"""Step 0: is Jev calibrated on real indoor frames?

    python pilot/run.py build      # sample images and questions (deterministic)
    python pilot/run.py ask        # one Jev call per image, all its questions (resumable)
    python pilot/run.py latency    # latency against questions per call
    python pilot/run.py report     # calibration, confident accuracy, go / no-go

Outputs go to runs/pilot/.
"""
import io
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bqm import jev  # noqa: E402

CFG = json.loads((ROOT / "pilot/config.json").read_text())
OUT = ROOT / "runs/pilot"
OUT.mkdir(parents=True, exist_ok=True)
QFILE, AFILE, LFILE = OUT / "questions.jsonl", OUT / "answers.jsonl", OUT / "latency.jsonl"


def load_rows():
    return pq.read_table(ROOT / "data/nyuv2/test.parquet").to_pylist()


def jpeg(row):
    buf = io.BytesIO()
    Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(
        buf, "JPEG", quality=CFG["jpeg_quality"])
    return buf.getvalue()


def areas(row):
    a = np.array(Image.open(io.BytesIO(row["label"]["bytes"])))
    v, c = np.unique(a, return_counts=True)
    names = CFG["label_names"]
    return {names[k - 1]: n / a.size for k, n in zip(v.tolist(), c.tolist()) if k > 0}


def build():
    rng = random.Random(CFG["seed"])
    rows = load_rows()
    idx = sorted(rng.sample(range(len(rows)), CFG["n_images"]))
    group = {c: g for g in CFG["confusion_groups"] for c in g}
    with QFILE.open("w") as f:
        for i in idx:
            ar = areas(rows[i])
            pos = [c for c in CFG["classes"] if ar.get(c, 0) >= CFG["positive_min_area"]]
            present_groups = {tuple(group[c]) for c in ar if c in group}
            neg = [c for c in CFG["classes"] if ar.get(c, 0) == 0
                   and (c not in group or tuple(group[c]) not in present_groups)]
            pos = rng.sample(pos, min(len(pos), CFG["positives_per_image"]))
            neg = rng.sample(neg, min(len(neg), CFG["negatives_per_image"]))
            for c, y in [(c, 1) for c in pos] + [(c, 0) for c in neg]:
                f.write(json.dumps({"image": i, "cls": c, "label": y,
                                    "area": round(ar.get(c, 0), 4)}) + "\n")
    qs = [json.loads(l) for l in QFILE.open()]
    print(f"{len(idx)} images, {len(qs)} questions, {sum(q['label'] for q in qs)} positive")


def ask_all():
    rows = load_rows()
    qs = [json.loads(l) for l in QFILE.open()]
    done = {json.loads(l)["image"] for l in AFILE.open()} if AFILE.exists() else set()
    by_img = {}
    for q in qs:
        by_img.setdefault(q["image"], []).append(q)
    todo = [i for i in by_img if i not in done]

    def one(i):
        questions = {f"q{k}": jev.noul(CFG["question_template"].format(name=q["cls"]))
                     for k, q in enumerate(by_img[i])}
        ans, usage, ms = jev.ask(questions, images={f"img-{i}": jpeg(rows[i])}, model=CFG["model"])
        return {"image": i, "ms": ms, "input_tokens": usage.get("input_tokens"),
                "answers": [{**q, "p": ans[f"q{k}"]["noul"]} for k, q in enumerate(by_img[i])]}

    with ThreadPoolExecutor(4) as ex, AFILE.open("a") as f:
        for n, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"{n}/{len(todo)}")
    print("done")


def latency():
    rows = load_rows()
    rng = random.Random(CFG["seed"] + 1)
    imgs = rng.sample(range(len(rows)), CFG["latency_probe"]["n_images"])
    with LFILE.open("w") as f:
        for i in imgs:
            img = {f"img-{i}": jpeg(rows[i])}
            for n in CFG["latency_probe"]["question_counts"]:
                qs = {f"q{k}": jev.noul(CFG["question_template"].format(name=c))
                      for k, c in enumerate(CFG["classes"][:n])}
                _, usage, ms = jev.ask(qs, images=img, model=CFG["model"])
                f.write(json.dumps({"image": i, "n_questions": n, "ms": ms,
                                    "input_tokens": usage.get("input_tokens")}) + "\n")
    print("done")


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def report():
    recs = [json.loads(l) for l in AFILE.open()]
    a = [x for r in recs for x in r["answers"]]
    p = np.array([x["p"] for x in a])
    y = np.array([x["label"] for x in a])
    t = CFG["thresholds"]
    conf = (p >= t["confident_yes"]) | (p <= t["confident_no"])
    conf_acc = ((p >= 0.5) == y)[conf].mean()
    out = {
        "images": len(recs), "answers": len(a), "positives": int(y.sum()),
        "ece_10bin": round(ece(p, y), 4),
        "brier": round(float(((p - y) ** 2).mean()), 4),
        "accuracy_at_0.5": round(float(((p >= 0.5) == y).mean()), 4),
        "confident_share": round(float(conf.mean()), 4),
        "confident_accuracy": round(float(conf_acc), 4),
        "unsure_share": round(float(1 - conf.mean()), 4),
        "recall_pos_at_0.5": round(float((p[y == 1] >= 0.5).mean()), 4),
        "false_yes_on_neg_at_0.5": round(float((p[y == 0] >= 0.5).mean()), 4),
        "reliability": [],
        "median_ms_per_call": int(np.median([r["ms"] for r in recs])),
        "median_input_tokens_per_call": int(np.median([r["input_tokens"] or 0 for r in recs])),
    }
    edges = np.linspace(0, 1, 11)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            out["reliability"].append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                                       "mean_p": round(float(p[m].mean()), 3),
                                       "frac_true": round(float(y[m].mean()), 3)})
    # positives by visible area
    out["positive_recall_by_area"] = []
    for lo, hi in [(0.01, 0.03), (0.03, 0.1), (0.1, 1.01)]:
        m = (y == 1) & (np.array([x["area"] for x in a]) >= lo) & (np.array([x["area"] for x in a]) < hi)
        if m.any():
            out["positive_recall_by_area"].append({"area": f"{lo}-{min(hi, 1)}", "n": int(m.sum()),
                                                   "recall_at_0.5": round(float((p[m] >= 0.5).mean()), 3)})
    # per class
    per = {}
    for x in a:
        per.setdefault(x["cls"], []).append(((x["p"] >= 0.5) == x["label"]))
    out["worst_classes"] = sorted(({"cls": c, "n": len(v), "acc": round(float(np.mean(v)), 3)}
                                   for c, v in per.items() if len(v) >= 8), key=lambda d: d["acc"])[:6]
    if LFILE.exists():
        lat = [json.loads(l) for l in LFILE.open()]
        out["latency_by_questions"] = [
            {"n_questions": n, "median_ms": int(np.median([r["ms"] for r in lat if r["n_questions"] == n])),
             "median_input_tokens": int(np.median([r["input_tokens"] for r in lat if r["n_questions"] == n]))}
            for n in CFG["latency_probe"]["question_counts"]]
    g = CFG["go_bars"]
    out["go"] = bool(out["ece_10bin"] <= g["ece_max"] and out["confident_accuracy"] >= g["confident_accuracy_min"])
    (OUT / "report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"build": build, "ask": ask_all, "latency": latency, "report": report}[sys.argv[1]]()
