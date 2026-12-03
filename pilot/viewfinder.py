"""Step 0e: the probe-question view-finder, full evaluation (config: pilot/viewfinder_config.json).

    python pilot/viewfinder.py coco     # M1, M2 (300 COCO images, 80 probes) -> runs/viewfinder/coco.jsonl
    python pilot/viewfinder.py callsize # M3 (first 100 images, 289 probes)    -> callsize.jsonl
    python pilot/viewfinder.py speed    # M4 (20 images, 1..289 probes)        -> speed.jsonl
    python pilot/viewfinder.py streams  # M5 (4 TUM sequences at 1 Hz)         -> streams.jsonl
    python pilot/viewfinder.py report   # -> report.json
"""
import io
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bqm import jev  # noqa: E402

C = json.loads((ROOT / "pilot/viewfinder_config.json").read_text())
OUT = ROOT / "runs/viewfinder"
COCO = ROOT / "data/coco"
TUM = ROOT / "data/tum"
V, TH, NO = C["vocabulary"], C["threshold"], C["confident_no"]
SEQS = ["rgbd_dataset_freiburg1_room", "rgbd_dataset_freiburg1_desk", "rgbd_dataset_freiburg1_desk2",
        "rgbd_dataset_freiburg3_long_office_household"]


def probe(img, ref, kinds):
    ans, usage, ms = jev.ask({k: jev.noul(C["probe_template"].format(name=k)) for k in kinds}, images={ref: img})
    return {k: ans[k]["noul"] for k in kinds}, ms, usage.get("input_tokens")


def write(name, recs):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in recs))


def read(name):
    return [json.loads(l) for l in (OUT / name).open()]


# ---------- COCO sample and truth ----------
def coco_sample():
    ann = json.loads((COCO / "annotations/instances_val2017.json").read_text())
    names = {c["id"]: c["name"] for c in ann["categories"]}
    imgs = {i["id"]: i for i in ann["images"]}
    area = {}
    for a in ann["annotations"]:
        im = imgs[a["image_id"]]
        k = names[a["category_id"]]
        frac = a["area"] / (im["width"] * im["height"])
        area.setdefault(a["image_id"], {})[k] = max(frac, area.get(a["image_id"], {}).get(k, 0))
    cc = C["coco"]
    ok = sorted(i for i, ks in area.items() if set(ks) & set(cc["indoor_kinds"]) and not set(ks) & set(cc["impossible_indoors"]))
    pick = random.Random(cc["seed"]).sample(ok, cc["n_images"])
    return [{"id": i, "url": imgs[i]["coco_url"], "file": imgs[i]["file_name"], "present": area[i]} for i in pick]


def coco_image(s):
    f = COCO / "val2017" / s["file"]
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(urllib.request.urlopen(s["url"], timeout=60).read())
    b = f.read_bytes()
    im = Image.open(io.BytesIO(b))
    if min(im.size) < 280:  # amendment 1: Jev's minimum side
        k = 280 / min(im.size)
        buf = io.BytesIO()
        im.convert("RGB").resize((round(im.width * k), round(im.height * k))).save(buf, "JPEG", quality=95)
        b = buf.getvalue()
    return b


def coco():
    sample = coco_sample()
    def one(s):
        p, ms, tok = probe(coco_image(s), f"img-{s['id']}", V)
        return {"id": s["id"], "present": s["present"], "p": p, "ms": ms, "input_tokens": tok}
    for s in sample:          # download first, so the timed run measures Jev only
        coco_image(s)
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(one, sample))
    write("coco.jsonl", recs)
    (OUT / "coco_wall.json").write_text(json.dumps({"calls": len(recs), "wall_s": round(time.time() - t0, 1), "workers": 4}))


def callsize():
    sample = coco_sample()[:100]
    kinds = V + C["extra_kinds"]
    def one(s):
        p, ms, tok = probe(coco_image(s), f"img-{s['id']}", kinds)
        return {"id": s["id"], "p": p, "ms": ms, "input_tokens": tok}
    with ThreadPoolExecutor(4) as ex:
        write("callsize.jsonl", list(ex.map(one, sample)))


def speed():
    sample = coco_sample()[100:120]
    kinds = V + C["extra_kinds"]
    recs = []
    for s in sample:
        img = coco_image(s)
        for n in (1, 10, 40, 80, 160, len(kinds)):
            _, ms, tok = probe(img, f"img-{s['id']}", kinds[:n])
            recs.append({"id": s["id"], "n_probes": n, "ms": ms, "input_tokens": tok})
    write("speed.jsonl", recs)


def tum_views(seq):
    d = TUM / seq
    rows = [l.split() for l in (d / "rgb.txt").read_text().splitlines() if not l.startswith("#")]
    out, nxt = [], float(rows[0][0])
    for ts, path in ((float(r[0]), r[1]) for r in rows):
        if ts >= nxt:
            nxt = ts + 1.0
            buf = io.BytesIO()
            Image.open(d / path).convert("RGB").save(buf, "JPEG", quality=90)
            out.append((round(ts - float(rows[0][0]), 2), buf.getvalue()))
    return out


def streams():
    recs = []
    for seq in SEQS:
        vs = tum_views(seq)
        def one(tv):
            p, ms, tok = probe(tv[1], "view", V)
            return {"seq": seq, "t": tv[0], "p": p, "ms": ms, "input_tokens": tok}
        with ThreadPoolExecutor(4) as ex:
            recs += list(ex.map(one, vs))
    write("streams.jsonl", recs)


# ---------- analysis ----------
def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):  # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def size(frac):
    return "small" if frac < 0.01 else "medium" if frac < 0.10 else "large"


def presence(recs, kinds=V):
    ys, ps, sz = [], [], []
    for r in recs:
        for k in kinds:
            ys.append(k in r["present"])
            ps.append(r["p"][k])
            sz.append(size(r["present"][k]) if k in r["present"] else None)
    ys, ps = np.array(ys), np.array(ps)
    yes, no = ps >= TH, ps <= NO
    bins = np.minimum((ps * 10).astype(int), 9)
    ece = sum(abs(ys[bins == b].mean() - ps[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    out = {"probes": int(len(ps)), "positives": int(ys.sum()), "auroc": round(auroc(ps[ys], ps[~ys]), 4),
           "precision_at_0.85": round(float(ys[yes].mean()), 4), "recall_at_0.85": round(float(yes[ys].mean()), 4),
           "confident_no_accuracy": round(float((~ys[no]).mean()), 4), "unsure_share": round(float((~yes & ~no).mean()), 4),
           "false_yes_rate_on_absent": round(float(yes[~ys].mean()), 5), "ece": round(float(ece), 4),
           "recall_by_size": {s: {"n": int(sum(1 for z in sz if z == s)),
                                  "recall": round(float(np.mean([y for y, z in zip(yes, sz) if z == s])), 4)}
                              for s in ("small", "medium", "large")}}
    return out


def report():
    rep = {"config": "pilot/viewfinder_config.json"}
    recs = read("coco.jsonl")
    rep["M1_presence"] = presence(recs)
    per = {}
    for k in V:
        pos = [r["p"][k] for r in recs if k in r["present"]]
        if len(pos) >= 10:
            neg = [r["p"][k] for r in recs if k not in r["present"]]
            per[k] = {"n": len(pos), "recall": round(float(np.mean(np.array(pos) >= TH)), 3),
                      "false_yes": int(sum(p >= TH for p in neg)), "auroc": round(auroc(pos, neg), 3)}
    rep["M1_presence"]["per_kind"] = dict(sorted(per.items(), key=lambda kv: kv[1]["recall"]))
    # M2: view-finder trials
    trials = []
    for r in recs:
        for k, frac in r["present"].items():
            unc = [x for x in V if x not in r["present"] or x == k]
            trials.append({"size": size(frac), "hit": max(r["p"][x] for x in unc) >= TH, "own": r["p"][k] >= TH})
    ff = []
    for r in recs:
        unc = {x: r["p"][x] for x in V if x not in r["present"]}
        top = max(unc, key=unc.get)
        if unc[top] >= TH:
            ff.append({"id": r["id"], "kind": top, "p": round(unc[top], 3)})
    rep["M2_viewfinder"] = {
        "one_new_object_trials": len(trials),
        "hit_rate": round(float(np.mean([t["hit"] for t in trials])), 4),
        "attributable_hit_rate": round(float(np.mean([t["own"] for t in trials])), 4),
        "by_size": {s: {"n": sum(t["size"] == s for t in trials),
                        "hit": round(float(np.mean([t["hit"] for t in trials if t["size"] == s])), 4),
                        "attributable": round(float(np.mean([t["own"] for t in trials if t["size"] == s])), 4)}
                    for s in ("small", "medium", "large")},
        "complete_list_views": len(recs), "false_fire_rate_upper_bound": round(len(ff) / len(recs), 4),
        "false_fires": ff}
    # M3: call size
    cs = {r["id"]: r for r in read("callsize.jsonl")}
    base = [r for r in recs if r["id"] in cs]
    big = [{**r, "p": {k: cs[r["id"]]["p"][k] for k in V}} for r in base]
    d = [abs(cs[r["id"]]["p"][k] - r["p"][k]) for r in base for k in V]
    pb, pg = presence(base), presence(big)
    rep["M3_call_size"] = {"images": len(base), "probes": len(V) + len(C["extra_kinds"]),
                           "mean_abs_dp_on_coco_80": round(float(np.mean(d)), 4),
                           "share_dp_over_0.2": round(float(np.mean(np.array(d) > 0.2)), 4),
                           "80_probes": {k: pb[k] for k in ("auroc", "precision_at_0.85", "recall_at_0.85")},
                           "289_probes": {k: pg[k] for k in ("auroc", "precision_at_0.85", "recall_at_0.85")},
                           "median_ms_80": int(np.median([r["ms"] for r in base])),
                           "median_ms_289": int(np.median([cs[i]["ms"] for i in cs]))}
    # M4: speed
    sp = read("speed.jsonl")
    wall = json.loads((OUT / "coco_wall.json").read_text())
    rep["M4_speed"] = {"by_probe_count": {n: {"median_ms": int(np.median([r["ms"] for r in sp if r["n_probes"] == n])),
                                              "p95_ms": int(np.percentile([r["ms"] for r in sp if r["n_probes"] == n], 95)),
                                              "median_input_tokens": int(np.median([r["input_tokens"] for r in sp if r["n_probes"] == n]))}
                                          for n in sorted({r["n_probes"] for r in sp})},
                       "throughput_calls_per_s_at_4_workers": round(wall["calls"] / wall["wall_s"], 2),
                       "coco_80_probe_calls": {"median_ms": int(np.median([r["ms"] for r in recs])),
                                               "p95_ms": int(np.percentile([r["ms"] for r in recs], 95)),
                                               "p99_ms": int(np.percentile([r["ms"] for r in recs], 99))}}
    # M5: streams
    st = read("streams.jsonl")
    s5 = {}
    for seq in SEQS:
        b = sorted((r for r in st if r["seq"] == seq), key=lambda r: r["t"])
        covered, trig = set(), []
        for r in b:
            fired = sorted(k for k in V if r["p"][k] >= TH and k not in covered)
            if fired:
                trig.append([r["t"], fired])
                covered |= set(fired)
        lab = lambda p: "yes" if p >= TH else "no" if p <= NO else "u"  # noqa: E731
        blips = 0
        for k in V:
            s = [lab(r["p"][k]) for r in b]
            blips += sum(1 for x, y, z in zip(s, s[1:], s[2:]) if x == z and {x, y} == {"yes", "no"})
        minutes = len(b) / 60
        s5[seq] = {"views": len(b), "minutes": round(minutes, 2), "trigger_views": len(trig),
                   "triggers_per_minute": round(len(trig) / minutes, 2), "kinds_detected": sorted(covered),
                   "confident_blips": blips, "blips_per_kind_minute": round(blips / (len(V) * minutes), 5),
                   "median_ms": int(np.median([r["ms"] for r in b])), "triggers": trig}
    rep["M5_streams"] = s5
    tok = float(np.median([r["input_tokens"] for r in recs]))
    rep["efficiency"] = {"jev_calls_per_view": 1, "median_input_tokens_per_view_80_probes": int(tok),
                         "input_tokens_per_robot_hour_1hz": int(tok * 3600),
                         "usd_per_robot_hour_1hz": round(tok * 3600 * jev.PRICE_PER_M_INPUT / 1e6, 3)}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "M5_streams"}, indent=1)[:6000])


if __name__ == "__main__":
    {"coco": coco, "callsize": callsize, "speed": speed, "streams": streams, "report": report}[sys.argv[1]]()
