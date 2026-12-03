"""Step 0c: probe questions in place of the novelty question.

Jev answers "A {kind} is visible" for every kind in the vocabulary (one call per image); code calls a
view new when a kind no belief covers gets a confident yes.

    python pilot/probe.py      # writes runs/pilot/probe.jsonl and probe_report.json
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))
from bqm import jev  # noqa: E402
import run as pilot  # noqa: E402

NC = json.loads((ROOT / "pilot/novelty_config.json").read_text())
PC = json.loads((ROOT / "pilot/probe_config.json").read_text())
OUT = ROOT / "runs/pilot"
CLASSES = pilot.CFG["classes"]
GROUP = {c: set(g) for g in pilot.CFG["confusion_groups"] for c in g}


def jobs():
    """The exact images and dropped classes of step 0b."""
    rows = pilot.load_rows()
    imgs = sorted({json.loads(l)["image"] for l in pilot.QFILE.open()})[:NC["n_images"]]
    rng = random.Random(pilot.CFG["seed"] + 2)
    out = []
    for i in imgs:
        ar = pilot.areas(rows[i])
        present = [c for c in CLASSES if ar.get(c, 0) > 0]
        big = [c for c in present if ar[c] >= NC["drop_min_area"]]
        if not big:
            continue
        out.append((i, rng.choice(big), present))
    return rows, out


def score(p, covered, rule):
    cov = set(covered)
    if rule == "group":
        cov |= {g for c in covered for g in GROUP.get(c, {c})}
    unc = {c: p[c] for c in CLASSES if c not in cov}
    top = max(unc, key=unc.get) if unc else None
    return (unc[top] if top else 0.0), top


def auroc(pos, neg):
    return float(np.mean([(x > y) + 0.5 * (x == y) for x in pos for y in neg]))


def main():
    rows, js = jobs()

    def one(job):
        i, drop, present = job
        ans, usage, ms = jev.ask({c: jev.noul(PC["probe_template"].format(name=c)) for c in CLASSES},
                                 images={f"img-{i}": pilot.jpeg(rows[i])})
        return {"image": i, "dropped": drop, "present": present, "p": {c: ans[c]["noul"] for c in CLASSES}, "ms": ms}

    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(one, js))
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    th = PC["threshold"]
    rep = {"images": len(recs), "probes_per_call": len(CLASSES),
           "median_ms": int(np.median([r["ms"] for r in recs])),
           "dropped_probe_recall_at_0.85": round(float(np.mean([r["p"][r["dropped"]] >= th for r in recs])), 3)}
    for rule in ("strict", "group"):
        d = [score(r["p"], [c for c in r["present"] if c != r["dropped"]], rule) for r in recs]
        a = [score(r["p"], r["present"], rule) for r in recs]
        ds, as_ = [x[0] for x in d], [x[0] for x in a]
        rep[rule] = {"auroc_dropped_vs_all": round(auroc(ds, as_), 3),
                     "recall_one_dropped": round(float(np.mean([x >= th for x in ds])), 3),
                     "fires_on_all_listed": round(float(np.mean([x >= th for x in as_])), 3),
                     "fired_by_the_dropped_class": round(float(np.mean(
                         [s >= th and top == r["dropped"] for (s, top), r in zip(d, recs)])), 3),
                     "false_fire_kinds": sorted({top for s, top in a if s >= th})}
    rep["step_0b"] = PC["compare_with"]
    (OUT / "probe_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
