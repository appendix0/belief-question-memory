"""Step 0b: does the critic's novelty question fire when a present object is left out of the list?

    python pilot/novelty.py      # writes runs/pilot/novelty.jsonl and novelty_report.json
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
OUT = ROOT / "runs/pilot"


def main():
    rows = pilot.load_rows()
    imgs = sorted({json.loads(l)["image"] for l in pilot.QFILE.open()})[:NC["n_images"]]
    rng = random.Random(pilot.CFG["seed"] + 2)
    jobs = []
    for i in imgs:
        ar = pilot.areas(rows[i])
        present = [c for c in pilot.CFG["classes"] if ar.get(c, 0) > 0]
        big = [c for c in present if ar[c] >= NC["drop_min_area"]]
        if not big:
            continue
        extra = ["Other small objects are visible."] if ar.get("otherprop", 0) >= 0.01 else []
        st = lambda cs: [NC["statement_template"].format(name=c) for c in cs] + extra  # noqa: E731
        drop = rng.choice(big)
        jobs.append((i, drop, st(present), st([c for c in present if c != drop])))

    def one(job):
        i, drop, full, dropped = job
        q = lambda items: jev.noul(NC["question"].format(items="; ".join(items)))  # noqa: E731
        ans, usage, ms = jev.ask({"all_listed": q(full), "one_dropped": q(dropped)},
                                 images={f"img-{i}": pilot.jpeg(rows[i])})
        return {"image": i, "dropped": drop, "n_listed": len(full),
                "p_all_listed": ans["all_listed"]["noul"], "p_one_dropped": ans["one_dropped"]["noul"], "ms": ms}

    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(one, jobs))
    (OUT / "novelty.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    a = np.array([r["p_all_listed"] for r in recs])
    d = np.array([r["p_one_dropped"] for r in recs])
    auroc = float(np.mean([(x > y) + 0.5 * (x == y) for x in d for y in a]))
    rep = {"images": len(recs), "mean_p_all_listed": round(float(a.mean()), 3),
           "mean_p_one_dropped": round(float(d.mean()), 3), "auroc_dropped_vs_all": round(auroc, 3),
           "recall_one_dropped_at_0.85": round(float((d >= NC["threshold"]).mean()), 3),
           "fires_on_all_listed_at_0.85": round(float((a >= NC["threshold"]).mean()), 3),
           "recall_one_dropped_at_0.5": round(float((d >= 0.5).mean()), 3),
           "fires_on_all_listed_at_0.5": round(float((a >= 0.5).mean()), 3),
           "paired_dropped_higher": round(float((d > a).mean()), 3)}
    (OUT / "novelty_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
