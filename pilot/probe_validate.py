"""Step 0d: validate probe questions (clean false alarms, a larger list, robot frames).

    python pilot/probe_validate.py nyu    # part A -> runs/pilot/probe_v_nyu.jsonl
    python pilot/probe_validate.py tum    # part B -> runs/pilot/probe_v_tum.jsonl
    python pilot/probe_validate.py report # -> runs/pilot/probe_v_report.json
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
sys.path.insert(0, str(ROOT / "demo"))
from bqm import jev  # noqa: E402

VC = json.loads((ROOT / "pilot/probe_validate_config.json").read_text())
OUT = ROOT / "runs/pilot"
V, TH = VC["vocabulary"], VC["threshold"]


def probe(jpeg_bytes, ref):
    ans, usage, ms = jev.ask({k: jev.noul(VC["probe_template"].format(name=k)) for k in V}, images={ref: jpeg_bytes})
    return {k: ans[k]["noul"] for k in V}, ms


def nyu():
    import probe as p0
    rows, js = p0.jobs()
    def one(j):
        p, ms = probe(p0.pilot.jpeg(rows[j[0]]), f"img-{j[0]}")
        return {"image": j[0], "p": p, "ms": ms}
    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(one, js))
    (OUT / "probe_v_nyu.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def tum():
    import view_anchor as va
    views = va.views_1hz()
    def one(v):
        p, ms = probe(v.rgb, f"view-{v.id}")
        return {"view": v.id, "t": v.t, "p": p, "ms": ms}
    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(one, views))
    (OUT / "probe_v_tum.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def report():
    rep = {}
    a = [json.loads(l) for l in (OUT / "probe_v_nyu.jsonl").open()]
    imp = VC["impossible_indoors"]
    yes = [(r["image"], k, round(r["p"][k], 2)) for r in a for k in imp if r["p"][k] >= TH]
    f = len(yes) / (len(a) * len(imp))
    rng = random.Random(0)
    flat = [r["p"][k] >= TH for r in a for k in imp]
    sim = {k: round(float(np.mean([any(rng.choice(flat) for _ in range(k)) for _ in range(20000)])), 3)
           for k in (10, 30, 50, 100, 200, 500)}
    rep["A_nyu"] = {"images": len(a), "probes_per_call": len(V), "median_ms": int(np.median([r["ms"] for r in a])),
                    "impossible_probes": len(a) * len(imp), "confident_yes_on_impossible": yes,
                    "false_yes_rate_f": round(f, 4),
                    "p_false_fire_by_absent_kinds_formula": {k: round(1 - (1 - f) ** k, 3) for k in sim},
                    "p_false_fire_by_absent_kinds_resampled": sim,
                    "mean_p_on_impossible": round(float(np.mean([r["p"][k] for r in a for k in imp])), 4)}
    b = sorted((json.loads(l) for l in (OUT / "probe_v_tum.jsonl").open()), key=lambda r: r["t"])
    covered, trig = set(), []
    for r in b:
        fired = sorted(k for k in V if r["p"][k] >= TH and k not in covered)
        if fired:
            trig.append({"view": r["view"], "t": r["t"], "kinds": fired})
            covered |= set(fired)
    st = lambda p: "yes" if p >= TH else "no" if p <= 1 - TH else "unsure"  # noqa: E731
    blips = {}
    for k in V:
        s = [st(r["p"][k]) for r in b]
        n = sum(1 for x, y, z in zip(s, s[1:], s[2:]) if x == z and x != y and {x, y} == {"yes", "no"})
        if n:
            blips[k] = n
    rep["B_tum"] = {"views": len(b), "median_ms": int(np.median([r["ms"] for r in b])), "trigger_views": len(trig),
                    "triggers": trig, "kinds_ever_confident_yes": sorted(covered),
                    "confident_blips_by_kind": blips,
                    "missed_by_old_build": {k: next((r["t"] for r in b if r["p"][k] >= TH), None)
                                            for k in ("teddy bear", "potted plant", "cell phone")}}
    (OUT / "probe_v_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    {"nyu": nyu, "tum": tum, "report": report}[sys.argv[1]]()
