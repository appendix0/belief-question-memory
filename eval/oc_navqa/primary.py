"""Primary outcome of the OC-NaVQA preregistration (§10), from run directories written by run.py.

    python eval/oc_navqa/primary.py runs/oc_navqa/<run_id> [<run_id> ...] [--out FILE]
    python eval/oc_navqa/primary.py <run group> [<run group> ...]   # pooled: every answers.jsonl below each group

Share correct over the non-text questions: position within 15 m of the ground truth, time or duration
within 2 min, yes/no by exact match. A missing answer is wrong (score.py's DAAAM metrics instead score
it as [0, 0, 0] or 0 s, which can land within the threshold). Per arm: the mean of the per-run shares.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import score

POSITION_M, TIME_MIN = 15.0, 2.0


def correct(row):
    """1 if a non-text answer is correct under §10, 0 if not; None for text (not in the primary outcome)."""
    e = score.error_of(row)
    if row["type"] == "text":
        return None
    if e["missing"]:
        return 0
    if row["type"] == "position":
        return int(e["position_error"] <= POSITION_M)
    if row["type"] == "time":
        return int(e["time_error"] <= TIME_MIN)
    if row["type"] == "duration":
        return int(e["duration_error"] <= TIME_MIN)
    return e["binary_iscorrect"]


def run_share(run_dir):
    d = Path(run_dir)
    rows = [json.loads(l) for l in (d / "answers.jsonl").read_text().splitlines()]
    per_q = {r["id"]: c for r in rows if (c := correct(r)) is not None}
    man = json.loads((d / "manifest.json").read_text())
    return {"run_id": man["run_id"], "arm": man["arm"], "commit": man["commit"], "dirty": man["dirty"],
            "questions": len(per_q), "share_correct": float(np.mean(list(per_q.values()))) if per_q else None,
            "per_question": per_q}


def pooled(group):
    """One run over several sequences: every run directory (answers.jsonl + manifest.json) below `group`, split by
    arm; the share is over all their non-text questions together (pooled, not a mean of per-sequence shares)."""
    by = {}
    for ans in sorted(Path(group).rglob("answers.jsonl")):
        r = run_share(ans.parent)
        by.setdefault(r["arm"], []).append(r)
    out = []
    for arm, rs in by.items():
        per_q = {q: c for r in rs for q, c in r["per_question"].items()}
        out.append({"run_id": f"{Path(group).name}:{arm}", "arm": arm, "commit": sorted({r["commit"] for r in rs}),
                    "dirty": any(r["dirty"] for r in rs), "sequences": len(rs), "questions": len(per_q),
                    "share_correct": float(np.mean(list(per_q.values()))) if per_q else None, "per_question": per_q})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    runs = [r for d in a.run_dirs for r in ([run_share(d)] if (Path(d) / "answers.jsonl").exists() else pooled(d))]
    arms = {}
    for r in runs:
        arms.setdefault(r["arm"], []).append(r["share_correct"])
    out = {"runs": runs, "arms": {k: {"runs": len(v), "per_run": v, "mean": float(np.mean(v))} for k, v in arms.items()}}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"arms": out["arms"], "runs": [{k: r[k] for k in ("run_id", "arm", "questions", "share_correct")}
                                                    for r in runs]}, indent=2))


if __name__ == "__main__":
    main()
