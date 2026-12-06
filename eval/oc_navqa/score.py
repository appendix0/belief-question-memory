"""Score an OC-NaVQA run directory written by run.py.

    python eval/oc_navqa/score.py runs/oc_navqa/<run_id> [--judge-text]

Per-question errors follow DAAAM's scripts/eval_navqa.py `evaluate_output` (BSD-3-Clause, MIT-SPARK/DAAAM):
position = Euclidean distance in metres to the ground truth, a missing answer scored as [0, 0, 0] (DAAAM) and,
separately, counted as missing; binary = exact "yes"/"no" match; time = |gt minutes ago - (t_q - predicted
seconds) / 60|; duration = |gt minutes - predicted seconds / 60|; text = LLM judge (DAAAM's prompt), off by
default as in DAAAM and the public NaVQA evaluation. Summary: DAAAM's means plus medians, share of positions
within 15 m, share of times within 2 min, and balanced binary accuracy. Writes scores.json beside the answers.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

JUDGE_MODEL = "gpt-5-mini"
JUDGE_PROMPT = (
    "You grade answers to questions about what a robot observed. Decide whether the predicted answer conveys "
    "the same content as the reference answer. Treat near-synonyms and adjacent colours or materials as matches "
    "(white and beige, orange and red, metal and steel) and ignore phrasing, units and extra detail. A different "
    "object, colour family, count, direction or name, or a refusal to answer, is wrong.\n"
    "Question: {question}\nReference answer: {reference}\nPredicted answer: {predicted}\n"
    "Reply with exactly one word: yes or no."
)


def error_of(a, judge=None):
    t, gt, pred = a["type"], a["answers"], a["prediction"]
    e = {"missing": pred is None}
    if t == "position":
        p = np.array(pred if pred is not None else [0.0, 0.0, 0.0], float)
        e["position_error"] = float(np.linalg.norm(np.array(gt["position"], float) - p))
    elif t == "binary":
        g = next(x.lower().strip() for x in gt["text"] if x.lower().strip() in ("yes", "no"))
        e["binary_iscorrect"], e["binary_ground_truth"] = int((pred or "unknown") == g), g
    elif t == "time":
        e["time_error"] = abs(float(gt["time"]) - (a["t_q"] - (pred if pred is not None else 0.0)) / 60.0)
    elif t == "duration":
        e["duration_error"] = abs(float(gt["duration"]) - (pred if pred is not None else 0.0) / 60.0)
    elif t == "text" and judge and pred is not None:
        e["text_iscorrect"] = judge(a["question"].split("\n")[-1].strip(), gt["text"][0], str(pred))
    return e


def summary(rows):
    def vals(types, key):
        return [r["error"][key] for r in rows if r["type"] in types and key in r["error"]]
    pos, tim = vals(("position",), "position_error"), vals(("time",), "time_error") + vals(("duration",), "duration_error")
    binr = [r for r in rows if r["type"] == "binary"]
    by = {g: [r["error"]["binary_iscorrect"] for r in binr if r["error"]["binary_ground_truth"] == g] for g in ("yes", "no")}
    acc = vals(("binary",), "binary_iscorrect") + vals(("text",), "text_iscorrect")
    s = {
        "questions": len(rows),
        "by_type": {t: sum(1 for r in rows if r["type"] == t) for t in ("position", "time", "duration", "binary", "text")},
        "missing": {t: sum(1 for r in rows if r["type"] == t and r["error"]["missing"]) for t in
                    ("position", "time", "duration", "binary", "text")},
        "binary_accuracy": float(np.mean(vals(("binary",), "binary_iscorrect"))) if binr else None,
        "binary_balanced_accuracy": float(np.mean([np.mean(v) for v in by.values() if v])) if binr else None,
        "question_accuracy": float(np.mean(acc)) if acc else None,
        "spatial_error_mean_m": float(np.mean(pos)) if pos else None,
        "spatial_error_median_m": float(np.median(pos)) if pos else None,
        "spatial_within_15m": float(np.mean(np.array(pos) <= 15)) if pos else None,
        "temporal_error_mean_min": float(np.mean(tim)) if tim else None,
        "temporal_error_median_min": float(np.median(tim)) if tim else None,
        "temporal_within_2min": float(np.mean(np.array(tim) <= 2)) if tim else None,
        "answer_tokens": {k: sum(r["tokens"][k] for r in rows) for k in ("input_tokens", "output_tokens")},
        "prediction_from": {k: sum(1 for r in rows if r["prediction_from"] == k) for k in ("pointed", "stated", "none")},
    }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--judge-text", action="store_true")
    a = ap.parse_args()
    d = Path(a.run_dir)
    judge, llm = None, None
    if a.judge_text:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from bqm.llm import LLM
        llm = LLM(JUDGE_MODEL)

        def judge(q, ref, pred):
            # DAAAM's prompt; our client returns JSON, so the one-word reply is wrapped in {"verdict": ...}
            v = str(llm.json(JUDGE_PROMPT.format(question=q, reference=ref, predicted=pred)
                             + '\nReturn JSON: {"verdict": "yes" or "no"}', "").get("verdict", "")).strip().lower()
            assert v.startswith(("yes", "no")), v
            return int(v.startswith("yes"))
    rows = [json.loads(l) for l in (d / "answers.jsonl").read_text().splitlines()]
    for r in rows:
        r["error"] = error_of(r, judge)
    man = json.loads((d / "manifest.json").read_text())
    out = {"run_id": man["run_id"], "commit": man["commit"], "dirty": man["dirty"], "judge_text": a.judge_text,
           "judge_models_reported": sorted(llm.models_seen) if llm else None,
           "summary": summary(rows), "per_question": [{k: r[k] for k in ("id", "type", "prediction", "error")} for r in rows]}
    (d / "scores.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
