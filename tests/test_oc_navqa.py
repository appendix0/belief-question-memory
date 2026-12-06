"""OC-NaVQA harness: the runner's answer records score the way DAAAM's eval_navqa.py scores them."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval/oc_navqa"))
import run  # noqa: E402
import score  # noqa: E402


def record(q, raw):
    """What run.py writes for one question, given the answerer's raw reply."""
    pred, how = run.prediction(q, raw)
    return {"id": "x", "type": q["type"], "t_q": q["t_q"], "question": q["question"], "answers": q["answers"],
            "prediction": pred, "prediction_from": how, "raw": raw, "read": None, "error": None,
            "tokens": {"calls": 1, "input_tokens": 10, "output_tokens": 2}}


class Scoring(unittest.TestCase):
    def q(self, t, answers, t_q=600.0):
        return {"type": t, "t_q": t_q, "answers": answers, "question": f"The current time is {t_q} ...\n Q?"}

    def test_position_pointed_beats_stated(self):
        q = self.q("position", {"position": [3.0, 4.0, 0.0]})
        r = record(q, {"position_xyz": [0.0, 0.0, 0.0], "value": [3.0, 4.0, 0.0]})
        self.assertEqual(r["prediction_from"], "pointed")
        self.assertAlmostEqual(score.error_of(r)["position_error"], 5.0)

    def test_missing_position_scores_as_origin_like_daaam(self):
        q = self.q("position", {"position": [3.0, 4.0, 0.0]})
        e = score.error_of(record(q, {"value": "near the door"}))
        self.assertEqual((e["missing"], e["position_error"]), (True, 5.0))

    def test_time_is_minutes_ago_from_seconds_since_start(self):
        q = self.q("time", {"time": 4.0}, t_q=600.0)          # truth: 4 min before 600 s = 360 s
        self.assertAlmostEqual(score.error_of(record(q, {"value": 360}))["time_error"], 0.0)
        self.assertAlmostEqual(score.error_of(record(q, {"value": "300"}))["time_error"], 1.0)

    def test_duration_in_seconds(self):
        q = self.q("duration", {"duration": 2.3})
        self.assertAlmostEqual(score.error_of(record(q, {"value": 138}))["duration_error"], 0.0)

    def test_binary_exact(self):
        q = self.q("binary", {"text": ["Yes"]})
        self.assertEqual(score.error_of(record(q, {"value": "yes"}))["binary_iscorrect"], 1)
        self.assertEqual(score.error_of(record(q, {"value": "probably"}))["binary_iscorrect"], 0)

    def test_summary_reads_every_field_the_runner_writes(self):
        rows = [record(self.q("position", {"position": [0, 0, 20]}), {"value": [0, 0, 0]}),
                record(self.q("time", {"time": 1.0}), {"value": 540}),
                record(self.q("binary", {"text": ["no"]}), {"value": "no"}),
                record(self.q("text", {"text": ["red"]}), {"value": "red"})]
        for r in rows:
            r["error"] = score.error_of(r)
        s = score.summary(json.loads(json.dumps(rows)))
        self.assertEqual((s["questions"], s["spatial_within_15m"], s["temporal_within_2min"], s["binary_accuracy"]),
                         (4, 0.0, 1.0, 1.0))
        self.assertEqual(s["answer_tokens"], {"input_tokens": 40, "output_tokens": 8})


class Questions(unittest.TestCase):
    def test_sequence_0_loads_with_corrected_positions(self):
        qs = run.load_questions(0)
        self.assertEqual(len(qs), 30)
        self.assertTrue(all(len(q["answers"]["position"]) == 3 for q in qs if q["type"] == "position"))
        self.assertTrue(all(q["question"].startswith("The current time is") for q in qs))


class Geometry(unittest.TestCase):
    def test_pose_matches_the_position_stated_in_questions(self):
        import coda
        s = coda.Sequence(0)
        for q in run.load_questions(0):
            T, _ = s.world_from_lidar(s.t0 + q["t_q"])
            self.assertLess(np.linalg.norm(T[:3, 3] - np.array(q["at"])), 0.5, q["question"][:60])


class FramesArm(unittest.TestCase):
    """The comparison arm sees every 32nd second up to t_q, nothing later, and its pointing is lifted to 3D."""

    def test_stride_cutoff_and_grounding(self):
        import frames
        from bqm.writer import View

        class LLM:
            def __init__(self):
                self.seen = None
            def json(self, system, text, images=()):
                self.seen = (json.loads(text), len(images))
                return {"answer": "there", "position": {"frame": "K1", "u": 320, "v": 240}, "value": [0, 0, 0]}
        llm = LLM()
        fa = frames.FramesAnswerer(llm, ROOT / "configs/frames_answer_prompt.md", stride_s=32.0)
        depth = np.full((480, 640), 2.0)
        K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]
        for t in range(0, 200):
            fa.offer(View(f"v{t}", float(t), b"jpg", depth, K, np.eye(4).tolist()))
        self.assertEqual([round(v.t) for _, v in fa.frames], [0, 32, 64, 96, 128, 160, 192])
        r = fa.answer("Where?", tq=100.0)
        self.assertEqual([f["id"] for f in llm.seen[0]["frames"]], ["K0", "K1", "K2", "K3"])
        self.assertEqual(llm.seen[1], 4)
        self.assertEqual(r["position_xyz"], [0.0, 0.0, 2.0])
        q = {"type": "position", "t_q": 100.0, "answers": {"position": [0, 0, 0]}, "question": "q"}
        self.assertEqual(run.prediction(q, r), ([0.0, 0.0, 2.0], "pointed"))


class PrimaryOutcome(unittest.TestCase):
    """Preregistration §10: a missing answer is wrong, even where DAAAM's placeholder lands within the threshold."""

    def test_missing_is_wrong_near_origin_and_short_duration(self):
        import primary
        near = Scoring.q(None, "position", {"position": [0.0, 11.1, 0.0]})       # like SHORT_f2: 11.1 m from origin
        short = Scoring.q(None, "duration", {"duration": 1.0})                     # like SHORT_39: 1 min
        self.assertEqual(primary.correct(record(near, {"value": "somewhere"})), 0)
        self.assertEqual(primary.correct(record(short, {"value": None})), 0)
        self.assertEqual(primary.correct(record(near, {"value": [0.0, 0.0, 0.0]})), 1)   # a stated answer counts
        self.assertEqual(primary.correct(record(short, {"value": 70})), 1)
        self.assertIsNone(primary.correct(record(Scoring.q(None, "text", {"text": ["red"]}), {"value": "red"})))

    def test_run_share_over_non_text_questions(self):
        import tempfile
        import primary
        rows = [record(Scoring.q(None, "binary", {"text": ["yes"]}), {"value": "yes"}),
                record(Scoring.q(None, "time", {"time": 1.0}), {"value": None}),
                record(Scoring.q(None, "text", {"text": ["red"]}), {"value": "blue"})]
        for i, r in enumerate(rows):
            r["id"] = f"q{i}"
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            (Path(d) / "manifest.json").write_text(json.dumps({"run_id": "r", "arm": "memory", "commit": "c", "dirty": False}))
            s = primary.run_share(d)
        self.assertEqual((s["questions"], s["share_correct"]), (2, 0.5))


class PooledOutcome(unittest.TestCase):
    def test_one_run_pooled_over_sequences_split_by_reader(self):
        import tempfile
        import primary
        def write(d, arm, oks):
            d.mkdir(parents=True)
            rows = []
            for i, ok in enumerate(oks):
                r = record(Scoring.q(None, "binary", {"text": ["yes"]}), {"value": "yes" if ok else "no"})
                r["id"] = f"{d.parent.name}-{i}"
                rows.append(r)
            (d / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            (d / "manifest.json").write_text(json.dumps({"run_id": d.name, "arm": arm, "commit": "c", "dirty": False}))
        with tempfile.TemporaryDirectory() as t:
            g = Path(t) / "r1"
            write(g / "seq3" / "records", "records", [1, 0, 0, 0])        # 1/4
            write(g / "seq4" / "records", "records", [1, 1])              # 2/2 -> pooled 3/6, not mean(0.25, 1)
            write(g / "seq3" / "hybrid", "hybrid", [1, 1, 1, 0])
            out = {r["arm"]: r for r in primary.pooled(g)}
        self.assertEqual((out["records"]["sequences"], out["records"]["questions"], out["records"]["share_correct"]),
                         (2, 6, 0.5))
        self.assertEqual(out["hybrid"]["share_correct"], 0.75)


class MemoryArmPosition(unittest.TestCase):
    """A malformed position reply must not lose the answer (the frames arm already checks its form)."""

    def test_malformed_position_keeps_stated_value(self):
        import tempfile
        from bqm.answer import Answerer
        from bqm.store import Memory

        class LLM:
            def json(self, system, text, images=()):
                return {"answer": "there", "position": [1, 2], "value": [1.0, 2.0, 3.0]}
        with tempfile.TemporaryDirectory() as d:
            mem = Memory(Path(d) / "m.sqlite", gap_s=1.5)
            r = Answerer(mem, LLM(), ROOT / "configs/answer_prompt.md").answer("Where?", 10.0, at=[0, 0, 0])
            for bad in ({"observation": "F1"}, "F1"):
                LLM.json = lambda self, s, t, images=(), bad=bad: {"answer": "x", "position": bad, "value": [1, 2, 3]}
                Answerer(mem, LLM(), ROOT / "configs/answer_prompt.md").answer("Where?", 10.0, at=[0, 0, 0])
        q = {"type": "position", "t_q": 10.0, "answers": {"position": [0, 0, 0]}, "question": "q"}
        self.assertEqual(run.prediction(q, r), ([1.0, 2.0, 3.0], "stated"))


if __name__ == "__main__":
    unittest.main()
