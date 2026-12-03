"""Regression tests for the 2026-12-03 code review findings."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from bqm import geometry  # noqa: E402
from bqm.answer import Answerer  # noqa: E402
from bqm.store import Memory  # noqa: E402
from bqm.writer import Config, View, Writer  # noqa: E402
from test_worked_example import DEPTH, DESK_POSE, K, FakeLLM, ScriptedAuthor, ScriptedJev, clock  # noqa: E402


def run_example(tmp):
    mem = Memory(Path(tmp) / "m.sqlite", gap_s=120)
    w = Writer(mem, ScriptedAuthor(), Config(safety_net_s=3600), image_dir=Path(tmp) / "img", jev=ScriptedJev())
    v = lambda t: View(f"v{t}", t, b"\xff\xd8jpeg", DEPTH, K, DESK_POSE)  # noqa: E731
    w.process(v(clock(2, 40)))
    w.process(v(clock(2, 52)), turn={"text": "The headset next to the monitor is mine."})
    w.process(v(clock(11, 29)))
    return mem


class Review(unittest.TestCase):
    def test_every_record_cites_an_observation_or_turn(self):
        with tempfile.TemporaryDirectory() as d:
            m = run_example(d)
            obs = {r["id"] for r in m.db.execute("SELECT id FROM observations")}
            turns = {r["id"] for r in m.db.execute("SELECT id FROM turns")}
            for table in ("anchors", "beliefs", "events"):
                for r in m.db.execute(f"SELECT id, evidence FROM {table}"):
                    self.assertIn(r["evidence"], obs | turns, f"{table} {r['id']} cites {r['evidence']}")
            told = m.db.execute("SELECT evidence FROM beliefs WHERE source='told'").fetchone()
            self.assertIn(told["evidence"], turns)

    def test_new_place_lists_its_birth_observation(self):
        with tempfile.TemporaryDirectory() as d:
            m = run_example(d)
            first = m.read("P1", "observations")[0]
            self.assertEqual((first["t"], first["why"]), (clock(2, 40), "new"))

    def test_backproject_ignores_missing_depth(self):
        depth = np.full((480, 640), 2.0)
        depth[237:244, 317:321] = 0.0          # more than half the window has no depth
        xyz = geometry.backproject(320, 240, depth, K, DESK_POSE)
        self.assertAlmostEqual(float(xyz[2]), 2.0)
        self.assertIsNone(geometry.backproject(320, 240, np.zeros((480, 640)), K, DESK_POSE))

    def test_malformed_author_output_is_skipped(self):
        class Bad:
            def write(self, why, view, ctx, turn=None):
                return {"places": [{"key": "p1", "name": "desk"}, {"key": "p2", "name": "shelf", "pixel": [320, 240]}],
                        "objects": [{"name": "no key"}, "junk"],
                        "beliefs": [{"text": "A mug is on the shelf.", "place": "p2"},
                                    {"text": "Ghost place.", "place": "P99"}, {"place": "p2"}],
                        "identity_checks": [{"object": "O42", "question": "?"}], "mentions": [7]}

        class Jev:
            def __call__(self, qs, view, model):
                return {k: (0.95 if k == "__novel__" else 0.9) for k in qs}, {}

        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            Writer(m, Bad(), jev=Jev()).process(View("v0", 0.0, b"", DEPTH, K, DESK_POSE))
            self.assertEqual([a["name"] for a in m.anchors()], ["shelf"])
            bs = {b["text"]: b for b in m.db.execute("SELECT * FROM beliefs")}
            self.assertEqual(set(bs), {"A mug is on the shelf.", "Ghost place."})
            self.assertEqual(bs["Ghost place."]["place"], None)       # unknown anchor dropped
            self.assertEqual(bs["Ghost place."]["checkable"], 0)
            self.assertEqual(m.stats()["identity_links"], 0)

    def test_long_timeline_keeps_its_start(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite", gap_s=5)
            b = m.add_belief("The door is open.", 0, place="P1")
            for i in range(40):                 # 40 alternating segments, 10 s apart
                m.log_answer(b, i * 10.0, p=0.95 if i % 2 == 0 else 0.05)
            line = Answerer(m, None, ROOT / "configs/answer_prompt.md").compute(b, 1000)
            self.assertTrue(line.startswith("yes 00:00-00:00"), line)
            self.assertIn("yes/no changes: 39", line)

    def test_catalogue_has_nothing_born_after_question_time(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            m.add_anchor("place", "desk", 10.0)
            m.add_anchor("place", "later shelf", 50.0)
            names = [a["name"] for a in Answerer(m, None, ROOT / "configs/answer_prompt.md").catalogue(20.0)]
            self.assertEqual(names, ["desk"])

    def test_ground_without_depth_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            m.add_observation("F1", 0.0, {"pose": DESK_POSE, "K": K}, None, None, "new", ["P1"])
            a = Answerer(m, FakeLLM({}), ROOT / "configs/answer_prompt.md")
            self.assertIsNone(a.ground("F1", 320, 240))


if __name__ == "__main__":
    unittest.main(verbosity=2)
