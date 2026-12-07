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
    w = Writer(mem, ScriptedAuthor(), Config(safety_net_s=3600, places=False, thumb_s=0, new_cooldown_s=0), image_dir=Path(tmp) / "img", jev=ScriptedJev())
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

    def test_new_object_lists_its_birth_observation(self):
        with tempfile.TemporaryDirectory() as d:
            m = run_example(d)
            first = m.read("O1", "observations")[0]
            self.assertEqual((first["t"], first["why"]), (clock(2, 40), "safety net"))   # no probes in this run

    def test_backproject_ignores_missing_depth(self):
        depth = np.full((480, 640), 2.0)
        depth[237:244, 317:321] = 0.0          # more than half the window has no depth
        xyz = geometry.backproject(320, 240, depth, K, DESK_POSE)
        self.assertAlmostEqual(float(xyz[2]), 2.0)
        self.assertIsNone(geometry.backproject(320, 240, np.zeros((480, 640)), K, DESK_POSE))

    def test_malformed_author_output_is_skipped(self):
        class Bad:
            def write(self, why, view, ctx, turn=None):
                return {"objects": [{"key": "o1", "name": "shelf"}, {"name": "no key"}, "junk"],
                        "beliefs": [{"text": "A mug is on the shelf.", "objects": ["o1"], "pixel": [320, 240]},
                                    {"text": "Ghost object.", "objects": ["O99"], "pixel": [320, 240]},
                                    {"text": "Bad pixel.", "objects": "o1", "pixel": [320, 240]},
                                    {"text": "Off image.", "objects": ["o1", "O99"], "pixel": [9999, 1]},
                                    {"objects": ["o1"]}],
                        "identity_checks": [{"object": "O42", "question": "?"}], "mentions": [7]}

        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            Writer(m, Bad(), jev=ConstJev()).process(View("v0", 0.0, b"", DEPTH, K, DESK_POSE))
            self.assertEqual([a["name"] for a in m.anchors()], ["shelf"])
            bs = {b["text"]: b for b in m.db.execute("SELECT * FROM beliefs")}
            self.assertEqual(set(bs), {"A mug is on the shelf.", "Off image."})   # no known object: not filed
            self.assertIsNone(bs["Off image."]["x"])                                # bad pixel: not camera-checkable
            self.assertEqual(m.anchors_of(bs["Off image."]["id"]), ["O1"])         # unknown object ref dropped
            self.assertEqual(m.stats()["identity_links"], 0)

    def test_long_timeline_keeps_its_start(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite", gap_s=5)
            b = m.add_belief("The door is open.", 0, objects=["O1"], point=(0, 0, 2))
            for i in range(40):                 # 40 alternating segments, 10 s apart
                m.log_answer(b, i * 10.0, p=0.95 if i % 2 == 0 else 0.05)
            line = Answerer(m, None, ROOT / "configs/answer_prompt.md").compute(b, 1000)
            self.assertTrue(line.startswith("yes 00:00-00:00"), line)
            self.assertIn("yes/no changes: 39", line)

    def test_catalogue_has_nothing_born_after_question_time(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            m.add_anchor("desk", 10.0)
            m.add_anchor("later shelf", 50.0)
            names = [a["name"] for a in Answerer(m, None, ROOT / "configs/answer_prompt.md").catalogue(20.0)]
            self.assertEqual(names, ["desk"])

    def test_ground_without_depth_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            m.add_observation("F1", 0.0, {"pose": DESK_POSE, "K": K}, None, None, "new", ["O1"])
            a = Answerer(m, FakeLLM({}), ROOT / "configs/answer_prompt.md")
            self.assertIsNone(a.ground("F1", 320, 240))


class ConstJev:
    def __call__(self, qs, view, model):
        return {k: 0.9 for k in qs}, {}


class BeliefPoints(unittest.TestCase):
    """The fixes for the TUM demo: a belief is asked only when its own point is in view and not blocked."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.m = Memory(Path(self.d.name) / "m.sqlite")
        o = self.m.add_anchor("mug", 0.0)
        self.b = self.m.add_belief("The mug is on the desk.", 0.0, objects=[o], point=(0.0, 0.0, 2.0))

    def tearDown(self):
        self.d.cleanup()

    def asked(self, pose, depth=DEPTH):
        class Silent:
            def write(self, *a, **k):
                return {}
        return Writer(self.m, Silent(), jev=ConstJev()).process(View("v", 1.0, b"", depth, K, pose))["beliefs"]

    def test_asked_when_its_point_is_in_view(self):
        self.assertEqual(self.asked(DESK_POSE), [self.b])

    def test_not_asked_when_out_of_frame(self):
        turned = np.eye(4)
        turned[0, 3] = 1.5                 # camera 1.5 m to the side: the point projects off the image
        self.assertEqual(self.asked(turned.tolist()), [])

    def test_not_asked_at_the_image_edge(self):
        side = np.eye(4)
        side[0, 3] = 1.25                  # the point lands 7 px from the left edge: object may be cut off
        self.assertEqual(self.asked(side.tolist()), [])

    def test_not_asked_behind_a_thin_partition(self):
        self.assertEqual(self.asked(DESK_POSE, np.full((480, 640), 1.8)), [])   # 0.2 m in front of the point

    def test_not_asked_when_blocked(self):
        self.assertEqual(self.asked(DESK_POSE, np.full((480, 640), 1.0)), [])   # something 1 m in front



class Probes(unittest.TestCase):
    """The view-finder: probe kinds no object in view covers call the author; dismissed kinds stay quiet."""

    class Jev:
        def __init__(self, yes):
            self.yes = yes
        def __call__(self, qs, view, model):
            return {k: (0.95 if any(q["instructions"] == f"A {y} is visible in this image." for y in self.yes)
                        else 0.9 if not q["instructions"].endswith("in this image.") else 0.02)
                    for k, q in qs.items()}, {}

    class Author:
        def __init__(self, out=None):
            self.calls, self.out = [], out or {}
        def write(self, why, view, ctx, turn=None):
            self.calls.append((why, ctx["jev_sees_uncovered"]))
            return self.out

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.m = Memory(Path(self.d.name) / "m.sqlite")
        o = self.m.add_anchor("mug", 0.0, kind="cup")
        self.m.add_observation("F0", 0.0, {}, None, None, "seed", [o])   # a recent image: no safety net
        self.m.add_belief("The mug is on the desk.", 0.0, objects=[o], point=(0.0, 0.0, 2.0))

    def tearDown(self):
        self.d.cleanup()

    def run_view(self, yes, author, t=1.0, pose=DESK_POSE):
        w = getattr(self, "w", None) or Writer(self.m, author, Config(probe_kinds=("cup", "laptop", "bear"), places=False, thumb_s=0, new_cooldown_s=0),
                                               jev=self.Jev(yes))
        w.author, w.jev, self.w = author, self.Jev(yes), w
        return w.process(View(f"v{t}", t, b"", DEPTH, K, pose))

    def test_hidden_point_in_frame_still_covers(self):
        a = self.Author()
        blocked = np.full((480, 640), 1.0)                                # something in front of the mug's point
        w = Writer(self.m, a, Config(probe_kinds=("cup",), places=False, thumb_s=0, new_cooldown_s=0), jev=self.Jev(["cup"]))
        r = w.process(View("v", 1.0, b"", blocked, K, DESK_POSE))
        self.assertEqual((r["beliefs"], r["uncovered"], a.calls), ([], [], []))

    def test_far_same_kind_point_does_not_cover(self):
        far = self.m.add_anchor("far mug", 0.0, kind="cup")
        self.m.add_belief("The far mug is on the shelf.", 0.0, objects=[far], point=(0.0, 0.0, 30.0))
        a = self.Author()
        side = np.eye(4)
        side[0, 3] = 3.0                                                  # the near mug is out of frame
        side[2, 3] = -10.0                                                # the far mug projects in, 40 m away
        r = self.run_view(["cup"], a, pose=side.tolist())
        self.assertEqual(r["uncovered"], ["cup"])

    def test_null_probe_answer_is_not_yes(self):
        class NullJev:
            def __call__(self, qs, view, model):
                return {k: None for k in qs}, {}
        w = Writer(self.m, self.Author(), Config(probe_kinds=("laptop",), places=False, thumb_s=0, new_cooldown_s=0), jev=NullJev())
        r = w.process(View("v", 1.0, b"", DEPTH, K, DESK_POSE))
        self.assertEqual(r["probes_yes"], [])

    def test_new_object_without_a_point_is_not_found(self):
        a = self.Author({"objects": [{"key": "l", "name": "laptop", "kind": "laptop"}],
                         "beliefs": [{"text": "The laptop is open.", "objects": ["l"], "pixel": None}]})
        r = self.run_view(["laptop"], a)
        self.assertEqual(r["dismissed"], ["laptop"])                      # quiet here, so no new duplicate each view

    def test_covered_kind_is_quiet(self):
        a = self.Author()
        r = self.run_view(["cup"], a)
        self.assertEqual((r["probes_yes"], r["uncovered"], a.calls), (["cup"], [], []))

    def test_uncovered_kind_calls_the_author(self):
        a = self.Author({"objects": [{"key": "l", "name": "black laptop", "kind": "laptop"}],
                         "beliefs": [{"text": "The black laptop is open.", "objects": ["l"], "pixel": [320, 240]}]})
        r = self.run_view(["cup", "laptop"], a)
        self.assertEqual(a.calls, [("new", ["laptop"])])
        self.assertEqual(r["dismissed"], [])
        self.assertEqual(self.m.anchors()[-1]["kind"], "laptop")
        r2 = self.run_view(["cup", "laptop"], self.Author(), t=2.0)       # the laptop's point is now in view
        self.assertEqual(r2["uncovered"], [])

    def test_look_alike_is_dismissed_nearby(self):
        a = self.Author({})                                               # 'bear' fires; the author finds no bear
        r = self.run_view(["bear"], a)
        self.assertEqual(r["dismissed"], ["bear"])
        a2 = self.Author()
        self.assertEqual(self.run_view(["bear"], a2, t=2.0)["uncovered"], [])   # quiet at the same spot
        far = np.eye(4)
        far[0, 3] = 5.0                                                   # 5 m away: it may be a real bear
        self.assertEqual(self.run_view(["bear"], a2, t=3.0, pose=far.tolist())["uncovered"], ["bear"])

    def test_far_reuse_becomes_another_object(self):
        mug = self.m.anchors()[0]["id"]
        a = self.Author({"beliefs": [
            {"text": "The mug is on the desk.", "objects": [mug], "pixel": [322, 240]},          # the known mug
            {"text": "The mug is upright.", "objects": [mug], "pixel": [600, 240]},              # ~1 m away
            {"text": "The mug is on the shelf.", "objects": [mug], "pixel": [605, 242]}]})       # same second mug
        r = self.run_view(["laptop"], a)
        subj = [b["subject"] for b in self.m.checkable_beliefs()][1:]
        new = [x for x in self.m.anchors() if x["id"] != mug]
        self.assertEqual([(x["name"], x["kind"]) for x in new], [("another mug", "cup")])
        self.assertEqual(subj, [mug, new[0]["id"], new[0]["id"]])
        self.assertIn(new[0]["id"], r["created"])

    def test_large_or_unnamed_objects_do_not_split(self):
        desk = self.m.add_anchor("desk", 0.0, kind="dining table")
        cab = self.m.add_anchor("cabinet", 0.0)
        for o in (desk, cab):
            self.m.add_belief("x", 0.0, objects=[o], point=(0.0, 0.0, 2.0))
        a = self.Author({"beliefs": [{"text": "The desk is white.", "objects": [desk], "pixel": [600, 240]},
                                     {"text": "The cabinet is closed.", "objects": [cab], "pixel": [600, 240]}]})
        self.run_view(["laptop"], a)
        self.assertEqual(len(self.m.anchors()), 3)


class TwoViewChange(unittest.TestCase):
    """An event needs two views that agree; a one-view blip is only a logged answer."""

    def run_ps(self, ps):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            o = m.add_anchor("door", 0.0)
            m.add_observation("F0", 0.0, {}, None, None, "seed", [o])
            m.add_belief("The door is open.", 0.0, objects=[o], point=(0.0, 0.0, 2.0))
            class J:
                def __call__(self, qs, view, model):
                    return {k: ps[int(view.t)] for k in qs}, {}
            class A:
                def write(self, *a, **k):
                    return {}
            w = Writer(m, A(), Config(safety_net_s=1e9, places=False, thumb_s=0, new_cooldown_s=0), jev=J())
            for t in range(len(ps)):
                w.process(View(f"v{t}", float(t), b"", DEPTH, K, DESK_POSE))
            return [dict(r) for r in m.db.execute("SELECT * FROM events")]

    def test_blip_is_not_an_event(self):
        self.assertEqual(self.run_ps([0.95, 0.95, 0.05, 0.95, 0.95]), [])

    def test_unsure_between_does_not_cancel(self):
        ev = self.run_ps([0.95, 0.05, 0.5, 0.05])
        self.assertEqual([(e["old"], e["new"], e["after_t"], e["by_t"]) for e in ev], [("yes", "no", 0.0, 1.0)])

    def test_two_views_make_an_event(self):
        ev = self.run_ps([0.95, 0.95, 0.05, 0.05])
        self.assertEqual([(e["old"], e["new"], e["after_t"], e["by_t"]) for e in ev], [("yes", "no", 1.0, 2.0)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
