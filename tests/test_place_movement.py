"""Robot movement from the pose log, the place buffer, and the question-time Jev check."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bqm import movement  # noqa: E402
from bqm.answer import Answerer  # noqa: E402
from bqm.store import Memory  # noqa: E402
from bqm.writer import Config, View, Writer  # noqa: E402

K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]


def pose(x, y, z=0.0, yaw_deg=0.0):
    """Camera looking along world +x rotated by yaw about the up axis (z), at (x, y, z)."""
    a = np.radians(yaw_deg)
    fwd = np.array([np.cos(a), np.sin(a), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    right = np.cross(down, fwd)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, [x, y, z]
    return T.tolist()


def jpg(shade=128):
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (shade, shade, shade)).save(b, "JPEG")
    return b.getvalue()


def view(t, x, y, z=0.0, yaw=0.0, shade=128):
    return View(f"v{t}", float(t), jpg(shade), np.full((480, 640), 3.0), K, pose(x, y, z, yaw))


class Movement(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = Memory(Path(self.tmp.name) / "m.sqlite")

    def tearDown(self):
        self.tmp.cleanup()

    def log(self, track):
        for t, (x, y, z, yaw) in enumerate(track):
            self.m.log_view(f"v{t}", float(t), pose(x, y, z, yaw))

    def test_still_turn_and_climb(self):
        track = [(t * 1.0, 0, 0, 0) for t in range(10)]                 # 0-9 s: walk 1 m/s along x
        track += [(9.0, 0, 0, 0)] * 8                                    # 10-17 s: stand still
        track += [(9.0, 0, 0, 90)] + [(9.0, t + 1.0, 0, 90) for t in range(5)]   # 18 s: turn left 90, walk +y
        track += [(9.0, 6.0, 0.4 * (t + 1), 90) for t in range(5)]      # 24-28 s: climb 2 m in place
        self.log(track)
        segs = movement.segments(self.m, until=100)
        kinds = [s["kind"] for s in segs]
        still = [s for s in segs if s["kind"] == "still"]
        self.assertTrue(still and still[0]["start"] <= 10 and still[0]["end"] >= 17, segs)
        turn = [s for s in segs if s["kind"] == "turn"]
        self.assertEqual((turn[0]["side"], turn[0]["deg"]), ("left", 90))
        self.assertIn("up", kinds)
        self.assertNotIn("down", kinds)

    def test_a_270_degree_turn_keeps_its_direction(self):
        """Fix 8: 270 deg left is reported as 270 left, not 90 right."""
        self.log([(0, 0, 0, 0)] * 3 + [(0, 0, 0, 45 * k) for k in range(1, 7)] + [(0, 0, 0, 270)] * 3)
        turn = [s for s in movement.segments(self.m, until=100) if s["kind"] == "turn"]
        self.assertEqual([(s["side"], s["deg"]) for s in turn], [("left", 270)])

    def test_touching_still_stretches_are_one(self):
        """Fix 10: a one-view wobble does not split one stretch of standing still in two."""
        self.log([(0, 0, 0, 0)] * 5 + [(0.5, 0, 0, 0)] + [(0, 0, 0, 0)] * 7)
        still = [s for s in movement.segments(self.m, until=100) if s["kind"] == "still"]
        self.assertEqual([(s["start"], s["end"]) for s in still], [(0.0, 12.0)])

    def test_right_turn_and_summary_cutoff(self):
        self.log([(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, -90), (2, -1, 0, -90), (2, -2, 0, -90)])
        turn = [s for s in movement.segments(self.m, until=100) if s["kind"] == "turn"]
        self.assertEqual(turn[0]["side"], "right")
        s = movement.summary(self.m, until=1.0)            # nothing after the question time
        self.assertIn("00:01 at (1.0, 0.0, 0.0)", s)
        self.assertNotIn("00:02", s)


class Author:
    """Names a place when asked, from a script: view time -> place answer (or nothing)."""

    def __init__(self, script):
        self.script, self.calls = script, []

    def write(self, why, view, ctx, turn=None):
        self.calls.append((view.t, why, [p["id"] for p in ctx.get("known_places", [])]))
        pl = self.script.get(view.t)
        return {"place": pl} if pl else {}


class Jev:
    """Place statements answered by which place the camera is in: kitchen x < 10, hallway x >= 10."""

    def __call__(self, questions, view, model):
        x = np.asarray(view.pose)[0, 3]
        out = {}
        for k, q in questions.items():
            s = q["instructions"]
            if "kitchen" in s:
                out[k] = 0.95 if x < 10 else 0.05
            elif "hallway" in s:
                out[k] = 0.95 if x >= 10 else 0.05
            else:
                out[k] = 0.5
        return out, {}


class PlaceBuffer(unittest.TestCase):
    """Places are labels on the view log; Jev and the buffer only say whether the place changed, and where now."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = Memory(Path(self.tmp.name) / "m.sqlite")

    def tearDown(self):
        self.tmp.cleanup()

    KITCHEN = {"name": "kitchen", "description": "a small kitchen", "statement": "This picture was taken in the kitchen."}
    HALLWAY = {"name": "hallway", "description": "a long hallway", "statement": "This picture was taken in the hallway."}

    def labels(self):
        return [r["place"] for r in self.m.db.execute("SELECT place FROM views ORDER BY t")]

    def test_leave_name_and_return(self):
        a = Author({0.0: self.KITCHEN, 5.0: self.HALLWAY})
        w = Writer(self.m, a, Config(), image_dir=Path(self.tmp.name) / "img", jev=Jev())
        xs = [0, 1, 2, 3, 12, 12, 12, 12, 12, 3, 3, 3]           # kitchen, hallway from t=4, back at t=9
        recs = [w.process(view(t, x, 0)) for t, x in enumerate(xs)]
        k, h = [p["id"] for p in self.m.places()]
        self.assertEqual([p["name"] for p in self.m.places()], ["kitchen", "hallway"])
        self.assertEqual(self.m.db.execute("SELECT COUNT(*) n FROM anchors").fetchone()["n"], 0)   # no place books
        self.assertEqual(recs[5].get("left_place"), k)                  # two "no" in a row: left at t=4
        self.assertEqual(recs[10].get("returned_to"), k)                # back: Jev confirmed the kitchen, no author
        self.assertEqual([c[0] for c in a.calls], [0.0, 5.0])
        self.assertEqual(a.calls[1][2], [k])                            # the author saw the known kitchen
        self.assertEqual(self.labels(), [k, k, k, k, None, h, h, h, h, None, k, k])   # left at the first "no"
        ans = Answerer(self.m, None, ROOT / "configs/answer_prompt.md")
        self.assertEqual(ans.places(tq=100).splitlines(),
                         [f"- {k} kitchen: 00:00-00:03; 00:10-00:11", f"- {h} hallway: 00:05-00:08"])
        self.assertEqual(ans.places(tq=6).splitlines(), [f"- {k} kitchen: 00:00-00:03", f"- {h} hallway: 00:05-00:06"])

    def test_unsure_answers_do_not_split_a_visit(self):
        class Unsure(Jev):
            def __call__(self, questions, view, model):
                out, u = super().__call__(questions, view, model)
                return {k: (0.5 if view.t in (2, 3, 5) and v > 0.5 else v) for k, v in out.items()}, u
        w = Writer(self.m, Author({0.0: self.KITCHEN}), Config(), jev=Unsure())
        for t in range(8):
            w.process(view(t, 0, 0))
        k = self.m.places()[0]["id"]
        self.assertEqual(self.m.visits(100), [{"place": k, "start": 0.0, "end": 7.0}])

    def test_author_without_a_place_is_not_asked_every_view(self):
        a = Author({})
        w = Writer(self.m, a, Config(safety_net_s=60), jev=Jev())
        for t in range(10):
            w.process(view(t, t, 0))
        self.assertEqual([c[0] for c in a.calls], [0.0])               # again only after the safety net

    def test_a_named_place_jev_never_confirms_backs_off(self):
        """Fix 1: a place dropped before Jev ever confirmed it does not reset the back-off."""
        cellar = {"name": "cellar", "description": "", "statement": "This picture was taken in a cellar."}
        a = Author({float(t): cellar for t in range(20)})
        w = Writer(self.m, a, Config(safety_net_s=60), jev=Jev())
        w.jev = lambda qs, v, model: ({k: (0.05 if "cellar" in q["instructions"] else 0.5) for k, q in qs.items()}, {})
        for t in range(20):
            w.process(view(t, 0, 0))
        self.assertEqual([c[0] for c in a.calls], [0.0])

    def test_malformed_place_answers_are_ignored(self):
        """Fix A: whatever the author returns for "place", the writer neither crashes nor makes a bad place."""
        bad = [{"id": ["P1"]}, {"id": {"x": 1}}, {"name": 3, "statement": "x"}, {"name": "attic", "statement": ["no"]},
               "the kitchen", ["P1"], {"name": " ", "statement": " "}]
        a = Author({float(t * 61): b for t, b in enumerate(bad)})
        w = Writer(self.m, a, Config(safety_net_s=60), jev=Jev())
        for t, _ in enumerate(bad):
            w.process(view(t * 61, 0, 0))
        self.assertEqual(self.m.places(), [])
        self.assertEqual(len(a.calls), len(bad))


class AuthorScale(unittest.TestCase):
    """The writer's cost must not grow with the whole memory: the author sees only nearby objects, and a kind it was
    just called for stays quiet for new_cooldown_s."""

    def test_author_sees_only_the_nearest_objects(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            for k in range(120):                                   # objects every 0.25 m along x, 0 to 30 m: 59 within 15 m
                a = m.add_anchor(f"cone {k}", 0.0, "a traffic cone")
                m.add_belief(f"Cone {k} is on the road.", 0.0, objects=[a], point=(0.25 * k, 3.0, 0.0))
            seen = {}

            class A:
                def write(self, why, view, ctx, turn=None):
                    seen.update(ctx)
                    return {}
            w = Writer(m, A(), Config(places=False, thumb_s=0, safety_net_s=0), jev=Jev())
            w.process(view(0, 0, 0))                               # camera at the origin
            names = [o["name"] for o in seen["known_objects"]]
            self.assertEqual(len(names), 40)                       # capped
            self.assertTrue(all(o["metres_away"] <= 15 for o in seen["known_objects"]))
            self.assertEqual(names[0], "cone 0")                   # nearest first
            self.assertNotIn("cone 100", names)                    # 25 m away: not listed

    def test_new_object_calls_cool_down_per_kind(self):
        class Probe(Jev):
            def __call__(self, questions, view, model):
                return {k: 0.95 if "person" in q["instructions"] else 0.05 for k, q in questions.items()}, {}
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            a = Author({})
            w = Writer(m, a, Config(places=False, thumb_s=0, safety_net_s=1e9, probe_kinds=("person",)), jev=Probe())
            for t in range(25):
                w.process(view(t, 0.3 * t, 0))                     # creeping 0.3 m/s: within 5 m for 10 s
            self.assertEqual([c[0] for c in a.calls], [0.0, 10.0, 20.0])

    def test_cooldown_applies_only_near_the_last_call(self):
        """Review finding 3: walking on, a new object of the same kind 6 m further is not held back."""
        class Probe(Jev):
            def __call__(self, questions, view, model):
                return {k: 0.95 if "person" in q["instructions"] else 0.05 for k, q in questions.items()}, {}
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            a = Author({})
            w = Writer(m, a, Config(places=False, thumb_s=0, safety_net_s=1e9, probe_kinds=("person",)), jev=Probe())
            for t in range(25):
                w.process(view(t, t, 0))                           # walking 1 m/s
            self.assertEqual([c[0] for c in a.calls], [0.0, 6.0, 12.0, 18.0, 24.0])

    def test_objects_without_a_point_are_listed(self):
        """Review finding 1: an object known only from what a person said reaches the author (no duplicate)."""
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            p = m.add_anchor("passport", 0.0, "the user's passport")
            m.add_belief("Who owns the passport?", 0.0, objects=[p], source="told")
            far = m.add_anchor("bench", 0.0, "a bench")
            m.add_belief("The bench is on the plaza.", 0.0, objects=[far], point=(50.0, 0.0, 0.0))
            seen = {}

            class A:
                def write(self, why, view, ctx, turn=None):
                    seen.update(ctx)
                    return {}
            Writer(m, A(), Config(places=False, thumb_s=0, safety_net_s=0), jev=Jev()).process(view(0, 0, 0))
            got = {o["name"]: o["metres_away"] for o in seen["known_objects"]}
            self.assertEqual(got, {"passport": None})                   # the far bench is not listed
            self.assertEqual(seen["known_objects_within_m"], 15.0)


class QuestionTimeCheck(unittest.TestCase):
    def test_best_images_by_jev_in_time_order(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            o = m.add_anchor("hydrant", 0.0, "a red fire hydrant", kind="fire hydrant")
            for t in range(10):
                m.log_view(f"v{t}", float(t), pose(t, 0))
                f = Path(d) / f"F{t}.jpg"
                f.write_bytes(jpg(shade=20 * t))
                m.add_observation(f"F{t}", float(t), {"pose": pose(t, 0), "K": K}, str(f), None, "new", [o])
            m.commit()

            class LLM:
                last = None

                def json(self, system, text, images=()):
                    if system.startswith("You route"):
                        return {"anchors": [o], "categories": ["observations"], "look_for": "a red fire hydrant"}
                    LLM.last = json.loads(text)
                    return {"answer": "ok"}
            shades = {}

            def jev(stmt, b):
                shade = Image.open(io.BytesIO(b)).getpixel((0, 0))[0]
                shades[shade] = stmt
                return 0.9 if shade in range(30, 70) else 0.1      # the images of t = 2 and 3 show it
            r = Answerer(m, LLM(), ROOT / "configs/answer_prompt.md", max_images=2, jev=jev).answer("Where?", 9.0)
            self.assertEqual(r["_read"]["images"], ["F2", "F3"])
            self.assertEqual(r["_read"]["checked"], 10)
            self.assertEqual(LLM.last["image_checks"], {"F2": 0.9, "F3": 0.9})
            self.assertIn("This picture shows a red fire hydrant.", set(shades.values()))
            self.assertIn("Walked 9 m", LLM.last["robot_path"])
            self.assertIn("robot at (2.0, 0.0, 0.0)", LLM.last["memory"])


class CheckFailures(unittest.TestCase):
    """Fixes 2, 3, 6: the question-time check survives failed Jev calls and reaches older images."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.m = Memory(d / "m.sqlite")
        self.o = self.m.add_anchor("hydrant", 0.0, "a red fire hydrant", kind="fire hydrant")
        for t in range(10):
            self.m.log_view(f"v{t}", float(t), pose(t, 0))
            f = d / f"F{t}.jpg"
            f.write_bytes(jpg(shade=20 * t))
            self.m.add_observation(f"F{t}", float(t), {"pose": pose(t, 0), "K": K}, str(f), None, "new", [self.o])
        self.m.commit()

    def tearDown(self):
        self.tmp.cleanup()

    def ans(self, jev, **kw):
        o = self.o

        class LLM:
            def json(self, system, text, images=()):
                if system.startswith("You route"):
                    return {"anchors": [o], "categories": ["observations"], "look_for": "a red fire hydrant"}
                return {"answer": "ok"}
        return Answerer(self.m, LLM(), ROOT / "configs/answer_prompt.md", jev=jev, **kw).answer("Where?", 9.0)

    @staticmethod
    def shade(b):
        return Image.open(io.BytesIO(b)).getpixel((0, 0))[0] // 20

    def test_one_failed_check_costs_only_that_image(self):
        def jev(stmt, b):
            if self.shade(b) == 3:
                raise RuntimeError("HTTP 400")
            return 0.9 if self.shade(b) in (2, 4) else 0.1
        r = self.ans(jev, max_images=2)
        self.assertEqual(r["_read"]["images"], ["F2", "F4"])

    def test_no_scores_at_all_shows_the_latest(self):
        def jev(stmt, b):
            raise RuntimeError("down")
        self.assertEqual(self.ans(jev, max_images=2)["_read"]["images"], ["F8", "F9"])

    def test_too_many_candidates_are_spread_over_time(self):
        seen = []

        def jev(stmt, b):
            seen.append(self.shade(b))
            return 0.5
        self.ans(jev, max_checked=4)
        self.assertEqual(sorted(seen), [0, 3, 6, 9])


class IdentityDistance(unittest.TestCase):
    def test_distance_ignores_beliefs_made_with_the_sighting(self):
        """Fix 7: a belief the author wrote in the same reply as the sighting does not make it look 0 m away."""
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            o = m.add_anchor("headset A", 0.0, "white headset")
            other = m.add_anchor("desk", 0.0, "a desk")
            m.add_belief("Headset A is on the desk.", 0.0, objects=[o, other], point=(0, 0, 0))
            m.add_belief("The desk is tidy.", 5.0, objects=[other, o], point=(3.9, 0, 0))   # about the desk
            m.add_belief("Headset A is on the shelf.", 10.0, objects=[o], point=(4, 0, 0))  # same reply as the link
            m.add_identity_link(o, (4, 0, 0), 10.0, None, evidence=None)
            text, _ = Answerer(m, None, ROOT / "configs/answer_prompt.md").read([o], ["identity_links"], 20.0)
            self.assertIn("4.0 m from its nearest belief point", text)


if __name__ == "__main__":
    unittest.main()
