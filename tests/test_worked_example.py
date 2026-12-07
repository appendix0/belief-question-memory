"""Replays the sketch's worked example (section 5: one day at the corner desk) through the real
writer, memory and answer reads. Jev and the LLMs are scripted; geometry is synthetic."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bqm.answer import Answerer  # noqa: E402
from bqm.store import Memory  # noqa: E402
from bqm.writer import Config, View, Writer  # noqa: E402

K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]
DESK_POSE = np.eye(4).tolist()                       # camera at origin, looking at +z
ROOM_POSE = (np.eye(4) + np.diag([0, 0, 0, 0])).tolist()
ROOM_POSE[0][3] = 10.0                              # meeting room: 10 m along x
DEPTH = np.full((480, 640), 2.0)                    # a surface 2 m ahead
H = 3600


def clock(h, m):
    return h * H + m * 60


class ScriptedJev:
    """Probabilities by question and time, as in the sketch's table."""

    def __call__(self, questions, view, model):
        t, out = view.t, {}
        for k, q in questions.items():
            s = q["instructions"]
            if s.endswith(" is visible in this image."):        # probe questions (the view-finder)
                kind = s[2:-len(" is visible in this image.")]
                desk = view.pose == DESK_POSE
                out[k] = {"tv": 0.95 if desk else 0.02,
                          "headset": 0.95 if (desk and t < clock(11, 0)) or not desk else 0.02}.get(kind, 0.02)
            elif "second headset" in s:
                out[k] = 0.93
            elif "monitor is on" in s:
                out[k] = 0.08
            elif "Headset A" in s and "corner desk" in s:
                out[k] = 0.97 if t < clock(11, 0) else 0.04
            elif "is headset A" in s:
                out[k] = 0.70
            else:
                raise AssertionError(s)
        return out, {}


class ScriptedAuthor:
    def __init__(self):
        self.calls = []

    def write(self, why, view, ctx, turn=None):
        self.calls.append((why, view.t))
        self.ctx = ctx
        if view.t == clock(2, 40):
            return {"objects": [{"key": "d", "name": "corner desk"},
                                {"key": "o1", "name": "headset A", "description": "white over-ear headset",
                                 "kind": "headset"},
                                {"key": "m", "name": "monitor", "kind": "tv"}],
                    "beliefs": [
                        {"text": "Headset A is on the corner desk.", "objects": ["o1", "d"], "pixel": [300, 260]},
                        {"text": "There is a second headset on the corner desk.", "objects": ["d"], "pixel": [360, 260]},
                        {"text": "The monitor is on.", "objects": ["m"], "pixel": [320, 150]}]}
        o1 = next(o["id"] for o in ctx["known_objects"] if o["name"] == "headset A")
        if why == "turn":
            return {"beliefs": [{"text": "Who owns headset A?", "objects": [o1], "source": "told", "answer": "user"}],
                    "mentions": [o1]}
        if view.t == clock(13, 10):
            return {"identity_checks": [{"object": o1, "pixel": [320, 240],
                                         "question": "The white headset on this table is headset A."}]}
        return {}


class FakeLLM:
    def __init__(self, find):
        self.find, self.last = find, None

    def json(self, system, text, images=()):
        if system.startswith("You route"):
            return self.find
        self.last = text
        return {"answer": "ok", "cites": []}


class WorkedExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.mem = Memory(Path(cls.tmp.name) / "m.sqlite", gap_s=120)  # views here are 60 s apart
        cls.author = ScriptedAuthor()
        w = Writer(cls.mem, cls.author, Config(safety_net_s=2 * H, probe_kinds=("tv", "headset"), places=False, thumb_s=0, new_cooldown_s=0),
                   image_dir=Path(cls.tmp.name) / "img", jev=ScriptedJev())

        def view(t, pose=DESK_POSE):
            return View(id=f"v{t}", t=t, rgb=b"\xff\xd8jpeg", depth=DEPTH, K=K, pose=pose)

        cls.recs = [w.process(view(clock(2, 40)))]
        cls.recs += [w.process(view(clock(2, 40) + 60 * i)) for i in range(1, 11)]   # 02:41-02:50
        cls.recs.append(w.process(view(clock(2, 52)),
                                  turn={"text": "The headset next to the monitor is mine."}))
        cls.recs += [w.process(view(clock(11, 29) + 60 * i)) for i in range(3)]     # 11:29-11:31
        cls.recs.append(w.process(view(clock(13, 10), ROOM_POSE)))

    def test_anchors_and_beliefs(self):
        s = self.mem.stats()
        self.assertEqual(s["anchors"], 3)          # corner desk, headset A, monitor: objects only
        self.assertEqual(s["beliefs"], 4)          # Q1-Q3 seen, Q4 told

    def test_author_called_only_when_needed(self):
        # 02:40: probes see a tv and a headset, nothing covers them (and no image kept yet); turn;
        # safety net at the 11:29 revisit; 13:10: the headset probe fires where headset A is not in view
        self.assertEqual([w for w, _ in self.author.calls], ["new+safety net", "turn", "safety net", "new"])

    def test_probes_quiet_when_covered(self):
        # 02:41-02:50: tv and headset probes say yes, but the monitor and headset A are in view
        for r in self.recs[1:11]:
            self.assertEqual(sorted(r["probes_yes"]), ["headset", "tv"])
            self.assertEqual(r["uncovered"], [])
        self.assertEqual(self.recs[-1]["uncovered"], ["headset"])
        self.assertEqual(self.recs[-1]["dismissed"], ["headset"])   # linked to headset A, nothing new: quiet here

    def test_author_sees_where_known_objects_are(self):
        known = {o["name"]: o for o in self.author.ctx["known_objects"]}     # context of the last call (13:10)
        self.assertFalse(known["headset A"]["in_view"])
        self.assertIsNone(known["headset A"]["pixel"])                    # the desk is 10 m away

    def test_each_belief_has_its_point_and_subject(self):
        rows = {r["text"]: r for r in self.mem.db.execute("SELECT * FROM beliefs")}
        q1 = rows["Headset A is on the corner desk."]
        o1 = self.mem.db.execute("SELECT id FROM anchors WHERE name='headset A'").fetchone()["id"]
        self.assertEqual(q1["subject"], o1)
        self.assertAlmostEqual(q1["z"], 2.0)                               # lifted through depth and pose
        self.assertIsNone(rows["Who owns headset A?"]["x"])               # told: no point, never asked by Jev

    def test_area_is_a_radius_search(self):
        names = lambda ids: sorted(self.mem.anchor(a)["name"] for a in ids)  # noqa: E731
        self.assertEqual(names(self.mem.anchors_near([0, 0, 2], 1.0)), ["corner desk", "headset A", "monitor"])
        self.assertEqual(names(self.mem.anchors_near([10, 0, 2], 1.0)), ["headset A"])   # via its sighting

    def test_event_window(self):
        ev = self.mem.db.execute("SELECT * FROM events").fetchall()
        self.assertEqual(len(ev), 1)
        e = ev[0]
        self.assertEqual((e["old"], e["new"]), ("yes", "no"))
        self.assertEqual(e["after_t"], clock(2, 52))   # last confident "yes": the 02:52 view re-checked Q1
        self.assertEqual(e["by_t"], clock(11, 29))     # first confident "no"

    def test_observations_kept_only_when_needed(self):
        why = [r["why"] for r in self.mem.db.execute("SELECT why FROM observations ORDER BY t")]
        # the change is confirmed by a second view (11:30); the event still dates from 11:29
        self.assertEqual(why, ["new,safety net", "referent", "safety net", "after", "new"])   # the revisit is also past the safety-net interval
        self.assertEqual(len(self.recs), 16)                          # 16 views, 5 kept

    def test_identity_link(self):
        """The author's proposal is recorded with where and when; Jev does not score identity."""
        l = self.mem.db.execute("SELECT * FROM identity_links").fetchone()
        self.assertIsNone(l["p"])
        self.assertEqual(l["t"], clock(13, 10))
        self.assertIsNotNone(l["x"])

    def test_categories_under_headset(self):
        o1 = self.mem.db.execute("SELECT id FROM anchors WHERE name='headset A'").fetchone()["id"]
        cats = {r["category"] for r in self.mem.db.execute("SELECT category FROM idx WHERE anchor=?", (o1,))}
        self.assertEqual(cats, {"beliefs", "events", "identity_links", "observations", "turns"})
        trail = self.mem.trail(o1)
        self.assertEqual([r["kind"] for r in trail], ["event", "identity_link"])

    def test_timeline(self):
        q1 = self.mem.db.execute("SELECT id FROM beliefs WHERE text LIKE 'Headset A%'").fetchone()["id"]
        segs = [(s["state"], s["start"], s["end"]) for s in self.mem.timeline(q1)]
        self.assertEqual(segs, [("yes", clock(2, 40), clock(2, 52)), ("not seen", clock(2, 52), clock(11, 29)),
                                ("no", clock(11, 29), clock(11, 31))])

    def test_no_future_reads(self):
        o1 = self.mem.db.execute("SELECT id FROM anchors WHERE name='headset A'").fetchone()["id"]
        self.assertEqual(self.mem.read(o1, "events", until=clock(11, 0)), [])
        self.assertEqual(self.mem.read(o1, "events", until=clock(11, 29)), [])      # seen once at 11:29: not yet known
        ev = self.mem.read(o1, "events", until=clock(11, 30))                        # confirmed by the 11:30 view
        self.assertEqual([(e["after_t"], e["by_t"], e["t"]) for e in ev], [(clock(2, 52), clock(11, 29), clock(11, 30))])

    def test_where_is_my_headset_reads(self):
        o1 = self.mem.db.execute("SELECT id FROM anchors WHERE name='headset A'").fetchone()["id"]
        llm = FakeLLM({"anchors": [o1], "categories": ["events", "identity_links", "answers"]})
        a = Answerer(self.mem, llm, ROOT / "configs/answer_prompt.md")
        r = a.answer("Where's my headset?", clock(15, 0))
        mem_text = __import__("json").loads(llm.last)["memory"]
        self.assertIn("went yes -> no, after 172:00, by 689:00", mem_text)   # 02:52, 11:29 as mm:ss
        self.assertIn("proposed sighting of object", mem_text)
        self.assertIn("m from its nearest belief point (not verified)", mem_text)
        self.assertIn("Who owns headset A?", mem_text)
        self.assertIn("now: user", mem_text)
        self.assertIn("yes/no changes: 1", mem_text)
        self.assertEqual(r["_read"]["anchors"], [o1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
