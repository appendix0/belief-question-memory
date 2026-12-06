"""Thumbnails, the Jev scan, and (below) the hybrid reader."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from bqm import scan  # noqa: E402
from bqm.store import Memory  # noqa: E402
from bqm.writer import Config, View, Writer  # noqa: E402
from test_place_movement import K, pose  # noqa: E402


def jpg(shade, size=(640, 480)):
    b = io.BytesIO()
    Image.new("RGB", size, (shade, shade, shade)).save(b, "JPEG")
    return b.getvalue()


def shade(b):
    return round(Image.open(io.BytesIO(b)).getpixel((0, 0))[0] / 20)


class NoAuthor:
    def write(self, why, view, ctx, turn=None):
        return {}


class Thumbnails(unittest.TestCase):
    def test_every_4_s_short_side_320_whatever_the_critic(self):
        with tempfile.TemporaryDirectory() as d:
            m = Memory(Path(d) / "m.sqlite")
            w = Writer(m, NoAuthor(), Config(places=False, safety_net_s=1e9), image_dir=Path(d) / "img",
                       jev=lambda qs, v, model: ({k: 0.5 for k in qs}, {}))
            for t in range(10):
                w.process(View(f"v{t}", float(t), jpg(20 * t), np.full((480, 640), 2.0), K, pose(t, 0)))
            th = m.thumbs()
            self.assertEqual([x["t"] for x in th], [0.0, 4.0, 8.0])
            self.assertEqual(Image.open(th[0]["path"]).size, (427, 320))
            self.assertEqual([x["t"] for x in m.thumbs(until=5)], [0.0, 4.0])


class JevScan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.m = Memory(d / "m.sqlite")
        for t in range(0, 12, 4):                                  # thumbnails at 0, 4, 8
            (d / f"th{t}.jpg").write_bytes(jpg(20 * t, (427, 320)))
            self.m.add_thumb(f"v{t}", float(t), str(d / f"th{t}.jpg"))
        for t in (4, 6):                                           # kept full frames at 4 (same view) and 6
            (d / f"F{t}.jpg").write_bytes(jpg(20 * t))
            self.m.add_observation(f"F{t}", float(t), {"pose": pose(t, 0), "K": K}, str(d / f"F{t}.jpg"), None, "new", [])
        self.m.commit()

    def tearDown(self):
        self.tmp.cleanup()

    def test_frames_stand_in_for_thumbs_and_nothing_after_tq(self):
        self.assertEqual([(x["id"], x["t"]) for x in scan.items(self.m, until=7)],
                         [("thumb:v0", 0.0), ("F4", 4.0), ("F6", 6.0)])

    def test_best_first_and_a_failure_costs_one_frame(self):
        def jev(stmt, b):
            if shade(b) == 0:
                raise RuntimeError("HTTP 400")
            return {4: 0.2, 6: 0.95, 8: 0.6}[shade(b)]
        r = scan.scan(self.m, "This picture shows a hydrant.", until=100, jev=jev)
        self.assertEqual([(x["id"], x["p"]) for x in r], [("F6", 0.95), ("thumb:v8", 0.6), ("F4", 0.2), ("thumb:v0", None)])


class HybridReader(unittest.TestCase):
    """The reader's tool loop: records and frames, the t_q cutoff, the budget, a forced last round."""

    def setUp(self):
        from bqm.hybrid import HybridReader
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        m = self.m = Memory(d / "m.sqlite")
        pid = m.add_place("plaza", 0.0, "a brick plaza", "This picture was taken on a brick plaza.")
        for t in range(0, 20):
            m.log_view(f"v{t}", float(t), pose(t, 0))
            m.label_view(f"v{t}", pid, 0.9)
            if t % 4 == 0:
                (d / f"th{t}.jpg").write_bytes(jpg(10 * t, (427, 320)))
                m.add_thumb(f"v{t}", float(t), str(d / f"th{t}.jpg"))
        (d / "F6.jpg").write_bytes(jpg(60))
        Image.fromarray(np.full((480, 640), 3000, np.uint16)).save(d / "F6_depth.png")
        m.add_observation("F6", 6.0, {"pose": pose(6, 0), "K": K}, str(d / "F6.jpg"), str(d / "F6_depth.png"), "new", [])
        m.commit()
        self.HR = HybridReader

    def tearDown(self):
        self.tmp.cleanup()

    def reader(self, script, **kw):
        class LLM:
            def __init__(self):
                self.prompts, self.images = [], []

            def json(self, system, text, images=()):
                self.prompts.append(__import__("json").loads(text))
                self.images.append(len(images))
                return script[len(self.prompts) - 1]
        llm = LLM()
        jev = lambda stmt, b: 0.95 if shade(b) == 3 else 0.1      # the frame with shade 60 (F6) shows it
        return self.HR(self.m, llm, ROOT / "configs/hybrid_prompt.md", jev, **kw), llm

    def test_records_frames_scan_look_point(self):
        script = [{"calls": [{"tool": "places", "args": {}}, {"tool": "scan", "args": {"statement": "a statue"}},
                             {"tool": "frames", "args": {"between": [0, 100]}}]},
                  {"calls": [{"tool": "look", "args": {"ids": ["F6", "thumb:v8"], "size": "small"}}]},
                  {"answer": "On the plaza.", "value": [6, 0, 3], "position": {"frame": "F6", "x": 0.5, "y": 0.5}}]
        h, llm = self.reader(script)
        r = h.answer("Where is the statue?", 10.0)
        t1 = llm.prompts[1]["transcript"]
        self.assertIn("plaza: 00:00-00:10", t1[0]["result"])                 # nothing after t_q = 10 s
        self.assertEqual(t1[1]["result"]["best"][0]["id"], "F6")             # the scan found it
        self.assertEqual([f["id"] for f in t1[2]["result"]], ["thumb:v0", "thumb:v4", "F6", "thumb:v8"])
        self.assertEqual(llm.images, [0, 0, 2])                              # looked images reach the next round
        self.assertEqual(r["_read"]["rounds"], 3)
        self.assertEqual(r["_read"]["left"], {"rounds": 6, "small": 18, "large": 6, "scans": 3})
        self.assertEqual(len(r["position_xyz"]), 3)

    def test_budget_and_forced_last_round(self):
        scans = {"calls": [{"tool": "scan", "args": {"statement": "x"}}] * 3}
        h, llm = self.reader([scans, scans, {"calls": [{"tool": "path", "args": {}}]}], budget={"rounds": 3})
        r = h.answer("Q?", 19.0)
        results = [c["result"] for c in llm.prompts[2]["transcript"]]
        self.assertEqual(sum(isinstance(x, dict) for x in results), 4)        # 4 scans, then refused
        self.assertIn("scan budget used up", results)
        self.assertTrue(llm.prompts[2]["last_round"])
        self.assertEqual(r["_read"]["rounds"], 3)

    def test_malformed_calls_do_not_crash(self):
        script = [{"calls": ["nonsense", {"tool": "rm"}, {"tool": "read", "args": {"book": "O99"}},
                             {"tool": "point", "args": {"frame": "thumb:v4", "x": 0.5, "y": 0.5}},
                             {"tool": "where", "args": {"t": 999}}, {"tool": "look", "args": {"ids": "F6", "crop": [0.9, 0, 0.1, 1]}},
                             {"tool": "frames", "args": {"bogus": 1}}]},
                  {"answer": "I cannot tell.", "value": None},          # no value: sent back once
                  {"answer": "I cannot tell.", "value": None}]          # accepted the second time
        h, llm = self.reader(script)
        r = h.answer("Q?", 19.0)
        self.assertIn("no value", r["_read"]["sent_back"])
        res = [c["result"] for c in llm.prompts[1]["transcript"]]
        self.assertIn("unknown tool", res[0]["error"])
        self.assertEqual(res[2], "no object O99")
        self.assertIn("full frame", res[3])
        self.assertIn("between 0 and the question time", res[4])
        self.assertEqual(res[5]["attached_next_round"], ["F6"])               # a bad crop is ignored, the image shown
        self.assertIn("bad arguments", res[6]["error"])
        self.assertEqual(r["answer"], "I cannot tell.")


class ReviewFixes(unittest.TestCase):
    """The code-review findings of 2026-12-06, one test each."""

    def setUp(self):
        HybridReader.setUp(self)                          # the same small memory as the reader tests

    def tearDown(self):
        self.tmp.cleanup()

    def reader(self, script, **kw):
        return HybridReader.reader(self, script, **kw)

    def test_frames_k1_tool_errors_string_crop_and_empty_scan(self):
        Path(self.m.db.execute("SELECT rgb FROM observations WHERE id='F6'").fetchone()["rgb"]).unlink()  # broken file
        script = [{"calls": [{"tool": "frames", "args": {"place": "plaza", "k": 1}},
                             {"tool": "look", "args": {"ids": ["F6"]}},
                             {"tool": "look", "args": {"ids": ["thumb:v4"], "crop": ["0.2", "0.3", "0.8", "0.9"]}},
                             {"tool": "scan", "args": {"statement": "x", "among": ["nope"]}}]},
                  {"answer": "done", "value": "x"}]
        h, llm = self.reader(script)
        r = h.answer("Q?", 19.0)
        res = [c["result"] for c in llm.prompts[1]["transcript"]]
        self.assertEqual([f["id"] for f in res[0]], ["thumb:v16"])          # k=1: the latest, no ZeroDivisionError
        self.assertIn("look failed: FileNotFoundError", res[1]["error"])   # an error result, not a lost question
        self.assertEqual(res[2]["attached_next_round"], ["thumb:v4"])       # string crop converted, not a crash
        self.assertIn("no scan was spent", res[3])
        self.assertEqual(r["_read"]["left"]["scans"], 4)

    def test_text_answer_without_value_is_accepted(self):
        h, llm = self.reader([{"answer": "a red bench"}])
        r = h.answer("Q?", 19.0, qtype="text")
        self.assertFalse(r["_read"].get("sent_back"))
        self.assertEqual(len(llm.prompts), 1)


class RunnerAndLoader(unittest.TestCase):
    def test_memory_arm_readers(self):
        sys.path.insert(0, str(ROOT / "eval/oc_navqa"))
        import run
        self.assertEqual(run.check_readers("memory", "records,hybrid"), ["records", "hybrid"])
        self.assertEqual(run.check_readers("frames", "records"), ["frames"])
        for bad in ("frames", "records,frames", ""):
            with self.assertRaises(SystemExit):
                run.check_readers("memory", bad)

    def test_one_frame_per_second_after_a_gap(self):
        sys.path.insert(0, str(ROOT / "eval/oc_navqa"))
        import coda_rect
        s = coda_rect.RectSequence.__new__(coda_rect.RectSequence)
        s.rate_hz = 1.0
        s.frame_t = np.r_[np.arange(0, 3, 0.1), np.arange(8, 11, 0.1)]       # a 5 s gap after 2.9 s
        s.pose_t = np.array([0.0, 20.0])
        t = s.frame_t[s.selected()]
        self.assertTrue(np.all(np.diff(t) >= 0.99), t)
        self.assertEqual(len(t), 6)

    def test_pilot_box_partly_in_view_is_ignored_not_negative(self):
        sys.path.insert(0, str(ROOT / "eval/oc_navqa"))
        import scan_pilot
        P = np.array([[500, 0, 320, 0], [0, 500, 240, 0], [0, 0, 1, 0]], float)      # camera looks along +z
        long_rail = {"cX": 4.0, "cY": 0.0, "cZ": 5.0, "l": 9.0, "w": 0.2, "h": 1.0, "y": 0.0}   # centre off-screen
        self.assertTrue(scan_pilot.corners_in_view(P, long_rail, 640, 480))
        far_left = {"cX": -40.0, "cY": 0.0, "cZ": 5.0, "l": 1.0, "w": 1.0, "h": 1.0, "y": 0.0}
        self.assertFalse(scan_pilot.corners_in_view(P, far_left, 640, 480))


if __name__ == "__main__":
    unittest.main()
