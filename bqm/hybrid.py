"""Hybrid reader: one LLM that reads the description memory (records) and the frame memory (kept frames and
thumbnails), choosing per question, in a few rounds of tool calls.

Each round the reader returns JSON: {"calls": [{"tool": ..., "args": {...}}, ...]} to use tools, or
{"answer": ..., "value": ..., "cites": [...], "position": {"frame": id, "x": 0-1, "y": 0-1} | null} to finish.
Tools (every one refuses anything recorded after the question time t_q):
  books(query)                  objects in memory (id, name, description), all or those matching the words
  read(book, categories)        records of one object: beliefs, answers (timelines), events, identity_links,
                                observations, turns
  places()                      the places the robot was in, with when
  path()                        the robot's positions every 10 s, standing still, turns, going up or down
  where(t)                      the robot's position and place at time t
  frames(at|between|place|around_event|of_book, k)
                                frame ids (kept full frames and 4-s thumbnails) with time, place, position
  scan(statement, among)        Jev's probability that each frame shows the statement, best first
  look(ids, size, crop)         the images, attached to the next round (small: 512 px; large: full; crop: a
                                region, fractions 0-1, of a full frame)
  point(frame, x, y)            a point of a full frame (fractions 0-1) lifted to 3D with its depth and pose
The budget (rounds, small and large images, scans) is enforced; the last round must answer.
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import geometry, movement
from . import scan as scan_mod
from .answer import Answerer, _ts

BUDGET = {"rounds": 6, "small": 20, "large": 6, "scans": 4}
SMALL_PX = 512
CATS = ("beliefs", "answers", "events", "identity_links", "observations", "turns")


def _num(v, lo=None, hi=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        return None
    return v


class HybridReader:
    def __init__(self, mem, llm, prompt_path, jev, budget=None):
        self.mem, self.llm, self.jev = mem, llm, jev
        self.system = Path(prompt_path).read_text()
        self.budget = dict(BUDGET, **(budget or {}))
        self.records = Answerer(mem, llm, prompt_path)          # its record reading, not its LLM call

    # ---------- what the tools see ----------
    def _items(self, tq):
        return {x["id"]: x for x in scan_mod.items(self.mem, tq)}

    def _describe(self, x):
        pl = self.mem.place_at(x["t"])
        v = self.mem.db.execute("SELECT pose FROM views WHERE t<=? ORDER BY t DESC LIMIT 1", (x["t"],)).fetchone()
        p = np.asarray(json.loads(v["pose"]), float)[:3, 3] if v else None
        return {"id": x["id"], "kind": x["kind"], "time": _ts(x["t"]), "t": round(x["t"], 1),
                "place": (self.mem.place(pl)["name"] if pl else None),
                "robot_at": None if p is None else [round(float(c), 1) for c in p]}

    @staticmethod
    def _spread(xs, k):
        if len(xs) <= k:
            return xs
        if k == 1:
            return xs[-1:]                       # one frame: the latest
        return [xs[i] for i in sorted({round(j * (len(xs) - 1) / (k - 1)) for j in range(k)})]

    # ---------- tools ----------
    def t_books(self, tq, query=None):
        out = []
        words = [w for w in str(query or "").lower().split() if len(w) > 2]
        for a in self.mem.anchors(until=tq):
            bs = [b["text"] for b in self.mem.read(a["id"], "beliefs", tq)]
            text = " ".join([a["name"], a["description"] or ""] + bs).lower()
            if not words or any(w in text for w in words):
                out.append({"id": a["id"], "name": a["name"], "description": a["description"]})
        return out[:60]

    def t_read(self, tq, book=None, categories=None):
        if not self.mem.anchor(str(book)) or self.mem.anchor(str(book))["born_t"] > tq:
            return f"no object {book}"
        cats = [c for c in (categories if isinstance(categories, list) else [categories]) if c in CATS] or ["beliefs"]
        text, _ = self.records.read([str(book)], cats, tq)
        return text

    def t_places(self, tq):
        return self.records.places(tq) or "no place labels yet"

    def t_path(self, tq):
        return movement.summary(self.mem, tq) or "no poses yet"

    def t_where(self, tq, t=None):
        t = _num(t, 0, tq)
        if t is None:
            return "where(t) needs a time between 0 and the question time"
        v = self.mem.db.execute("SELECT t, pose, place FROM views WHERE t<=? ORDER BY t DESC LIMIT 1", (t,)).fetchone()
        if not v:
            return "no view by then"
        p = np.asarray(json.loads(v["pose"]), float)[:3, 3]
        pl = self.mem.place(v["place"]) if v["place"] else None
        return {"time": _ts(v["t"]), "robot_at": [round(float(c), 1) for c in p], "place": pl["name"] if pl else None}

    def t_frames(self, tq, at=None, between=None, place=None, around_event=None, of_book=None, k=12):
        xs = list(self._items(tq).values())
        k = int(_num(k, 1, 40) or 12)
        if of_book is not None:
            ids = {o["id"] for o in self.mem.read(str(of_book), "observations", tq)}
            xs = [x for x in xs if x["id"] in ids]
        if place is not None:
            pid = next((p["id"] for p in self.mem.places(tq) if place in (p["id"], p["name"])), None)
            xs = [x for x in xs if pid and self.mem.place_at(x["t"]) == pid]
        if around_event is not None:
            e = self.mem.db.execute("SELECT * FROM events WHERE id=? AND t<=?", (str(around_event), tq)).fetchone()
            if not e:
                return f"no event {around_event}"
            between = [e["after_t"] - 10, e["by_t"] + 10]
        if between is not None and isinstance(between, list) and len(between) == 2:
            a, b = _num(between[0]), _num(between[1])
            if a is not None and b is not None:
                xs = [x for x in xs if a <= x["t"] <= b]
        if at is not None and _num(at) is not None:
            xs = sorted(sorted(xs, key=lambda x: abs(x["t"] - float(at)))[:k], key=lambda x: x["t"])
        return [self._describe(x) for x in self._spread(xs, k)]

    def t_scan(self, tq, statement=None, among=None):
        if self.left["scans"] <= 0:
            return "scan budget used up"
        if not isinstance(statement, str) or not statement.strip():
            return "scan needs a statement"
        among = among if isinstance(among, list) else None
        if not scan_mod.items(self.mem, tq, among):
            return "no frame matches `among` (use ids from frames()); no scan was spent"
        self.left["scans"] -= 1
        r = scan_mod.scan(self.mem, statement.strip(), tq, self.jev, among=among)
        self.log["scans"].append({"statement": statement, "frames": len(r)})
        return {"statement": statement, "frames_scanned": len(r),
                "best": [self._describe(self._items(tq)[x["id"]]) | {"p": x["p"]} for x in r[:10]]}

    def t_look(self, tq, ids=None, size="small", crop=None):
        items = self._items(tq)
        ids = [i for i in (ids if isinstance(ids, list) else [ids]) if i in items]
        size = "large" if size == "large" else "small"
        shown = []
        for i in ids:
            if self.left[size] <= 0:
                break
            x = items[i]
            im = Image.open(x["path"]).convert("RGB")
            c = [_num(v, 0, 1) for v in crop] if isinstance(crop, list) and len(crop) == 4 else None
            if c and all(v is not None for v in c) and c[0] < c[2] and c[1] < c[3]:
                w, h = im.size
                im = im.crop((int(c[0] * w), int(c[1] * h), int(c[2] * w), int(c[3] * h)))
            if size == "small" and max(im.size) > SMALL_PX:
                f = SMALL_PX / max(im.size)
                im = im.resize((round(im.width * f), round(im.height * f)), Image.BILINEAR)
            b = io.BytesIO()
            im.save(b, "JPEG", quality=88)
            self.pending.append((i, b.getvalue()))
            self.left[size] -= 1
            shown.append(i)
        self.log["looked"] += shown
        return {"attached_next_round": shown, "not_shown": [i for i in ids if i not in shown]}

    def t_point(self, tq, frame=None, x=None, y=None):
        o = self.mem.db.execute("SELECT * FROM observations WHERE id=? AND t<=?", (str(frame), tq)).fetchone()
        x, y = _num(x, 0, 1), _num(y, 0, 1)
        if not o or not o["depth"] or x is None or y is None:
            return "point needs a full frame (not a thumbnail) and x, y in 0-1"
        d = np.array(Image.open(o["depth"])).astype(float) / 1000.0
        meta = json.loads(o["pose"])
        xyz = geometry.backproject(x * (d.shape[1] - 1), y * (d.shape[0] - 1), d, meta["K"], meta["pose"])
        if xyz is None:
            return "no depth at that point"
        p = [round(float(c), 2) for c in xyz]
        self.log["points"].append({"frame": frame, "xyz": p})
        return {"frame": frame, "xyz": p}

    TOOLS = ("books", "read", "places", "path", "where", "frames", "scan", "look", "point")

    def call(self, tq, c):
        if not isinstance(c, dict) or c.get("tool") not in self.TOOLS:
            return {"error": f"unknown tool; use one of {list(self.TOOLS)}"}
        args = c.get("args") if isinstance(c.get("args"), dict) else {}
        try:
            return getattr(self, "t_" + c["tool"])(tq, **args)
        except TypeError as e:
            return {"error": f"bad arguments for {c['tool']}: {e}"}
        except Exception as e:               # one failed tool call is a result, never the end of the question
            return {"error": f"{c['tool']} failed: {type(e).__name__}: {e}"}

    # ---------- the loop ----------
    def answer(self, question, tq, history=(), at=None, qtype=None):
        """qtype: the question's type, if known; a "text" answer needs no structured value."""
        self.left = dict(self.budget)
        self.pending, self.log = [], {"rounds": 0, "calls": [], "looked": [], "scans": [], "points": []}
        here = self.mem.robot_position(tq) if at is None else np.asarray(at, float)
        objs = self.mem.anchors(until=tq)
        overview = {"objects": len(objs), "object_names": [f"{a['id']} {a['name']}" for a in objs][:80],
                    "places": self.t_places(tq), "frames": len(self._items(tq))}
        transcript = []
        r = {}
        for rnd in range(1, self.budget["rounds"] + 1):
            last = rnd == self.budget["rounds"]
            prompt = json.dumps({"question": question, "asked_at": _ts(tq), "robot_now": None if here is None else
                                 [round(float(c), 1) for c in here], "earlier_turns": list(history),
                                 "memory_overview": overview if rnd == 1 else None,
                                 "round": rnd, "last_round": last,
                                 "left": {k: v for k, v in self.left.items() if k != "rounds"}
                                 | {"rounds": self.budget["rounds"] - rnd},
                                 "images_attached": [i for i, _ in self.pending], "transcript": transcript},
                                ensure_ascii=False, default=str)
            imgs = [b for _, b in self.pending]
            self.pending = []
            r = self.llm.json(self.system, prompt, images=imgs)
            self.log["rounds"] = rnd
            calls = r.get("calls") if isinstance(r.get("calls"), list) else []
            searched = any(c in ("scan", "frames") for c in self.log["calls"])
            v = r.get("value")
            no_value = (v is None or (isinstance(v, list) and all(x is None for x in v))) and not (
                qtype == "text" and isinstance(r.get("answer"), str) and r["answer"].strip())
            why = None
            if searched and not self.log["looked"]:
                why = "you found candidate frames but looked at none; look() at the best first"
            elif no_value:
                why = ("you gave no value while rounds are left; search the frames (frames, scan), look, and point "
                       "into a full frame if a position is asked")
            if "answer" in r and why and not last and self.left["small"] > 0 and not self.log.get("sent_back"):
                self.log["sent_back"] = why          # an answer that skipped the evidence goes back, once per question
                transcript.append({"round": rnd, "your_answer_was_not_accepted": r.get("answer"), "why": why})
                continue
            if "answer" in r or last or not calls:
                break
            for c in calls[:8]:
                out = self.call(tq, c)
                self.log["calls"].append(c.get("tool") if isinstance(c, dict) else None)
                transcript.append({"round": rnd, "call": c, "result": out})
        pos = r.get("position")
        if isinstance(pos, dict) and pos.get("frame"):
            got = self.t_point(tq, pos.get("frame"), pos.get("x"), pos.get("y"))
            if isinstance(got, dict):
                r["position_xyz"] = got["xyz"]
        if r.get("answer") is None and r.get("value") is None:
            r.setdefault("answer", None)
        r["_read"] = {"hybrid": True, **self.log, "left": dict(self.left)}
        return r
