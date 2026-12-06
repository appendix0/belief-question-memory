"""Memory (sketch 4.2): object -> category -> time, in one SQLite file plus an image folder.

An anchor is one object: the book. It has no location; where it is, is a belief. Each
camera-checkable belief has its own 3D point (the spot it is about) and a subject (the object
it is about). Every record is stored once and listed under every anchor it involves. Answers
are listed through their belief, so the 1 Hz log does not multiply index rows. Timelines are
derived when read, never stored. Areas are never stored: they are radius searches at question time.

Places are not books. A place is a label on the view log, like its time: every 1 Hz view records where the
robot was (`views.place`) and Jev's probability for it (`views.place_p`). `places` lists the labels: a name,
a description and the statement Jev checks. Visits are runs of views with the same label, derived when read.
"""
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CATEGORIES = ("beliefs", "answers", "events", "identity_links", "observations", "turns")

SCHEMA = """
CREATE TABLE IF NOT EXISTS anchors (id TEXT PRIMARY KEY, name TEXT, kind TEXT, description TEXT, born_t REAL, evidence TEXT);
CREATE TABLE IF NOT EXISTS beliefs (
  id TEXT PRIMARY KEY, text TEXT, answer_type TEXT, source TEXT CHECK (source IN ('seen','told','inferred')),
  subject TEXT, x REAL, y REAL, z REAL, born_t REAL, author TEXT, evidence TEXT);
CREATE TABLE IF NOT EXISTS views (id TEXT PRIMARY KEY, t REAL, pose TEXT, place TEXT, place_p REAL);
CREATE INDEX IF NOT EXISTS views_place ON views (place, t);
CREATE TABLE IF NOT EXISTS places (id TEXT PRIMARY KEY, name TEXT, description TEXT, statement TEXT, born_t REAL,
  evidence TEXT);
CREATE TABLE IF NOT EXISTS thumbs (view TEXT PRIMARY KEY, t REAL, path TEXT);
CREATE TABLE IF NOT EXISTS answers (belief TEXT, view TEXT, t REAL, p REAL, value TEXT, model TEXT);
CREATE INDEX IF NOT EXISTS answers_bt ON answers (belief, t);
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, belief TEXT, old TEXT, new TEXT, after_t REAL, by_t REAL, t REAL, evidence TEXT);
CREATE TABLE IF NOT EXISTS identity_links (
  id TEXT PRIMARY KEY, object TEXT, x REAL, y REAL, z REAL, t REAL, p REAL, evidence TEXT);
CREATE TABLE IF NOT EXISTS observations (id TEXT PRIMARY KEY, t REAL, pose TEXT, rgb TEXT, depth TEXT, why TEXT);
CREATE TABLE IF NOT EXISTS turns (id TEXT PRIMARY KEY, t REAL, speaker TEXT, text TEXT, beliefs TEXT);
CREATE TABLE IF NOT EXISTS idx (
  anchor TEXT, category TEXT, t REAL, record TEXT, PRIMARY KEY (anchor, category, t, record));
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


@dataclass
class Thresholds:
    yes: float = 0.85
    no: float = 0.15


def _xyz(point):
    return tuple(float(v) for v in point) if point is not None else (None, None, None)


class Memory:
    def __init__(self, path, thresholds=Thresholds(), gap_s=5.0):
        self.gap_s = gap_s  # longer than this without an answer = not seen (1 Hz views: a few seconds)
        self.path = Path(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.th = thresholds

    # ---------- writing ----------
    def next_id(self, prefix):
        n = self.db.execute("SELECT v FROM meta WHERE k=?", (prefix,)).fetchone()
        n = int(n["v"]) + 1 if n else 1
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (prefix, str(n)))
        return f"{prefix}{n}"

    def _list(self, anchors, category, t, record):
        for a in dict.fromkeys(a for a in anchors if a):
            self.db.execute("INSERT OR IGNORE INTO idx VALUES (?,?,?,?)", (a, category, t, record))

    def add_anchor(self, name, t, description="", evidence=None, kind=None):
        """kind: the object's word in the probe vocabulary, or None if it has none."""
        aid = self.next_id("O")
        self.db.execute("INSERT INTO anchors VALUES (?,?,?,?,?,?)", (aid, name, kind, description, t, evidence))
        return aid

    def add_belief(self, text, t, objects=(), point=None, source="seen", answer_type="noul",
                   author="llm", evidence=None):
        """objects[0] is the subject. A belief with a 3D point is camera-checkable; without one it is not."""
        bid = self.next_id("B")
        self.db.execute("INSERT INTO beliefs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (bid, text, answer_type, source, objects[0] if objects else None, *_xyz(point),
                         t, author, evidence))
        self._list(objects, "beliefs", t, bid)
        return bid

    def log_view(self, vid, t, pose):
        self.db.execute("INSERT OR REPLACE INTO views (id, t, pose) VALUES (?,?,?)", (vid, t, json.dumps(pose)))

    def add_place(self, name, t, description, statement, evidence=None):
        pid = self.next_id("P")
        self.db.execute("INSERT INTO places VALUES (?,?,?,?,?,?)", (pid, name, description, statement, t, evidence))
        return pid

    def add_thumb(self, vid, t, path):
        """A small image of this view (no depth), kept every few seconds whatever the critic decides."""
        self.db.execute("INSERT OR REPLACE INTO thumbs VALUES (?,?,?)", (vid, t, path))

    def thumbs(self, until=None):
        q = "SELECT * FROM thumbs" + (" WHERE t<=?" if until is not None else "") + " ORDER BY t"
        return [dict(r) for r in self.db.execute(q, [until] if until is not None else [])]

    def label_view(self, vid, place, p=None):
        """Where the robot was at this view, with Jev's probability for that place's statement."""
        self.db.execute("UPDATE views SET place=?, place_p=? WHERE id=?", (place, p, vid))

    def unlabel_since(self, place, t):
        """The robot had already left `place` at t: views from t on are not in it."""
        self.db.execute("UPDATE views SET place=NULL, place_p=NULL WHERE place=? AND t>=?", (place, t))

    def log_answer(self, belief, t, p=None, value=None, view=None, model=None):
        self.db.execute("INSERT INTO answers VALUES (?,?,?,?,?,?)", (belief, view, t, p, value, model))

    def add_event(self, belief, old, new, after_t, by_t, evidence=None, t=None):
        """The change happened after after_t and by by_t; t is when it was recorded (confirmed), by_t if not given.
        Listed at t, so a question asked before the confirmation does not see it."""
        eid, t = self.next_id("E"), by_t if t is None else t
        self.db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
                        (eid, belief, old, new, after_t, by_t, t, evidence))
        self._list(self.anchors_of(belief), "events", t, eid)
        return eid

    def add_identity_link(self, obj, point, t, p, evidence=None):
        lid = self.next_id("L")
        self.db.execute("INSERT INTO identity_links VALUES (?,?,?,?,?,?,?,?)",
                        (lid, obj, *_xyz(point), t, p, evidence))
        self._list([obj], "identity_links", t, lid)
        return lid

    def add_observation(self, oid, t, pose, rgb, depth, why, anchors):
        """A kept view, listed under every object with a belief point in it."""
        self.db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?)", (oid, t, json.dumps(pose), rgb, depth, why))
        self._list(anchors, "observations", t, oid)
        return oid

    def add_turn(self, t, speaker, text, anchors=(), beliefs=()):
        tid = self.next_id("T")
        self.db.execute("INSERT INTO turns VALUES (?,?,?,?,?)", (tid, t, speaker, text, json.dumps(list(beliefs))))
        self._list(anchors, "turns", t, tid)
        return tid

    def commit(self):
        self.db.commit()

    # ---------- reading ----------
    def anchors_of(self, belief):
        return [r["anchor"] for r in self.db.execute(
            "SELECT DISTINCT anchor FROM idx WHERE category='beliefs' AND record=?", (belief,))]

    def anchor(self, aid):
        r = self.db.execute("SELECT * FROM anchors WHERE id=?", (aid,)).fetchone()
        return dict(r) if r else None

    def anchors(self, until=None):
        q = "SELECT * FROM anchors" + (" WHERE born_t<=?" if until is not None else "")
        return [dict(r) for r in self.db.execute(q, [until] if until is not None else [])]

    def checkable_beliefs(self, until=None):
        q = "SELECT * FROM beliefs WHERE x IS NOT NULL" + (" AND born_t<=?" if until is not None else "")
        return [dict(r) for r in self.db.execute(q, [until] if until is not None else [])]

    def belief(self, bid):
        return dict(self.db.execute("SELECT * FROM beliefs WHERE id=?", (bid,)).fetchone())

    def read(self, anchor, category, until=None, since=None):
        """One category of one anchor's book, in time order, up to `until`."""
        assert category in CATEGORIES
        if category == "answers":
            return [a for b in self.read(anchor, "beliefs", until) for a in self.answers(b["id"], until, since)]
        q = (f"SELECT r.* FROM idx i JOIN {category} r ON r.id=i.record WHERE i.anchor=? AND i.category=?"
             + (" AND i.t<=?" if until is not None else "") + (" AND i.t>=?" if since is not None else "")
             + " ORDER BY i.t")
        args = [anchor, category] + ([until] if until is not None else []) + ([since] if since is not None else [])
        return [dict(r) for r in self.db.execute(q, args)]

    def answers(self, belief, until=None, since=None):
        q = "SELECT * FROM answers WHERE belief=?" + (" AND t<=?" if until is not None else "") \
            + (" AND t>=?" if since is not None else "") + " ORDER BY t"
        args = [belief] + ([until] if until is not None else []) + ([since] if since is not None else [])
        return [dict(r) for r in self.db.execute(q, args)]

    def state(self, p):
        if p is None:
            return None
        return "yes" if p >= self.th.yes else "no" if p <= self.th.no else "unsure"

    def current(self, belief, until=None):
        """The last confident answer: (state, time) or (None, None)."""
        q = ("SELECT p, value, t FROM answers WHERE belief=?" + (" AND t<=?" if until is not None else "")
             + " AND (value IS NOT NULL OR p>=? OR p<=?) ORDER BY t DESC LIMIT 1")
        args = [belief] + ([until] if until is not None else []) + [self.th.yes, self.th.no]
        r = self.db.execute(q, args).fetchone()
        if not r:
            return None, None
        return (r["value"] if r["value"] is not None else self.state(r["p"])), r["t"]

    def timeline(self, belief, until=None):
        """Segments (runs of the same confident answer) and gaps (unsure, or not seen for > gap_s)."""
        out, prev_t = [], None
        for a in self.answers(belief, until):
            s = a["value"] if a["value"] is not None else self.state(a["p"])
            if prev_t is not None and a["t"] - prev_t > self.gap_s and out and out[-1]["state"] != "not seen":
                out.append({"state": "not seen", "start": prev_t, "end": a["t"]})
            if out and out[-1]["state"] == s:
                out[-1]["end"] = a["t"]
                out[-1]["n"] += 1
            else:
                out.append({"state": s, "start": a["t"], "end": a["t"], "n": 1})
            prev_t = a["t"]
        return out

    def trail(self, obj, until=None):
        """An object's events and identity links, merged by time."""
        rows = [{**e, "kind": "event"} for e in self.read(obj, "events", until)] + \
               [{**l, "kind": "identity_link"} for l in self.read(obj, "identity_links", until)]
        return sorted(rows, key=lambda r: r["t"])

    def last_observation_any(self):
        return self.db.execute("SELECT MAX(t) m FROM observations").fetchone()["m"]

    def last_observation_t(self, anchor):
        r = self.db.execute("SELECT MAX(t) m FROM idx WHERE anchor=? AND category='observations'", (anchor,)).fetchone()
        return r["m"]

    # ---------- space, computed when asked ----------
    def subject_points(self, aid, until=None):
        """Where an object has been seen: the points of beliefs about it and of its sightings."""
        q = "SELECT x, y, z FROM beliefs WHERE subject=? AND x IS NOT NULL" + (" AND born_t<=?" if until is not None else "")
        pts = [tuple(r) for r in self.db.execute(q, [aid] + ([until] if until is not None else []))]
        pts += [(l["x"], l["y"], l["z"]) for l in self.read(aid, "identity_links", until) if l["x"] is not None]
        return np.array(pts, float).reshape(-1, 3)

    def anchors_near(self, xyz, radius, until=None):
        """Objects with a belief point or sighting within `radius` of a point: an area, computed when asked."""
        xyz = np.asarray(xyz, float)
        out = []
        for a in self.anchors(until):
            pts = [(b["x"], b["y"], b["z"]) for b in self.read(a["id"], "beliefs", until) if b["x"] is not None]
            pts = np.array(pts, float).reshape(-1, 3)
            pts = np.vstack([pts, self.subject_points(a["id"], until)])
            if len(pts) and np.min(np.linalg.norm(pts - xyz, axis=1)) <= radius:
                out.append(a["id"])
        return out

    def places(self, until=None):
        q = "SELECT * FROM places" + (" WHERE born_t<=?" if until is not None else "") + " ORDER BY born_t"
        return [dict(r) for r in self.db.execute(q, [until] if until is not None else [])]

    def place(self, pid):
        r = self.db.execute("SELECT * FROM places WHERE id=?", (pid,)).fetchone()
        return dict(r) if r else None

    def place_at(self, t):
        """The place label of the view at time t (None if unlabelled or no view then)."""
        r = self.db.execute("SELECT place FROM views WHERE t=?", (t,)).fetchone()
        return r["place"] if r else None

    def confirmed_positions(self, place):
        """Where the robot stood when Jev confirmed it was in this place (camera positions)."""
        rows = self.db.execute("SELECT pose FROM views WHERE place=? AND place_p>=?", (place, self.th.yes))
        return np.array([json.loads(r["pose"]) for r in rows], float).reshape(-1, 4, 4)[:, :3, 3]

    def visits(self, until):
        """Runs of consecutive views with the same place label, up to `until`: [{place, start, end}]."""
        out, cur = [], None
        for r in self.db.execute("SELECT t, place FROM views WHERE t<=? ORDER BY t", (until,)):
            if r["place"] is not None and cur is not None and cur["place"] == r["place"]:
                cur["end"] = r["t"]
            else:
                cur = {"place": r["place"], "start": r["t"], "end": r["t"]} if r["place"] is not None else None
                if cur:
                    out.append(cur)
        return out

    def robot_position(self, until):
        r = self.db.execute("SELECT pose FROM views WHERE t<=? ORDER BY t DESC LIMIT 1", (until,)).fetchone()
        return None if not r else np.asarray(json.loads(r["pose"]), float)[:3, 3]

    def stats(self):
        return {c: self.db.execute(f"SELECT COUNT(*) n FROM {c}").fetchone()["n"]
                for c in ("anchors", "beliefs", "views", "answers", "events", "identity_links", "observations", "turns",
                          "places", "thumbs")}
