"""Memory (sketch 4.2): anchor -> category -> time, in one SQLite file plus an image folder.

Every record is stored once and listed under every anchor it involves. Answers are
listed through their belief (anchor -> belief -> answers by time), so the 1 Hz log does
not multiply index rows. Timelines are derived when read, never stored.
"""
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = ("beliefs", "answers", "events", "identity_links", "observations", "turns")

SCHEMA = """
CREATE TABLE IF NOT EXISTS anchors (
  id TEXT PRIMARY KEY, kind TEXT CHECK (kind IN ('place','object')), name TEXT,
  description TEXT, x REAL, y REAL, z REAL, radius REAL, born_t REAL, evidence TEXT);
CREATE TABLE IF NOT EXISTS beliefs (
  id TEXT PRIMARY KEY, text TEXT, answer_type TEXT, source TEXT CHECK (source IN ('seen','told','inferred')),
  checkable INTEGER, place TEXT, born_t REAL, author TEXT, evidence TEXT);
CREATE TABLE IF NOT EXISTS answers (
  belief TEXT, t REAL, p REAL, value TEXT, view TEXT, model TEXT);
CREATE INDEX IF NOT EXISTS answers_bt ON answers (belief, t);
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, belief TEXT, old TEXT, new TEXT, after_t REAL, by_t REAL, t REAL, evidence TEXT);
CREATE TABLE IF NOT EXISTS identity_links (
  id TEXT PRIMARY KEY, object TEXT, place TEXT, t REAL, p REAL, evidence TEXT);
CREATE TABLE IF NOT EXISTS observations (
  id TEXT PRIMARY KEY, t REAL, pose TEXT, rgb TEXT, depth TEXT, why TEXT, place TEXT);
CREATE TABLE IF NOT EXISTS turns (
  id TEXT PRIMARY KEY, t REAL, speaker TEXT, text TEXT, beliefs TEXT);
CREATE TABLE IF NOT EXISTS idx (
  anchor TEXT, category TEXT, t REAL, record TEXT, PRIMARY KEY (anchor, category, t, record));
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


@dataclass
class Thresholds:
    yes: float = 0.85
    no: float = 0.15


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

    def add_anchor(self, kind, name, t, description="", xyz=(None, None, None), radius=None, evidence=None):
        aid = self.next_id("P" if kind == "place" else "O")
        self.db.execute("INSERT INTO anchors VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (aid, kind, name, description, *xyz, radius, t, evidence))
        return aid

    def add_belief(self, text, t, place=None, objects=(), source="seen", checkable=True,
                   answer_type="noul", author="llm", evidence=None):
        bid = self.next_id("B")
        self.db.execute("INSERT INTO beliefs VALUES (?,?,?,?,?,?,?,?,?)",
                        (bid, text, answer_type, source, int(checkable), place, t, author, evidence))
        self._list([place, *objects], "beliefs", t, bid)
        return bid

    def log_answer(self, belief, t, p=None, value=None, view=None, model=None):
        self.db.execute("INSERT INTO answers VALUES (?,?,?,?,?,?)", (belief, t, p, value, view, model))

    def add_event(self, belief, old, new, after_t, by_t, evidence=None):
        eid = self.next_id("E")
        self.db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
                        (eid, belief, old, new, after_t, by_t, by_t, evidence))
        self._list(self.anchors_of(belief), "events", by_t, eid)
        return eid

    def add_identity_link(self, obj, place, t, p, evidence=None):
        lid = self.next_id("L")
        self.db.execute("INSERT INTO identity_links VALUES (?,?,?,?,?,?)", (lid, obj, place, t, p, evidence))
        self._list([obj, place], "identity_links", t, lid)
        return lid

    def add_observation(self, oid, t, pose, rgb, depth, why, places):
        """A kept view, listed under the places in it (objects reach it through the records that cite it)."""
        self.db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?)",
                        (oid, t, json.dumps(pose), rgb, depth, why, places[0] if places else None))
        self._list(places, "observations", t, oid)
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

    def anchors(self, kind=None, until=None):
        q, a = "SELECT * FROM anchors WHERE 1=1", []
        if kind:
            q, a = q + " AND kind=?", a + [kind]
        if until is not None:
            q, a = q + " AND born_t<=?", a + [until]
        return [dict(r) for r in self.db.execute(q, a)]

    def beliefs_at(self, place, checkable=True):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM beliefs WHERE place=? AND checkable=?", (place, int(checkable)))]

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

    def last_observation_t(self, place):
        r = self.db.execute("SELECT MAX(t) m FROM idx WHERE anchor=? AND category='observations'", (place,)).fetchone()
        return r["m"]

    def stats(self):
        return {c: self.db.execute(f"SELECT COUNT(*) n FROM {c}").fetchone()["n"]
                for c in ("anchors", "beliefs", "answers", "events", "identity_links", "observations", "turns")}
