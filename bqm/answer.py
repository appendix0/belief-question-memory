"""Answer process (sketch 4.3): find the anchors -> read the right categories -> compute -> answer.

Plain retrieval: no agent loop. Nothing recorded after the question time t_q is read.
Every answer also gets the robot's own path up to t_q (bqm/movement.py) and the places it was in (runs of the
place labels on the view log). With a Jev check (`jev`), the candidate images of the chosen books are scored
against what the question looks for, and the best ones are shown; without it, the latest ones are.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import geometry, movement

FIND_SYSTEM = """You route a question to a robot's memory. The memory is a library: one book per
anchor (an object: a headset, a desk, a door). Each book has chapters (categories), each in time order:
beliefs (belief-questions and meaning told by people), answers (the vision model's answers over
time, read as timelines), events (changes of a belief, with a time window), identity_links
(sightings judged to be the object), observations (kept camera images showing the object),
turns (what people said). Pick the anchors the question is about (match names, descriptions and
belief text; "my headset" finds the headset through an ownership belief; "here" means the anchors
listed in "near_robot") and the categories it needs:
- is it there now / when did it change: answers (+ events)
- where is X / where has it been: events, identity_links (+ answers)
- what happened here / on that desk / what changed: events (+ answers)
- what did someone say: turns, beliefs
- how many times / how long: answers, events
- nothing fits: observations
The robot's own path (positions, standing still, turns, going up or down) and the places it was in, with
when, are always given to the answerer: you need not pick anything for them.
Also say what a picture that answers the question would show ("look_for"): only the thing that would be
visible, in a few words ("a red fire hydrant", "the exit door of a building"), never a position, a time or
reasoning; null if no picture can answer it.
Return JSON: {"anchors": ["id", ...], "categories": ["...", ...], "look_for": "..." or null}"""


def _ts(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def _pos(pose_json):
    p = np.asarray(json.loads(pose_json)["pose"], float)[:3, 3]
    return f"({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})"


def _spread(rows, n):
    """At most n rows, evenly spread over the list (which is in time order), keeping the first and last."""
    if len(rows) <= n:
        return rows
    return [rows[i] for i in sorted({round(k * (len(rows) - 1) / (n - 1)) for k in range(n)})]


class Answerer:
    def __init__(self, mem, llm, answer_prompt_path, max_images=6, near_m=2.0, jev=None, max_checked=48):
        """jev: callable (statement, jpeg bytes) -> p, the question-time check; None = no check."""
        self.mem, self.llm, self.max_images, self.near_m = mem, llm, max_images, near_m
        self.jev, self.max_checked = jev, max_checked
        self.system = Path(answer_prompt_path).read_text()

    def catalogue(self, tq):
        m = self.mem
        out = []
        for a in m.anchors(until=tq):
            bs = [b["text"] for b in m.read(a["id"], "beliefs", tq)]
            out.append({"id": a["id"], "name": a["name"],
                        "description": a["description"], "beliefs": bs[:12]})
        return out

    def find(self, question, tq, history, here):
        cat = self.catalogue(tq)
        if not cat:
            return [], [], None
        r = self.llm.json(FIND_SYSTEM, json.dumps({"question": question, "earlier_turns": history,
                                                   "near_robot": here, "anchors": cat}, ensure_ascii=False))
        ids = {a["id"] for a in cat}
        look = r.get("look_for") if isinstance(r.get("look_for"), str) and r.get("look_for").strip() else None
        return [a for a in r.get("anchors", []) if a in ids], [c for c in r.get("categories", [])], look

    def read(self, anchors, categories, tq):
        """Render the chosen categories of the chosen books as text; collect evidence images."""
        m, lines, evidence = self.mem, [], []
        cats = set(categories) | {"beliefs"}
        for aid in anchors:
            a = m.anchor(aid)
            lines.append(f"\n## {aid}: {a['name']} ({a['description']})")
            for b in m.read(aid, "beliefs", tq):
                cur, cur_t = m.current(b["id"], tq)
                line = f"- belief {b['id']}: \"{b['text']}\" [{b['source']}] now: {cur or 'unknown'}"
                if b["x"] is not None:
                    line += f", about the point ({b['x']:.1f}, {b['y']:.1f}, {b['z']:.1f})"
                if cur_t is not None:
                    line += f" (last confident {_ts(cur_t)})"
                lines.append(line)
                if "answers" in cats and b["x"] is not None:
                    lines.append("  timeline: " + self.compute(b["id"], tq))
            if "events" in cats:
                for e in m.read(aid, "events", tq):
                    lines.append(f"- event {e['id']}: belief {e['belief']} went {e['old']} -> {e['new']}, "
                                 f"after {_ts(e['after_t'])}, by {_ts(e['by_t'])}; observation {e['evidence']}")
                    evidence.append(e["evidence"])
            if "identity_links" in cats:
                for l in m.read(aid, "identity_links", tq):
                    at, how = "", ""
                    if l["x"] is not None:
                        at = f" at ({l['x']:.1f}, {l['y']:.1f}, {l['z']:.1f}) m"
                        before = [b for b in m.read(aid, "beliefs", l["t"]) if b["x"] is not None
                                  and b["subject"] == l["object"] and b["born_t"] < l["t"]]
                        if before:
                            d = min(np.linalg.norm(np.array([b["x"], b["y"], b["z"]]) - [l["x"], l["y"], l["z"]])
                                    for b in before)
                            how = f", {d:.1f} m from its nearest belief point"
                    lines.append(f"- identity link {l['id']}: proposed sighting of object {l['object']}{at} "
                                 f"at {_ts(l['t'])}{how} (not verified); observation {l['evidence']}")
                    evidence.append(l["evidence"])
            if "turns" in cats:
                for t in m.read(aid, "turns", tq):
                    lines.append(f"- turn {t['id']} at {_ts(t['t'])}, {t['speaker']}: \"{t['text']}\"")
            if "observations" in cats:
                obs = m.read(aid, "observations", tq)
                for o in obs:
                    lines.append(f"- observation {o['id']} at {_ts(o['t'])}, {self._where(o)} ({o['why']})")
                evidence += [o["id"] for o in obs[-3:]]
        return "\n".join(lines), [e for e in dict.fromkeys(evidence) if e]

    def compute(self, belief, tq):
        """A belief's timeline as one short line: segments, gaps, changes, time spent yes."""
        segs = self.mem.timeline(belief, tq)
        conf = [s["state"] for s in segs if s["state"] in ("yes", "no")]
        flips = sum(1 for a, b in zip(conf, conf[1:]) if a != b)  # changes across gaps count too
        yes_s = sum(s["end"] - s["start"] for s in segs if s["state"] == "yes")
        fmt = lambda ss: "; ".join(f"{s['state']} {_ts(s['start'])}-{_ts(s['end'])}" for s in ss)  # noqa: E731
        txt = fmt(segs) if len(segs) <= 12 else f"{fmt(segs[:3])}; ... {len(segs) - 11} segments ...; {fmt(segs[-8:])}"
        return f"{txt} | yes/no changes: {flips}, time seen yes: {int(yes_s)} s"

    def fallback(self, anchors, tq):
        """No record covers the question: the kept observations of these objects, by time."""
        obs = []
        for aid in anchors:
            obs += self.mem.read(aid, "observations", tq)
        obs = sorted({o["id"]: o for o in obs}.values(), key=lambda o: o["t"])
        return "\n".join(f"- observation {o['id']} at {_ts(o['t'])}, {self._where(o)} ({o['why']})"
                          for o in obs), [o["id"] for o in obs[-self.max_images:]]

    def _where(self, o):
        """Where an observation was taken: the robot's position, and its place label if it had one."""
        pl = self.mem.place_at(o["t"])
        name = self.mem.place(pl)["name"] if pl else None
        return f"robot at {_pos(o['pose'])}" + (f" in {pl} {name}" if name else "")

    def places(self, tq):
        """The places the robot was in, from the place labels on the view log: one line per place, its visits."""
        by = {}
        for v in self.mem.visits(tq):
            by.setdefault(v["place"], []).append(f"{_ts(v['start'])}-{_ts(v['end'])}")
        return "\n".join(f"- {pid} {self.mem.place(pid)['name']}: {'; '.join(spans)}" for pid, spans in by.items())

    def _jev_safe(self, stmt, jpeg):
        try:
            return self.jev(stmt, jpeg)
        except Exception:            # one failed check costs that image its score, not the whole answer
            return None

    def check(self, look, ids, tq):
        """Question-time Jev check: score candidate images against what the question looks for; the best are shown,
        in time order. Returns (ids, {id: p}). More candidates than max_checked: an even spread over time.
        No score at all (every check failed): the latest images, as without a check."""
        rows = [self.mem.db.execute("SELECT * FROM observations WHERE id=? AND t<=?", (i, tq)).fetchone() for i in ids]
        rows = _spread([r for r in rows if r and r["rgb"]], self.max_checked)
        if not rows:
            return [], {}
        stmt = f"This picture shows {look}."
        with ThreadPoolExecutor(8) as ex:
            ps = list(ex.map(lambda r: self._jev_safe(stmt, Path(r["rgb"]).read_bytes()), rows))
        p = {r["id"]: (None if v is None else round(float(v), 3)) for r, v in zip(rows, ps)}
        if all(v is None for v in p.values()):
            return [r["id"] for r in rows[-self.max_images:]], {}
        best = sorted(rows, key=lambda r: (p[r["id"]] is not None, p[r["id"]] or 0, r["t"]), reverse=True)
        return [r["id"] for r in sorted(best[:self.max_images], key=lambda r: r["t"])], p

    def answer(self, question, tq, history=(), at=None):
        """at: the robot's position (default: its last pose at tq). "Here" = objects within near_m of it."""
        at = self.mem.robot_position(tq) if at is None else at
        here = self.mem.anchors_near(at, self.near_m, tq) if at is not None else []
        anchors, cats, look = self.find(question, tq, list(history), here)
        text, ev = self.read(anchors, cats, tq) if anchors else ("", [])
        if not text.strip():
            text, ev = self.fallback(here, tq)
        checked = {}
        if self.jev and look and anchors:   # candidates: every image in the chosen books, not only the latest
            cand = list(dict.fromkeys(ev + [o["id"] for a in anchors for o in self.mem.read(a, "observations", tq)]))
            cand = sorted(cand, key=lambda i: self.mem.db.execute(
                "SELECT t FROM observations WHERE id=?", (i,)).fetchone()["t"])
            pick, checked = self.check(look, cand, tq)
        else:
            pick = ev[-self.max_images:]
        imgs, ids = [], []
        for oid in pick:
            o = self.mem.db.execute("SELECT * FROM observations WHERE id=? AND t<=?", (oid, tq)).fetchone()
            if o and o["rgb"]:
                imgs.append(Path(o["rgb"]).read_bytes())
                ids.append(oid)
        prompt = json.dumps({"question": question, "asked_at": _ts(tq), "earlier_turns": list(history),
                             "robot_path": movement.summary(self.mem, tq), "places_visited": self.places(tq),
                             "objects_near_robot": list(here), "images_in_order": ids,
                             "image_checks": {i: checked.get(i) for i in ids} if checked else None,
                             "memory": text}, ensure_ascii=False)
        r = self.llm.json(self.system, prompt, images=imgs)
        if r.get("not_covered") and not r.get("_fallback"):
            # Sketch 4.3 step 4: no record covers the question -> read the kept observations directly.
            text2, ev2 = self.fallback(list(dict.fromkeys(list(anchors) + here)), tq)
            if ev2:
                imgs, ids = [], []
                for oid in ev2[-self.max_images:]:
                    o = self.mem.db.execute("SELECT * FROM observations WHERE id=?", (oid,)).fetchone()
                    if o["rgb"]:
                        imgs.append(Path(o["rgb"]).read_bytes())
                        ids.append(oid)
                prompt = json.dumps({"question": question, "asked_at": _ts(tq), "earlier_turns": list(history),
                                     "robot_path": movement.summary(self.mem, tq), "places_visited": self.places(tq),
                                     "objects_near_robot": list(here), "images_in_order": ids,
                                     "memory": text + "\n\nKept observations of these objects:\n" + text2},
                                    ensure_ascii=False)
                r = self.llm.json(self.system, prompt, images=imgs)
                r["_fallback"] = True
        pos = r.get("position")
        if isinstance(pos, dict) and pos.get("observation") in ids and all(
                isinstance(pos.get(k), (int, float)) for k in ("u", "v")):
            r["position_xyz"] = self.ground(pos["observation"], pos["u"], pos["v"])
        r["_read"] = {"anchors": anchors, "categories": cats, "images": ids, "memory_chars": len(text),
                      "fallback": bool(r.get("_fallback")), "look_for": look, "checked": len(checked)}
        return r

    def ground(self, oid, u, v):
        """Lift a pixel of a kept observation to a 3D point through its depth and pose."""
        o = self.mem.db.execute("SELECT * FROM observations WHERE id=?", (oid,)).fetchone()
        if not o or not o["depth"]:
            return None
        meta = json.loads(o["pose"])
        from PIL import Image
        depth = np.array(Image.open(o["depth"])).astype(float) / 1000.0
        xyz = geometry.backproject(u, v, depth, meta["K"], meta["pose"])
        return None if xyz is None else [round(float(x), 3) for x in xyz]
