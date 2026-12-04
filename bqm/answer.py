"""Answer process (sketch 4.3): find the anchors -> read the right categories -> compute -> answer.

Plain retrieval: no agent loop, no ranking (Say x Can is stage 2).
Nothing recorded after the question time t_q is read.
"""
import json
from pathlib import Path

import numpy as np

from . import geometry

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
Return JSON: {"anchors": ["id", ...], "categories": ["...", ...]}"""


def _ts(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


class Answerer:
    def __init__(self, mem, llm, answer_prompt_path, max_images=6, near_m=2.0):
        self.mem, self.llm, self.max_images, self.near_m = mem, llm, max_images, near_m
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
            return [], []
        r = self.llm.json(FIND_SYSTEM, json.dumps({"question": question, "earlier_turns": history,
                                                   "near_robot": here, "anchors": cat}, ensure_ascii=False))
        ids = {a["id"] for a in cat}
        return [a for a in r.get("anchors", []) if a in ids], [c for c in r.get("categories", [])]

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
                    at = f" at ({l['x']:.1f}, {l['y']:.1f}, {l['z']:.1f}) m" if l["x"] is not None else ""
                    lines.append(f"- identity link {l['id']}: object {l['object']} seen{at} "
                                 f"at {_ts(l['t'])}, p = {l['p']:.2f}; observation {l['evidence']}")
                    evidence.append(l["evidence"])
            if "turns" in cats:
                for t in m.read(aid, "turns", tq):
                    lines.append(f"- turn {t['id']} at {_ts(t['t'])}, {t['speaker']}: \"{t['text']}\"")
            if "observations" in cats:
                obs = m.read(aid, "observations", tq)
                for o in obs:
                    lines.append(f"- observation {o['id']} at {_ts(o['t'])} ({o['why']})")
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
        return "\n".join(f"- observation {o['id']} at {_ts(o['t'])} ({o['why']})" for o in obs), \
            [o["id"] for o in obs[-self.max_images:]]

    def answer(self, question, tq, history=(), at=None):
        """at: the robot's position (default: its last pose at tq). "Here" = objects within near_m of it."""
        at = self.mem.robot_position(tq) if at is None else at
        here = self.mem.anchors_near(at, self.near_m, tq) if at is not None else []
        anchors, cats = self.find(question, tq, list(history), here)
        text, ev = self.read(anchors, cats, tq) if anchors else ("", [])
        if not text.strip():
            text, ev = self.fallback(here, tq)
        imgs, ids = [], []
        for oid in ev[-self.max_images:]:
            o = self.mem.db.execute("SELECT * FROM observations WHERE id=? AND t<=?", (oid, tq)).fetchone()
            if o and o["rgb"]:
                imgs.append(Path(o["rgb"]).read_bytes())
                ids.append(oid)
        prompt = json.dumps({"question": question, "asked_at": _ts(tq), "earlier_turns": list(history),
                             "objects_near_robot": list(here), "images_in_order": ids, "memory": text},
                            ensure_ascii=False)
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
                      "fallback": bool(r.get("_fallback"))}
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
