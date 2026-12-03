"""Writing process (sketch 4.1): visibility check -> Jev -> critic -> LLM author (only when called)."""
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import geometry
from . import jev as jev_api

NOVEL_EMPTY = "This image shows at least one object or piece of furniture (ignore walls, floor, ceiling and lighting)."
NOVEL_Q = ("Something clearly visible in this image is not described by any of these statements "
           "(ignore walls, floor, ceiling and lighting): {items}")


@dataclass
class View:
    id: str
    t: float
    rgb: bytes            # JPEG
    depth: np.ndarray     # metres, HxW
    K: list
    pose: list            # 4x4 camera-to-world


@dataclass
class Config:
    yes: float = 0.85
    no: float = 0.15
    safety_net_s: float = 60.0
    place_radius_m: float = 1.0
    max_range_m: float = 6.0
    jev_model: str = "jev-latest"


def jev_call(questions, view, model):
    ans, usage, ms = jev_api.ask(questions, images={f"view-{view.id}": view.rgb}, model=model)
    return {k: v["noul"] for k, v in ans.items()}, usage


@dataclass
class Writer:
    mem: object
    author: object
    cfg: Config = field(default_factory=Config)
    image_dir: Path = None
    jev: object = jev_call
    log: list = field(default_factory=list)

    def process(self, view, turn=None):
        """One view (and optionally the person's turn spoken at this view)."""
        m, c = self.mem, self.cfg
        rec = {"view": view.id, "t": view.t, "jev_calls": 0, "author": None, "events": [], "keep": []}
        places = [a for a in m.anchors("place") if a["x"] is not None and geometry.visible(
            (a["x"], a["y"], a["z"]), a["radius"], view.depth, view.K, view.pose, c.max_range_m)]
        beliefs = [b for p in places for b in m.beliefs_at(p["id"])]
        rec["places"], rec["beliefs"] = [p["id"] for p in places], len(beliefs)

        # Jev: every belief in view plus the critic's question, one call.
        qs = {b["id"]: jev_api.noul(b["text"]) for b in beliefs}
        # The critic's question. With no beliefs in view, the listed form is ill-posed for Jev (0.30 on a full
        # kitchen), so it asks whether anything is there at all.
        qs["__novel__"] = jev_api.noul(NOVEL_Q.format(items="; ".join(b["text"] for b in beliefs))
                                       if beliefs else NOVEL_EMPTY)
        p, _ = self.jev(qs, view, c.jev_model)
        rec["jev_calls"] += 1

        # Critic: decide everything to write, keep the observation, then write citing it.
        keep = set()
        for b in beliefs:
            old, old_t = m.current(b["id"])
            m.log_answer(b["id"], view.t, p=p[b["id"]], view=view.id, model=c.jev_model)
            new = m.state(p[b["id"]])
            if new in ("yes", "no") and old in ("yes", "no") and new != old:
                rec["events"].append((b["id"], old, new, old_t, view.t))
                keep.add("after")
        novel = p["__novel__"] >= c.yes
        if novel:
            keep.add("new")
        if turn is not None:
            keep.add("referent")
        for pl in places:
            last = m.last_observation_t(pl["id"])
            if last is None or view.t - last >= c.safety_net_s:
                keep.add("safety net")

        obs = self._keep(view, sorted(keep), [pl["id"] for pl in places]) if keep else None
        rec["keep"] = sorted(keep)
        new_places = []
        if novel:
            new_places += self._author(view, "new", places, rec, obs)
        if turn is not None:
            new_places += self._author(view, "turn", places, rec, obs, turn=turn)
        if obs and new_places:
            m._list(new_places, "observations", view.t, obs)
        for bid, old, new, old_t, t in rec["events"]:
            m.add_event(bid, old, new, old_t, t, evidence=obs)
        for obj, place, q in rec.pop("pending_links", []):
            pl, _ = self.jev({"same": jev_api.noul(q)}, view, c.jev_model)
            rec["jev_calls"] += 1
            m.add_identity_link(obj, place, view.t, pl["same"], evidence=obs)
        m.commit()
        self.log.append(rec)
        return rec

    # ---------- the LLM author ----------
    def _author(self, view, why, places, rec, obs, turn=None):
        m, c = self.mem, self.cfg
        ctx = {
            "time": view.t,
            "places_in_view": [{"id": p["id"], "name": p["name"], "description": p["description"]} for p in places],
            "beliefs_in_view": [{"id": b["id"], "text": b["text"], "place": b["place"]}
                                for p in places for b in m.beliefs_at(p["id"])],
            "known_objects": [{"id": o["id"], "name": o["name"], "description": o["description"]}
                              for o in m.anchors("object")],
            "known_places": [{"id": p["id"], "name": p["name"]} for p in m.anchors("place")],
        }
        out = self.author.write(why, view, ctx, turn)
        rec["author"] = why if rec["author"] is None else rec["author"] + "+" + why
        ids, created_places = {}, []
        known = {a["id"] for a in m.anchors()}
        for pl in _items(out, "places", "key", "name", "pixel"):
            xyz = geometry.backproject(pl["pixel"][0], pl["pixel"][1], view.depth, view.K, view.pose)
            if xyz is None:
                continue
            ids[pl["key"]] = m.add_anchor("place", pl["name"], view.t, pl.get("description", ""),
                                          tuple(float(x) for x in xyz), pl.get("radius_m", c.place_radius_m),
                                          evidence=obs)
            created_places.append(ids[pl["key"]])
        for ob in _items(out, "objects", "key", "name"):
            ids[ob["key"]] = m.add_anchor("object", ob["name"], view.t, ob.get("description", ""), evidence=obs)
        known |= set(ids.values())
        ref = lambda k: ids.get(k, k) if ids.get(k, k) in known else None  # noqa: E731  unknown refs dropped
        turn_id = None
        if turn is not None:
            turn_id = m.add_turn(view.t, turn.get("speaker", "person"), turn["text"],
                                 anchors=[ref(a) for a in out.get("mentions", []) if isinstance(a, str)])
        new_checkable = []
        told = []
        for b in _items(out, "beliefs", "text"):
            place = ref(b["place"]) if isinstance(b.get("place"), str) else None
            if m.anchor(place)["kind"] != "place" if place else False:
                place = None  # a belief is checked at a place, never at an object
            bid = m.add_belief(b["text"], view.t, place=place,
                               objects=[ref(o) for o in b.get("objects", []) if isinstance(o, str)],
                               source=b.get("source", "seen"), checkable=bool(b.get("checkable", True)) and bool(place),
                               author=why, evidence=turn_id or obs)
            if b.get("answer") is not None:
                m.log_answer(bid, view.t, p=1.0, value=str(b["answer"]), view=turn_id or view.id)
                told.append(bid)
            elif bool(b.get("checkable", True)) and place:
                new_checkable.append(bid)
        if new_checkable:  # first answers for new beliefs, from this view
            p, _ = self.jev({bid: jev_api.noul(m.belief(bid)["text"]) for bid in new_checkable}, view, c.jev_model)
            rec["jev_calls"] += 1
            for bid in new_checkable:
                m.log_answer(bid, view.t, p=p[bid], view=view.id, model=c.jev_model)
        for lk in _items(out, "identity_checks", "object", "question"):
            if ref(lk["object"]):
                rec.setdefault("pending_links", []).append(
                    (ref(lk["object"]), ref(lk["place"]) if isinstance(lk.get("place"), str) else None, lk["question"]))
        if turn_id:
            m.db.execute("UPDATE turns SET beliefs=? WHERE id=?", (json.dumps(told), turn_id))
        return created_places

    def _keep(self, view, why, places):
        m = self.mem
        oid = m.next_id("F")
        rgb = depth = None
        if self.image_dir:
            self.image_dir.mkdir(parents=True, exist_ok=True)
            rgb = str(self.image_dir / f"{oid}.jpg")
            Path(rgb).write_bytes(view.rgb)
            depth = str(self.image_dir / f"{oid}_depth.png")
            Image.fromarray(np.clip(view.depth * 1000, 0, 65535).astype(np.uint16)).save(depth)
        return m.add_observation(oid, view.t, {"pose": view.pose, "K": view.K}, rgb, depth, ",".join(why), places)


def _items(out, key, *required):
    """The author's list `key`, keeping only well-formed items (an LLM can return anything)."""
    v = out.get(key) if isinstance(out, dict) else None
    return [x for x in (v if isinstance(v, list) else [])
            if isinstance(x, dict) and all(x.get(r) not in (None, "") for r in required)
            and (key != "places" or (isinstance(x["pixel"], list) and len(x["pixel"]) == 2))]


class LLMAuthor:
    """The LLM author: creates anchors, writes belief-questions, turns speech into meaning beliefs,
    and proposes identity links for Jev to score. Prompt is frozen in configs/author_prompt.md."""

    def __init__(self, llm, prompt_path):
        self.llm = llm
        self.system = Path(prompt_path).read_text()

    def write(self, why, view, ctx, turn=None):
        img = Image.open(io.BytesIO(view.rgb))
        text = json.dumps({"called_because": why, "image_size": list(img.size),
                           "person_said": turn["text"] if turn else None, **ctx}, ensure_ascii=False)
        return self.llm.json(self.system, text, images=[view.rgb])
