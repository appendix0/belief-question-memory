"""Writing process (sketch 4.1): visibility check -> Jev -> critic -> LLM author (only when called).

Each camera-checkable belief has its own 3D point; a belief is asked only when its point is in view
and not blocked. New objects are found by probe questions (step 0e): in the same Jev call, one atomic
"A {kind} is visible" per kind in a vocabulary; a confident yes for a kind no object in view covers
calls the author.

The place buffer: the robot is always somewhere (a room, a corridor, outdoors). A place is a label on the
view log, like the time, not a book. The current place's statement ("This picture was taken in an office.")
is asked on every view in the same Jev call, and the view is labelled with the place and Jev's answer. Two
confident "no" in a row mean the robot left at the first of them; known places it was confirmed in nearby
are asked first (a return), and only if none is confirmed does the author name where it is now.
Identity links are the author's proposals, recorded with where and when; they are not scored by Jev.
"""
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import geometry
from . import jev as jev_api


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
    point_radius_m: float = 0.05  # a belief point counts as blocked behind depth closer than radius + tolerance
    occlusion_tol_m: float = 0.10  # (0.15 m in all: a thin partition or a monitor in front hides the point)
    edge_px: int = 16             # a point this close to the image edge is not asked: its object may be cut off
    max_range_m: float = 6.0
    jev_model: str = "jev-latest"
    probe_kinds: tuple = ()       # the view-finder's vocabulary; empty = no probes
    probe_template: str = "A {name} is visible in this image."
    dismiss_m: float = 2.0        # a kind the author found nothing for stays quiet within this distance of the camera
    split_m: float = 0.6          # a reused object's new point farther than this from all its points = another object
    no_split_kinds: tuple = ("person", "dining table", "bed", "couch", "refrigerator")   # large or moving; None too
    places: bool = True           # the place buffer (off = objects only, as before it)
    place_near_m: float = 20.0    # a known place is asked again where the robot is within this of where it was in it
    author_near_m: float = 15.0   # the author sees known objects with a point this close to the camera (or in view)
    author_max_objects: int = 40  # ... at most this many, nearest first (objects in view always shown)
    new_cooldown_s: float = 10.0  # a kind the author was just called for stays quiet this long (0 = no cooldown) ...
    new_cooldown_m: float = 5.0   # ... while the camera is within this distance of where that call was made
    thumb_s: float = 4.0          # a thumbnail every this many seconds, whatever the critic decides (0 = none)
    thumb_short_px: int = 320     # thumbnail short side (Jev rejects images whose short side is under ~300 px)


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
    dismissed: list = field(default_factory=list)   # (kind, camera xyz): probe fired, author created nothing new
    pending: dict = field(default_factory=dict)     # belief -> (old, old_t, new, first_t): a change seen once
    place: str = None                               # the place buffer: the place the robot is in (places.id)
    place_no: int = 0                               # confident "no" in a row for the current place
    place_no_t: float = None                        # the first view of that run
    place_asked_t: float = None                     # last author call for a place not yet confirmed (back-off)
    thumb_t: float = None                           # when the last thumbnail was kept
    kind_called: dict = field(default_factory=dict) # kind -> (time, camera xyz) of the last author call for it

    def _visible(self, xyz, view):
        c = self.cfg
        return geometry.visible(xyz, c.point_radius_m, view.depth, view.K, view.pose, c.max_range_m,
                                occlusion_tol=c.occlusion_tol_m, margin=c.edge_px)

    def process(self, view, turn=None):
        """One view (and optionally the person's turn spoken at this view)."""
        m, c = self.mem, self.cfg
        rec = {"view": view.id, "t": view.t, "jev_calls": 0, "author": None, "events": [], "keep": []}
        m.log_view(view.id, view.t, view.pose)
        if self.image_dir and c.thumb_s and (self.thumb_t is None or view.t - self.thumb_t >= c.thumb_s - 1e-6):
            self._thumb(view)
        seen = [b for b in m.checkable_beliefs() if self._visible((b["x"], b["y"], b["z"]), view)]
        in_view = list(dict.fromkeys(a for b in seen for a in m.anchors_of(b["id"])))
        rec["beliefs"], rec["in_view"] = [b["id"] for b in seen], in_view

        # Jev: every belief whose point is in view, plus the probes, one call.
        here = m.place(self.place) if self.place else None
        qs = {b["id"]: jev_api.noul(b["text"]) for b in seen}
        if here:
            qs["place"] = jev_api.noul(here["statement"])
        probes = {f"probe{i}": k for i, k in enumerate(c.probe_kinds)}
        qs.update({q: jev_api.noul(c.probe_template.format(name=k)) for q, k in probes.items()})
        p = {}
        if qs:
            p, _ = self.jev(qs, view, c.jev_model)
            rec["jev_calls"] += 1
        cam = np.asarray(view.pose, float)[:3, 3]
        # A kind is covered when one of its objects has a point inside this frame and in range, even if hidden
        # or at the edge (a same-kind object far down the line of sight does not cover a new one nearby).
        covered = {a["kind"] for a in m.anchors() if a["kind"] and (a["id"] in in_view or any(
            self._in_frame(pt, view) for pt in m.subject_points(a["id"])))}
        rec["probes_yes"] = [k for q, k in probes.items() if (p.get(q) or 0) >= c.yes]   # no answer = not yes
        rec["uncovered"] = [k for k in rec["probes_yes"] if k not in covered and not any(
            d == k and np.linalg.norm(cam - x) <= c.dismiss_m for d, x in self.dismissed)
            and not self._cooling(k, view.t, cam)]

        # Critic: decide everything to write, keep the observation, then write citing it.
        keep, call = set(), []
        for b in seen:
            bid = b["id"]
            old, old_t = m.current(bid)
            m.log_answer(bid, view.t, p=p.get(bid), view=view.id, model=c.jev_model)
            new = m.state(p.get(bid))
            pend = self.pending.get(bid)
            if pend:   # a change seen once: a second view decides
                if new == pend[2]:
                    rec["events"].append((bid, pend[0], new, pend[1], pend[3]))   # window ends at the first view of it
                    keep.add("after")
                    del self.pending[bid]
                elif new == pend[0]:
                    del self.pending[bid]   # one view only: not an event
            elif new in ("yes", "no") and old in ("yes", "no") and new != old:
                self.pending[bid] = (old, old_t, new, view.t)
        if here:   # the place buffer: label this view, then the leave rule
            pp = p.get("place")
            m.label_view(view.id, self.place, pp)
            st = m.state(pp)
            if st == "yes":
                self.place_asked_t = None          # confirmed: the author's naming worked
            if st == "no":
                self.place_no, self.place_no_t = self.place_no + 1, self.place_no_t if self.place_no else view.t
            else:
                self.place_no = 0
            if self.place_no >= 2:                 # left at the first of the two "no"
                m.unlabel_since(self.place, self.place_no_t)
                rec["left_place"], self.place, self.place_no = self.place, None, 0
                keep.add("place")
        rec["place"] = self.place
        if c.places and self.place is None:
            cands = [(d, q) for d, q in self._place_candidates(cam) if q != rec.get("left_place")]
            back = self._place_return(view, cands) if cands else None
            rec["jev_calls"] += bool(cands)
            if back:
                self.place = rec["place"] = back
                rec["returned_to"], self.place_asked_t = back, None
                keep.add("place")
            elif self.place_asked_t is None or view.t - self.place_asked_t >= c.safety_net_s:
                call.append("place")   # an author that names no place is asked again only after the safety net
                keep.add("place")
                self.place_asked_t = view.t
        if rec["uncovered"]:
            keep.add("new")
            call.append("new")
        if turn is not None:
            keep.add("referent")
            call.append("turn")
        last = m.last_observation_any()
        if last is None or view.t - last >= c.safety_net_s or any(
                m.last_observation_t(a) is None or view.t - m.last_observation_t(a) >= c.safety_net_s for a in in_view):
            keep.add("safety net")   # also catches what the vocabulary cannot name
            call.append("safety net")

        obs = self._keep(view, sorted(keep), in_view) if keep else None
        rec["keep"] = sorted(keep)
        if call:
            touched = self._author(view, "+".join(call), seen, in_view, rec, obs, turn=turn)
            self.kind_called.update({k: (view.t, cam) for k in rec["uncovered"]})   # stamped once the call succeeded
            if obs:
                m._list(touched, "observations", view.t, obs)
            # found = a new object of that kind with at least one point (one without a point can never cover it)
            found = {m.anchor(a)["kind"] for a in rec.get("created", []) if len(m.subject_points(a))}
            rec["dismissed"] = [k for k in rec["uncovered"] if k not in found]   # nothing new of that kind here
            self.dismissed += [(k, cam) for k in rec["dismissed"]]
        for bid, old, new, old_t, t in rec["events"]:
            m.add_event(bid, old, new, old_t, t, evidence=obs, t=view.t)   # recorded now, at the confirming view
        for obj, point in rec.pop("pending_links", []):
            m.add_identity_link(obj, point, view.t, None, evidence=obs)   # a proposal: where and when, no Jev score
        m.commit()
        self.log.append(rec)
        return rec

    # ---------- the LLM author ----------
    def _pixel_of(self, xyz, view):
        """Where a 3D point falls in this image, or None if outside it."""
        pr = geometry.project(xyz, view.K, view.pose)
        h, w = view.depth.shape
        if pr is None or not (0 <= pr[0] < w and 0 <= pr[1] < h):
            return None
        return [round(pr[0]), round(pr[1])]

    def _in_frame(self, xyz, view):
        pr = geometry.project(xyz, view.K, view.pose)
        return self._pixel_of(xyz, view) is not None and pr is not None and pr[2] <= self.cfg.max_range_m

    def _cooling(self, kind, t, cam):
        """A kind the author was just called for, near here: quiet for new_cooldown_s within new_cooldown_m."""
        last = self.kind_called.get(kind)
        return bool(last) and t - last[0] < self.cfg.new_cooldown_s and \
            float(np.linalg.norm(cam - last[1])) <= self.cfg.new_cooldown_m

    # ---------- the place buffer ----------
    def _place_candidates(self, cam):
        """Known places the robot was confirmed in within place_near_m of here, nearest first: (distance, place)."""
        out = []
        for pl in self.mem.places():
            pts = self.mem.confirmed_positions(pl["id"])
            if len(pts):
                d = float(np.min(np.linalg.norm(pts - cam, axis=1)))
                if d <= self.cfg.place_near_m:
                    out.append((d, pl["id"]))
        return sorted(out)

    def _place_return(self, view, cands):
        """Ask Jev the nearby known places in one call; the best confident yes is where the robot is (a return)."""
        p, _ = self.jev({pid: jev_api.noul(self.mem.place(pid)["statement"]) for _, pid in cands}, view,
                        self.cfg.jev_model)
        best = max((pid for _, pid in cands), key=lambda pid: p.get(pid) or 0)
        if self.mem.state(p.get(best)) != "yes":
            return None
        self.mem.label_view(view.id, best, p.get(best))
        return best

    def _author(self, view, why, seen, in_view, rec, obs, turn=None):
        m, c = self.mem, self.cfg
        # The author's list of known objects is bounded: those in view, then the nearest within author_near_m (at
        # most author_max_objects in all, objects in view always kept), plus objects that have no 3D point at all
        # (known only from what people said; few), so the prompt does not grow with the whole memory.
        cam = np.asarray(view.pose, float)[:3, 3]
        near, pointless = [], []
        for a in m.anchors():
            pts = m.subject_points(a["id"])
            d = float(np.min(np.linalg.norm(pts - cam, axis=1))) if len(pts) else None
            if a["id"] in in_view or (d is not None and d <= c.author_near_m):
                near.append((a["id"] not in in_view, d if d is not None else 0.0, d, a, pts))
            elif d is None:
                pointless.append((True, 0.0, None, a, pts))
        near.sort(key=lambda x: (x[0], x[1]))
        known = []
        for not_in_view, _, d, a, pts in near[:max(c.author_max_objects, sum(1 for x in near if not x[0]))] + pointless:
            pix = next((px for px in (self._pixel_of(pt, view) for pt in pts) if px), None)
            known.append({"id": a["id"], "name": a["name"], "kind": a["kind"], "description": a["description"],
                          "in_view": a["id"] in in_view, "pixel": pix,
                          "metres_away": None if d is None else round(d, 1)})
        ctx = {"time": view.t, "jev_sees_uncovered": rec.get("uncovered", []), "kinds": list(c.probe_kinds),
               "beliefs_in_view": [{"id": b["id"], "text": b["text"], "objects": m.anchors_of(b["id"]),
                                    "pixel": self._pixel_of((b["x"], b["y"], b["z"]), view)} for b in seen],
               "known_objects": known, "known_objects_within_m": c.author_near_m,
               "known_objects_at_most": c.author_max_objects}
        if "place" in why.split("+"):
            cam = np.asarray(view.pose, float)[:3, 3]
            near = dict((a, d) for d, a in self._place_candidates(cam))
            ctx["known_places"] = [{"id": pl["id"], "name": pl["name"], "description": pl["description"],
                                    "metres_away": None if pl["id"] not in near else round(near[pl["id"]], 1)}
                                   for pl in m.places()]
        out = self.author.write(why, view, ctx, turn)
        rec["author"] = why
        ids, touched = {}, []
        for ob in _items(out, "objects", "key", "name"):
            kind = ob.get("kind") if ob.get("kind") in c.probe_kinds else None
            ids[ob["key"]] = m.add_anchor(ob["name"], view.t, ob.get("description", ""), evidence=obs, kind=kind)
            touched.append(ids[ob["key"]])
        known_ids = {a["id"] for a in m.anchors()}

        def ref(k):  # an id or a key from this reply; anything else is dropped
            r = ids.get(k, k) if isinstance(k, str) else None
            return r if r in known_ids else None

        def refs(v):
            return list(dict.fromkeys(r for r in (ref(k) for k in (v if isinstance(v, list) else [])) if r))

        turn_id = None
        if turn is not None:
            turn_id = m.add_turn(view.t, turn.get("speaker", "person"), turn["text"], anchors=refs(out.get("mentions")))
        new_checkable, told, splits = [], [], {}
        for b in _items(out, "beliefs", "text"):
            objs = refs(b.get("objects"))
            if not objs:
                continue  # a belief must sit in at least one book
            point = None
            if b.get("answer") is None and _pixel_ok(b.get("pixel"), view):
                xyz = geometry.backproject(b["pixel"][0], b["pixel"][1], view.depth, view.K, view.pose)
                point = None if xyz is None else tuple(float(x) for x in xyz)
            if point is not None and objs[0] not in ids.values():
                objs[0] = self._split(objs[0], point, splits, view, obs, ids)
            bid = m.add_belief(b["text"], view.t, objects=objs, point=point, source=b.get("source", "seen"),
                               author=why, evidence=turn_id or obs)
            touched += objs
            if b.get("answer") is not None:
                m.log_answer(bid, view.t, p=1.0, value=str(b["answer"]), view=turn_id or view.id)
                told.append(bid)
            elif point is not None:
                new_checkable.append(bid)
        if new_checkable:  # first answers for new beliefs, from this view
            p, _ = self.jev({bid: jev_api.noul(m.belief(bid)["text"]) for bid in new_checkable}, view, c.jev_model)
            rec["jev_calls"] += 1
            for bid in new_checkable:
                m.log_answer(bid, view.t, p=p[bid], view=view.id, model=c.jev_model)
        for lk in _items(out, "identity_checks", "object"):
            obj = ref(lk["object"])
            if obj:
                point = None
                if _pixel_ok(lk.get("pixel"), view):
                    xyz = geometry.backproject(lk["pixel"][0], lk["pixel"][1], view.depth, view.K, view.pose)
                    point = None if xyz is None else tuple(float(x) for x in xyz)
                rec.setdefault("pending_links", []).append((obj, point))
                touched.append(obj)
        if "place" in why.split("+"):
            self._set_place(out.get("place"), view, obs, rec)
        if turn_id:
            m.db.execute("UPDATE turns SET beliefs=? WHERE id=?", (json.dumps(told), turn_id))
        rec["created"] = list(ids.values())
        return list(dict.fromkeys(touched))

    def _set_place(self, pl, view, obs, rec):
        """The author's answer to "where is the robot now": a known place id, or a new place with its statement.
        Anything else the author returns (wrong types, missing fields) is ignored."""
        m = self.mem
        if not isinstance(pl, dict):
            return
        pid, name, stmt = pl.get("id"), pl.get("name"), pl.get("statement")
        if isinstance(pid, str) and m.place(pid):
            pass
        elif isinstance(name, str) and name.strip() and isinstance(stmt, str) and stmt.strip():
            desc = pl.get("description") if isinstance(pl.get("description"), str) else ""
            pid = m.add_place(name.strip(), view.t, desc, stmt.strip(), evidence=obs)
            rec.setdefault("created_places", []).append(pid)
        else:
            return
        p, _ = self.jev({"place": jev_api.noul(m.place(pid)["statement"])}, view, self.cfg.jev_model)
        rec["jev_calls"] += 1
        m.label_view(view.id, pid, p.get("place"))
        if m.state(p.get("place")) == "yes":
            self.place_asked_t = None   # back-off ends only once Jev confirms the place
        self.place, self.place_no = pid, 0
        rec["place"] = pid

    def _far(self, aid, point):
        pts = self.mem.subject_points(aid)
        return len(pts) > 0 and np.min(np.linalg.norm(pts - np.asarray(point), axis=1)) > self.cfg.split_m

    def _split(self, aid, point, splits, view, obs, ids):
        """The author reused a known object for a point far from everywhere it has been seen: a second object
        of the same kind (two laptops, three chairs), filed in its own book. Large or moving kinds are exempt."""
        a = self.mem.anchor(aid)
        if a["kind"] in (None, *self.cfg.no_split_kinds) or not self._far(aid, point):
            return aid
        for other in splits.get(aid, []):          # an object already split off in this reply, near this point
            if not self._far(other, point):
                return other
        new = self.mem.add_anchor(f"another {a['name']}", view.t, a["description"], evidence=obs, kind=a["kind"])
        splits.setdefault(aid, []).append(new)
        ids[f"split:{new}"] = new                  # counts as created: its kind is found, not dismissed
        return new

    def _thumb(self, view):
        im = Image.open(io.BytesIO(view.rgb)).convert("RGB")
        f = self.cfg.thumb_short_px / min(im.size)
        if f < 1:
            im = im.resize((round(im.width * f), round(im.height * f)), Image.BILINEAR)
        d = self.image_dir / "thumbs"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{view.id}.jpg"
        im.save(path, "JPEG", quality=85)
        self.mem.add_thumb(view.id, view.t, str(path))
        self.thumb_t = view.t

    def _keep(self, view, why, anchors):
        m = self.mem
        oid = m.next_id("F")
        rgb = depth = None
        if self.image_dir:
            self.image_dir.mkdir(parents=True, exist_ok=True)
            rgb = str(self.image_dir / f"{oid}.jpg")
            Path(rgb).write_bytes(view.rgb)
            depth = str(self.image_dir / f"{oid}_depth.png")
            Image.fromarray(np.clip(view.depth * 1000, 0, 65535).astype(np.uint16)).save(depth)
        return m.add_observation(oid, view.t, {"pose": view.pose, "K": view.K}, rgb, depth, ",".join(why), anchors)


def _items(out, key, *required):
    """The author's list `key`, keeping only well-formed items (an LLM can return anything)."""
    v = out.get(key) if isinstance(out, dict) else None
    return [x for x in (v if isinstance(v, list) else [])
            if isinstance(x, dict) and all(x.get(r) not in (None, "") for r in required)]


def _pixel_ok(px, view):
    h, w = view.depth.shape
    return (isinstance(px, list) and len(px) == 2 and all(isinstance(v, (int, float)) for v in px)
            and 0 <= px[0] < w and 0 <= px[1] < h)


class LLMAuthor:
    """The LLM author: creates object anchors, writes belief-questions with their pixel, turns speech into
    meaning beliefs, names the place the robot is in, and proposes identity links. Prompt: configs/author_prompt.md."""

    def __init__(self, llm, prompt_path):
        self.llm = llm
        self.system = Path(prompt_path).read_text()

    def write(self, why, view, ctx, turn=None):
        img = Image.open(io.BytesIO(view.rgb))
        text = json.dumps({"called_because": why, "image_size": list(img.size),
                           "person_said": turn["text"] if turn else None, **ctx}, ensure_ascii=False)
        return self.llm.json(self.system, text, images=[view.rgb])
