"""Jev scan: search the frame memory by content. Jev scores a statement ("This picture shows a red fire hydrant.")
on every kept frame and thumbnail up to a time, and the frames come back best first, with calibrated
probabilities. A kept full frame stands in for the thumbnail of the same view. A check that fails leaves that
frame unscored (None), never the whole scan.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def items(mem, until, among=None):
    """The frame memory up to `until`: kept full frames (with depth) and thumbnails, one per view, in time order.
    among: optional list of item ids to restrict to."""
    full = [{"id": o["id"], "kind": "frame", "t": o["t"], "path": o["rgb"]}
            for o in mem.db.execute("SELECT * FROM observations WHERE t<=? AND rgb IS NOT NULL ORDER BY t", (until,))]
    have = {round(f["t"], 3) for f in full}
    thumbs = [{"id": f"thumb:{x['view']}", "kind": "thumb", "t": x["t"], "path": x["path"]}
              for x in mem.thumbs(until) if round(x["t"], 3) not in have]
    out = sorted(full + thumbs, key=lambda x: x["t"])
    return [x for x in out if among is None or x["id"] in set(among)]


def scan(mem, statement, until, jev, among=None, workers=8):
    """Score `statement` on each frame (jev: callable (statement, jpeg bytes) -> p). Best first; unscored last."""
    xs = items(mem, until, among)

    def one(x):
        try:
            return jev(statement, Path(x["path"]).read_bytes())
        except Exception:
            return None
    with ThreadPoolExecutor(workers) as ex:
        ps = list(ex.map(one, xs))
    out = [{k: x[k] for k in ("id", "kind", "t")} | {"p": None if p is None else round(float(p), 3)}
           for x, p in zip(xs, ps)]
    return sorted(out, key=lambda r: (r["p"] is not None, r["p"] or 0), reverse=True)
