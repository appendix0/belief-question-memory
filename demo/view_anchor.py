"""Demonstration: the writing process on a real RGB-D walk (TUM RGB-D freiburg1_room), at 1 Hz.

For every 1 Hz view it records which belief points the visibility check finds in view (from pose
and depth), which beliefs Jev is asked, whether the author is called and whether the view is kept.
It then checks that the belief points about one physical object sit under one anchor.

    python demo/view_anchor.py run [seq]      # real Jev + real LLM author; writes runs/demo_tum_probes/<seq>/
    python demo/view_anchor.py figure [seq]   # contact sheet, top-down map of belief points, coherence.json
seq: room (default), desk, desk2, long_office
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bqm import geometry  # noqa: E402
from bqm.llm import LLM  # noqa: E402
from bqm.store import Memory  # noqa: E402
from bqm.writer import Config, LLMAuthor, View, Writer  # noqa: E402

SEQS = {"room": "rgbd_dataset_freiburg1_room", "desk": "rgbd_dataset_freiburg1_desk",
        "desk2": "rgbd_dataset_freiburg1_desk2", "long_office": "rgbd_dataset_freiburg3_long_office_household"}
NAME = sys.argv[2] if len(sys.argv) > 2 else "room"
SEQ = ROOT / "data/tum" / SEQS[NAME]
OUT = ROOT / "runs/demo_tum_probes" / NAME
K = ([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]] if "freiburg3" in SEQS[NAME]   # TUM colour cameras
     else [[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
PROBES = json.loads((ROOT / "configs/probe_kinds.json").read_text())
DEPTH_SCALE = 5000.0


def _list(name):
    rows = [l.split() for l in (SEQ / name).read_text().splitlines() if not l.startswith("#")]
    return [(float(r[0]), r[1:]) for r in rows]


def _pose(v):
    tx, ty, tz, qx, qy, qz, qw = map(float, v)
    x, y, z, w = qx, qy, qz, qw
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [tx, ty, tz]
    return T.tolist()


def views_1hz():
    rgb, depth, gt = _list("rgb.txt"), _list("depth.txt"), _list("groundtruth.txt")
    dt, gtt = np.array([d[0] for d in depth]), np.array([g[0] for g in gt])
    t0, out, next_t = rgb[0][0], [], rgb[0][0]
    for ts, (path,) in rgb:
        if ts < next_t:
            continue
        next_t = ts + 1.0
        di, gi = int(np.abs(dt - ts).argmin()), int(np.abs(gtt - ts).argmin())
        if abs(dt[di] - ts) > 0.03 or abs(gtt[gi] - ts) > 0.03:
            continue
        buf = io.BytesIO()
        Image.open(SEQ / path).convert("RGB").save(buf, "JPEG", quality=90)
        d = np.array(Image.open(SEQ / depth[di][1][0])).astype(float) / DEPTH_SCALE
        out.append(View(id=f"v{len(out)}", t=round(ts - t0, 2), rgb=buf.getvalue(), depth=d, K=K,
                        pose=_pose(gt[gi][1])))
    return out


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*"):
        if f.is_file():
            f.unlink()
    views = views_1hz()
    mem = Memory(OUT / "memory.sqlite", gap_s=1.5)
    llm = LLM("gpt-5.6-luna")
    cfg = Config(probe_kinds=tuple(PROBES["kinds"]), probe_template=PROBES["template"])
    w = Writer(mem, LLMAuthor(llm, ROOT / "configs/author_prompt.md"), cfg, image_dir=OUT / "img")
    log = []
    for v in views:
        rec = w.process(v)
        rec = {k: rec.get(k) for k in ("view", "t", "beliefs", "in_view", "author", "created", "keep", "jev_calls",
                                       "probes_yes", "uncovered", "dismissed", "place", "left_place",
                                       "returned_to")} \
            | {"events": [list(e[:3]) for e in rec["events"]]}
        log.append(rec)
        print(json.dumps(rec))
    (OUT / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    s = {"views": len(views), **mem.stats(), "llm": llm.usage,
         "author_calls": sum(1 for r in log if r["author"]), "kept": sum(1 for r in log if r["keep"]),
         "max_beliefs_asked": max(len(r["beliefs"]) for r in log)}
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


def coherence(mem):
    """Per anchor: how far its own belief points spread; and pairs of anchors whose points touch
    (candidates for one object split into two books)."""
    anchors = {a["id"]: a for a in mem.anchors()}
    pts = {aid: mem.subject_points(aid) for aid in anchors}
    per = []
    for aid, a in anchors.items():
        P = pts[aid]
        med = np.median(P, axis=0) if len(P) else None
        spread = float(np.max(np.linalg.norm(P - med, axis=1))) if len(P) else None
        per.append({"anchor": aid, "name": a["name"], "kind": a["kind"], "points": len(P),
                    "spread_m": None if spread is None else round(spread, 2),
                    "beliefs": [b["text"] for b in mem.read(aid, "beliefs") if b["subject"] == aid]})
    close = []
    ids = [a for a in anchors if len(pts[a])]
    for i, x in enumerate(ids):
        for y in ids[i + 1:]:
            d = float(np.min(np.linalg.norm(pts[x][:, None] - pts[y][None], axis=2)))
            if d <= 0.3:
                close.append({"a": x, "b": y, "names": [anchors[x]["name"], anchors[y]["name"]], "min_dist_m": round(d, 2)})
    return {"anchors": per, "touching_pairs": close}


def figure():
    log = [json.loads(l) for l in (OUT / "log.jsonl").read_text().splitlines()]
    views = {v.id: v for v in views_1hz()}
    mem = Memory(OUT / "memory.sqlite")
    anchors = {a["id"]: a for a in mem.anchors()}
    beliefs = {b["id"]: b for b in mem.checkable_beliefs()}
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    pal = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (0, 160, 160),
           (240, 50, 230), (140, 170, 0), (200, 120, 150), (0, 128, 128), (170, 110, 40), (128, 0, 0),
           (0, 0, 128), (128, 128, 0), (90, 90, 90), (255, 140, 0)]
    colours = {aid: pal[i % len(pal)] for i, aid in enumerate(anchors)}

    # Contact sheet: every 4th view, with the belief points in view coloured by their subject object.
    picks = log[::4][:12]
    tw, th = 320, 240
    sheet = Image.new("RGB", (4 * tw, 3 * (th + 58)), "white")
    for k, r in enumerate(picks):
        v = views[r["view"]]
        im = Image.open(io.BytesIO(v.rgb)).convert("RGB")
        dr = ImageDraw.Draw(im)
        labelled = set()
        for bid in r["beliefs"]:
            b = beliefs[bid]
            pr = geometry.project((b["x"], b["y"], b["z"]), v.K, v.pose)
            col = colours.get(b["subject"], (0, 0, 0))
            dr.ellipse([pr[0] - 7, pr[1] - 7, pr[0] + 7, pr[1] + 7], fill=col, outline="white", width=2)
            if b["subject"] not in labelled:
                labelled.add(b["subject"])
                dr.text((pr[0] + 10, pr[1] - 10), f"{b['subject']} {anchors[b['subject']]['name'][:22]}", fill=col,
                        font=font, stroke_width=2, stroke_fill="white")
        im = im.resize((tw, th))
        x, y = (k % 4) * tw, (k // 4) * (th + 58)
        sheet.paste(im, (x, y))
        d = ImageDraw.Draw(sheet)
        d.text((x + 4, y + th + 2), f"t={r['t']:.0f}s  objects in view: {len(r['in_view'])}", fill="black", font=small)
        d.text((x + 4, y + th + 18), f"Jev asked {len(r['beliefs'])} beliefs", fill="black", font=small)
        tag = (f"author: {r['author']}" if r["author"] else "author: -") + "   kept: " + (", ".join(r["keep"]) or "-")
        d.text((x + 4, y + th + 34), tag, fill=(180, 0, 0) if r["keep"] else (90, 90, 90), font=small)
    sheet.save(OUT / "contact_sheet.png")

    # Top-down map: every belief point, coloured by its subject object; camera path in grey.
    cams = np.array([np.asarray(v.pose)[:3, 3] for v in views.values()])
    up = int(np.argmin(cams.std(axis=0)))            # the camera moves least along the vertical axis
    ax = [i for i in range(3) if i != up]
    P = np.array([[b["x"], b["y"], b["z"]] for b in beliefs.values()] + cams.tolist())
    lo, hi = P[:, ax].min(axis=0) - 0.3, P[:, ax].max(axis=0) + 0.3
    S, left = 900 / max(hi - lo), 330
    W, Hh = int((hi[0] - lo[0]) * S) + left + 20, int((hi[1] - lo[1]) * S) + 60
    mp = Image.new("RGB", (W, Hh), "white")
    d = ImageDraw.Draw(mp)
    to = lambda q: (left + (q[ax[0]] - lo[0]) * S, 20 + (hi[1] - q[ax[1]]) * S)  # noqa: E731
    d.line([to(c) for c in cams], fill=(190, 190, 190), width=3)
    d.text(to(cams[0]), "camera start", fill=(120, 120, 120), font=small)
    for b in beliefs.values():
        x, y = to((b["x"], b["y"], b["z"]))
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=colours[b["subject"]], outline="white")
    for i, (aid, a) in enumerate(anchors.items()):
        d.rectangle([8, 20 + i * 20, 22, 34 + i * 20], fill=colours[aid])
        n = sum(1 for b in beliefs.values() if b["subject"] == aid)
        d.text((28, 20 + i * 20), f"{aid} {a['name'][:30]} ({n})", fill="black", font=small)
    d.line([(left, Hh - 26), (left + S, Hh - 26)], fill="black", width=3)
    d.text((left + S + 8, Hh - 34), "1 m.  Top-down view; dots = belief points, coloured by the object they are about",
           fill=(90, 90, 90), font=small)
    mp.save(OUT / "points_map.png")

    c = coherence(mem)
    (OUT / "coherence.json").write_text(json.dumps(c, indent=2, ensure_ascii=False))
    print(json.dumps(c, indent=2, ensure_ascii=False))
    print("written", OUT / "contact_sheet.png", OUT / "points_map.png")


if __name__ == "__main__":
    {"run": run, "figure": figure}[sys.argv[1]]()
