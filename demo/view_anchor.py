"""Demonstration: the writing process on a real RGB-D walk (TUM RGB-D freiburg1_room), at 1 Hz.

For every 1 Hz view it records which place anchors the visibility check finds in view (from pose
and depth), which beliefs Jev is asked, whether the author is called and whether the view is kept.

    python demo/view_anchor.py run      # real Jev + real LLM author; writes runs/demo_tum/
    python demo/view_anchor.py figure   # contact sheet + visibility chart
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

SEQ = ROOT / "data/tum/rgbd_dataset_freiburg1_room"
OUT = ROOT / "runs/demo_tum"
K = [[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]]   # TUM freiburg1 colour camera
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
    w = Writer(mem, LLMAuthor(llm, ROOT / "configs/author_prompt.md"), Config(), image_dir=OUT / "img")
    log = []
    for v in views:
        rec = w.process(v)
        proj = {}
        for a in mem.anchors("place"):
            p = geometry.project((a["x"], a["y"], a["z"]), v.K, v.pose)
            if p:
                proj[a["id"]] = [round(p[0]), round(p[1]), round(p[2], 2)]
        rec = {k: rec[k] for k in ("view", "t", "places", "beliefs", "author", "keep", "jev_calls")}
        rec["projected"] = proj
        log.append(rec)
        print(json.dumps(rec))
    (OUT / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    s = {"views": len(views), **mem.stats(), "llm": llm.usage,
         "author_calls": sum(1 for r in log if r["author"]), "kept": sum(1 for r in log if r["keep"])}
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


def figure():
    log = [json.loads(l) for l in (OUT / "log.jsonl").read_text().splitlines()]
    views = {v.id: v for v in views_1hz()}
    mem = Memory(OUT / "memory.sqlite")
    places = {a["id"]: a for a in mem.anchors("place")}
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    colours = {}
    pal = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40), (128, 0, 0)]
    for i, pid in enumerate(places):
        colours[pid] = pal[i % len(pal)]

    # Contact sheet: every 4th view.
    picks = log[::4][:12]
    tw, th = 320, 240
    sheet = Image.new("RGB", (4 * tw, 3 * (th + 58)), "white")
    for k, r in enumerate(picks):
        v = views[r["view"]]
        im = Image.open(io.BytesIO(v.rgb)).convert("RGB")
        dr = ImageDraw.Draw(im)
        for pid, (u, vv, z) in r["projected"].items():
            if pid not in r["places"]:
                continue
            rad = max(6, int(K[0][0] * places[pid]["radius"] / max(z, 0.1)))
            dr.ellipse([u - rad, vv - rad, u + rad, vv + rad], outline=colours[pid], width=4)
            dr.ellipse([u - 6, vv - 6, u + 6, vv + 6], fill=colours[pid])
            dr.text((u + 9, vv - 9), f"{pid} {places[pid]['name']}", fill=colours[pid], font=font,
                    stroke_width=2, stroke_fill="white")
        im = im.resize((tw, th))
        x, y = (k % 4) * tw, (k // 4) * (th + 58)
        sheet.paste(im, (x, y))
        d = ImageDraw.Draw(sheet)
        d.text((x + 4, y + th + 2), f"t={r['t']:.0f}s  in view: {', '.join(r['places']) or '-'}", fill="black", font=small)
        d.text((x + 4, y + th + 18), f"Jev asked {r['beliefs']} beliefs (+ critic question)", fill="black", font=small)
        tag = (f"author: {r['author']}" if r["author"] else "author: -") + "   kept: " + (", ".join(r["keep"]) or "-")
        d.text((x + 4, y + th + 34), tag, fill=(180, 0, 0) if r["keep"] else (90, 90, 90), font=small)
    sheet.save(OUT / "contact_sheet.png")

    # Visibility chart: place anchors x 1 Hz views.
    cw, rh, left, top = 18, 26, 230, 40
    n = len(log)
    ch = Image.new("RGB", (left + n * cw + 20, top + (len(places) + 3) * rh + 30), "white")
    d = ImageDraw.Draw(ch)
    d.text((left, 8), "1 Hz views (seconds) ->", fill="black", font=small)
    for j, r in enumerate(log):
        if j % 5 == 0:
            d.text((left + j * cw, 22), str(int(r["t"])), fill="black", font=small)
    for i, (pid, a) in enumerate(places.items()):
        y = top + i * rh
        d.text((6, y + 4), f"{pid} {a['name'][:24]}", fill=colours[pid], font=small)
        born = next((j for j, r in enumerate(log) if pid in r["projected"]), None)
        for j, r in enumerate(log):
            x = left + j * cw
            if pid in r["places"]:
                d.rectangle([x + 1, y + 3, x + cw - 2, y + rh - 4], fill=colours[pid])
            elif born is not None and j >= born:
                d.rectangle([x + 1, y + 3, x + cw - 2, y + rh - 4], outline=(200, 200, 200))
    y = top + len(places) * rh + 6
    d.text((6, y + 4), "author called", fill="black", font=small)
    d.text((6, y + rh + 4), "observation kept", fill="black", font=small)
    for j, r in enumerate(log):
        x = left + j * cw
        if r["author"]:
            d.ellipse([x + 4, y + 7, x + cw - 4, y + rh - 5], fill=(30, 30, 30))
        if r["keep"]:
            d.ellipse([x + 4, y + rh + 7, x + cw - 4, y + 2 * rh - 5], fill=(200, 0, 0))
    d.text((6, y + 2 * rh + 8), "filled = anchor in view (visibility check from pose + depth); outline = exists, not in view",
           fill=(90, 90, 90), font=small)
    ch.save(OUT / "visibility.png")
    print("written", OUT / "contact_sheet.png", OUT / "visibility.png")


if __name__ == "__main__":
    {"run": run, "figure": figure}[sys.argv[1]]()
