"""Step 0 pilot (preregistration 2026-12-06_hybrid-oc-navqa-6seq.md §14): does a Jev scan find frames that show a
kind of object? Ground truth: CODa's 3D labels (`3d_bbox/os1`), which cover two ~25 s windows per sequence.
Reads no OC-NaVQA question or answer.

    python eval/oc_navqa/scan_pilot.py <seq> [<seq> ...] [--out FILE]

For every labelled frame among the 1 Hz views and every pilot class, a frame is
  positive  when an instance of the class has its centre in the image, within MAX_M of the camera, and the LiDAR
            depth at that pixel is not more than OCCL_M nearer than the box (not hidden),
  negative  when no instance of the class has its centre in the image at any distance,
  ignored   otherwise (only far, or hidden).
Jev scores "This picture shows <phrase>." on the full frame and on its thumbnail (320 px short side).
Reported per class and pooled: recall at p >= 0.85 on positives, false-hit rate at p >= 0.85 on negatives, and the
false hits a scan of SCAN_N frames would return at that rate.
"""
import argparse
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import coda_rect  # noqa: E402
from bqm import jev as jev_api  # noqa: E402

MAX_M, OCCL_M, YES, SCAN_N = 15.0, 1.0, 0.85, 400
CLASSES = {"Pedestrian": "a person", "Bike": "a bicycle", "Pole": "a pole", "Railing": "a railing",
           "Bollard": "a bollard", "Traffic Sign": "a traffic sign", "Scooter": "a scooter", "Car": "a car",
           "Trash Can": "a trash can", "Emergency Phone": "an emergency call box on a pole"}


def labels(seq):
    """{frame index: [boxes]} for the labelled frames that are also 1 Hz views."""
    s = coda_rect.RectSequence(seq)
    sel = set(s.selected())
    d = s.dir / "3d_bbox/os1" / str(seq)
    out = {}
    for f in sorted(d.glob("*.json")):
        i = int(f.stem.rsplit("_", 1)[1])
        if i in sel and (s.dir / "cam0" / f"{i}.jpg").exists():
            out[i] = json.loads(f.read_text())["3dbbox"]
    return s, out


def corners_in_view(P, b, w, h):
    """Whether any of the box's 8 corners projects into the image (in front of the camera)."""
    cy, sy = np.cos(b["y"]), np.sin(b["y"])
    for dx in (-1, 1):
        for dy in (-1, 1):
            for dz in (-1, 1):
                x, y = dx * b["l"] / 2, dy * b["w"] / 2
                X = P @ np.array([b["cX"] + cy * x - sy * y, b["cY"] + sy * x + cy * y, b["cZ"] + dz * b["h"] / 2, 1.0])
                if X[2] > 0.3 and 0 <= X[0] / X[2] < w and 0 <= X[1] / X[2] < h:
                    return True
    return False


def judge(s, i, boxes):
    """Per class: 'pos', 'neg' or None (ignored) for frame i."""
    dep = np.array(Image.open(s.dir / "depth" / f"{i}.png")).astype(float) / 1000.0
    h, w = dep.shape
    state = {c: "neg" for c in CLASSES}
    for b in boxes:
        c = b["classId"]
        if c not in CLASSES:
            continue
        X = s.P @ np.array([b["cX"], b["cY"], b["cZ"], 1.0])
        u, v, z = (X[0] / X[2], X[1] / X[2], X[2]) if X[2] > 0.3 else (-1, -1, X[2])
        if not (0 <= u < w and 0 <= v < h):
            if state[c] != "pos" and corners_in_view(s.P, b, w, h):
                state[c] = None                  # part of it is in the picture: neither positive nor negative
            continue
        win = dep[max(0, int(v) - 3):int(v) + 4, max(0, int(u) - 3):int(u) + 4]
        win = win[win > 0]
        hidden = win.size and np.median(win) < z - OCCL_M - max(b["l"], b["w"]) / 2
        if z <= MAX_M and not hidden:
            state[c] = "pos"
        elif state[c] != "pos":
            state[c] = None
    return state


def thumb(jpeg, short=320):
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    f = short / min(im.size)
    if f < 1:                                        # as the writer's thumbnails: shrink only
        im = im.resize((round(im.width * f), round(im.height * f)), Image.BILINEAR)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs", type=int, nargs="+")
    ap.add_argument("--out", default=str(ROOT / "runs/scan_pilot/results.json"))
    a = ap.parse_args()
    jobs = []
    for seq in a.seqs:
        s, lab = labels(seq)
        for i, boxes in lab.items():
            st = judge(s, i, boxes)
            full = (s.dir / "cam0" / f"{i}.jpg").read_bytes()
            small = thumb(full)
            for c, g in st.items():
                if g:
                    jobs += [(seq, i, c, g, "full", full), (seq, i, c, g, "thumb", small)]

    def one(j):
        seq, i, c, g, kind, img = j
        try:
            p = jev_api.check(f"This picture shows {CLASSES[c]}.", img)
        except Exception as e:
            p = None
        return {"seq": seq, "frame": i, "class": c, "truth": g, "image": kind, "p": p}
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(one, jobs))
    summ = {}
    for kind in ("full", "thumb"):
        for c in list(CLASSES) + ["ALL"]:
            rs = [r for r in rows if r["image"] == kind and (c == "ALL" or r["class"] == c) and r["p"] is not None]
            pos = [r for r in rs if r["truth"] == "pos"]
            neg = [r for r in rs if r["truth"] == "neg"]
            fhr = sum(r["p"] >= YES for r in neg) / len(neg) if neg else None
            summ[f"{kind}/{c}"] = {"positives": len(pos), "negatives": len(neg),
                                   "recall": round(sum(r["p"] >= YES for r in pos) / len(pos), 3) if pos else None,
                                   "false_hit_rate": None if fhr is None else round(fhr, 4),
                                   "false_hits_per_scan": None if fhr is None else round(fhr * SCAN_N, 1)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seqs": a.seqs, "yes": YES, "max_m": MAX_M, "scan_n": SCAN_N, "summary": summ,
                               "failed": sum(r["p"] is None for r in rows), "rows": rows,
                               "jev_models": sorted(jev_api.MODELS_SEEN)}, indent=1))
    for k in ("full/ALL", "thumb/ALL"):
        print(k, summ[k])


if __name__ == "__main__":
    main()
