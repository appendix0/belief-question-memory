"""Pinhole geometry. pose = 4x4 camera-to-world; K = 3x3 intrinsics; depth in metres."""
import numpy as np


def backproject(u, v, depth, K, pose):
    """Pixel (u, v) with its depth -> world point, or None if depth is missing."""
    w = _window(depth, u, v)
    w = w[w > 0]  # 0 = no depth; including it pulls the point toward the camera
    if w.size == 0:
        return None
    d = float(np.median(w))
    x = (u - K[0][2]) * d / K[0][0]
    y = (v - K[1][2]) * d / K[1][1]
    return (np.asarray(pose) @ np.array([x, y, d, 1.0]))[:3]


def project(xyz, K, pose):
    """World point -> (u, v, z) in this camera."""
    c = np.linalg.inv(np.asarray(pose)) @ np.array([*xyz, 1.0])
    if c[2] <= 0:
        return None
    return K[0][0] * c[0] / c[2] + K[0][2], K[1][1] * c[1] / c[2] + K[1][2], c[2]


def visible(xyz, radius, depth, K, pose, max_range=6.0, occlusion_tol=0.3, margin=0):
    """A point is in view: it projects into the image (at least `margin` px from the edge), is in range,
    and is not behind closer depth."""
    p = project(xyz, K, pose)
    if p is None:
        return False
    u, v, z = p
    h, w = depth.shape
    if not (margin <= u < w - margin and margin <= v < h - margin) or z > max_range:
        return False
    d = _window(depth, u, v)
    d = d[d > 0]
    if d.size == 0:
        return False  # no depth there: cannot tell, so it is not asked
    return float(np.median(d)) >= z - radius - occlusion_tol


def _window(depth, u, v, r=3):
    h, w = depth.shape
    u, v = int(round(u)), int(round(v))
    return depth[max(0, v - r):min(h, v + r + 1), max(0, u - r):min(w, u + r + 1)]
