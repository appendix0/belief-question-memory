"""CODa sequence -> 1 Hz views for the writer: ZED left colour (cam3), its depth, and the camera's world pose.

Read straight from CODa's RGB-D archive (depthonly/<seq>.zip) plus the sequence's poses and calibration
(sequences/<seq>.zip, small files extracted to data/coda/<seq>/). World frame: CODa `dense_global` poses,
the frame OC-NaVQA's positions use. Time: seconds since the sequence's first pose (DAAAM's START_TIMES).
"""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from bqm.writer import View

ROOT = Path(__file__).resolve().parents[2]
DEPTH_SCALE = 1000.0          # CODa 3d_raw depth PNGs: uint16 millimetres (CODa devkit check_stereo_pc.py divides by
                              # 1000; sampled frame median 2.8 m; ground-truth positions project onto their objects)
PAIR_TOL_S = 0.05             # an RGB frame and a depth frame closer than this are one view


def _mat(path, key):
    """A matrix from a CODa calibration YAML (rows, cols, data), without a YAML dependency."""
    block = Path(path).read_text().split(key + ":", 1)[1]
    rows, cols = (int(re.search(rf"{k}:\s*(\d+)", block).group(1)) for k in ("rows", "cols"))
    data = re.search(r"data:\s*\[([^\]]*)\]", block).group(1)
    return np.array([float(x) for x in data.replace(",", " ").split()]).reshape(rows, cols)


def _quat_R(qw, qx, qy, qz):
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Sequence:
    def __init__(self, seq=0, rate_hz=1.0):
        self.seq = seq
        self.dir = ROOT / "data/coda" / str(seq)
        self.zip_path = ROOT / "data/coda/zips" / f"depthonly_{seq}.zip"
        cal = self.dir / "calibrations" / str(seq)
        self.K = _mat(cal / "calib_cam3_intrinsics.yaml", "camera_matrix")
        self.cam_from_lidar = _mat(cal / "calib_os1_to_cam3.yaml", "extrinsic_matrix")
        P = np.loadtxt(self.dir / "poses/dense_global" / f"{seq}.txt")   # t x y z qw qx qy qz (LiDAR in world)
        self.pose_t, self.pose = P[:, 0], P[:, 1:]
        self.t0 = float(self.pose_t[0])
        self.rate_hz = rate_hz

    def world_from_lidar(self, t):
        i = int(np.clip(np.searchsorted(self.pose_t, t), 1, len(self.pose_t) - 1))
        t0, t1 = self.pose_t[i - 1], self.pose_t[i]
        a = 0.0 if t1 == t0 else float(np.clip((t - t0) / (t1 - t0), 0, 1))
        p = (1 - a) * self.pose[i - 1, :3] + a * self.pose[i, :3]
        q0, q1 = self.pose[i - 1, 3:], self.pose[i, 3:]
        q = (1 - a) * q0 + a * (q1 if np.dot(q0, q1) >= 0 else -q1)     # nlerp; 0.1 s apart
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _quat_R(*q), p
        return T, float(min(abs(t - t0), abs(t - t1)))

    def camera_pose(self, t):
        T, gap = self.world_from_lidar(t)
        return T @ np.linalg.inv(self.cam_from_lidar), gap

    def _frames(self, z):
        found = {}
        for n in z.namelist():
            m = re.fullmatch(rf"(2d_raw|3d_raw)/cam3/{self.seq}/\w+_(\d+)\.png", n)
            if m:
                found.setdefault(m.group(1), []).append((int(m.group(2)) / 1e9, n))
        return sorted(found["2d_raw"]), sorted(found["3d_raw"])

    def views(self, limit=None):
        """1 Hz views, yielded one at a time: the first RGB frame at least 1 s after the last view that has a
        depth frame within 50 ms and a pose, with that depth frame and pose."""
        n = 0
        with zipfile.ZipFile(self.zip_path) as z:
            rgb, depth = self._frames(z)
            dt = np.array([d[0] for d in depth])
            next_t = rgb[0][0]
            for ts, name in rgb:
                if ts < next_t:
                    continue
                j = int(np.abs(dt - ts).argmin())
                if abs(dt[j] - ts) > PAIR_TOL_S or not (self.pose_t[0] <= ts <= self.pose_t[-1]):
                    continue                            # try the next frame of this second
                next_t = ts + 1.0 / self.rate_hz
                buf = io.BytesIO()
                Image.open(io.BytesIO(z.read(name))).convert("RGB").save(buf, "JPEG", quality=90)
                d = np.array(Image.open(io.BytesIO(z.read(depth[j][1])))).astype(float) / DEPTH_SCALE
                pose, gap = self.camera_pose(ts)
                yield View(id=f"v{n}", t=round(ts - self.t0, 3), rgb=buf.getvalue(), depth=d,
                           K=self.K.tolist(), pose=pose.tolist())
                n += 1
                if limit and n >= limit:
                    return
