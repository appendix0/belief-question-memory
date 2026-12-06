"""CODa sequences without a ZED archive -> 1 Hz views: the rectified left camera (cam0), depth from the LiDAR
projected into it, and the camera's world pose.

    python eval/oc_navqa/coda_rect.py fetch <seq>      # small files + one frame and one LiDAR scan per second

Frames and scans are read by HTTP range from CODa's sequence zip (no full download) and kept under
data/coda_rect/<seq>/: cam0/<frame>.jpg (the PNG re-encoded as JPEG, quality 90) and depth/<frame>.png (uint16
millimetres, 0 = no return; the LiDAR scan projected into cam0 with CODa's calib_os1_to_cam0, nearest return
per pixel, before any hole filling). World frame: CODa `dense_global` poses (LiDAR in world), as DAAAM
evaluates. Time: seconds since DAAAM's START_TIMES for the sequence (the sequence's first frame).
cam0 and the LiDAR share CODa's frame index (synchronised at 10 Hz).
"""
import io
import json
import struct
import sys
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bqm.writer import View  # noqa: E402
from coda import _mat, _quat_R  # noqa: E402

URL = "https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/sequences/{seq}.zip"
START_TIMES = {0: 1673884185.589118, 3: 1673985684.662767, 4: 1674087704.955325, 6: 1674764557.790565,
               16: 1675881269.033398, 21: 1676052119.125703, 22: 1676064138.910544}   # DAAAM daaam/utils/evaluation.py
DATA = ROOT / "data/coda_rect"
MIN_Z, MAX_Z = 0.5, 65.0      # metres: LiDAR returns used for depth (65.535 m is the uint16 mm ceiling)
FILL_PX = 3                   # a pixel with no return takes the nearest surface (smallest depth) within this radius
SMALL = ("calibrations/", "poses/dense_global/", "timestamps/", "metadata/", "3d_bbox/")


class RemoteZip:
    """Members of a remote zip read by HTTP range (zip64 aware). The member table is cached beside the data."""

    def __init__(self, url, cache):
        self.url, self.cache = url, Path(cache)
        if self.cache.exists():
            self.members = json.loads(self.cache.read_text())
            return
        size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])
        tail = self._range(max(0, size - 65558), size - 1)
        i = tail.rfind(b"PK\x06\x06")
        if i >= 0:
            cd_size, cd_off = struct.unpack("<QQ", tail[i + 40:i + 56])
        else:
            j = tail.rfind(b"PK\x05\x06")
            cd_size, cd_off = struct.unpack("<II", tail[j + 12:j + 20])
        cd, p, self.members = self._range(cd_off, cd_off + cd_size - 1), 0, {}
        while cd[p:p + 4] == b"PK\x01\x02":
            method = struct.unpack("<H", cd[p + 10:p + 12])[0]
            csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
            n, e, k = struct.unpack("<HHH", cd[p + 28:p + 34])
            off = struct.unpack("<I", cd[p + 42:p + 46])[0]
            name, extra, q = cd[p + 46:p + 46 + n].decode(), cd[p + 46 + n:p + 46 + n + e], 0
            while q + 4 <= len(extra):
                hid, hs = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:                                 # zip64 sizes and offset
                    vals, r = [], q + 4
                    for f in (usize, csize, off):
                        if f == 0xFFFFFFFF:
                            vals.append(struct.unpack("<Q", extra[r:r + 8])[0])
                            r += 8
                        else:
                            vals.append(f)
                    usize, csize, off = vals
                q += 4 + hs
            self.members[name] = [off, csize, method]
            p += 46 + n + e + k
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        self.cache.write_text(json.dumps(self.members))

    def _range(self, a, b, tries=6):
        for k in range(tries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                return urllib.request.urlopen(req, timeout=120).read()
            except OSError:
                if k == tries - 1:
                    raise
        return b""

    def read(self, name, slack=1024):
        """One request: the local header (its extra field is assumed under `slack` bytes) and the data."""
        off, csize, method = self.members[name]
        buf = self._range(off, off + 30 + len(name.encode()) + slack + csize - 1)
        n, e = struct.unpack("<HH", buf[26:30])
        if 30 + n + e + csize > len(buf):
            return self.read(name, slack=e + 64)
        data = buf[30 + n + e:30 + n + e + csize]
        return data if method == 0 else zlib.decompress(data, -15)


def project(points, P, shape):
    """LiDAR points (N x 3, LiDAR frame) -> depth image (metres, 0 = no return): nearest return per pixel."""
    h, w = shape
    X = np.c_[points, np.ones(len(points))] @ P.T
    z = X[:, 2]
    ok = (z > MIN_Z) & (z < MAX_Z)
    u, v, z = (X[ok, 0] / z[ok]).round().astype(int), (X[ok, 1] / z[ok]).round().astype(int), z[ok]
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[ok], v[ok], z[ok]
    d = np.full(h * w, np.inf)
    np.minimum.at(d, v * w + u, z)
    d[np.isinf(d)] = 0.0
    return d.reshape(h, w)


def fill(depth, r=FILL_PX):
    """Holes take the smallest depth among returns within r pixels (the nearest surface); returns are kept."""
    big = np.where(depth > 0, depth, np.inf)
    best = big.copy()
    h, w = depth.shape
    pad = np.pad(big, r, constant_values=np.inf)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            best = np.minimum(best, pad[r + dy:r + dy + h, r + dx:r + dx + w])
    out = np.where(depth > 0, depth, best)
    out[np.isinf(out)] = 0.0
    return out


class RectSequence:
    def __init__(self, seq, rate_hz=1.0):
        self.seq, self.dir, self.rate_hz = seq, DATA / str(seq), rate_hz
        cal = self.dir / "calibrations" / str(seq)
        self.P = _mat(cal / "calib_os1_to_cam0.yaml", "projection_matrix")            # rectified cam0 <- LiDAR
        Prect = _mat(cal / "calib_cam0_intrinsics.yaml", "projection_matrix")
        R = _mat(cal / "calib_cam0_intrinsics.yaml", "rectification_matrix")
        E = _mat(cal / "calib_os1_to_cam0.yaml", "extrinsic_matrix")
        self.K = Prect[:, :3]
        self.cam_from_lidar = np.eye(4)
        self.cam_from_lidar[:3, :3], self.cam_from_lidar[:3, 3] = R @ E[:3, :3], R @ E[:3, 3]
        assert np.allclose(self.K @ self.cam_from_lidar[:3], self.P, atol=1e-3), "cam0 calibration disagrees"
        Pp = np.loadtxt(self.dir / "poses/dense_global" / f"{seq}.txt")
        self.pose_t, self.pose = Pp[:, 0], Pp[:, 1:]
        self.frame_t = np.loadtxt(self.dir / "timestamps" / f"{seq}.txt")
        self.t0 = START_TIMES[seq]

    def world_from_lidar(self, t):
        i = int(np.clip(np.searchsorted(self.pose_t, t), 1, len(self.pose_t) - 1))
        a0, a1 = self.pose_t[i - 1], self.pose_t[i]
        a = 0.0 if a1 == a0 else float(np.clip((t - a0) / (a1 - a0), 0, 1))
        p = (1 - a) * self.pose[i - 1, :3] + a * self.pose[i, :3]
        q0, q1 = self.pose[i - 1, 3:], self.pose[i, 3:]
        q = (1 - a) * q0 + a * (q1 if np.dot(q0, q1) >= 0 else -q1)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _quat_R(*q), p
        return T

    def camera_pose(self, t):
        return self.world_from_lidar(t) @ np.linalg.inv(self.cam_from_lidar)

    def selected(self):
        """Frame indices kept at rate_hz: the first frame at or after each step, inside the pose log."""
        out, nxt = [], None
        for i, t in enumerate(self.frame_t):
            if not (self.pose_t[0] <= t <= self.pose_t[-1]):
                continue
            if nxt is None or t >= nxt - 1e-6:
                out.append(i)
                step = 1.0 / self.rate_hz
                nxt = t + step if nxt is None else nxt + step
                while nxt <= t + 1e-6:              # after a gap, move the grid past this frame: one per step
                    nxt += step
        return out

    def views(self, limit=None):
        n = 0
        for i in self.selected():
            img, dep = self.dir / "cam0" / f"{i}.jpg", self.dir / "depth" / f"{i}.png"
            if not (img.exists() and dep.exists()):
                continue                                      # not fetched: skipped and counted by the caller
            d = fill(np.array(Image.open(dep)).astype(float) / 1000.0)
            t = float(self.frame_t[i])
            yield View(id=f"v{n}", t=round(t - self.t0, 3), rgb=img.read_bytes(), depth=d,
                       K=self.K.tolist(), pose=self.camera_pose(t).tolist())
            n += 1
            if limit and n >= limit:
                return


def fetch(seq, limit=None, workers=16):
    d = DATA / str(seq)
    z = RemoteZip(URL.format(seq=seq), d / "members.json")

    def small(name):
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(z.read(name))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(small, [n for n in z.members if n.startswith(SMALL) and not (d / n).exists()]))
    s = RectSequence(seq)
    (d / "cam0").mkdir(exist_ok=True)
    (d / "depth").mkdir(exist_ok=True)
    todo = [i for i in s.selected()[:limit]
            if not ((d / "cam0" / f"{i}.jpg").exists() and (d / "depth" / f"{i}.png").exists())]

    def one(i):
        im = Image.open(io.BytesIO(z.read(f"2d_rect/cam0/{seq}/2d_rect_cam0_{seq}_{i}.png"))).convert("RGB")
        pts = np.frombuffer(z.read(f"3d_comp/os1/{seq}/3d_comp_os1_{seq}_{i}.bin"), dtype=np.float32).reshape(-1, 4)[:, :3]
        depth = project(pts.astype(float), s.P, (im.height, im.width))
        Image.fromarray(np.clip(depth * 1000, 0, 65535).astype(np.uint16)).save(d / "depth" / f"{i}.png")
        im.save(d / "cam0" / f"{i}.jpg", "JPEG", quality=90)    # written last: both present = done
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(one, todo)):
            if k % 100 == 0:
                print(f"seq {seq}: {k + 1}/{len(todo)}", flush=True)
    print(f"seq {seq}: {len(todo)} views fetched")


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
