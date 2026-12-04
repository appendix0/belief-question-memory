"""Comparison arm: no memory, every Nth frame. The same answering model gets the frames recorded every
`stride_s` seconds up to the question time, each with its time and the robot's position, and points at
a pixel for position questions; the pixel is lifted to 3D with that frame's depth and pose, as the
memory arm's answerer does with its kept observations."""
import io
import json
from pathlib import Path

import numpy as np

from bqm import geometry


def _ts(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


class FramesAnswerer:
    def __init__(self, llm, prompt_path, stride_s=32.0):
        self.llm, self.stride_s = llm, stride_s
        self.system = Path(prompt_path).read_text()
        self.frames = []          # (id, View)

    def offer(self, view):
        """Keep the first view at or after each multiple of stride_s."""
        if not self.frames or view.t >= len(self.frames) * self.stride_s:
            self.frames.append((f"K{len(self.frames)}", view))

    def answer(self, question, tq, at=None):
        shown = [(fid, v) for fid, v in self.frames if v.t <= tq]
        listing = [{"id": fid, "time": _ts(v.t), "robot_position": [round(float(x), 2) for x in np.asarray(v.pose)[:3, 3]]}
                   for fid, v in shown]
        prompt = json.dumps({"question": question, "asked_at": _ts(tq), "frames": listing}, ensure_ascii=False)
        r = self.llm.json(self.system, prompt, images=[v.rgb for _, v in shown])
        pos = r.get("position")
        byid = dict(shown)
        if isinstance(pos, dict) and pos.get("frame") in byid and all(isinstance(pos.get(k), (int, float)) for k in "uv"):
            v = byid[pos["frame"]]
            h, w = v.depth.shape
            if 0 <= pos["u"] < w and 0 <= pos["v"] < h:
                xyz = geometry.backproject(pos["u"], pos["v"], v.depth, v.K, v.pose)
                r["position_xyz"] = None if xyz is None else [round(float(x), 3) for x in xyz]
        r["_read"] = {"frames": [fid for fid, _ in shown]}
        return r
