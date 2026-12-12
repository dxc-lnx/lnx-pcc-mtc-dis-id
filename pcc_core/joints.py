"""Joint-based slabs: a slab is the span between two consecutive transverse joints.

Pure rules, no video or model: the pipeline (joint_run.py) feeds them observations, and the review app
ports them to C++. Frames are processed-frame indices; coordinates are in imgsz x imgsz model space
(y grows downwards, so a joint moves down the image as the car drives over it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Line = tuple[float, float, float, float]   # x_left, y_left, x_right, y_right

_EXTRAP_FRAMES = 5   # observed frames used for the slope when extrapolating a joint beyond its track


def mask_center_line(mask: np.ndarray) -> Line | None:
    """Centre line of a transverse joint mask: least-squares y = a*x + b over its pixels, from its
    leftmost to its rightmost column. A blob narrower than 2 px gives a horizontal line at its mean y."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    if x1 - x0 < 2:
        y = float(ys.mean())
        return x0, y, x1, y
    a, b = np.polyfit(xs.astype(float), ys.astype(float), 1)
    return x0, float(a * x0 + b), x1, float(a * x1 + b)


def line_y(line: Line, x: float) -> float:
    """y of the line at x, extended linearly beyond its ends."""
    xl, yl, xr, yr = line
    if xr - xl < 1:
        return (yl + yr) / 2
    return yl + (yr - yl) * (x - xl) / (xr - xl)


@dataclass
class JointObs:
    frame: int
    track_id: int
    line: Line


@dataclass
class Joint:
    joint_id: int
    track_ids: list[int]
    obs: list[JointObs] = field(default_factory=list)

    @property
    def frames(self) -> list[int]:
        return sorted({o.frame for o in self.obs})

    @property
    def first_frame(self) -> int:
        return min(o.frame for o in self.obs)

    @property
    def last_frame(self) -> int:
        return max(o.frame for o in self.obs)

    @property
    def frames_seen(self) -> int:
        return len({o.frame for o in self.obs})

    def _observed(self, x: float) -> tuple[np.ndarray, np.ndarray]:
        """(frames, y at x) per distinct observed frame; several observations on one frame are averaged."""
        by_frame: dict[int, list[float]] = {}
        for o in self.obs:
            by_frame.setdefault(o.frame, []).append(line_y(o.line, x))
        fs = sorted(by_frame)
        return np.array(fs, float), np.array([sum(by_frame[f]) / len(by_frame[f]) for f in fs])

    def y_at(self, frame: int, x: float) -> float:
        """y of the joint at column x on `frame`: interpolated between observed frames, extrapolated
        linearly (slope over the nearest observed frames) before or after its track."""
        fs, ys = self._observed(x)
        if len(fs) == 1:
            return float(ys[0])
        if fs[0] <= frame <= fs[-1]:
            return float(np.interp(frame, fs, ys))
        sl = slice(0, _EXTRAP_FRAMES) if frame < fs[0] else slice(-_EXTRAP_FRAMES, None)
        a, b = np.polyfit(fs[sl], ys[sl], 1)
        return float(a * frame + b)
