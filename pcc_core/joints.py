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


def _same_joint(a: Joint, b: Joint, x: float, cfg) -> bool:
    """Two tracks of one joint: close on the frames they share, or one continues the other after a short gap."""
    shared = sorted(set(a.frames) & set(b.frames))
    if shared:
        diff = np.mean([abs(a.y_at(f, x) - b.y_at(f, x)) for f in shared])
        return bool(diff < cfg.similar_y_limit_px)
    for first, second in ((a, b), (b, a)):
        gap = second.first_frame - first.last_frame
        if 1 <= gap <= cfg.max_jt_misses:
            f = second.first_frame
            return abs(first.y_at(f, x) - second.y_at(f, x)) < 2 * cfg.similar_y_limit_px
    return False


def build_joints(obs: list[JointObs], cfg) -> tuple[list[Joint], list[int]]:
    """Joint list from transverse joint observations: tracks seen on more than cfg.min_joint_frames frames,
    tracks of the same joint merged, ordered by last-seen frame (ties: lower in the image first), ids 0..n-1.
    Returns (joints, fragment track ids). cfg is the resolved (frame-rate scaled) config."""
    by_track: dict[int, list[JointObs]] = {}
    for o in obs:
        by_track.setdefault(o.track_id, []).append(o)
    tracks = {t: Joint(-1, [t], v) for t, v in by_track.items()}
    fragments = sorted(t for t, j in tracks.items() if j.frames_seen <= cfg.min_joint_frames)
    ids = sorted(t for t in tracks if t not in fragments)
    x = cfg.imgsz / 2

    parent = {t: t for t in ids}

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if root(a) != root(b) and _same_joint(tracks[a], tracks[b], x, cfg):
                parent[root(b)] = root(a)
    groups: dict[int, list[int]] = {}
    for t in ids:
        groups.setdefault(root(t), []).append(t)
    joints = [Joint(-1, sorted(g), [o for t in g for o in tracks[t].obs]) for g in groups.values()]
    joints.sort(key=lambda j: (j.last_frame, -j.y_at(j.last_frame, x)))
    for i, j in enumerate(joints):
        j.joint_id = i
    return joints, fragments
