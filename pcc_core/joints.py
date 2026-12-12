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


def split_at_gaps(items: list, frame_of, max_gap: int) -> list[list]:
    """Split one track's observations where more than max_gap frames pass without it: the tracker reuses
    an id after losing an object, so the pieces are different objects."""
    items = sorted(items, key=frame_of)
    out: list[list] = []
    for it in items:
        if out and frame_of(it) - frame_of(out[-1][-1]) <= max_gap:
            out[-1].append(it)
        else:
            out.append([it])
    return out


def build_joints(obs: list[JointObs], cfg) -> tuple[list[Joint], list[int]]:
    """Joint list from transverse joint observations: tracks split where they vanish for more than
    cfg.max_jt_misses frames, pieces seen on more than cfg.min_joint_frames frames kept, pieces of the same
    joint merged, ordered by last-seen frame (ties: lower in the image first), ids 0..n-1.
    Returns (joints, track ids with a fragment piece). cfg is the resolved (frame-rate scaled) config."""
    by_track: dict[int, list[JointObs]] = {}
    for o in obs:
        by_track.setdefault(o.track_id, []).append(o)
    tracks: dict[tuple[int, int], Joint] = {}
    for t, v in by_track.items():
        for k, piece in enumerate(split_at_gaps(v, lambda o: o.frame, cfg.max_jt_misses)):
            tracks[(t, k)] = Joint(-1, [t], piece)
    short = {key for key, j in tracks.items() if j.frames_seen <= cfg.min_joint_frames}
    fragments = sorted({key[0] for key in short})
    ids = sorted(key for key in tracks if key not in short)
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
    joints = [Joint(-1, sorted({key[0] for key in g}), [o for key in g for o in tracks[key].obs])
              for g in groups.values()]
    joints.sort(key=lambda j: (j.last_frame, -j.y_at(j.last_frame, x)))
    for i, j in enumerate(joints):
        j.joint_id = i
    return joints, fragments


@dataclass
class JointSlab:
    slab_id: int
    near: int             # joint id of the joint nearer the car (leaves the view first)
    far: int
    entrance_frame: int   # first frame the near joint is seen
    exit_frame: int       # last frame the far joint is seen


def build_slabs(joints: list[Joint]) -> list[JointSlab]:
    """One slab between each pair of consecutive joints (joints in road order, as build_joints returns them)."""
    return [JointSlab(k, joints[k].joint_id, joints[k + 1].joint_id, joints[k].first_frame, joints[k + 1].last_frame)
            for k in range(len(joints) - 1)]


@dataclass
class DistressObs:
    frame: int
    track_id: int
    cls: str
    x: float
    y: float


@dataclass
class LaneObs:
    frame: int
    left_x: float | None    # inner edge of the lane from the longitudinal joints, when detected
    right_x: float | None


_REUSED_ID_STEP = 1_000_000   # id of the k-th piece of a reused distress track: track_id + k * step


def assign_distresses(joints: list[Joint], slabs: list[JointSlab], distress: list[DistressObs],
                      lanes: list[LaneObs], max_gap: int | None = None) -> dict[int, list[dict]]:
    """slab_id -> distresses on it, as dicts for count_slab_distresses. On each frame a distress votes for the
    slab whose two joints bracket its centroid; the majority wins (ties: the nearer slab). Distresses outside
    the lane on more than half of the frames where both lane edges are known are ignored. With max_gap, a
    track that vanishes for more than max_gap frames is split into separate distresses (tracker id reuse);
    later pieces get the id track_id + k * 1_000_000."""
    out: dict[int, list[dict]] = {s.slab_id: [] for s in slabs}
    if not slabs:
        return out
    by_id = {j.joint_id: j for j in joints}
    lane_at = {ln.frame: ln for ln in lanes}
    by_track: dict[tuple[int, str], list[DistressObs]] = {}
    for d in distress:
        by_track.setdefault((d.track_id, d.cls), []).append(d)
    tracks: list[tuple[int, str, list[DistressObs]]] = []
    for (tid, cls), obs in by_track.items():
        pieces = split_at_gaps(obs, lambda d: d.frame, max_gap) if max_gap is not None else \
            [sorted(obs, key=lambda d: d.frame)]
        tracks += [(tid + k * _REUSED_ID_STEP, cls, piece) for k, piece in enumerate(pieces)]
    for tid, cls, obs in tracks:
        lane_n = lane_out = 0
        votes: dict[int, int] = {}
        for d in obs:
            ln = lane_at.get(d.frame)
            if ln is not None and ln.left_x is not None and ln.right_x is not None:
                lane_n += 1
                lane_out += not (ln.left_x <= d.x <= ln.right_x)
            for s in slabs:
                if by_id[s.near].y_at(d.frame, d.x) >= d.y > by_id[s.far].y_at(d.frame, d.x):
                    votes[s.slab_id] = votes.get(s.slab_id, 0) + 1
                    break
        if not votes or (lane_n and lane_out > lane_n / 2):
            continue
        best = min(votes, key=lambda k: (-votes[k], k))
        last = obs[-1]
        out[best].append({'class': cls, 'id': tid, 'first_seen_frame': obs[0].frame, 'last_seen_frame': last.frame,
                          'center_x': last.x, 'center': last.y})
    return out
