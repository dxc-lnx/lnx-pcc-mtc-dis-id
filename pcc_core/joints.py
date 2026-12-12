"""Joint-based slabs: a slab is the span between two consecutive transverse joints.

Pure rules, no video or model: the pipeline (joint_run.py) feeds them observations, and the review app
ports them to C++. Frames are processed-frame indices; coordinates are in imgsz x imgsz model space
(y grows downwards, so a joint moves down the image as the car drives over it).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from functools import cached_property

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


LaneEdge = tuple[float, float]   # longitudinal joint as x = a*y + b (straight in the image)


def fit_lane_edge(points_yx: np.ndarray) -> LaneEdge | None:
    """Least-squares x = a*y + b through a longitudinal joint's skeleton points (rows of (y, x));
    None with fewer than two distinct rows."""
    pts = np.asarray(points_yx, float).reshape(-1, 2)
    if len(pts) < 2 or np.ptp(pts[:, 0]) < 1:
        return None
    a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
    return float(a), float(b)


LanePiece = tuple[float, float, float, float]   # a, b of x = a*y + b, and the piece's y range (y_min, y_max)
_MIN_PIECE_PX = 10   # shorter longitudinal joint pieces give unreliable slopes


def lane_piece(points_yx: np.ndarray) -> LanePiece | None:
    """One detected piece of a longitudinal joint as a line with its y range; None if under 10 px tall.
    The model splits a longitudinal joint at each transverse joint, so a frame has several pieces per side."""
    pts = np.asarray(points_yx, float).reshape(-1, 2)
    if len(pts) < 2 or np.ptp(pts[:, 0]) < _MIN_PIECE_PX:
        return None
    a, b = fit_lane_edge(pts)
    return a, b, float(pts[:, 0].min()), float(pts[:, 0].max())


def edge_at(pieces: list[LanePiece], y: float, side: str) -> LaneEdge | None:
    """Lane edge to use at height y: among the pieces whose y range covers y (10 px margin), the one nearest
    the lane centre (largest x for side 'left', smallest for 'right'); if none covers y, the nearest piece."""
    if not pieces:
        return None
    covering = [p for p in pieces if p[2] - _MIN_PIECE_PX <= y <= p[3] + _MIN_PIECE_PX]
    if covering:
        pick = max if side == 'left' else min
        p = pick(covering, key=lambda p: p[0] * y + p[1])
    else:
        p = min(pieces, key=lambda p: min(abs(y - p[2]), abs(y - p[3])))
    return p[0], p[1]


def extend_to_lane(line: Line, left: LaneEdge | None, right: LaneEdge | None) -> Line:
    """The joint line stretched (or cut) to meet the lane edges, so it crosses the whole slab. A side without
    an edge, or one the line can't meet, keeps its own end."""
    xl, yl, xr, yr = line
    m = (yr - yl) / (xr - xl) if xr - xl >= 1 else 0.0
    c = (yl + yr) / 2 - m * (xl + xr) / 2

    def meet(edge: LaneEdge | None, x0: float) -> float:
        if edge is None or abs(1 - edge[0] * m) < 1e-6:
            return x0
        return (edge[0] * c + edge[1]) / (1 - edge[0] * m)   # x = a*y + b with y = m*x + c

    nl, nr = meet(left, xl), meet(right, xr)
    if nl >= nr:
        return line
    return nl, m * nl + c, nr, m * nr + c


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

    # Observations are fixed once a Joint is built, so the derived values below are computed once.

    @cached_property
    def frames(self) -> list[int]:
        return sorted({o.frame for o in self.obs})

    @cached_property
    def first_frame(self) -> int:
        return self.frames[0]

    @cached_property
    def last_frame(self) -> int:
        return self.frames[-1]

    @property
    def frames_seen(self) -> int:
        return len(self.frames)

    @cached_property
    def _coef(self):
        """Per observed frame, the joint as y = a*x + b (several observations on one frame averaged: a mean of
        lines is a line), plus degree-1 fits of a and b over the first and last _EXTRAP_FRAMES frames."""
        by_frame: dict[int, list[tuple[float, float]]] = {}
        for o in self.obs:
            xl, yl, xr, yr = o.line
            ab = (0.0, (yl + yr) / 2) if xr - xl < 1 else ((yr - yl) / (xr - xl), yl - (yr - yl) / (xr - xl) * xl)
            by_frame.setdefault(o.frame, []).append(ab)
        fs = sorted(by_frame)
        a = [sum(v[0] for v in by_frame[f]) / len(by_frame[f]) for f in fs]
        b = [sum(v[1] for v in by_frame[f]) / len(by_frame[f]) for f in fs]
        fits = None
        if len(fs) > 1:
            fits = []
            for sl in (slice(0, _EXTRAP_FRAMES), slice(-_EXTRAP_FRAMES, None)):
                fa = np.polyfit(fs[sl], a[sl], 1)
                fb = np.polyfit(fs[sl], b[sl], 1)
                fits.append((float(fa[0]), float(fa[1]), float(fb[0]), float(fb[1])))
        return fs, a, b, fits

    def y_at(self, frame: int, x: float) -> float:
        """y of the joint at column x on `frame`: interpolated between observed frames, extrapolated
        linearly (slope over the nearest observed frames) before or after its track."""
        fs, a, b, fits = self._coef
        if fits is None:
            return a[0] * x + b[0]
        if frame < fs[0] or frame > fs[-1]:
            sa, ia, sb, ib = fits[0] if frame < fs[0] else fits[1]
            return (sa * frame + ia) * x + sb * frame + ib
        i = bisect.bisect_left(fs, frame)
        if fs[i] == frame:
            return a[i] * x + b[i]
        t = (frame - fs[i - 1]) / (fs[i] - fs[i - 1])
        return ((1 - t) * a[i - 1] + t * a[i]) * x + (1 - t) * b[i - 1] + t * b[i]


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
    cfg.max_jt_misses frames (rejoined when the gap is at most cfg.max_misses and the position fits), pieces seen on more than cfg.min_joint_frames frames kept, pieces of the same
    joint merged, ordered by last-seen frame (ties: lower in the image first), ids 0..n-1.
    Returns (joints, track ids with a fragment piece). cfg is the resolved (frame-rate scaled) config."""
    by_track: dict[int, list[JointObs]] = {}
    for o in obs:
        by_track.setdefault(o.track_id, []).append(o)
    x = cfg.imgsz / 2
    tracks: dict[tuple[int, int], Joint] = {}
    for t, v in by_track.items():
        pieces = [Joint(-1, [t], p) for p in split_at_gaps(v, lambda o: o.frame, cfg.max_jt_misses)]
        # the detector also drops a far-away joint for a while and the tracker resumes the same id: rejoin
        # pieces when the gap is at most max_misses frames and the later piece starts where the earlier was heading
        joined = pieces[:1]
        for p in pieces[1:]:
            prev = joined[-1]
            gap = p.first_frame - prev.last_frame
            if gap <= cfg.max_misses and abs(prev.y_at(p.first_frame, x) - p.y_at(p.first_frame, x)) \
                    < 2 * cfg.similar_y_limit_px:
                joined[-1] = Joint(-1, [t], prev.obs + p.obs)
            else:
                joined.append(p)
        for k, piece in enumerate(joined):
            tracks[(t, k)] = piece
    short = {key for key, j in tracks.items() if j.frames_seen <= cfg.min_joint_frames}
    fragments = sorted({key[0] for key in short})
    ids = sorted(key for key in tracks if key not in short)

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
    left_pieces: list[LanePiece] = field(default_factory=list)    # longitudinal joint pieces as lines
    right_pieces: list[LanePiece] = field(default_factory=list)

    def edges_at(self, y: float) -> tuple[LaneEdge | None, LaneEdge | None]:
        return edge_at(self.left_pieces, y, 'left'), edge_at(self.right_pieces, y, 'right')


def lane_bounds(lane: 'LaneObs | None', y: float) -> tuple[float | None, float | None]:
    """x of the lane's left and right edges at height y on that frame: from the longitudinal joint pieces when
    there are any (the lane narrows towards the top), else the joints' centroid x; None where unknown."""
    if lane is None:
        return None, None
    le, re = lane.edges_at(y)
    lo = le[0] * y + le[1] if le is not None else lane.left_x
    hi = re[0] * y + re[1] if re is not None else lane.right_x
    return lo, hi


def assign_distresses(joints: list[Joint], slabs: list[JointSlab], distress: list[DistressObs],
                      lanes: list[LaneObs], max_gap: int | None = None) -> dict[int, list[dict]]:
    """slab_id -> distresses on it, as dicts for count_slab_distresses. On each frame a distress votes for the
    slab whose two joints bracket its centroid; the majority wins (ties: the nearer slab). Distresses outside
    the lane (lane_bounds at the distress's height) on more than half of the frames where both lane edges are
    known are ignored. With max_gap, a
    track that vanishes for more than max_gap frames is split into pieces that are placed separately (the
    tracker may reuse the id for another distress); the pieces keep the track id, so two pieces on one slab
    count once (count_slab_distresses de-duplicates by id) and pieces on different slabs count on each."""
    out: dict[int, list[dict]] = {s.slab_id: [] for s in slabs}
    if not slabs:
        return out
    by_id = {j.joint_id: j for j in joints}
    chain = [by_id[slabs[0].near]] + [by_id[s.far] for s in slabs]   # joints in road order, nearest first
    lane_at = {ln.frame: ln for ln in lanes}

    def brackets(k: int, d: DistressObs) -> bool:
        return chain[k].y_at(d.frame, d.x) >= d.y > chain[k + 1].y_at(d.frame, d.x)

    def bracket(d: DistressObs) -> int | None:
        """Index of the slab whose joints bracket d. Joints further along the road are higher in the image, so
        binary search for the first joint above d; if that doesn't bracket d (order broken by extrapolation),
        fall back to the first slab that does."""
        lo, hi = 0, len(chain)
        while lo < hi:
            mid = (lo + hi) // 2
            if chain[mid].y_at(d.frame, d.x) < d.y:
                hi = mid
            else:
                lo = mid + 1
        k = lo - 1
        if 0 <= k < len(slabs) and brackets(k, d):
            return k
        return next((i for i in range(len(slabs)) if brackets(i, d)), None)

    by_track: dict[tuple[int, str], list[DistressObs]] = {}
    for d in distress:
        by_track.setdefault((d.track_id, d.cls), []).append(d)
    tracks: list[tuple[int, str, list[DistressObs]]] = []
    for (tid, cls), obs in by_track.items():
        pieces = split_at_gaps(obs, lambda d: d.frame, max_gap) if max_gap is not None else \
            [sorted(obs, key=lambda d: d.frame)]
        tracks += [(tid, cls, piece) for piece in pieces]
    for tid, cls, obs in tracks:
        lane_n = lane_out = 0
        votes: dict[int, int] = {}
        for d in obs:
            lo, hi = lane_bounds(lane_at.get(d.frame), d.y)
            if lo is not None and hi is not None:
                lane_n += 1
                lane_out += not (lo <= d.x <= hi)
            k = bracket(d)
            if k is not None:
                sid = slabs[k].slab_id
                votes[sid] = votes.get(sid, 0) + 1
        if not votes or (lane_n and lane_out > lane_n / 2):
            continue
        best = min(votes, key=lambda k: (-votes[k], k))
        last = obs[-1]
        out[best].append({'class': cls, 'id': tid, 'first_seen_frame': obs[0].frame, 'last_seen_frame': last.frame,
                          'center_x': last.x, 'center': last.y})
    return out
