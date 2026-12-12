"""Joint-based slabs in process_video: collect per-frame observations, apply the joints.py rules at the
end of the video, and write joints.csv, joint_frames.csv and gps.csv."""
from __future__ import annotations

import csv
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detect import FrameDetections
from .gps import GpsTrack
from .joints import (DistressObs, Joint, JointObs, JointSlab, LaneObs, assign_distresses, build_joints,
                     build_slabs, extend_to_lane, lane_piece)
from .labels import mask_to_polygon

JOINTS_CSV = 'joints.csv'
JOINT_FRAMES_CSV = 'joint_frames.csv'
GPS_CSV = 'gps.csv'
JOINTS_COLUMNS = ['joint_id', 'track_ids', 'first_frame', 'last_frame', 'frames_seen', 'kind']
JOINT_FRAMES_COLUMNS = ['video_frame', 'joint_id', 'track_id', 'x_left', 'y_left', 'x_right', 'y_right']
GPS_COLUMNS = ['video_frame', 'time_s', 'lat', 'lon']
DISTRESS_FRAMES_CSV = 'distress_frames.csv'
LANE_FRAMES_CSV = 'lane_frames.csv'
DISTRESS_FRAMES_COLUMNS = ['video_frame', 'track_id', 'class', 'x', 'y']
LANE_FRAMES_COLUMNS = ['video_frame', 'side', 'a', 'b', 'y_min', 'y_max']


def _num(v: float) -> str:
    """Full precision (shortest round-trip form): the review app recomputes slabs from these numbers."""
    return repr(float(v))


@dataclass
class JointResult:
    joints: list[Joint]
    fragments: list[int]
    slabs: list[JointSlab]
    distresses: dict[int, list[dict]]                 # slab_id -> distress dicts for count_slab_distresses
    obs: list[JointObs]                               # every transverse joint observation, fragments included
    polygons: dict[int, list[tuple[str, np.ndarray]]] = field(default_factory=dict)  # frame -> (class, poly px)
    lanes: dict[int, LaneObs] = field(default_factory=dict)                          # frame -> lane edges
    imgsz: int = 640                                                                  # model image size


class JointRecorder:
    """Collects what the joint rules need from every processed frame."""

    def __init__(self, keep_polygons: bool):
        self.keep_polygons = keep_polygons
        self.joint_obs: list[JointObs] = []
        self.distress_obs: list[DistressObs] = []
        self.lane_obs: list[LaneObs] = []
        self.polygons: dict[int, list[tuple[str, np.ndarray]]] = {}
        self.imgsz = 640

    def add(self, fd: FrameDetections, processed: int) -> None:
        data = fd.data
        self.imgsz = fd.roi_frame.shape[1]
        lefts = [c['center_x'] for c in data['Longitudinal_joint-Left']['centroids']]
        rights = [c['center_x'] for c in data['Longitudinal_joint-Right']['centroids']]
        lane = LaneObs(processed, float(max(lefts)) if lefts else None, float(min(rights)) if rights else None,
                       _pieces(data['Longitudinal_joint-Left']), _pieces(data['Longitudinal_joint-Right']))
        self.lane_obs.append(lane)
        for tj in data['Transverse_joint']:
            line = tj.get('line')
            if line is None:
                y = float(tj['center_y'])
                line = (0.0, y, float(self.imgsz), y)
            line = tuple(float(v) for v in line)
            line = extend_to_lane(line, *lane.edges_at((line[1] + line[3]) / 2))   # across the whole slab
            self.joint_obs.append(JointObs(processed, int(tj['id']), line))
        for d in data['distress']:
            self.distress_obs.append(DistressObs(processed, int(d['id']), str(d['class']),
                                                 float(d['center_x']), float(d['center'])))
        if self.keep_polygons:
            self.polygons[processed] = _polygons(fd)

    def finish(self, cfg) -> JointResult:
        joints, fragments = build_joints(self.joint_obs, cfg)
        slabs = build_slabs(joints)
        distresses = assign_distresses(joints, slabs, self.distress_obs, self.lane_obs, max_gap=cfg.max_distress_misses)
        return JointResult(joints, fragments, slabs, distresses, self.joint_obs, self.polygons,
                           {ln.frame: ln for ln in self.lane_obs}, self.imgsz)


def _pieces(side: dict) -> list:
    """Lane-edge pieces (joints.lane_piece) from one side's longitudinal joint skeletons."""
    return [p for p in (lane_piece(c) for c in side.get('masks_coords') or []) if p is not None]


def _polygons(fd: FrameDetections) -> list[tuple[str, np.ndarray]]:
    det = fd.detections
    if not len(det) or det.mask is None or det.class_id is None:
        return []
    names = det.data.get('class_name') if det.data else None
    out = []
    for i in range(len(det)):
        poly = mask_to_polygon(det.mask[i])
        if poly is not None:
            out.append((str(names[i]) if names is not None else str(int(det.class_id[i])), poly))
    return out


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix('.csv.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _joint_of_obs(result: JointResult) -> dict[tuple[int, int], int]:
    """(frame, track_id) -> joint id; a reused track id can belong to several joints, or to none (fragment)."""
    return {(o.frame, o.track_id): j.joint_id for j in result.joints for o in j.obs}


def write_joint_csvs(out_dir: Path, result: JointResult, stride: int) -> None:
    """joints.csv (one row per joint) and joint_frames.csv (every observation; fragments have no joint_id).
    Frame numbers are video frames."""
    _write_csv(out_dir / JOINTS_CSV, JOINTS_COLUMNS, [
        {'joint_id': j.joint_id, 'track_ids': ';'.join(str(t) for t in j.track_ids),
         'first_frame': j.first_frame * stride, 'last_frame': j.last_frame * stride,
         'frames_seen': j.frames_seen, 'kind': 'ai'} for j in result.joints])
    joint_of = _joint_of_obs(result)
    rows = [{'video_frame': o.frame * stride, 'joint_id': joint_of.get((o.frame, o.track_id), ''),
             'track_id': o.track_id,
             **{k: _num(v) for k, v in zip(('x_left', 'y_left', 'x_right', 'y_right'), o.line)}}
            for o in sorted(result.obs, key=lambda o: (o.frame, o.track_id))]
    _write_csv(out_dir / JOINT_FRAMES_CSV, JOINT_FRAMES_COLUMNS, rows)


def write_frame_csvs(out_dir: Path, recorder: JointRecorder, stride: int) -> None:
    """distress_frames.csv (every distress detection) and lane_frames.csv (every longitudinal joint piece,
    x = a*y + b over y_min..y_max, plus each side's innermost joint centroid x as side '<side>_centroid' in b),
    at every processed frame, so the review app gets the pipeline's counts."""
    _write_csv(out_dir / DISTRESS_FRAMES_CSV, DISTRESS_FRAMES_COLUMNS, [
        {'video_frame': d.frame * stride, 'track_id': d.track_id, 'class': d.cls, 'x': _num(d.x), 'y': _num(d.y)}
        for d in recorder.distress_obs])
    rows = []
    for ln in recorder.lane_obs:
        for side, pieces in (('left', ln.left_pieces), ('right', ln.right_pieces)):
            rows += [{'video_frame': ln.frame * stride, 'side': side, 'a': _num(a), 'b': _num(b),
                      'y_min': _num(y0), 'y_max': _num(y1)} for a, b, y0, y1 in pieces]
        for side, x in (('left_centroid', ln.left_x), ('right_centroid', ln.right_x)):   # lane_bounds' fallback
            if x is not None:
                rows.append({'video_frame': ln.frame * stride, 'side': side, 'a': '', 'b': _num(x),
                             'y_min': '', 'y_max': ''})
    _write_csv(out_dir / LANE_FRAMES_CSV, LANE_FRAMES_COLUMNS, rows)


def write_gps_csv(path: Path, processed_frames: int, stride: int, fps: float, track: GpsTrack) -> None:
    """GPS (car position) at every processed frame; lat/lon blank when the video has no GPS."""
    rows = []
    for p in range(processed_frames):
        vf = p * stride
        t = vf / fps
        pos = track.at(t) if len(track) else None
        rows.append({'video_frame': vf, 'time_s': f'{t:.3f}',
                     'lat': '' if pos is None else f'{pos[0]:.7f}', 'lon': '' if pos is None else f'{pos[1]:.7f}'})
    _write_csv(path, GPS_COLUMNS, rows)


def best_overlay_frame(result: JointResult, slab: JointSlab, center_y: float) -> int:
    """Processed frame in the slab's range where its middle (between its two joints, at the image centre
    column) is closest to center_y."""
    by_id = {j.joint_id: j for j in result.joints}
    near, far = by_id[slab.near], by_id[slab.far]
    x = center_y   # square model input: the centre column has the same coordinate as the centre row
    return min(range(slab.entrance_frame, slab.exit_frame + 1),
               key=lambda f: abs((near.y_at(f, x) + far.y_at(f, x)) / 2 - center_y))


def slab_joint_lines(result: JointResult, slab: JointSlab, frame: int) -> list[tuple[int, tuple, str]]:
    """(joint id, line, how) to draw on `frame`, every line across the lane. how = 'detected' for every joint
    detected there; the slab's own two joints are always included when not: 'edge' at the bottom row for a
    start joint that has passed (the slab runs out of view), at the top row for an end joint not yet seen;
    'estimated' (Joint.y_at) when the detector only missed it on this frame."""
    joint_of = _joint_of_obs(result)
    out = [(joint_of[(o.frame, o.track_id)], o.line, 'detected') for o in result.obs
           if o.frame == frame and (o.frame, o.track_id) in joint_of]
    seen = {jid for jid, _, _ in out}
    by_id = {j.joint_id: j for j in result.joints}
    lane = result.lanes.get(frame)
    bottom = result.imgsz - 1
    for jid in (slab.near, slab.far):
        if jid in seen:
            continue
        j = by_id[jid]
        xl = float(np.median([o.line[0] for o in j.obs]))
        xr = float(np.median([o.line[2] for o in j.obs]))
        if frame > j.last_frame:     # passed below the detector's reach: the slab runs out of view
            line, how = (xl, bottom, xr, bottom), 'edge'
        elif frame < j.first_frame:
            line, how = (xl, 0.0, xr, 0.0), 'edge'
        else:
            line, how = (xl, j.y_at(frame, xl), xr, j.y_at(frame, xr)), 'estimated'
        if lane is not None:
            line = extend_to_lane(line, *lane.edges_at((line[1] + line[3]) / 2))
        out.append((jid, line, how))
    return out


def _class_color(name: str) -> tuple[int, int, int]:
    h = zlib.crc32(name.encode())
    return 80 + h % 176, 80 + (h >> 8) % 176, 80 + (h >> 16) % 176


def render_slab_overlays(video: Path, out_dir: Path, cfg, result: JointResult, fps: float, track: GpsTrack,
                         disp: tuple[int, int]) -> dict[int, str]:
    """One overlay JPEG per slab (slabs/slab_NNNN.jpg): the frame where the slab is most centred, re-read from
    the video, with the recorded polygons, the joint lines (this slab's two thicker) and the slab id.
    Returns slab_id -> path relative to out_dir."""
    from .detect import preprocess
    from .overlay import write_jpeg

    out: dict[int, str] = {}
    if not result.slabs:
        return out
    cap = cv2.VideoCapture(str(video))
    try:
        for s in result.slabs:
            f = best_overlay_frame(result, s, cfg.imgsz / 2)
            vf = f * cfg.frame_stride
            cap.set(cv2.CAP_PROP_POS_FRAMES, vf)
            ok, frame = cap.read()
            if not ok:
                continue
            img, _ = preprocess(frame, cfg)
            for name, poly in result.polygons.get(f, []):
                c = _class_color(name)
                cv2.polylines(img, [poly.astype(np.int32).reshape(-1, 1, 2)], True, c, 2)
                x, y = poly.reshape(-1, 2).mean(axis=0)
                cv2.putText(img, name, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
            w = img.shape[1]
            for jid, (xl, yl, xr, yr), how in slab_joint_lines(result, s, f):
                mine = jid in (s.near, s.far)
                color = (0, 255, 255) if mine else (200, 200, 200)
                cv2.line(img, (int(xl), int(yl)), (int(xr), int(yr)), color,
                         1 if how == 'estimated' else (3 if mine else 1))
                label = f"J{jid} (est.)" if how == 'estimated' else f"J{jid}"
                # label right of the line, kept inside the image (above the line at the bottom row)
                tx = int(min(max(xr + 4, 0), w - 9 * len(label)))
                ty = int(min(max(yr + 5, 14), img.shape[0] - 8))
                cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            mid = int(cfg.imgsz / 2)
            cv2.putText(img, f"Slab {s.slab_id}", (mid - 40, mid), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            name = f"slab_{s.slab_id:04d}.jpg"
            write_jpeg(out_dir / 'slabs' / name, cv2.resize(img, disp), track.at(vf / fps) if len(track) else None)
            out[s.slab_id] = f'slabs/{name}'
    finally:
        cap.release()
    return out
