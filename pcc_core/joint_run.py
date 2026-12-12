"""Joint-based slabs in process_video: collect per-frame observations, apply the joints.py rules at the
end of the video, and write joints.csv, joint_frames.csv and gps.csv."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .detect import FrameDetections
from .gps import GpsTrack
from .joints import (DistressObs, Joint, JointObs, JointSlab, LaneObs, assign_distresses, build_joints,
                     build_slabs)
from .labels import mask_to_polygon

JOINTS_CSV = 'joints.csv'
JOINT_FRAMES_CSV = 'joint_frames.csv'
GPS_CSV = 'gps.csv'
JOINTS_COLUMNS = ['joint_id', 'track_ids', 'first_frame', 'last_frame', 'frames_seen', 'kind']
JOINT_FRAMES_COLUMNS = ['video_frame', 'joint_id', 'track_id', 'x_left', 'y_left', 'x_right', 'y_right']
GPS_COLUMNS = ['video_frame', 'time_s', 'lat', 'lon']


@dataclass
class JointResult:
    joints: list[Joint]
    fragments: list[int]
    slabs: list[JointSlab]
    distresses: dict[int, list[dict]]                 # slab_id -> distress dicts for count_slab_distresses
    obs: list[JointObs]                               # every transverse joint observation, fragments included
    polygons: dict[int, list[tuple[str, np.ndarray]]] = field(default_factory=dict)  # frame -> (class, poly px)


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
        for tj in data['Transverse_joint']:
            line = tj.get('line')
            if line is None:
                y = float(tj['center_y'])
                line = (0.0, y, float(self.imgsz), y)
            self.joint_obs.append(JointObs(processed, int(tj['id']), tuple(float(v) for v in line)))
        for d in data['distress']:
            self.distress_obs.append(DistressObs(processed, int(d['id']), str(d['class']),
                                                 float(d['center_x']), float(d['center'])))
        lefts = [c['center_x'] for c in data['Longitudinal_joint-Left']['centroids']]
        rights = [c['center_x'] for c in data['Longitudinal_joint-Right']['centroids']]
        self.lane_obs.append(LaneObs(processed, float(max(lefts)) if lefts else None,
                                     float(min(rights)) if rights else None))
        if self.keep_polygons:
            self.polygons[processed] = _polygons(fd)

    def finish(self, cfg) -> JointResult:
        joints, fragments = build_joints(self.joint_obs, cfg)
        slabs = build_slabs(joints)
        distresses = assign_distresses(joints, slabs, self.distress_obs, self.lane_obs)
        return JointResult(joints, fragments, slabs, distresses, self.joint_obs, self.polygons)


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


def write_joint_csvs(out_dir: Path, result: JointResult, stride: int) -> None:
    """joints.csv (one row per joint) and joint_frames.csv (every observation; fragments have no joint_id).
    Frame numbers are video frames."""
    _write_csv(out_dir / JOINTS_CSV, JOINTS_COLUMNS, [
        {'joint_id': j.joint_id, 'track_ids': ';'.join(str(t) for t in j.track_ids),
         'first_frame': j.first_frame * stride, 'last_frame': j.last_frame * stride,
         'frames_seen': j.frames_seen, 'kind': 'ai'} for j in result.joints])
    joint_of = {t: j.joint_id for j in result.joints for t in j.track_ids}
    rows = [{'video_frame': o.frame * stride, 'joint_id': joint_of.get(o.track_id, ''), 'track_id': o.track_id,
             **{k: f'{v:.1f}' for k, v in zip(('x_left', 'y_left', 'x_right', 'y_right'), o.line)}}
            for o in sorted(result.obs, key=lambda o: (o.frame, o.track_id))]
    _write_csv(out_dir / JOINT_FRAMES_CSV, JOINT_FRAMES_COLUMNS, rows)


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
