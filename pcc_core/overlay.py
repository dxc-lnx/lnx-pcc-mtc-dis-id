"""Annotated frames: per-slab overlay JPEGs (with GPS EXIF) and optional debug video."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import piexif
import supervision as sv

from . import legacy_tracking as lt


def _dms(coord: float):
    coord = abs(float(coord))
    d = int(coord)
    m_float = (coord - d) * 60.0
    m = int(m_float)
    s = (m_float - m) * 60.0
    return [(d, 1), (m, 1), (int(round(s * 1_000_000)), 1_000_000)]


def gps_exif_bytes(lat: float, lon: float) -> bytes:
    gps = {
        piexif.GPSIFD.GPSVersionID: (2, 2, 0, 0),
        piexif.GPSIFD.GPSLatitudeRef: b'N' if lat >= 0 else b'S',
        piexif.GPSIFD.GPSLatitude: _dms(lat),
        piexif.GPSIFD.GPSLongitudeRef: b'E' if lon >= 0 else b'W',
        piexif.GPSIFD.GPSLongitude: _dms(lon),
    }
    return piexif.dump({'0th': {}, 'Exif': {}, 'GPS': gps, '1st': {}, 'thumbnail': None})


def write_jpeg(path: Path, frame: np.ndarray, lat_lon: tuple[float, float] | None = None, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"JPEG encode failed for {path}")
    data = buf.tobytes()
    if lat_lon is not None:
        out = io.BytesIO()
        piexif.insert(gps_exif_bytes(*lat_lon), data, out)
        data = out.getvalue()
    path.write_bytes(data)


class Annotator:
    def __init__(self):
        self.mask = sv.MaskAnnotator()
        self.label = sv.LabelAnnotator(text_scale=0.4, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)

    def __call__(self, roi_frame: np.ndarray, detections: sv.Detections, labels: list[str],
                 active_slabs: list[lt.Slab], frame_index: int) -> np.ndarray:
        img = self.mask.annotate(scene=roi_frame.copy(), detections=detections)
        if labels and len(labels) == len(detections):
            img = self.label.annotate(scene=img, detections=detections, labels=labels)
        for slab in active_slabs:
            pos = lt.get_slab_text_position(slab)
            if pos is not None and slab.slab_id is not None:
                cv2.putText(img, f"Slab {slab.slab_id}", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"frame {frame_index}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return img


def display_size(cfg, orig_w: int, orig_h: int) -> tuple[int, int]:
    """Undo the square resize: width overlay_width, height matching the ROI's real aspect ratio."""
    roi_h = orig_h * cfg.roi_y_limit / cfg.pre_resize
    w = cfg.overlay_width
    return w, max(1, int(round(w * roi_h / orig_w)))


class BestFrameKeeper:
    """For each active slab, keep the annotated frame where the slab is closest to the image centre."""

    def __init__(self, center_y: float):
        self.center_y = center_y
        self.best: dict[int, tuple[float, int, np.ndarray]] = {}   # id(slab) -> (score, frame_index, image)

    def wants(self, slabs: list[lt.Slab]) -> list[tuple[lt.Slab, float]]:
        out = []
        for slab in slabs:
            pos = lt.get_slab_text_position(slab)
            if pos is None:
                continue
            score = abs(pos[1] - self.center_y)
            cur = self.best.get(id(slab))
            if cur is None or score < cur[0]:
                out.append((slab, score))
        return out

    def update(self, slab: lt.Slab, score: float, frame_index: int, image: np.ndarray) -> None:
        self.best[id(slab)] = (score, frame_index, image)

    def pop(self, slab: lt.Slab) -> tuple[int, np.ndarray] | None:
        item = self.best.pop(id(slab), None)
        return None if item is None else (item[1], item[2])
