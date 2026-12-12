"""Export model predictions as YOLO-seg training data (images/ + labels/ + data.yaml + detections.csv).

Images are the imgsz x imgsz frames exactly as the model saw them, so polygons line up with the
training data format. detections.csv links each label line to its tracker id and slab, for review.
"""
from __future__ import annotations

import csv
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

log = logging.getLogger(__name__)

DETECTION_COLUMNS = ['image', 'video_frame', 'processed_frame', 'line', 'track_id', 'class_id', 'class_name',
                     'confidence', 'slab_id']


def mask_to_polygon(mask: np.ndarray) -> np.ndarray | None:
    """Largest external contour of a boolean mask as an (N, 2) array of x, y pixels; None if < 3 points."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
    return c if len(c) >= 3 else None


def polygon_line(class_id: int, poly: np.ndarray, w: int, h: int) -> str:
    xy = np.clip(poly.astype(float) / [w, h], 0.0, 1.0)
    return f"{int(class_id)} " + ' '.join(f'{v:.6f}' for v in xy.reshape(-1))


def slab_lookup(slabs) -> dict:
    """(distress tracker id, class name) and joint tracker id -> ids of active slabs holding them."""
    out: dict = {}
    for s in slabs:
        if s.status != 'active':
            continue
        keys = list(s.distress_map)
        keys += [j for j in (s.left_jt_id, s.right_jt_id, s.top_jt_id, s.bottom_jt_id) if j is not None]
        for k in keys:
            ids = out.setdefault(k, [])
            if s.slab_id not in ids:
                ids.append(s.slab_id)
    return out


class LabelWriter:
    def __init__(self, root: str | Path, video_stem: str, every: int = 1, skip_empty: bool = False):
        self.root, self.stem, self.every, self.skip_empty = Path(root), video_stem, max(1, int(every)), skip_empty
        if self.root.exists():   # a re-run replaces the previous export instead of mixing old and new frames
            log.warning("Replacing previous label export in %s", self.root)
            shutil.rmtree(self.root)
        (self.root / 'images').mkdir(parents=True, exist_ok=True)
        (self.root / 'labels').mkdir(parents=True, exist_ok=True)
        self._csv_tmp = self.root / 'detections.csv.tmp'
        self._csv_f = open(self._csv_tmp, 'w', newline='', encoding='utf-8')
        self._csv = csv.DictWriter(self._csv_f, fieldnames=DETECTION_COLUMNS)
        self._csv.writeheader()
        self.seen_names: dict[int, str] = {}
        self.images_written = 0

    def write(self, fd, processed: int, video_frame: int, slabs) -> None:
        if processed % self.every:
            return
        det = fd.detections
        h, w = fd.roi_frame.shape[:2]
        names = det.data.get('class_name') if det.data else None
        lookup = slab_lookup(slabs)
        lines, rows = [], []
        if len(det) and det.mask is not None and det.class_id is not None:
            for i in range(len(det)):
                poly = mask_to_polygon(det.mask[i])
                if poly is None:
                    continue
                cid = int(det.class_id[i])
                name = str(names[i]) if names is not None else str(cid)
                self.seen_names.setdefault(cid, name)
                tid = None if det.tracker_id is None else int(det.tracker_id[i])
                slab_ids = lookup.get((tid, name)) or lookup.get(tid) or []
                rows.append({'line': len(lines), 'track_id': '' if tid is None else tid, 'class_id': cid,
                             'class_name': name,
                             'confidence': '' if det.confidence is None else f'{float(det.confidence[i]):.4f}',
                             'slab_id': ';'.join(str(s) for s in slab_ids if s is not None)})
                lines.append(polygon_line(cid, poly, w, h))
        if not lines and self.skip_empty:
            return
        name = f'{self.stem}_f{video_frame:06d}'
        cv2.imwrite(str(self.root / 'images' / f'{name}.jpg'), fd.roi_frame)
        (self.root / 'labels' / f'{name}.txt').write_text(''.join(l + '\n' for l in lines))
        for r in rows:
            self._csv.writerow({'image': f'images/{name}.jpg', 'video_frame': video_frame,
                                'processed_frame': processed, **r})
        self.images_written += 1

    def close(self, names: dict[int, str] | None = None) -> None:
        self._csv_f.close()
        self._csv_tmp.replace(self.root / 'detections.csv')
        names = {int(k): str(v) for k, v in (names or self.seen_names).items()}
        data = {'path': '.', 'train': 'images', 'val': 'images',
                'nc': (max(names) + 1) if names else 0, 'names': dict(sorted(names.items()))}
        (self.root / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
