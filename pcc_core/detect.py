"""YOLO segmentation + ByteTrack for one video (preprocessing identical to v7 main/callback)."""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import supervision as sv

from .config import PipelineConfig
from .legacy_tracking import extract_distress_data


def empty_detection_data() -> dict:
    return {
        'Longitudinal_joint-Left': {'centroids': [], 'masks': [], 'masks_coords': [], 'ids': [], 'lookup': dict()},
        'Longitudinal_joint-Right': {'centroids': [], 'masks': [], 'masks_coords': [], 'ids': [], 'lookup': dict()},
        'Transverse_joint': [],
        'distress': [],
    }


def preprocess(frame: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, int]:
    """Video frame -> (imgsz x imgsz model input, pre_resize height): resize, drop the hood rows, resize."""
    frame = cv2.resize(frame, (cfg.pre_resize, cfg.pre_resize))
    height = frame.shape[0]
    frame = frame[:cfg.roi_y_limit, :]
    frame = cv2.resize(src=frame, dsize=(cfg.imgsz, cfg.imgsz))
    return frame, height


@dataclass
class FrameDetections:
    roi_frame: np.ndarray        # imgsz x imgsz BGR image the model saw
    detections: sv.Detections    # with tracker ids
    data: dict                   # joints / distresses sorted by extract_distress_data
    labels: list[str]
    height: int                  # frame height passed to match_jts_filter (v7: pre_resize)


class Detector:
    def __init__(self, cfg: PipelineConfig, fps: float, model=None, device: str | int | None = None):
        if model is None:
            from ultralytics import YOLO
            model = YOLO(str(cfg.weights_path()))
        self.model = model
        self.cfg = cfg
        self.device = device
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)  # sv.ByteTrack deprecation notice
            self.tracker = sv.ByteTrack(frame_rate=max(1, int(fps / cfg.frame_stride)), **asdict(cfg.tracker))

    def preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        return preprocess(frame, self.cfg)

    def __call__(self, frame: np.ndarray, frame_index: int) -> FrameDetections:
        roi, height = self.preprocess(frame)
        kwargs = dict(source=roi, agnostic_nms=self.cfg.agnostic_nms, imgsz=self.cfg.imgsz, verbose=False)
        if self.device is not None:
            kwargs['device'] = self.device
        results = self.model.predict(**kwargs)[0]
        detections = sv.Detections.from_ultralytics(ultralytics_results=results)
        detections = self.tracker.update_with_detections(detections=detections)
        data = empty_detection_data()
        labels = extract_distress_data(detections=detections, comb_lists=data, frame_index=frame_index, model=self.model)
        return FrameDetections(roi, detections, data, labels, height)
