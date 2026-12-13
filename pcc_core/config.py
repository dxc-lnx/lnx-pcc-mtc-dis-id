"""Pipeline configuration (defaults match record_distresses_v7_yolo.py)."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import yaml

DISTRESS_COLUMNS = [
    'Corner_break-H', 'Corner_break-L', 'Corner_break-M',
    'Linear_cracking-H', 'Linear_cracking-L', 'Linear_cracking-M',
    'Patch-H', 'Patch-L', 'Patch-M', 'Piece',
    'Scaling-H', 'Scaling-L', 'Scaling-M',
    'Spalling-H', 'Spalling-L', 'Spalling-M',
]
# Divided slab severity, computed per slab from the counts above (counting.divided_slab_level), not detected.
DIVIDED_COLUMNS = ['Divided_slab-H', 'Divided_slab-L', 'Divided_slab-M']
# The per-slab count columns of slabs.csv, in order.
SLAB_COLUMNS = DISTRESS_COLUMNS[:3] + DIVIDED_COLUMNS + DISTRESS_COLUMNS[3:]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / 'configs' / 'default.yaml'


@dataclass
class TrackerConfig:
    track_activation_threshold: float = 0.5
    minimum_consecutive_frames: int = 1
    lost_track_buffer: int = 200
    minimum_matching_threshold: float = 0.9


@dataclass
class PipelineConfig:
    weights: str = 'segment_runs/train-61_20260402/weights/best.pt'
    # Frame preprocessing (v7: resize full frame to 640x640, crop rows [:roi_y_limit], resize to imgsz)
    pre_resize: int = 640
    roi_y_limit: int = 580
    imgsz: int = 640
    agnostic_nms: bool = True
    # Frame rate handling. Videos may be 30, 60, 120 fps, ...
    # frame_stride 'auto' -> process every round(video_fps / target_fps)-th frame.
    frame_stride: int | str = 'auto'
    target_fps: float = 30.0
    # Frame-count thresholds below are defined at reference_fps and scaled to the processed rate
    # (processed_fps / reference_fps), so they mean the same time span at any frame rate.
    reference_fps: float = 30.0
    # Slab / joint / distress lifetimes, in frames at reference_fps
    max_misses: int = 15
    max_jt_misses: int = 8
    max_distress_misses: int = 7
    # Per-slab distress counting (v7 generate_slab_row)
    similar_x_limit_px: int = 20
    similar_y_limit_px: int = 20
    min_num_frames_for_distress: int = 7
    # Slab division: 'joints' = slab between two consecutive transverse joints (joints.py);
    # 'tracker' = the v7 slab tracker (legacy_tracking.py)
    slab_mode: str = 'joints'
    min_joint_frames: int = 7              # joint tracks seen on <= this many frames are fragments
    # Behaviour switches. Defaults are the fixed behaviour; set both to reproduce v7 exactly.
    legacy_dedupe_y_bug: bool = False      # v7 compared y against x when de-duplicating
    flush_active_at_end: bool = True       # v7 dropped slabs still active at end of video
    # Outputs
    save_overlays: bool = True
    overlay_width: int = 1280
    save_labels: bool = False              # export model-input frames + YOLO-seg labels to <video>/labels/
    label_every: int = 1                   # with save_labels: keep every Nth processed frame
    label_skip_empty: bool = False         # with save_labels: skip frames with no detections
    tracker: TrackerConfig = field(default_factory=TrackerConfig)

    # Thresholds that count frames and therefore scale with the processed frame rate
    FRAME_THRESHOLDS = ('max_misses', 'max_jt_misses', 'max_distress_misses', 'min_num_frames_for_distress',
                        'min_joint_frames')

    def stride_for(self, video_fps: float) -> int:
        if self.frame_stride == 'auto':
            return max(1, int(round(video_fps / self.target_fps)))
        return int(self.frame_stride)

    def for_video(self, video_fps: float) -> 'PipelineConfig':
        """Copy with an integer frame_stride and frame-count thresholds scaled to this video's processed rate."""
        stride = self.stride_for(video_fps)
        scale = (video_fps / stride) / self.reference_fps
        scaled = {k: max(1, int(round(getattr(self, k) * scale))) for k in self.FRAME_THRESHOLDS}
        out = replace(self, frame_stride=stride, **scaled)
        logging.getLogger(__name__).info(
            "Frame rate %.3f fps -> stride %d (processed %.3f fps), thresholds x%.3f: %s",
            video_fps, stride, video_fps / stride, scale, scaled)
        return out

    def weights_path(self) -> Path:
        p = Path(self.weights)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> PipelineConfig:
    """Load YAML config (default: configs/default.yaml), then apply non-None keyword overrides."""
    data: dict = {}
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text()) or {}
    elif path:
        raise FileNotFoundError(cfg_path)
    known = {f.name for f in fields(PipelineConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys in {cfg_path}: {sorted(unknown)}")
    tracker = TrackerConfig(**(data.pop('tracker', None) or {}))
    cfg = PipelineConfig(**data, tracker=tracker)
    for key, value in overrides.items():
        if value is not None:
            if key not in known:
                raise ValueError(f"Unknown config override: {key}")
            setattr(cfg, key, value)
    if cfg.frame_stride != 'auto':
        try:
            cfg.frame_stride = int(cfg.frame_stride)
        except (TypeError, ValueError):
            raise ValueError(f"frame_stride must be 'auto' or an integer >= 1, got {cfg.frame_stride!r}") from None
        if cfg.frame_stride < 1:
            raise ValueError("frame_stride must be 'auto' or an integer >= 1")
    if int(cfg.label_every) < 1:
        raise ValueError("label_every must be an integer >= 1")
    cfg.label_every = int(cfg.label_every)
    if cfg.slab_mode not in ('joints', 'tracker'):
        raise ValueError(f"slab_mode must be 'joints' or 'tracker', got {cfg.slab_mode!r}")
    if cfg.target_fps <= 0 or cfg.reference_fps <= 0:
        raise ValueError("target_fps and reference_fps must be > 0")
    return cfg
