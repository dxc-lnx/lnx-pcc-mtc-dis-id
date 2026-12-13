"""Process one video into a per-slab distress-count CSV."""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import cv2

from . import legacy_tracking as lt
from .config import DISTRESS_COLUMNS, SLAB_COLUMNS, PipelineConfig
from .counting import count_slab_distresses, divided_slab_columns, shattered_counts
from .gps import GpsTrack, load_track
from .joint_run import (GPS_CSV, JointRecorder, render_slab_overlays, write_frame_csvs, write_gps_csv,
                        write_joint_csvs)
from .labels import LabelWriter
from .overlay import Annotator, BestFrameKeeper, display_size, write_jpeg
from .tracking import SlabTracker

log = logging.getLogger(__name__)

CSV_NAME = 'slabs.csv'
CSV_COLUMNS = (['video', 'slab_id', 'entrance_frame', 'exit_frame', 'entrance_time_s', 'exit_time_s',
                'entry_lat', 'entry_lon', 'exit_lat', 'exit_lon']
               + SLAB_COLUMNS + ['overlay_image'])
ESC_KEY = 27


def _fmt_coord(v):
    return '' if v is None else f'{v:.7f}'


class _CsvRows:
    def __init__(self, video_name: str, fps: float, cfg: PipelineConfig, track: GpsTrack):
        self.video_name, self.fps, self.cfg, self.track = video_name, fps, cfg, track
        self.rows: list[dict] = []

    def to_video_frame(self, processed_index: int | None) -> int | None:
        return None if processed_index is None else processed_index * self.cfg.frame_stride

    def add(self, slab: lt.Slab, overlay_rel: str) -> None:
        self.add_values(slab.slab_id, slab.entry_frame, slab.exit_frame, slab.distresses, overlay_rel)

    def add_values(self, slab_id, entry_frame, exit_frame, distresses: list[dict], overlay_rel: str) -> None:
        """One slabs.csv row; entry/exit are processed-frame indices."""
        f_in, f_out = self.to_video_frame(entry_frame), self.to_video_frame(exit_frame)
        t_in = None if f_in is None else f_in / self.fps
        t_out = None if f_out is None else f_out / self.fps
        p_in = self.track.at(t_in) if t_in is not None else None
        p_out = self.track.at(t_out) if t_out is not None else None
        row = {
            'video': self.video_name, 'slab_id': slab_id,
            'entrance_frame': f_in, 'exit_frame': f_out,
            'entrance_time_s': '' if t_in is None else f'{t_in:.3f}',
            'exit_time_s': '' if t_out is None else f'{t_out:.3f}',
            'entry_lat': _fmt_coord(p_in[0] if p_in else None), 'entry_lon': _fmt_coord(p_in[1] if p_in else None),
            'exit_lat': _fmt_coord(p_out[0] if p_out else None), 'exit_lon': _fmt_coord(p_out[1] if p_out else None),
            'overlay_image': overlay_rel,
        }
        counts = count_slab_distresses(distresses, self.cfg)
        extra = set(counts) - set(DISTRESS_COLUMNS)
        if extra:
            log.warning("Slab %s has classes outside the CSV columns: %s", slab_id, sorted(extra))
        row.update({k: counts.get(k, 0) for k in DISTRESS_COLUMNS})
        row.update(divided_slab_columns(counts))
        shattered_counts(row)      # a Divided_slab-M/H slab counts no other distress (Piece kept)
        self.rows.append(row)

    def write(self, path: Path) -> None:
        def key(r):
            return (r['slab_id'] is None, r['slab_id'] if r['slab_id'] is not None else 0, r['entrance_frame'] or 0)
        tmp = path.with_suffix('.csv.tmp')
        with open(tmp, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            w.writeheader()
            for r in sorted(self.rows, key=key):
                w.writerow(r)
        tmp.replace(path)   # slabs.csv only appears once the video is fully processed


def process_video(video: str | Path, out_dir: str | Path, cfg: PipelineConfig, *, device=None,
                  gps_source: str | Path | None = None, show: bool = False, save_video: bool = False,
                  detector=None) -> Path:
    """Run detection + slab tracking on one video; write <out_dir>/slabs.csv (and overlays). Returns the CSV path."""
    from .detect import Detector  # imported here so tests can inject a detector without loading YOLO

    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 1000:
        log.warning("Video %s reports an invalid frame rate (%r); assuming 30 fps", video.name, fps)
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w, orig_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log.info("Video %s: %d frames @ %.3f fps, %dx%d", video.name, total, fps, orig_w, orig_h)
    base_cfg, cfg = cfg, cfg.for_video(fps)   # integer stride + thresholds scaled to this frame rate

    track = load_track(video, gps_source)
    log.info("GPS: %d samples from %s", len(track), track.source or '-')
    detector = detector or Detector(cfg, fps, device=device)
    joint_mode = cfg.slab_mode == 'joints'
    tracker = None if joint_mode else SlabTracker(cfg)
    recorder = JointRecorder(keep_polygons=cfg.save_overlays) if joint_mode else None
    rows = _CsvRows(video.name, fps, cfg, track)
    need_annot = show or save_video or cfg.save_overlays
    annotator = Annotator() if need_annot else None
    keeper = BestFrameKeeper(center_y=cfg.imgsz / 2) if cfg.save_overlays and not joint_mode else None
    disp_w, disp_h = display_size(cfg, orig_w, orig_h)
    writer = None
    if save_video:
        writer = cv2.VideoWriter(str(out_dir / f'{video.stem}_annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps / cfg.frame_stride, (disp_w, disp_h))
    slab_dir = out_dir / 'slabs'
    labels = LabelWriter(out_dir / 'labels', video.stem, cfg.label_every, cfg.label_skip_empty) \
        if cfg.save_labels else None

    def finish(slab: lt.Slab) -> None:
        rel = ''
        if keeper is not None:
            best = keeper.pop(slab)
            if best is not None:
                frame_idx, img = best
                name = f"slab_{slab.slab_id:04d}.jpg" if slab.slab_id is not None else f"slab_none_{frame_idx}.jpg"
                t = rows.to_video_frame(frame_idx) / fps
                write_jpeg(slab_dir / name, cv2.resize(img, (disp_w, disp_h)), track.at(t) if len(track) else None)
                rel = f'slabs/{name}'
        rows.add(slab, rel)

    t0 = time.time()
    processed = -1
    video_frame = -1
    stopped = False
    while True:
        video_frame += 1
        if video_frame % cfg.frame_stride:
            # skipped frame (e.g. 3 of every 4 at 120 fps): advance without converting the image
            if not cap.grab() and video_frame >= total:
                break
            continue
        ok, frame = cap.read()
        if not ok:
            if video_frame >= total:
                break
            continue   # v7 skipped unreadable frames
        processed = video_frame // cfg.frame_stride
        fd = detector(frame, processed)
        if joint_mode:
            recorder.add(fd, processed)
        else:
            for slab in tracker.step(fd, processed):
                finish(slab)
        if labels is not None:
            labels.write(fd, processed, video_frame, [] if joint_mode else tracker.active_slabs())

        if need_annot and (show or save_video or not joint_mode):
            active = [] if joint_mode else tracker.active_slabs()
            wanted = keeper.wants(active) if keeper is not None else []
            if show or save_video or wanted:
                img = annotator(fd.roi_frame, fd.detections, fd.labels, active, rows.to_video_frame(processed))
                for slab, score in wanted:
                    keeper.update(slab, score, processed, img)
                if writer is not None:
                    writer.write(cv2.resize(img, (disp_w, disp_h)))
                if show:
                    cv2.imshow('pcc_core', cv2.resize(img, (disp_w, disp_h)))
                    if (cv2.waitKey(1) & 0xFF) == ESC_KEY:
                        stopped = True
                        break
        if processed and processed % 500 == 0:
            log.info("frame %d/%d (%.1f fps)", video_frame, total, processed / max(1e-6, time.time() - t0))
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    if joint_mode:
        result = recorder.finish(cfg)
        log.info("Joints: %d (fragments: %d), slabs: %d", len(result.joints), len(result.fragments), len(result.slabs))
        images = render_slab_overlays(video, out_dir, cfg, result, fps, track, (disp_w, disp_h)) \
            if cfg.save_overlays else {}
        for s in result.slabs:
            rows.add_values(s.slab_id, s.entrance_frame, s.exit_frame, result.distresses[s.slab_id],
                            images.get(s.slab_id, ''))
        write_joint_csvs(out_dir, result, cfg.frame_stride)
        write_frame_csvs(out_dir, recorder, cfg.frame_stride)
        write_gps_csv(out_dir / GPS_CSV, processed + 1, cfg.frame_stride, fps, track)
    elif cfg.flush_active_at_end and processed >= 0:
        flushed = tracker.flush(processed)
        log.info("End of video: %d active slab(s) written", len(flushed))
        for slab in flushed:
            finish(slab)

    if labels is not None:
        model_names = getattr(getattr(detector, 'model', None), 'names', None)
        labels.close(dict(model_names) if model_names else None)
        log.info("Wrote %d label images to %s", labels.images_written, labels.root)

    csv_path = out_dir / CSV_NAME
    rows.write(csv_path)
    meta = {
        'video': str(video), 'frames': total, 'fps': fps, 'frame_stride': cfg.frame_stride,
        'processed_fps': fps / cfg.frame_stride, 'processed_frames': processed + 1,
        'stopped_early': stopped, 'slab_mode': cfg.slab_mode, 'slabs': len(rows.rows), 'gps_source': track.source, 'gps_samples': len(track),
        'labels_written': labels.images_written if labels is not None else None,
        'seconds': round(time.time() - t0, 1), 'config': base_cfg.to_dict(), 'resolved_config': cfg.to_dict(),
    }
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    log.info("Wrote %d slabs to %s in %.1fs", len(rows.rows), csv_path, meta['seconds'])
    return csv_path
