# `--save-labels` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Optional export of every processed frame (640×640 model input) with YOLO-seg label files and a detections table linking each polygon to its tracker ID and slab.

**Architecture:** New module `pcc_core/labels.py` (mask → polygon, `LabelWriter`). `pipeline.process_video` calls it once per processed frame after `tracker.step`, and finalizes it at the end. Config keys + CLI flags switch it on.

**Tech Stack:** OpenCV (`findContours`, `approxPolyDP`), supervision Detections, PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-save-labels-design.md`

## Global Constraints
- Off by default; normal runs produce exactly the same output as before.
- Image = `fd.roi_frame` (imgsz × imgsz), file stem `<video_stem>_f<video_frame:06d>`.
- Label line: `class_id x1 y1 x2 y2 ...`, coordinates normalized to [0, 1], 6 decimals.
- Class ids/names in the model's order (`model.names`); `data.yaml` has `nc` and `names`.
- No confidence filter.

## Review Focus
1. Mask with several disconnected blobs → one line using the largest contour (YOLO-seg allows one polygon per line).
2. Tiny mask whose contour has < 3 points → skipped, not written as a broken line.
3. Detections without tracker id or mask (e.g. FakeDetector's empty detections) → empty label file, no crash.
4. `--label-every N` with a frame stride → the N counts processed frames; names still use real video frame numbers.
5. A distress present in two slabs' maps → slab_id lists both, `;`-separated.

---

### Task 1: `pcc_core/labels.py`

**Files:** Create `pcc_core/labels.py`; Test `tests/test_labels.py`

**Interfaces — Produces:**
- `mask_to_polygon(mask: np.ndarray) -> np.ndarray | None` — largest external contour, `approxPolyDP(eps=1.0)`, shape (N, 2) in pixels; None if N < 3.
- `polygon_line(class_id: int, poly: np.ndarray, w: int, h: int) -> str`
- `slab_lookup(slabs) -> dict[tuple[int, str] | int, list[int]]` — `(tracker_id, class_name)` from each active slab's `distress_map`, and joint tracker ids (`left/right/top/bottom_jt_id`) → slab ids.
- `class LabelWriter(root: Path, video_stem: str, every: int = 1, skip_empty: bool = False)` with `write(fd, processed: int, video_frame: int, slabs) -> None` and `close(names: dict[int, str] | None) -> None` (writes `detections.csv`, `data.yaml`).

- [ ] Tests: `test_mask_to_polygon_square` (rectangle mask → ≥4 points inside its bounds), `test_mask_two_blobs_uses_largest`, `test_tiny_mask_skipped`, `test_polygon_line_normalized` (all coords in [0, 1], starts with class id), `test_writer_outputs` (two detections, one with a slab → files, csv rows with slab_id, `data.yaml` names), `test_writer_every_and_skip_empty`.
- [ ] Implement; tests pass.

### Task 2: config, pipeline, CLI wiring

**Files:** Modify `pcc_core/config.py`, `configs/default.yaml`, `pcc_core/pipeline.py`, `pcc_core/cli.py`; Test `tests/test_pipeline.py`

- [ ] Config fields `save_labels: bool = False`, `label_every: int = 1` (validated ≥ 1), `label_skip_empty: bool = False`; documented in `default.yaml`.
- [ ] Pipeline: `LabelWriter(out_dir/'labels', video.stem, ...)` when `cfg.save_labels`; `write(fd, processed, video_frame, tracker.active_slabs())` after `tracker.step`; `close(names)` with `detector.model.names` if present; `run.json` gets `labels_written`.
- [ ] CLI: `--save-labels`, `--label-every N`, `--skip-empty`.
- [ ] Test `test_save_labels_writes_one_image_per_processed_frame` (31 frames, stride 3 → 11 images/labels, `data.yaml`, `detections.csv`); existing tests still pass; `--help` shows the flags.
- [ ] Real run on `GX010225_cropped.mp4` and visual check of a few label files drawn back on their images.
- [ ] Update `implement/mtc-pcc-ai-deploy-plan.md` "How to run".
