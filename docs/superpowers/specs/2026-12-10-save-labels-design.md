# `--save-labels`: export model predictions as YOLO-seg training data

## Why
Predictions will be reviewed and corrected later (review app, not built yet), and the corrections feed both retraining and the per-slab CSV. This option produces the raw material: images + YOLO-seg labels, and a table linking every polygon to its tracker ID and slab.

## Approaches
- **Every processed frame at model resolution (chosen):** 640×640 frames exactly as the model saw them, matching the segment_v17 training data.
- Overlay frames only: one image per slab is too few to train on.
- Full-resolution frames: don't match the 640×640 training data.

## Design
- CLI `--save-labels`, `--label-every N` (default 1), `--skip-empty`. Config keys `save_labels`, `label_every`, `label_skip_empty`. Off by default.
- Output `output/<project>/<video>/labels/`:
  - `data.yaml`: nc + the model's class names, in order.
  - `images/<video>_f<videoframe:06d>.jpg`: the 640×640 model-input frame.
  - `labels/<video>_f<videoframe:06d>.txt`: one line per detection, `class x1 y1 x2 y2 ...` normalized to 0–1.
  - `detections.csv`: image, video_frame, processed_frame, line, track_id, class_id, class_name, confidence, slab_id.
- Frame numbers are original-video frame numbers, as in slabs.csv.
- No confidence filter. Empty frames get an empty label file unless `--skip-empty` is set.
- slab_id: the slab the distress is assigned to on that frame, or the slab a joint belongs to; blank if none.
