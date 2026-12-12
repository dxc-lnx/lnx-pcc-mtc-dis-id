# PCC Distress Processing App: video → per-slab CSV

**Status (2026-12-11):** Steps 1–5 are built and verified. Frame-rate independence, the `--save-labels` training-data export, and client deliverables (`generate-pcc-deliverables.py`: bundle + Google Earth KML/KMZ, see pcc_core/README.md §4b) have been added. **2026-12-12:** slabs are now divided by transverse joints (`slab_mode: joints`, default; `joints.csv`, `joint_frames.csv`, `gps.csv`), see pcc_core/README.md §3; the v7 tracker stays available as `--slab-mode tracker`. The user confirmed the joints on the test clip. **2026-12-12:** PCC Review app built (`cpp/review_app/`, Windows/macOS; Linux for development): slab-by-slab review with joint editing, count corrections, SAM and Polygon Delete; deliverables ship reviewed slabs (pcc_core/README.md §4a). The lane filter now uses the lane edges at each distress's height (counts change). Next: build and try the app on a Windows PC and a MacBook.

## How to run
Run from the project root after `make build`. The user guide is [pcc_core/README.md](../pcc_core/README.md). `./pcc` is a shortcut for `venv/bin/python -m pcc_core`, so `./pcc run -i <video or folder>` works too. `--project` names the output folder `output/<project>/` and defaults to the input folder's name. `--pattern '*_cropped.mp4'` filters folder files, and `-n` / `--dry-run` lists what would run.

**One video:**
```bash
venv/bin/python -m pcc_core run --input data/Alameda2025-11-02/GX010225_cropped.mp4 --project test --gpus 0,1 --save-video
# or
make process INPUT=data/Alameda2025-11-02/GX010225_cropped.mp4 PROJECT=test
```
Results: `output/test/GX010225_cropped/slabs.csv`, plus overlay images in `slabs/`, `process.log` and `run.json` in the same folder.

**All videos in a directory** (subfolders included; `.mp4 .mov .mkv .avi .flv .wmv .mpeg`, any case):
```bash
venv/bin/python -m pcc_core run --input data/Alameda2025-11-02 --project Alameda2025-11-02 --gpus 0,1 --jobs-per-gpu 2 
# or
make process INPUT=data/Alameda2025-11-02 PROJECT=Alameda2025-11-02 GPUS=0,1
```
Results: one folder per video under `output/Alameda2025-11-02/`, plus the combined `output/Alameda2025-11-02/all_slabs.csv`.

**Export images and labels** (for review and retraining): add `--save-labels` to either command.
```bash
venv/bin/python -m pcc_core run --input data/Alameda2025-11-02/GX010225_cropped.mp4 --project test --save-labels
make process INPUT=data/Alameda2025-11-02 PROJECT=Alameda2025-11-02 GPUS=0,1 ARGS="--save-labels"
```
Each video folder then also gets `labels/`:
- `images/<video>_f<frame>.jpg`: every processed frame at 640×640, exactly as the model saw it (the same size as the segment_v17 training images). `<frame>` is the original video frame number.
- `labels/<video>_f<frame>.txt`: YOLO-seg polygons, one line per detection (`class x1 y1 x2 y2 ...`, normalized). Frames with no detections get an empty file, which YOLO uses as background.
- `data.yaml`: the model's 19 class names in training order.
- `detections.csv`: one row per label line, with image, video_frame, processed_frame, line, track_id, class_id, class_name, confidence and slab_id. A joint shared by two slabs, or a distress the tracker attached to more than one slab, lists them all (e.g. `3;4`).

`--label-every N` keeps every Nth processed frame; `--skip-empty` drops frames with no detections. GX010225_cropped gives 654 images and 9,618 labels. A re-run of a video replaces its `labels/` folder, so keep corrected labels somewhere else. Videos already processed without labels are re-run automatically when `--save-labels` is added.

Notes:
- **Originals and cropped copies:** a directory run picks up every video file. If a folder holds both `GX010225.MP4` and `GX010225_cropped.mp4`, both are processed. To run only some of them, list the files: `--input data/x/*_cropped.mp4`. `--input` takes several files or directories.
- **Re-runs:** videos that already have a `slabs.csv` are skipped, so an interrupted batch can be restarted with the same command. Add `--force` to reprocess them.
- **GPUs:** `--gpus 0,1` uses both GPUs, and `--jobs-per-gpu 2` runs two videos at once on each. `--gpus cpu` runs without a GPU (slow).
- **Other options:** `--frame-stride auto|N`, `--target-fps`, `--weights`, `--config`, `--no-overlays`, `--save-video`, `--show`, `--gps-source`, `--email`. With `make`, pass them through `ARGS`, e.g. `make process INPUT=... PROJECT=... ARGS="--force --no-overlays"`.
- `venv/bin/python -m pcc_core run --help` lists every option.

## Context
The user wants their own processing app that turns PCC survey videos (GoPro, recorded at 30–120 fps, with embedded GPS) into a **CSV with one row per slab, giving the number of each MTC distress/severity on that slab**. These are out of scope for now:
- StreetSaver import
- sections and sample units
- the web platform and review UI

The app is a reusable Python package so a later web platform can call it. It does not use `image_pro_sh_v3.py`.

The detection and slab-tracking logic came from the research code in [record_distresses_v7_yolo.py](../record_distresses_v7_yolo.py). That script:
- has hardcoded video and weights paths,
- calls `cv2.imshow` and pauses 200 ms (`waitKey`) on every frame,
- asks for the video interactively with `input()`,
- counts all thresholds in frames, so it only behaves as intended at about 30 fps.

It also has bugs that change the CSV. Each one is fixed in `pcc_core` and can be switched back in the config:
1. A slab's row is only written when the slab retires. Slabs still in view when the video ends are lost. Fixed with `flush_active_at_end: true`.
2. In the duplicate check in `generate_slab_row`, `dist_y_px = |cur_y - rem_x|` compares y against x, so distresses are de-duplicated wrongly. Fixed with `legacy_dedupe_y_bug: false`.
3. The notebook's KML GPS route (`exiftool -p kml.fmt`) keeps only the last sample of each 1 s block, plus a rounded header point, which shifts positions by about 1 s. Replaced by reading the raw GPMF samples (see `gps.py`).

## CSV output (per video: `output/<project>/<video_stem>/slabs.csv`, plus a combined `output/<project>/all_slabs.csv`)
Columns:
- `video`, `slab_id`
- `entrance_frame`, `exit_frame`: frame numbers in the original video, whatever its frame rate or stride
- `entrance_time_s`, `exit_time_s`: seconds from the start of the video
- `entry_lat`, `entry_lon`, `exit_lat`, `exit_lon`
- 16 count columns: Corner_break-L/M/H, Linear_cracking-L/M/H, Patch-L/M/H, Piece, Scaling-L/M/H, Spalling-L/M/H
- `overlay_image` (relative path; in `all_slabs.csv` it is prefixed with the video folder)

Rows are sorted by slab_id.

Each video folder also has:
- `slabs/slab_XXXX.jpg`: overlay images with GPS EXIF
- `process.log`
- `run.json`: frames, fps, frame_stride, processed_fps, GPS source and sample count, run time, the config as given, and the config after frame-rate scaling (`resolved_config`)

## Layout: package `pcc_core/` at the project root
| Module | Contents | Source reused |
|---|---|---|
| `config.py` | `PipelineConfig` dataclass loaded from [configs/default.yaml](../configs/default.yaml): weights, ROI crop (`roi_y_limit=580`), imgsz 640, agnostic NMS, `frame_stride` / `target_fps` / `reference_fps`, `max_misses` / `max_jt_misses` / `max_distress_misses`, dedupe limits, `min_num_frames_for_distress`, the two bug-fix switches, overlay settings, ByteTrack params. Unknown keys and invalid values are rejected. `for_video(fps)` picks the stride and scales the frame thresholds for one video | v7 constants, `get_annotators` |
| `gps.py` | Reads GoPro GPMF GPS with `exiftool -ee3 -n -j -G3` and gives each of the ~10 Hz samples its own time (SampleTime + position within the block). Drops (0, 0) fixes. `GpsTrack.at(t)` interpolates linearly and clamps at the ends. Cropped videos lose GPMF, so `<name>_cropped.mp4` falls back to the original `<name>.MP4` beside it; `--gps-source` overrides | replaces notebook `get_gps_coords` and `kml.fmt` |
| `detect.py` | `Detector`: preprocess (resize 640, crop rows above 580, resize to imgsz), YOLO predict, ByteTrack update (its `frame_rate` is set to the processed fps), then sorts detections into joints and distresses | v7 `get_annotators`, `extract_distress_data` |
| `legacy_tracking.py` | Verbatim copy of v7's `Slab` class, joint/slab association, `assign_distresses`, `new_distress`, `retire_distresses` and helpers, so tracking behaves exactly as in v7 | v7 lines 31–101, 110–1118, 1217–1487 |
| `tracking.py` | `SlabTracker.step(fd, frame_index) -> retired slabs`, `flush()`, `active_slabs()`: the v7 per-frame callback with drawing removed | v7 `callback` |
| `counting.py` | `count_slab_distresses`: dedupes and counts distresses for each slab, with the y-distance fix | v7 `generate_slab_row` |
| `labels.py` | `LabelWriter`: with `--save-labels`, writes each processed 640×640 frame, its YOLO-seg label file, `data.yaml` and `detections.csv` (track id and slab for every label line) to `<video>/labels/` | new |
| `overlay.py` | `Annotator` (masks, labels, slab labels, frame number), `BestFrameKeeper` (keeps the frame where each slab is closest to the image center), `write_jpeg` with GPS EXIF | supervision annotators; notebook `_write_frame_jpeg`, `_build_gps_exif_bytes` |
| `pipeline.py` | `process_video(video, out_dir, cfg, ...) -> Path`: reads frames, applies the stride, runs detect → track → count, flushes active slabs at the end, writes `slabs.csv` (atomically), overlays and `run.json` | v7 `main` + `callback` |
| `cli.py` / `__main__.py` | `python -m pcc_core run --input <dirs or files> --project <name> [--config] [--weights] [--frame-stride auto\|N] [--target-fps] [--gpus 0,1\|cpu] [--jobs-per-gpu N] [--no-overlays] [--save-video] [--show] [--gps-source] [--force] [--email]` | replaces `run_para_video_pro.sh` |

Batch runner details (in `cli.py`):
- Recursively finds video files and runs them in a process pool, with each worker pinned to one GPU through `CUDA_VISIBLE_DEVICES` (this server has 2× RTX 6000 Ada). On WSL, `nvidia-smi` lists every process on both GPUs; GPU memory use confirms each worker stays on its own GPU.
- Skips videos whose `slabs.csv` already exists unless `--force` is given.
- Writes one log file per video.
- Merges the per-video results into `all_slabs.csv`.
- `--email` sends a completion email using [util/email_notification.py](../util/email_notification.py).
- `--show` turns on the live debug window, without the per-frame pause. `--save-video` writes an annotated MP4 for checking the tracking.

`record_distresses_v7_yolo.py` stays untouched as the reference.

## Frame rate
The frame rate is read from each video, not fixed. 29.97, 30, 59.94, 60, 119.88 and 120 fps footage all give the same results in time.

- **Frame stride:** `frame_stride: auto` (default) processes every Nth frame, where N = round(fps / `target_fps`) and `target_fps` defaults to 30. So 120 fps → every 4th frame, 60 fps → every 2nd, 30 fps → every frame. An integer forces a fixed stride.
- **Thresholds in time:** `max_misses` (15), `max_jt_misses` (8), `max_distress_misses` (7) and `min_num_frames_for_distress` (7) are defined at `reference_fps` (30) and scaled by processed_fps / 30. With the auto stride they stay the same. With `--frame-stride 1` on a 120 fps video they become 60 / 32 / 28 / 28 frames, the same durations.
- **ByteTrack** gets the processed frame rate, so its lost-track buffer also scales.
- **Speed:** skipped frames are only grabbed, not decoded, which cut a 120 fps test run from 122 s to 93 s with identical results.
- **Bad metadata:** an fps of 0 or above 1000 falls back to 30 with a warning.

## Steps
1. ✅ Baseline: [tests/baseline/run_v7_baseline.py](../tests/baseline/run_v7_baseline.py) runs v7 headless on `data/Alameda2025-11-02/GX010225_cropped.mp4` and saved `tests/baseline/GX010225_cropped_v7.csv` (13 slabs).
2. ✅ `pcc_core/` (config, gps, detect, legacy_tracking, tracking, counting, pipeline), ported faithfully, with `configs/default.yaml` pointing at `segment_runs/train-61_20260402/weights/best.pt`.
3. ✅ Overlays, the CSV writer with the new columns, and the end-of-video flush.
4. ✅ CLI and batch runner (multi-GPU, resume, combined CSV, email).
5. ✅ Tests and `makefile` targets: `make build` (venv), `make test`, `make test-slow`, `make process INPUT=... PROJECT=... [GPUS=0,1] [ARGS=...]`.
6. ✅ Frame-rate independence (auto stride, scaled thresholds, `--frame-stride`, `--target-fps`).
7. ✅ Training-data export: `--save-labels`, `--label-every`, `--skip-empty` (design: `docs/superpowers/specs/2026-12-10-save-labels-design.md`).

## Environment
`requirements.txt` pins torch 2.7.0+cu126, torchvision 0.22.0+cu126, ultralytics 8.4.37, supervision 0.30.9 (`sv.ByteTrack` was removed in 0.31+) and shapely 2.1.2. TensorFlow was removed; no code uses it. `make build` creates `venv/`.

## Verification
- `make test` (43 fast tests, including `test_cli` for the default project name, `--pattern` and `--dry-run`):
  - `test_gps`: GPMF parsing, per-sample timing, (0, 0) drops, interpolation and clamping, cropped → original fallback.
  - `test_counting`: duplicate and nearby distresses give the expected counts, including the y-bug fix.
  - `test_pipeline`: a fake detector shows that slabs still active at the end are written, that legacy mode drops them as v7 did, and that frame numbers are correct with a stride.
  - `test_frame_rate`: auto strides for 24–120 fps, unchanged thresholds at 30 fps, scaled thresholds at 120 fps with stride 1, invalid strides rejected, and a 120 fps clip reporting the right frame numbers and seconds.
  - `test_labels`: mask → polygon (largest blob, tiny masks skipped), normalized label lines, slab lookup, writer outputs, `label_every` / skip-empty, re-run replacement; plus pipeline tests that labels are off by default and give one image per processed frame.
- `make test-slow`: with both bug-fix switches set to v7 behavior, the output matches the v7 baseline exactly. ✅
- With the fixes on, `GX010225_cropped` gives 14 slabs: slab 13 is added by the end-of-video flush, and the dedupe fix changes slab 11's Piece count from 4 to 3.
- Frame rate: lossless 29.97 fps and 119.88 fps copies of the same clip give identical slabs, counts and times, with 120 fps frame numbers exactly 4× the 30 fps ones. ✅
- Label export: on GX010225_cropped, `slabs.csv` is identical to the run without `--save-labels`; 654 images, 9,618 label lines. Polygons drawn back on the exported frames line up with the joints and cracks. ✅
- Batch: 3 Alameda videos on `--gpus 0,1` finished in 2.9 min (57 slabs), merged into `all_slabs.csv`; a re-run skipped them. ✅
- Still to do:
  - Open 5–10 `slabs/slab_*.jpg` overlays and confirm the counts in the CSV match what's visible.
  - Load the entry lat/lon into a map and confirm the slabs fall along the driven path.

## Known sensitivity
Per-slab distress counts react to small image changes. In one test, re-encoding the clip lossily (mean pixel change about 1.6 levels) left slab tracking identical but changed counts on 6 of 13 slabs by ±1 (Piece, Linear cracking, Patch). This comes from the model and the matching thresholds, not the frame rate. Keep it in mind when comparing runs or judging how far one slab's count can be trusted.

## Later (not in this plan)
Review app: play the video with predictions and correct wrong labels. Corrections go both to retraining and to the per-slab CSV. The proposed approach is to correct each tracked distress once (change class or delete), using `detections.csv` to apply the fix to every frame's label and to the slab's counts. Drawing missed distresses comes next; outline editing stays in Roboflow.

Web platform, sections and sample units, StreetSaver export. These will call `pcc_core.pipeline.process_video`.
