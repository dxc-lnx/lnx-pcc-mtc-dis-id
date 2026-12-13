# pcc_core: PCC survey video → per-slab distress CSV

`pcc_core` runs the PCC distress model on GoPro survey videos. It tracks each concrete slab as it passes and writes a CSV with **one row per slab**: where the slab is (GPS), when it appears in the video, and how many of each MTC distress and severity it has.

It can also export the frames and the model's predictions as YOLO training data, to review and correct.

---

## 1. Setup (once)

From the project root (`lnx-pcc-mtc-dis-id/`):

```bash
make build          # creates venv/ with the pinned packages (torch 2.7 + CUDA 12.6, ultralytics, supervision)
make test           # optional: about 40 quick tests, no GPU needed
```

`exiftool` must be installed for GPS (`sudo apt install libimage-exiftool-perl`).

---

## 2. Run it

All commands run from the project root. `./pcc` is a shortcut for `venv/bin/python -m pcc_core`.

| I want to… | Command |
|---|---|
| Process **one video** | `./pcc run -i data/Alameda2025-11-02/GX010225_cropped.mp4` |
| Process **every video in a folder** (and its subfolders) | `./pcc run -i data/Alameda2025-11-02 --gpus 0,1` |
| Process only the **cropped** videos in a folder | `./pcc run -i data/Alameda2025-11-02 --pattern '*_cropped.mp4'` |
| See what would run, **without running** | add `-n` (`--dry-run`) |
| Also export **images + labels** for review/retraining | add `--save-labels` |
| Name the output folder myself | add `-p MyProject` |
| Redo videos that are already finished | add `--force` |

The same with `make`:

```bash
make process INPUT=data/Alameda2025-11-02 GPUS=0,1
make labels  INPUT=data/Alameda2025-11-02 GPUS=0,1                     # with --save-labels
make process INPUT=data/Alameda2025-11-02 ARGS="--pattern '*_cropped.mp4' --force"
```

**Good to know**
- **Output folder:** results go to `output/<project>/`. The project name defaults to the input folder's name, so `-i data/Alameda2025-11-02` writes to `output/Alameda2025-11-02/`.
- **Originals and cropped copies:** a folder run takes *every* video in it. If a folder has both `GX010225.MP4` and `GX010225_cropped.mp4`, both are processed. Use `--pattern` (or list the files) to choose, and `-n` to check first.
- **Restarting:** finished videos (those with a `slabs.csv`) are skipped. If a batch stops, run the same command again and it carries on. `--force` redoes everything.
- **Run time:** about 1.5 min per 20 s clip on one RTX 6000 Ada. `--gpus 0,1` runs two videos at once; `--jobs-per-gpu 2` runs two per GPU.

---

## 3. What you get

```
output/<project>/
  all_slabs.csv                 ← every video's slabs in one file
  <video>/
    slabs.csv                   ← one row per slab for this video
    slabs/slab_0007.jpg         ← overlay image for each slab (GPS in EXIF)
    joints.csv                  ← the transverse joints that divide the slabs (see below)
    joint_frames.csv            ← where each joint is on every frame (for the review app)
    gps.csv                     ← GPS position at every processed frame
    distress_frames.csv         ← every distress detection on every frame (for the review app)
    lane_frames.csv             ← the longitudinal joints (lane edges) on every frame (for the review app)
    process.log                 ← log; check here if a video failed
    run.json                    ← fps, frame stride, GPS source, slab mode, settings used
    labels/                     ← only with --save-labels (see section 4)
```

### How slabs are divided

A slab is the stretch of road **between two consecutive transverse joints**. The model finds and tracks each transverse joint as it passes under the car; slab 0 is between the first two joints, slab 1 between the second and third, and so on.

- A joint must be seen on more than `min_joint_frames` frames (default 7, about ¼ s); shorter tracks are noise (*fragments*) and are ignored.
- If the tracker loses a joint and picks it up again under a new id, or sees it twice, the pieces are joined into one joint. If it reuses an id for a different joint after a gap, the pieces are kept apart.
- The partial slabs before the first joint and after the last joint of a video are not written.
- Each distress goes to the slab whose two joints are above and below it on most of the frames where it is seen. Distresses outside the lane (beyond the longitudinal joints at the distress's height) are ignored.
- `entrance_frame` = when the slab's nearer joint is first seen; `exit_frame` = when its farther joint is last seen.
- In each `slabs/slab_XXXX.jpg` the slab's two joints are yellow (`J3 (est.)` = estimated where the model didn't detect it on that frame); other joints are grey.

`joints.csv`: `joint_id` (0, 1, … in road order), `track_ids` (tracker ids joined into this joint, `;`-separated), `first_frame`, `last_frame` (video frames), `frames_seen`, `kind` (`ai`). `joint_frames.csv`: one row per joint detection, `video_frame, joint_id, track_id, x_left, y_left, x_right, y_right` (the joint's centre line in the 640×640 model image; `joint_id` blank for fragments).

`--slab-mode tracker` (or `slab_mode: tracker` in the settings file) uses the older v7 slab tracker instead; it doesn't write the joint files.

### `slabs.csv` columns

| Column | Meaning |
|---|---|
| `video`, `slab_id` | source video, slab number (counts up through the video) |
| `entrance_frame`, `exit_frame` | frame numbers in the original video, when the slab is first and last tracked |
| `entrance_time_s`, `exit_time_s` | the same in seconds from the start of the video |
| `entry_lat`, `entry_lon`, `exit_lat`, `exit_lon` | GPS at those times (blank if the video has no GPS) |
| `Corner_break-L/M/H`, `Linear_cracking-L/M/H`, `Patch-L/M/H`, `Piece`, `Scaling-L/M/H`, `Spalling-L/M/H` | number of each distress on the slab |
| `Divided_slab-H/L/M` (after `Corner_break-M`) | 1 for the slab's divided-slab severity, else 0; computed, not detected (`counting.divided_slab_level`). A slab is divided when it has 4 or more `Piece` and at least one `Linear_cracking` or `Corner_break`. The majority crack severity is the one with the highest Linear_cracking + Corner_break count (a tie goes to the higher severity). MTC table, majority severity × pieces 4–5 / 6–8 / more than 8: L → L/L/M, M → L/M/H, H → M/H/H. A `Divided_slab-M` or `-H` slab is a **shattered slab** (a major structural distress): no other distress is counted for it, so every other count column is 0 (`Piece` is kept; `counting.shattered_counts`). Older `slabs.csv` files without these columns get them, and the shattered rule, from `generate-pcc-deliverables`. |
| `overlay_image` | path to the slab's overlay image (in `all_slabs.csv`, relative to `output/<project>/`) |

---

## 4. Images and labels (`--save-labels`)

```
<video>/labels/
  images/<video>_f000123.jpg    ← each processed frame, 640×640, exactly as the model saw it
  labels/<video>_f000123.txt    ← YOLO-seg polygons: "class x1 y1 x2 y2 ..." (0–1), one line per detection
  data.yaml                     ← the model's 19 class names, in training order
  detections.csv                ← one row per label line: track_id, class, confidence, slab_id
```

- The images are the same size and crop as the `segment_v17` training images, so `images/` + `labels/` can go straight into Roboflow or a YOLO training set.
- Frames with no detections get an empty label file (a background example). `--skip-empty` leaves them out.
- By default every 3rd processed frame is kept (about 10 per second, ~220 frames for a 20 s clip): enough to review, and a third of the size. `--label-every 1` keeps all of them.
- `detections.csv` links each polygon to the tracked object (`track_id`). Its `slab_id` column is filled only with `--slab-mode tracker` (a transverse joint between two slabs shows both, `3;4`); with joint-based slabs it is blank, and the review app works the slabs out from `joints.csv`.
- **A re-run replaces `labels/`.** Copy corrected labels somewhere else before re-running.
- Adding `--save-labels` to a folder that was already processed redoes those videos automatically, so the labels get made.

---

## 4a. Review before delivery (PCC Review app)

Reviewers check every slab in the **PCC Review** desktop app (Windows / macOS, `cpp/review_app/`, see its
[README](../cpp/review_app/README.md) and install guides) before the client bundle is made:

1. Process with labels: `./pcc run -i <videos> --save-labels` (or `make labels INPUT=...`), then put `output/<project>`
   in the shared folder (Dropbox / OneDrive / network drive).
2. Reviewers open `output/<project>` in PCC Review, slab by slab: add missed transverse joints (e.g. a slab over
   30 ft), delete false ones, correct the per-slab counts (−/+), fix polygons with SAM / Polygon Delete, and mark
   slabs reviewed. One person per video at a time; different videos at the same time.
3. Their work is in `<video>/review/` (`slabs_reviewed.csv`, `review_status.json`, `joints_reviewed.json`, images of
   new slabs, corrected labels). The AI's files are never changed.
4. `make deliver PROJECT=<project>` ships the reviewed slabs for reviewed videos (section 4b).

The app reads `joints.csv`, `joint_frames.csv`, `distress_frames.csv`, `lane_frames.csv` and `gps.csv`, so a video
processed before these files existed needs `--force` once.

## 4b. Deliverables for clients

After a run, copy a project's results into `deliverables/<project>/` with a Google Earth map:

| I want to… | Command |
|---|---|
| Build the client folder | `venv/bin/python generate-pcc-deliverables.py -p Alameda2025-11-02` (or `make deliver PROJECT=Alameda2025-11-02`) |
| Also make a single-file `.kmz` (images packed in, 960 px wide) | add `--kmz` |
| Also copy `labels/` (large; for the review app, not usually for clients) | add `--include-labels` |
| Replace an existing delivery | add `--force` |
| See what would be delivered | add `-n` |
| Change when the map switches zoom levels | `--lod-line-px 256 --lod-slab-px 2048` (defaults) |

```
deliverables/<project>/
  README.txt                   ← for the client: files, columns, how to open the map
  <project>.kml                ← Google Earth Pro; images load from the folders beside it
  <project>.kmz                ← only with --kmz; one file, works in Google Earth Web too
  all_slabs.csv
  <video>/slabs.csv
  <video>/slabs/slab_0007.jpg
  <video>/labels/              ← only with --include-labels
```

- **The map** shows each video as a **star** when zoomed out, a **line** at city zoom, and one **icon per slab** at street zoom. Click a slab for its distress counts and image. Icon colour = the slab's worst severity: green none, yellow L, orange M, red H (`Piece` doesn't count).
- Zoom switching uses a 1 km square around each video: star while it is under `--lod-line-px` pixels on screen, line up to `--lod-slab-px`, slab icons beyond. Lower `--lod-slab-px` to see slab icons from further out.
- Slabs are placed at their **exit** GPS position (the slab is nearest the camera then).
- **Reviewed videos:** when the PCC Review app has written `<video>/review/slabs_reviewed.csv`, the bundle ships those rows instead of the AI's, as the video's `slabs.csv` (slabs renumbered 0, 1, … in video order, images renamed to match). The summary prints `reviewed <video>: N/M slabs` (slabs marked reviewed). `review/` and the joint/frame/GPS CSVs are never shipped.
- `process.log` and `run.json` stay internal. Videos without `slabs.csv` (failed) are skipped and listed; videos without GPS are delivered but not on the map.
- **KMZ size:** about 1.5 MB per 20 s clip (~250 MB per hour of driving). The `.kml` is always made.

---

## 5. Frame rate, GPS, cropped videos

- **Any frame rate works** (30, 60, 120 fps …). It is read from each file. By default about 30 frames per second are processed: every 4th frame at 120 fps, every frame at 30 fps. Timing thresholds are in seconds, so the results don't depend on the frame rate. `--frame-stride 1` processes every frame (slower).
- **GPS** is read from the GoPro's embedded GPMF data (about 10 points/s) and interpolated for each frame.
- **Cropped videos** lose the GPS data when cropped. For `X_cropped.mp4`, GPS is taken from `X.MP4` in the same folder. To use another file: `--gps-source path/to/original.MP4` (single video only).
- No GPS found → the lat/lon columns are blank and a warning goes in `process.log`.

---

## 6. All options

Run `./pcc run --help` for the full list.

| Option | Default | What it does |
|---|---|---|
| `-i, --input` | (required) | video files and/or folders |
| `-p, --project` | input folder name | output folder name under `output/` |
| `--pattern` | `*` | file-name filter for videos found in folders |
| `-n, --dry-run` | | list what would be processed, then stop |
| `--gpus` | `0` | `0`, `0,1`, or `cpu` |
| `--jobs-per-gpu` | `1` | videos at once per GPU |
| `--force` | | redo finished videos |
| `--save-labels`, `--label-every N`, `--skip-empty` | off, `3` | training-data export (section 4) |
| `--slab-mode` | `joints` | `joints` = slabs between transverse joints; `tracker` = the v7 slab tracker |
| `--no-overlays` | | don't save per-slab images |
| `--save-video` | | also write an annotated MP4 per video |
| `--show` | | live preview window (one video at a time; ESC stops) |
| `--frame-stride`, `--target-fps` | `auto`, `30` | which frames to process |
| `--weights` | from config | use a different model `.pt` |
| `--config` | `configs/default.yaml` | use a different settings file |
| `--gps-source` | | GPS from another file (single video) |
| `--output-root` | `output` | parent folder for projects |
| `--email ADDRESS` | | email a summary when the batch finishes |
| `--log-level` | `info` | detail in `process.log` |

### Settings file

Model weights, ROI crop, tracking thresholds and export defaults live in [`configs/default.yaml`](../configs/default.yaml). Each line is commented. To try other settings, copy it and pass `--config my.yaml`. Unknown keys are rejected, so typos don't pass silently.

`legacy_dedupe_y_bug: true` with `flush_active_at_end: false` reproduces the original `record_distresses_v7_yolo.py` output exactly (that script lost slabs still in view at the end of a video, and de-duplicated distresses using x instead of y).

---

## 7. Use from Python

```python
from pcc_core import load_config, process_video

cfg = load_config(save_labels=True)                    # configs/default.yaml + overrides
csv_path = process_video('data/Alameda2025-11-02/GX010225_cropped.mp4', 'output/test/GX010225_cropped', cfg)
```

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `venv not found` | `make build` |
| A video shows `failed` | open `output/<project>/<video>/process.log` |
| "already done" but I want new results | add `--force` |
| Lat/lon columns are blank | the video has no GPS; for a cropped video, put the original next to it or use `--gps-source` |
| Wrong videos picked up from a folder | check with `-n`, then filter with `--pattern` |
| `nvidia-smi` shows every job on both GPUs | display quirk on WSL; each job really uses only its own GPU |
| Counts differ slightly between two copies of a video | expected: re-encoded copies differ slightly in pixels, which can change a count by ±1 |

---

## 9. Code map (for developers)

| File | Role |
|---|---|
| `cli.py` | `pcc run`: finds videos, runs them across GPUs, skips finished ones, merges `all_slabs.csv` |
| `pipeline.py` | `process_video()`: reads frames → detect → joints (or tracker) → count; writes outputs |
| `joints.py` | joint-based slab rules: joint list, slabs between joints, distress → slab |
| `joint_run.py` | collects joint/distress observations per frame; writes `joints.csv`, `joint_frames.csv`, `gps.csv`, slab images |
| `config.py` | `PipelineConfig`, `load_config()`, frame-rate scaling (`for_video`) |
| `detect.py` | crop/resize, YOLO segmentation, ByteTrack |
| `legacy_tracking.py` | v7 slab/joint/distress association (`--slab-mode tracker`); also extracts each frame's detections |
| `tracking.py` | `SlabTracker`: per-frame slab bookkeeping, retire and flush (`--slab-mode tracker`) |
| `counting.py` | per-slab distress de-duplication and counts |
| `gps.py` | GoPro GPMF GPS reading and interpolation |
| `overlay.py` | annotated overlay images with GPS EXIF |
| `labels.py` | `--save-labels` export |
| `deliverables.py` | client bundle (`generate-pcc-deliverables.py`, `make deliver`) |
| `kml.py` | Google Earth KML/KMZ: star → line → slab icons |

Tests: `make test` (fast) and `make test-slow` (full-model regression against the v7 baseline, run with `slab_mode: tracker`).
