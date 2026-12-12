# Design: joint-based slabs (pcc_core) + PCC Review app (C++ / Qt) (approved 2026-12-12)

## Context / why
`pcc_core` turns each survey video into one row per concrete slab (`output/<project>/<video>/slabs.csv`). Today
slabs come from a complex tracker (`legacy_tracking`) that pairs longitudinal and transverse joints; on the test
clip it makes 14 slabs, and `slabs.csv` doesn't say which joints bound a slab. **The user's position: the most
reliable slab count comes from transverse joints, so slabs must be divided by transverse joints.**

Before results go to the client (`generate-pcc-deliverables.py`) a person QCs each video on a Windows PC or
MacBook: confirms the transverse joints, deletes false ones, adds missed/fake ones (e.g. a > 30 ft slab), and
corrects per-slab distress counts. Polygon fixes (SAM, Polygon Delete, …) also become training data. Reviewers
share a project through a synced folder (Dropbox / OneDrive / share), several at once, normally on different videos.

Test-clip facts (`output/test/GX010225_cropped`, 654 frames): 22 Transverse_joint track ids in `detections.csv`;
13 are solid (28–117 frames), 9 are fragments (1–6 frames); tracks 64 and 65 overlap in time (326–360), possibly
one joint tracked twice.

This is **two pieces of work, done in this order**, each with its own implementation plan:
1. **pcc_core: joint-based slabs** (the app's input and the unreviewed deliverable both depend on it).
2. **PCC Review app** (`cpp/review_app/`), copied from the DistressReview app in
   `~/lnx-mtc-distress-id/cpp/review_app` and adapted.

## Decisions (from the user)
- Slabs are divided by **transverse joints**: slab = span between two consecutive joints.
- Joint-based division lives in **both the pipeline and the app**: pcc_core builds joint-based `slabs.csv` and a
  joint list; the app edits joints and re-derives slabs + distress assignment live with the same rules.
- Review is **slab by slab**; final counts = joint-derived counts corrected by the reviewer (−/+). No re-tracking.
- **Adding a missed/fake joint:** draw a line across the lane on any one frame; the app carries it through the
  other frames by following the neighbouring real joints; the reviewer can nudge it on any frame.
- **Shared synced folder, concurrent reviewers.**
- **App = copy of the old app, adapted (approach A).** Keep SAM (+ Region, To SAM, detail), Polygon Delete,
  Add/Edit, undo, copy/paste, **AI vs Human split view, Paste to next frames, Merge, Reduce vertices, Expiry date.**
- **Review data = every 3rd frame** (`--label-every 3`, ~70 MB per 27 s clip); the app handles gaps.
- **Client bundle after review:** only reviewed results, today's layout: `<video>/slabs.csv` + `all_slabs.csv` with
  reviewed rows, images in `<video>/slabs/`, `slab_id` renumbered 0..N-1 in video order. AI `slabs.csv` not shipped.

## Approaches considered (app)
- **A. Copy & adapt the old C++ app (chosen):** fastest, builds/packaging/SAM fallback already proven on Windows+Mac;
  the two copies drift.
- B. Shared library for both repos: no drift; refactors a working app and couples the repos.
- C. Python/PySide6: easiest tie to pcc_core; reviewers would need Python + torch/ONNX + SAM installed.

---

## Part 1: pcc_core joint-based slabs

### Per-video records collected during the run (every processed frame, independent of `--save-labels`)
- transverse joint observations: frame, track_id, polygon → centre line as (x_left, y_left, x_right, y_right) in
  640×640 model space;
- distress observations: frame, track_id, class, centroid (x, y);
- longitudinal joint x at each frame (left / right lane bounds), when detected;
- GPS per processed frame (from the existing `GpsTrack`).

### Rules (pure functions in a new `pcc_core/joints.py`, unit-tested; the C++ app ports them)
- **Joint list:** each Transverse_joint track seen on more than `min_joint_frames` frames (new config, default 7 at
  `reference_fps`, scaled like the other frame thresholds) is a joint; shorter tracks are fragments (kept in
  `joint_frames.csv` marked as such, not used).
- **Same joint, two tracks:** tracks are merged when, on frames they share, their centre lines are within
  `similar_y_limit_px`, or when one ends and another starts within `max_jt_misses` frames at a consistent position.
- **Order:** joints sorted by last-seen frame (they leave the view at the bottom in road order).
- **Slab k** = between consecutive joints J_k (near, leaves first) and J_{k+1}. `entrance_frame` = first frame J_k
  is seen; `exit_frame` = last frame J_{k+1} is seen; times and entry/exit GPS from those frames (my calls).
- **Partial slabs** before the first / after the last joint are **not counted** (my call: only slabs bounded by two
  joints are reliable; a slab cut by a chapter boundary is lost rather than double-counted).
- **Distress → slab:** on each frame where a distress is seen, it belongs to the slab whose two joints bracket its
  centroid (joint y interpolated at the distress x); a joint not visible on that frame is extrapolated from its
  nearest observed frames. Over the distress's frames the majority slab wins. A distress outside the left/right
  longitudinal joints on most of its frames is ignored (my call: other lane).
- **Counting** per slab reuses `count_slab_distresses` (min frames, same-class dedupe), unchanged.

### Outputs (per video folder)
- `slabs.csv`: same columns as today, joint-based rows, `slab_id` 0..N-1 in road order.
- `joints.csv` (new): joint_id, track_ids (`;`-joined), first_frame, last_frame, kind (`ai`).
- `joint_frames.csv` (new): frame, joint_id (blank for fragments), track_id, x_left, y_left, x_right, y_right.
- `gps.csv` (new): video_frame, time_s, lat, lon.
- `slabs/slab_NNNN.jpg`: overlay of the frame where the slab's middle is closest to the image centre; chosen after
  the run and read back by seeking the video (second pass over a few frames only) (my call).
- `run.json` records `slab_mode`.
- **Config `slab_mode: joints | tracker`**, default `joints`; `tracker` keeps today's behaviour and is what the v7
  regression test (`tests/test_regression.py`) runs with.

---

## Part 2: PCC Review app

### What the reviewer sees and does
```
Videos/Slabs                  | ◀ ▶  frame 000123  [000093 ────o──── 000219]  ▶ play  1×
 ▾ GX010225_cropped  3/12 ✓   |  +-------------------------------+   (AI | Human split view optional)
    ✓ slab 0  J0–J1  ~13 ft   |  |  640×640 frame, polygons,     |
    ● slab 1  J1–J2  ~34 ft ⚠ |  |  joints drawn as labelled     |
      slab 2  J2–J3  ~12 ft   |  |  lines J1 / J2 (this slab     |
 ▸ GX010226          0/20     |  |  highlighted)                 |
                              |  +-------------------------------+
                              | Slab 1 (J1–J2) [Add joint] [Delete joint ▾] [Same joint ▾] [Mark reviewed ✓] [Flag]
                              |  Linear_cracking-M 2 [-][+]  Spalling-L 1 [-][+] (auto 0) …
```
- **Open** `output/<project>` (subfolders with `slabs.csv`, `joints.csv`, `joint_frames.csv`, `labels/`). Left
  dock: videos → slabs with progress, status (unreviewed / reviewed / flagged / edited), filters (All /
  Unreviewed / Reviewed / Flagged / Long). Sign-in with reviewer name.
- **Selecting a slab** loads frames `entrance..exit` (exported `labels/images/<video>_fNNNNNN.jpg`, gaps skipped)
  into a **frame scrubber**: slider, ←/→, play/pause (Space) at `processed_fps / label_every`, speed
  0.5–4×. Joints are drawn as labelled lines on every frame; the selected slab's two joints are highlighted.
- **Joint edits** (the only way slabs change; slab list and auto counts re-derived immediately):
  - **Add joint:** draw a line across the lane on the current frame. On other frames its position is
    interpolated between the neighbouring real joints (same fraction of the gap as on the drawn frame; with one
    neighbour visible, it moves with that neighbour). **Nudge:** drag it on any frame; each nudge becomes a
    keyframe and positions between keyframes are interpolated. Stored as `kind = manual`.
  - **Delete joint:** a false joint; the two slabs beside it become one.
  - **Same joint:** mark two joints as one (duplicate tracks).
  - **Restore fragment** (my call): fragments are listed under "hidden fragments" and can be promoted to a joint.
- **Counts:** per counted class (16 distress columns + `Piece`), the slab's count = auto (joint rule) + the
  reviewer's −/+ adjustment, auto value shown greyed when different. Adjustments are keyed by the slab's two
  joint ids; when a joint edit changes a slab, its adjustments are dropped and the slab is shown as "changed –
  recheck" (my call).
- **"+1 to this slab"** (my call): after adding a polygon of a counted class, a non-modal "count it? [+1]" button.
- **Length hint** (my call): GPS distance between the slab's two joints' bottom-crossing positions (from
  `gps.csv` at each joint's last-seen frame) shown as "~N ft"; ⚠ over a Settings threshold (default 30 ft).
- **Canvas** (from old app): AI / Both / Human, split view, Select, Add, Edit, SAM (+Region, To SAM, detail),
  Polygon Delete, undo/redo, copy/cut/paste, Paste to next frames, Merge, Reduce vertices, Change class, hiding.
  Human layer of a frame = its reviewed labels if any, else a copy of the AI labels. Frames are shared by
  overlapping slabs.
- Polygon edits never change joints or counts (except via the +1 button).

### Files on disk (per video folder; AI files never modified)
```
<video>/review/
  review_status.json     per-slab status {status, reviewer, time, flag comment} keyed by joint pair; edit log
  joints_reviewed.json   joint edits: deleted ids, same-joint groups, promoted fragments, manual joints
                         (id, keyframes [frame, x_l, y_l, x_r, y_r]); count adjustments per joint pair
  slabs_reviewed.csv     written on every save: EXACTLY the slabs.csv columns; overlay_image = slabs/… for
                         unchanged slabs, review/slabs/… for new ones
  slabs/slab_NNNN.jpg    images for new slabs: 640×640 frame (slab middle nearest centre) with reviewed polygons
  labels_reviewed/<video>_fNNNNNN.txt   human polygons, YOLO-seg, only frames the reviewer edited
  review_presence/       who has this video open
```
- **One reviewer per video at a time** (my call): if another reviewer's presence file for the video is fresh, it
  opens read-only with a banner naming them. Different videos are fully concurrent. Status file read/merge/write
  semantics copied from the old `ResultsDir` (re-read when changed, merge on write, atomic writes).
- Thresholds from `run.json` `resolved_config` (fps-scaled; fall back to `config`); with `label_every > 1` the
  frame-count thresholds are divided by `label_every` when applied to exported frames.
- Classes/names from `labels/data.yaml`; colours from a fixed table in `core/classes.cpp` (my call).

### Code plan (copy from `~/lnx-mtc-distress-id/cpp/review_app`)
- **As is / near as is:** `src/sam/*`, `ui/sam_worker.*`, `ui/polygon_item.*`, `core/label_io.*`, `pyfmt.*`,
  `geometry.*`, `presence.*`, `expiry.*`, `tools/sam_probe.cpp`, `tools/fetch_windows_deps.ps1`,
  `CMakePresets.json`, `vcpkg.json`, install guides, `tools/make_icon.py`.
- **Adapt:** `ui/canvas.*` (drop weather/quantity/Distance; add joint-line layer, Add-joint line tool, joint drag),
  `core/patch_clean.*` → only `polygon_delete` + `merge_overlapping`, `core/classes.*` (PCC classes),
  `ui/main_window.*` (left dock, scrubber, slab panel; drop QA, exports, weather, cleans, prediction images,
  Distance), `ui/dialogs.*` (model folder, SAM device, long-slab threshold), `CMakeLists.txt` (`PccReview`).
- **New:** `core/project.*` (videos, slabs.csv, joints.csv, joint_frames.csv, gps.csv, detections.csv, run.json,
  data.yaml, frame index), `core/joints.*` (C++ port of `pcc_core/joints.py` rules + manual-joint interpolation),
  `core/review_state.*`, `ui/slab_tree.*`, `ui/slab_panel.*`, `ui/frame_scrubber.*`.
- **Drop:** `quantities`, `qa`, `exports`, `weather`, `pred_images`, `session`, `frame_list`, `distress_panel`.
- Name **PCC Review** (`PccReview.exe` / `.app`), expiry 2027-05-31 (my calls). SAM ONNX models reused from the
  old repo's exports, not committed.

### Deliverables change (`pcc_core/deliverables.py`)
- `load_video_results` returns `review/slabs_reviewed.csv` rows when present, else `slabs.csv`.
- Reviewed video: write those rows as `<video>/slabs.csv` (instead of copying the file), renumber `slab_id` 0..N-1
  by `exit_frame`, copy each image to `<video>/slabs/slab_NNNN.jpg` under the new id and rewrite `overlay_image`;
  `all_slabs.csv` and the header check use the written rows. No `review/`, `labels/`, `joints*.csv`, `gps.csv` in
  the bundle. Unreviewed videos delivered as today. Summary prints "reviewed: N/M slabs" per video.

### Pipeline default
`configs/default.yaml` `label_every: 3`; README updated (my call).

## Non-goals
Re-tracking from reviewed polygons; a training-dataset export command; GPS EXIF in app-made slab images; video
decoding in the app; a shared library with the old app; removing the legacy tracker.

## Implementation steps (after approval)
1. Write this design to `docs/superpowers/specs/2026-12-12-pcc-review-app-design.md`, commit by path.
2. superpowers:writing-plans → plan for Part 1 (pcc_core joints), implement test-first, run on the test clip and
   show the user the joint list / slab count before Part 2.
3. superpowers:writing-plans → plan for Part 2 (app + deliverables change).

## Verification
- Part 1 (`make test` + real run): unit tests for joint list (fragment drop, same-joint merge, order), slab
  derivation, distress bracketing/majority, lane filter, partial-slab exclusion; `slab_mode: tracker` keeps
  `test_legacy_mode_matches_v7_exactly` passing; run `./pcc run -i data/Alameda2025-11-02/GX010225_cropped.mp4
  -p test --save-labels --force` and compare the joint count with what the user counts in the video (expect ~13
  joints → ~12 slabs).
- Part 2 (`ctest` on WSL, linux preset): C++ joint rules give the same slabs/counts as Python on the test clip;
  manual-joint interpolation; review-state merge; read-only lock; `label_every 3` gaps; ported SAM / label_io /
  polygon_delete / merge tests; `ui_smoke` offscreen: open project, select slab, scrub, SAM click+accept, Polygon
  Delete, add a joint, delete a joint, +1 a count, mark reviewed, check files.
- Deliverables (`make test`): reviewed fixture → bundle `slabs.csv` renumbered, images resolve, `all_slabs.csv`
  matches, no `review/`; unreviewed video unchanged. Then `generate-pcc-deliverables.py -p test --force` and look
  at the KML.
- User builds and runs on Windows (`cmake --preset windows`, SAM on DirectML) and a MacBook (`--preset macos`).
