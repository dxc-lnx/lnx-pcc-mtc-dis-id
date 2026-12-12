# PCC Review app Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Windows/macOS desktop app (C++/Qt) to review joint-based PCC slab results slab by slab: correct polygons (SAM, Polygon Delete, …), add/delete/merge transverse joints, adjust per-slab counts; plus the deliverables step that ships the reviewed results.

**Architecture:** `cpp/review_app/` is a copy of `~/lnx-mtc-distress-id/cpp/review_app` (DistressReview) with its asphalt-specific parts removed and a new data model: `core/project` reads a pipeline video folder, `core/joints` ports `pcc_core/joints.py` and applies the reviewer's joint edits, `core/review_state` stores edits/counts/status under `<video>/review/` and writes `slabs_reviewed.csv`. The UI keeps the old canvas (tools, SAM, undo) and replaces the frame list/side panel with a slab tree, a frame scrubber and a slab panel. Python: the pipeline also writes the per-frame distress and lane positions the app needs for identical counts; `pcc_core/deliverables.py` ships reviewed rows.

**Tech Stack:** C++17, Qt 6 Widgets (6.8.3 on Linux via aqt), OpenCV, ONNX Runtime (SAM 2.1), CMake ≥ 3.21 presets (windows/vcpkg+DirectML, macos/Homebrew, linux), GoogleTest; Python 3.12 / pytest for the pipeline and deliverables.

**Spec:** `docs/superpowers/specs/2026-12-12-pcc-review-app-design.md` (Part 2; Part 1 is built). Old app to copy from: `/home/dxcheng/lnx-mtc-distress-id/cpp/review_app` (its README explains SAM models, presets, expiry, tests).

## Global Constraints
- App name **PCC Review**, executable `PccReview` (`.exe` / `.app`), bundle id `com.mtc.PccReview`; QSettings/app-data names must differ from DistressReview's so settings and expiry records are separate. Expiry preset `DR_EXPIRES_ON=2027-05-31` on windows/macos presets, as the old app.
- Keep from the old app: Select, Add, Edit, SAM (+ SAM Region, To SAM, detail slider `[`/`]`), Polygon Delete, undo/redo, copy/cut/paste, paste at cursor, **Paste to next frames**, **Merge**, **Reduce vertices**, Change class, hide/show, display modes AI/Both/Human, **AI vs Human split view**, sign-in, presence, expiry, SAM GPU→CPU fallback. Drop: quantities, weather, patch/alligator/surface clean, QA, predict.csv exports, prediction images, Distance tool, frame delete.
- AI files are never modified. Reviewer files live in `<video>/review/`: `review_status.json`, `joints_reviewed.json`, `slabs_reviewed.csv`, `slabs/slab_NNNN.jpg`, `labels_reviewed/<video>_fNNNNNN.txt`, `review_presence/`. Writes are atomic (temp + rename, old `atomic_write_text`).
- `slabs_reviewed.csv` has **exactly** the `slabs.csv` columns and formats (`%.3f` times, `%.7f` coordinates, blank when no GPS, `\r\n` line ends as Python's csv module). With no edits and no adjustments it is byte-identical to `slabs.csv`.
- Slabs are always the spans between consecutive joints (Part 1 rules). Joint edits are the only way slabs change. Polygon edits never change joints or counts (except the "+1" button).
- Final count per slab and class = auto (joint rule) + reviewer adjustment, never below 0. Adjustments and status are keyed by the slab key `"<near key>|<far key>"`; when a joint edit makes a slab disappear its adjustments and status are dropped (kept in the edit log), and new slabs show "changed – recheck".
- Joint keys: AI joint `J<joint_id>`; a same-joint group takes its smallest member's key; promoted fragment `T<track_id>`; manual joint `M<n>` (n increasing, never reused).
- One reviewer per video: a fresh presence file of another reviewer for that video → read-only with a banner naming them (viewing/scrubbing work, every edit action disabled).
- Frames in the pipeline CSVs are **video** frames; the rules work in **processed** frames (`video_frame / stride`); thresholds come from `run.json` `resolved_config` (fall back to `config`).
- Repo conventions: `tests/` is git-ignored everywhere (including `cpp/review_app/tests/`): test files stay on disk, commits carry code only; CMake builds tests only when `tests/` exists. `cpp/review_app/third_party/`, `cpp/third_party/`, `cpp/review_app/models/*.onnx|*.pt|*.npz|*.json`, `build/` are git-ignored.
- Namespace `dr` and the `DR_*` CMake options are kept in copied code.

## Review Focus
1. A video folder made in tracker mode, without `--save-labels`, or with a missing CSV → listed as "not reviewable: <reason>" in the tree, the rest of the project opens. (Task 4 test `Project.SkipsFolderWithoutJoints`)
2. A joint edit that removes the slab being viewed → the view moves to the slab now covering that frame range, no crash, undo restores it. (Task 8 smoke step)
3. A slab whose frame range holds no exported frame (short slab, `--label-every 3`) → the scrubber shows the nearest exported frame and says so. (Task 7 test `Scrubber.NearestFrameWhenRangeEmpty`)
4. A manual joint drawn beyond the last AI joint (only one neighbour) → it moves with that neighbour and the new slab is listed. (Task 5 test `Joints.ManualJointWithOneNeighbour`)
5. A stale presence file (> 5 min old, crash or sleep) → ignored, video editable. (Task 6 test `ReviewState.StalePresenceDoesNotLock`)

---

### Task 1: Pipeline writes `distress_frames.csv` and `lane_frames.csv`

**Files:** Modify `pcc_core/joint_run.py`, `pcc_core/pipeline.py`, `pcc_core/README.md` (§3 file list); Test `tests/test_joint_pipeline.py`

**Interfaces:**
- Produces (per video folder, joints mode): `distress_frames.csv` columns `video_frame,track_id,class,x,y` (every processed frame, model px, 2 decimals); `lane_frames.csv` columns `video_frame,left_x,right_x` (2 decimals, blank when not detected). `write_frame_csvs(out_dir: Path, recorder: JointRecorder, stride: int) -> None` in `joint_run.py`.

- [ ] **Step 1: Failing test** `test_joint_mode_writes_distress_and_lane_frames` (FakeJointDetector, 60 frames): `distress_frames.csv` has 60 rows with `track_id == '10'` and `class == 'Patch-M'`, row for frame 20 track 10 has `x == '300.00'` and `y == '200.00'`; `lane_frames.csv` has 60 rows, all `left_x == '100.00'`, `right_x == '500.00'`; with `frame_stride=2` on a 60 fps 120-frame video the last `video_frame` is `'118'`.
- [ ] **Step 2:** `venv/bin/python -m pytest tests/test_joint_pipeline.py -q` → the new test FAILs (file missing).
- [ ] **Step 3:** Implement `write_frame_csvs` (reuse `_write_csv`), call it from `process_video` next to `write_joint_csvs`; README lists both files ("for the review app").
- [ ] **Step 4:** `venv/bin/python -m pytest -q` → all pass.
- [ ] **Step 5:** Re-run the test clip so later tasks have the files: `./pcc run -i data/Alameda2025-11-02/GX010225_cropped.mp4 -p joints_test --save-labels --gpus 1 --force` → `output/joints_test/GX010225_cropped/` has both CSVs; `slabs.csv` unchanged.
- [ ] **Step 6: Commit** `git add pcc_core/joint_run.py pcc_core/pipeline.py pcc_core/README.md && git commit -m "Write per-frame distress and lane positions for the review app"`

---

### Task 2: Deliverables ship reviewed results

**Files:** Modify `pcc_core/deliverables.py`, `pcc_core/README.md` (§4b); Test `tests/test_deliverables.py`

**Interfaces:**
- Produces: `load_video_results(video_dir: Path) -> list[dict]` returns `review/slabs_reviewed.csv` rows when that file exists, else `slabs.csv` rows. `bundle_rows(video_dir: Path) -> tuple[list[dict], dict[str, Path]]` → rows as they go into the bundle and `{bundle image name: source image path}`: for a reviewed video rows sorted by `exit_frame` (ties: `entrance_frame`), `slab_id` renumbered 0..N-1, `overlay_image` rewritten to `slabs/slab_NNNN.jpg` under the new id, source = the row's original `overlay_image` (`slabs/…` or `review/slabs/…`); for an unreviewed video rows unchanged and images = the files in `slabs/`. `Summary.reviewed: dict[str, tuple[int, int]]` video → (slabs with status `reviewed` in `review/review_status.json`, total slabs).
- Bundle: each video's `slabs.csv` is **written** from `bundle_rows` (no copy), images copied under their bundle names, `all_slabs.csv` and `_check_headers` use the written rows, KML/KMZ tracks are built from the bundle rows (so hrefs resolve). Never shipped: `review/`, `joints.csv`, `joint_frames.csv`, `distress_frames.csv`, `lane_frames.csv`, `gps.csv` (and `labels/` unless `--include-labels`). CLI prints `  reviewed <video>: N/M slabs` per reviewed video.

- [ ] **Step 1: Failing tests** (extend `_make_video` with a `reviewed=` option that writes `review/slabs_reviewed.csv` with 2 rows — ids 7 and 3, exit frames 200 and 100, overlays `review/slabs/slab_0007.jpg` and `slabs/slab_0003.jpg` — plus `review/review_status.json` `{"version": 1, "slabs": {"J0|J1": {"status": "reviewed"}}}`):
  - `test_reviewed_video_ships_reviewed_rows_renumbered`: bundle `V1/slabs.csv` has 2 rows, `slab_id` `['0', '1']`, `exit_frame` `['100', '200']`, `overlay_image` `['slabs/slab_0000.jpg', 'slabs/slab_0001.jpg']`, both files exist; `all_slabs.csv` rows for V1 match.
  - `test_reviewed_bundle_excludes_review_and_joint_files`: no `V1/review`, no `V1/joints.csv`, `gps.csv`, `distress_frames.csv`.
  - `test_reviewed_map_links_resolve`: `summary.bad_hrefs == []` with `kmz=True`.
  - `test_summary_reports_reviewed_counts`: `summary.reviewed == {'V1': (1, 2)}`; V2 (unreviewed) delivered exactly as before.
- [ ] **Step 2:** `venv/bin/python -m pytest tests/test_deliverables.py -q` → new tests FAIL.
- [ ] **Step 3:** Implement per the interfaces.
- [ ] **Step 4:** `venv/bin/python -m pytest -q` → all pass (existing deliverables tests unchanged).
- [ ] **Step 5: Commit** `git add pcc_core/deliverables.py pcc_core/README.md && git commit -m "Deliver reviewed slab results"`

---

### Task 3: App skeleton: copied core, SAM and canvas build on Linux with tests

**Files:**
- Create `cpp/review_app/` from the old app: `CMakeLists.txt`, `CMakePresets.json`, `vcpkg.json`, `resources/*`, `tools/{sam_probe.cpp,fetch_windows_deps.ps1,make_icon.py}`, `src/sam/*`, `src/core/{pyfmt,label_io,geometry,presence,expiry}.{h,cpp}`, `src/core/polygon_ops.{h,cpp}` (from `patch_clean`: only `polygon_delete` and `merge_overlapping` and their helpers; no weathering exception), `src/core/classes.{h,cpp}` (new, PCC), `src/ui/{polygon_item,canvas,sam_worker}.{h,cpp}`, `tests/test_core.cpp` (ported subset), `tests/test_sam.cpp`, `tests/data/{sam_detail_expected.json,sam_messy_mask.png}`.
- Modify `.gitignore` (root): `cpp/review_app/third_party/`, `cpp/third_party/`, `cpp/review_app/models/`.
- Local setup (not committed): `ln -s /home/dxcheng/lnx-mtc-distress-id/cpp/review_app/third_party/qt cpp/review_app/third_party/qt`, `ln -s /home/dxcheng/lnx-mtc-distress-id/cpp/third_party/onnxruntime cpp/third_party/onnxruntime`, copy `sam2.1_{b,t}.{encoder,decoder_single,decoder_multi}.onnx` + `.json` into `cpp/review_app/models/`.
- Remove the user's empty, untracked placeholder `cpp/review_app/main.cpp` (approved with this plan) — the entry point is `cpp/review_app/src/main.cpp` (Task 7).

**Interfaces:**
- Produces: `dr::PccClass {int id; QString name; QColor color; bool counted;}`; `const std::vector<PccClass>& pcc_classes()` (the 19 classes of `data.yaml`, in order); `PccClass class_get(int id)` (grey placeholder for unknown ids); `int class_id_by_name(const QString&)` (-1 if unknown); `const QStringList& counted_columns()` = the 16 distress columns + `Piece` in `slabs.csv` order (`pcc_core/config.py:DISTRESS_COLUMNS`). Colours (my call, BGR-free QColor): Corner_break amber, Linear_cracking teal, Patch violet, Scaling orange, Spalling red — H/M/L as dark/mid/light shades; Piece light grey; joints: Longitudinal_joint-Left `#e8775a`, -Right `#e0e0e0`, Transverse_joint yellow `#ffd400`.
- Canvas: remove `clear_weather`, `Tool::Distance` and everything quantities/QA; keep the rest of its public API unchanged. `polygon_item` uses `class_get(cls).color`.
- CMake: libraries `dr_core`, `dr_sam`, `dr_ui`; targets `sam_probe`, `dr_tests` (+ `PccReview`, `dr_ui_smoke` from Task 7); `if(DR_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")`; `DR_REPO_ROOT` = this repo root; `project(pcc_review …)`.

- [ ] **Step 1:** Copy/trim the files; port tests: all `LabelIo`, `Simplify`, `PyFmt`, `Presence`, `Expiry` (adapted to the Task-6 store names), `PolygonDelete` (drop `WeatherUntouched`), `Merge` tests from the old `test_core.cpp`, all of `test_sam.cpp`; add `TEST(Classes, MatchDataYamlOrder)`: `pcc_classes().size() == 19`, ids 0..18 named as `output/joints_test/GX010225_cropped/labels/data.yaml`, `counted_columns()` equals the 17 columns of that video's `slabs.csv` between `exit_lon` and `overlay_image`.
- [ ] **Step 2:** `cd cpp/review_app && cmake --preset linux && cmake --build --preset linux -j` → builds; `ctest --test-dir build` → `Classes.MatchDataYamlOrder` FAILs until `classes.cpp` is filled in (write it last), then all pass (SAM engine tests run on CUDA or CPU with the copied models).
- [ ] **Step 3: Commit** `rm cpp/review_app/main.cpp && git add .gitignore cpp/review_app && git commit -m "PCC Review: copy DistressReview core, SAM and canvas"` (tests/ is ignored, so only code is staged).

---

### Task 4: `core/project`: read a pipeline video folder

**Files:** Create `cpp/review_app/src/core/project.{h,cpp}`; Test `cpp/review_app/tests/test_pcc.cpp` + fixture `cpp/review_app/tests/data/pcc_clip/GX010225_cropped/` (copy of `output/joints_test/GX010225_cropped/`: `slabs.csv`, `joints.csv`, `joint_frames.csv`, `distress_frames.csv`, `lane_frames.csv`, `gps.csv`, `run.json`, `slabs/slab_0005.jpg`, `labels/data.yaml`, and `labels/images|labels` for video frames 252–360 only) and `…/pcc_clip/OldTracker/` (only `slabs.csv`).

**Interfaces:**
- Produces (`dr`):
  - `struct RunInfo { double fps; int stride; int label_every; int imgsz; int min_num_frames_for_distress, similar_x_limit_px, similar_y_limit_px, max_distress_misses; bool legacy_dedupe_y_bug; };`
  - `struct Line { double xl, yl, xr, yr; };` `struct JointObs { int frame; int track_id; Line line; };` `struct DistressObs { int frame; int track_id; QString cls; double x, y; };` `struct LaneObs { int frame; std::optional<double> left_x, right_x; };` (frames processed)
  - `struct CsvTable { QStringList columns; std::vector<QHash<QString, QString>> rows; };` `CsvTable read_csv(const QString& path);` (throws `std::runtime_error` with the path)
  - `struct Video { QString name, dir; RunInfo run; QStringList class_names; std::vector<int> frames /*exported video frames, sorted*/; std::vector<JointObs> joint_obs /*incl. fragments*/; QHash<QPair<int,int>, int> ai_joint_of /*(processed frame, track) → AI joint id*/; int ai_joints = 0; std::vector<DistressObs> distress; QHash<int, LaneObs> lanes; QHash<int, std::pair<double,double>> gps /*video frame → lat, lon; absent = no GPS*/; CsvTable ai_slabs; QString image_path(int vf) const; QString ai_label_path(int vf) const; QString reviewed_label_path(int vf) const; QString review_dir() const; int processed(int vf) const; int video_frame(int processed) const; };`
  - `std::unique_ptr<Video> load_video(const QString& dir);` throws `std::runtime_error` whose message says which file is missing and why ("joints.csv missing: made with --slab-mode tracker?", "labels/ missing: run with --save-labels").
  - `struct ProjectEntry { QString dir; std::unique_ptr<Video> video; QString error; };` `std::vector<ProjectEntry> open_project(const QString& root);` — every subfolder with `slabs.csv` (or root itself if it has one), sorted by name; unreadable ones keep `error`.

- [ ] **Step 1: Failing tests:** `Project.LoadsClip` (name `GX010225_cropped`, `run.fps` ≈ 29.97, `stride == 1`, `label_every == 3`, `class_names.size() == 19`, `ai_joints == 12`, `frames.front() == 252`, `ai_slabs.rows.size() == 11`, `gps.contains(0)`, a fragment observation (track 39) is not in `ai_joint_of`, `image_path(252)` ends with `labels/images/GX010225_cropped_f000252.jpg`, `reviewed_label_path(252)` ends with `review/labels_reviewed/GX010225_cropped_f000252.txt`); `Project.SkipsFolderWithoutJoints` (`open_project(pcc_clip)` → 2 entries, `OldTracker` has `video == nullptr` and `error` contains `joints.csv`).
- [ ] **Step 2:** build + `ctest --test-dir cpp/review_app/build -R Project` → FAIL (missing).
- [ ] **Step 3:** Implement (CSV parsing: quoted fields not needed — the pipeline writes none; YAML: read `names:` map lines `  <id>: <name>`; JSON via `QJsonDocument`).
- [ ] **Step 4:** `ctest --test-dir cpp/review_app/build` → all pass.
- [ ] **Step 5: Commit** `git add cpp/review_app/src/core/project.* cpp/review_app/CMakeLists.txt && git commit -m "PCC Review: read pipeline video folders"`

---

### Task 5: `core/joints`: joint rules and joint edits

**Files:** Create `cpp/review_app/src/core/joints.{h,cpp}`; Test `tests/test_pcc.cpp`

**Interfaces:**
- Consumes: `Video`, `Line`, `JointObs`, `DistressObs`, `LaneObs`, `RunInfo` (Task 4).
- Produces:
  - `double line_y(const Line&, double x);` and `class TrackJoint { public: explicit TrackJoint(std::vector<JointObs>); int first_frame() const; int last_frame() const; double y_at(int frame, double x) const; std::optional<Line> line_on(int frame) const; }` — exact port of `pcc_core/joints.py` `line_y` / `Joint` (cached per-frame a,b; interpolation; degree-1 extrapolation over the first/last 5 frames).
  - `struct Keyframe { int frame; Line line; };` `struct ManualJoint { QString key; std::vector<Keyframe> keys; };` `struct JointEdits { QSet<QString> deleted; std::vector<QStringList> same; std::vector<int> promoted /*fragment track ids*/; std::vector<ManualJoint> manual; int next_manual = 1; };`
  - `class JointSet { public: JointSet(const Video&, const JointEdits&); int size() const; QString key(int i) const; QString kind(int i) const /*"ai"|"fragment"|"manual"*/; int first_frame(int i) const; int last_frame(int i) const; double y_at(int i, int frame, double x) const; std::optional<Line> detected(int i, int frame) const; int index_of(const QString& key) const; };` — joints in road order.
  - `struct SlabDef { QString near, far; int entrance_frame, exit_frame; QString key() const { return near + '|' + far; } };` `std::vector<SlabDef> slabs_of(const JointSet&);`
  - `std::vector<QHash<QString,int>> auto_counts(const Video&, const JointSet&, const std::vector<SlabDef>&);` (index = slab, class name → count, every `counted_columns()` key present) — port of `assign_distresses(max_gap = max_distress_misses)` (binary search with fallback scan, same-id pieces) + `count_slab_distresses`.
  - `struct JointDraw { QString key; Line line; QString how /*"detected"|"estimated"|"edge"*/; bool on_slab; };` `std::vector<JointDraw> joint_lines(const Video&, const JointSet&, const SlabDef* slab, int processed_frame);` — port of `slab_joint_lines` (lane extension uses `Video::lanes`, lines across `[left_x, right_x]` when the lane is known, else the line's own ends) plus every other joint whose y at the centre column is inside the image (`estimated`).
- Rules not in Part 1 (my calls, spec "Joint edits"):
  - AI joints from `joints.csv`/`ai_joint_of`; `deleted` removes keys; each `same` group becomes one joint (observations united, key = smallest member key by joint id); a promoted fragment track becomes joint `T<id>` from its observations; order AI/fragment joints by `(last_frame, -y at last frame)` as Part 1.
  - Manual joint: on its first keyframe frame F, its neighbours are the nearest non-manual joints below (near, larger y) and above (far) at the centre column. On any frame f its y at x = `y_near(f,x) − t(x)·(y_near(f,x) − y_far(f,x))`, where `t` at the line's two ends is taken from the keyframe nearest in frame (linear between the two surrounding keyframes). With one neighbour only, it keeps its keyframe offset from that neighbour. `first_frame`/`last_frame` = the neighbours' values blended by `t` at the centre (rounded); with one neighbour, that neighbour's ± the frame offset of the keyframe. It is inserted in road order between its neighbours.

- [ ] **Step 1: Failing tests:**
  - `Joints.TrackJointMatchesPython` (values from `pcc_core.joints.Joint` on the same obs: `y_at(15,320)==150` for frames 10/20 at y 100/200; extrapolation `y_at(30,320)≈300`).
  - `Joints.NoEditsReproduceSlabsCsv` — the parity test: on the fixture, `slabs_of(JointSet(v, {}))` has 11 slabs whose `video_frame(entrance/exit)` equal `slabs.csv`'s `entrance_frame/exit_frame`, and `auto_counts` equals every counted column of every row.
  - `Joints.DeleteJointMergesSlabs` (delete `J6` → 10 slabs, the slab `J5|J7` has entrance of J5 and exit of J7).
  - `Joints.SameJointMergesTracks` (same `{J6, J7}` → 11 joints, key `J6`).
  - `Joints.PromotedFragmentBecomesJoint` (promote track 86 → 13 joints, key `T86` present).
  - `Joints.ManualJointSplitsSlab` (manual joint drawn on processed frame 300 as a horizontal line across 100..540 at y = the mean of J5's and J6's y at the centre column on that frame → 12 slabs, slab keys `J5|M1` and `M1|J6`; its y at frame 300 equals the drawn y; at frame 310 it lies strictly between J5's and J6's y).
  - `Joints.ManualJointWithOneNeighbour` (manual joint drawn on the last processed frame 653 at y 100, above J11 (y ≈ 380 there) → 12 slabs, last slab key `J11|M1`; on frame 640 its y − J11's y equals the keyframe offset).
  - `Joints.JointLinesEdgesLikePython` (slab 5 on processed frame 331: J5 `how == "edge"` at y 639, J6 `detected`).
- [ ] **Step 2:** build + `ctest -R Joints` → FAIL.
- [ ] **Step 3:** Implement per the interfaces and rules.
- [ ] **Step 4:** `ctest --test-dir cpp/review_app/build` → all pass.
- [ ] **Step 5: Commit** `git add cpp/review_app/src/core/joints.* cpp/review_app/CMakeLists.txt && git commit -m "PCC Review: joint rules and joint edits"`

---

### Task 6: `core/review_state`: review files and `slabs_reviewed.csv`

**Files:** Create `cpp/review_app/src/core/review_state.{h,cpp}`; Modify `src/core/expiry.{h,cpp}` (`newest_review_date(const QStringList& status_files)`); Test `tests/test_pcc.cpp`

**Interfaces:**
- Consumes: Tasks 4–5; old `atomic_write_text`, `presence::{touch,leave,others}` (dir = `<video>/review/review_presence`).
- Produces:
  - `struct SlabStatus { QString status /*"unreviewed"|"reviewed"*/; bool flagged = false; QString comment, reviewer, time; };`
  - `class ReviewState { public: explicit ReviewState(const QString& video_dir); JointEdits edits() const; QHash<QString,int> adjustments(const QString& slab_key) const; SlabStatus status(const QString& slab_key) const; QSet<int> edited_frames() const; void set_edits(const JointEdits&, const QSet<QString>& live_slab_keys, const QString& reviewer); void adjust(const QString& slab_key, const QString& cls, int delta, int auto_count, const QString& reviewer); void set_status(const QString& slab_key, const SlabStatus&); void note_frame_edited(int video_frame); void save(); QString status_path() const; };` — `review_status.json` = `{"version":1,"slabs":{key:{status,flagged,comment,reviewer,time,adjust:{cls:delta}}},"frames_edited":[…]}`; `joints_reviewed.json` = `{"version":1,"deleted":[…],"same":[[…]],"promoted":[…],"manual":[{"key","keys":[{"frame","xl","yl","xr","yr"}]}],"next_manual":n,"log":[{"time","reviewer","what"}]}` (frames in video frames on disk). `set_edits` drops status/adjustments of keys not in `live_slab_keys` and logs it. `adjust` keeps `auto + delta >= 0`. `save()` re-reads the files and merges per slab key / per frame before the atomic write (old `ResultsDir::update_status` semantics).
  - `bool is_locked_by_other(const QString& video_dir, const QString& reviewer, QString* who);` (fresh presence of another reviewer/host).
  - `double slab_length_ft(const Video&, const JointSet&, const SlabDef&);` GPS distance (haversine, ft) between the near and far joints' `last_frame` positions in `gps.csv`; NaN without GPS.
  - `void write_slabs_reviewed(const Video&, const JointSet&, const std::vector<SlabDef>&, const std::vector<QHash<QString,int>>& auto_counts, const ReviewState&, const QHash<QString,QString>& new_images /*slab key → review/slabs/…*/, const QString& path);` — one row per slab, `slab_id` = index, times `%.3f` of `video_frame/fps`, GPS `%.7f` from `gps.csv`, counts = auto + adjustment, `overlay_image` = the AI row's image when (near, far) are the AI slab's joints (`J<k>|J<k+1>`), else `new_images[key]`.
- [ ] **Step 1: Failing tests:** `ReviewState.NoEditsWriteIdenticalCsv` (byte-identical to the fixture `slabs.csv`); `ReviewState.AdjustmentsAddAndNeverNegative` (`adjust("J5|J6","Piece",-9,3,…)` → written `Piece == 0`); `ReviewState.RoundTripAndMergeWithOtherWriter` (two `ReviewState` objects on one folder set different slab statuses and both `save()`; a third sees both); `ReviewState.DeletedSlabDropsAdjustments` (adjust `J5|J6`, then `set_edits` with `J6` deleted → `adjustments("J5|J6")` empty, log has one entry); `ReviewState.LockedByFreshPresenceOnly` (presence of "bob" now → locked, who == "bob"); `ReviewState.StalePresenceDoesNotLock` (presence file 6 min old → not locked); `ReviewState.SlabLengthFromGps` (slab 0 of the fixture → between 5 and 60 ft); `Expiry.NewestReviewDateFromStatusFiles`.
- [ ] **Step 2:** build + `ctest -R "ReviewState|Expiry"` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `ctest --test-dir cpp/review_app/build` → all pass.
- [ ] **Step 5: Commit** `git add cpp/review_app/src/core && git commit -m "PCC Review: review state and slabs_reviewed.csv"`

---

### Task 7: Main window: slab tree, frame scrubber, canvas with joints, polygon tools and SAM

**Files:** Create `src/main.cpp`, `src/ui/{main_window,slab_tree,frame_scrubber,dialogs}.{h,cpp}` (dialogs: Settings — model folder, SAM model, SAM device, long-slab threshold ft default 30 — SignIn, Flag, Shortcuts, copied/trimmed); Modify `src/ui/canvas.{h,cpp}` (joint layer); `CMakeLists.txt` (`PccReview`, `dr_ui_smoke`); Test `tests/test_pcc.cpp` (Scrubber), `tests/ui_smoke.cpp` (new, modelled on the old one)

**Interfaces:**
- Consumes: Tasks 3–6.
- Produces:
  - Canvas: `void set_joint_lines(const std::vector<JointDraw>&);` (drawn above polygons: `on_slab` thick yellow, others thin grey, `estimated` dashed, label `<key>` inside the image).
  - `class FrameScrubber : QWidget` — `void set_frames(const std::vector<int>& video_frames, int lo, int hi);` `int current() const;` signals `frame_changed(int video_frame)`; prev/next (←/→), play/pause (Space) at `processed_fps / label_every` × speed (0.5/1/2/4); `static int nearest_in(const std::vector<int>& frames, int lo, int hi, QString* note)` (the range's frames; if none, the nearest exported frame and a note "no exported frame in this slab; showing frame N").
  - `class SlabTree : QWidget` — videos → slabs (`slab i  <near>–<far>  ~N ft`, ⚠ over the threshold, status icon reviewed/flagged/edited/changed), per-video `reviewed/total`, filter All/Unreviewed/Reviewed/Flagged/Long, unreadable videos greyed with their error; signal `slab_activated(int video, int slab)`.
  - MainWindow: open folder (arg 1 or File › Open), sign-in, presence per video (60 s heartbeat), read-only banner, per-frame load/save of `labels_reviewed` (save on frame change, `note_frame_edited`), all kept canvas tools and actions ported from old `main_window.cpp` (`build_actions`, `ensure_sam`, `on_sam_prompt`, `toggle_sam_region`, `to_sam`, clipboard, `paste_to_next_frames` over the slab's exported frames, `apply_to_frames`, split view `build_split_view`/`load_ai_pane`/`sync_view`, `set_mode`, `update_enabled`, `check_expiry`), polygon labels in `"image"` label space (`pixel = norm × (w, h)`).
- [ ] **Step 1: Failing tests:** `Scrubber.RangeFrames` (`nearest_in({0,3,6,9},2,7)` → 3, note empty); `Scrubber.NearestFrameWhenRangeEmpty` (`nearest_in({0,30},12,20)` → 30, note non-empty; a tie picks the lower frame: `nearest_in({0,30},10,20)` → 0). `ui_smoke` part A on a temp copy of the fixture: window opens, tree lists `GX010225_cropped` (11 slabs) and `OldTracker` greyed; activate slab 5 → scrubber range video frames 253..360, image shown; step → next exported frame; Polygon Delete a region over a Piece → `review/labels_reviewed/<stem>.txt` written on frame change and differs from the AI file; Add polygon + undo; switch to AI vs Human; SAM click + accept adds a polygon (skipped with a message if no models found); screenshots written when a directory argument is given.
- [ ] **Step 2:** build + `ctest -R "Scrubber|dr_ui_smoke"` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `ctest --test-dir cpp/review_app/build` → all pass; `./cpp/review_app/build/PccReview output/joints_test` opens (WSLg) — check by eye that joint lines and polygons line up with the image.
- [ ] **Step 5: Commit** `git add cpp/review_app/src cpp/review_app/CMakeLists.txt && git commit -m "PCC Review: main window, slab tree, frame scrubber, polygon and SAM tools"`

---

### Task 8: Slab panel: counts, review status and joint editing

**Files:** Create `src/ui/slab_panel.{h,cpp}`, `src/core/slab_image.{h,cpp}`; Modify `src/ui/{main_window,canvas}.{h,cpp}`; Test `tests/ui_smoke.cpp` part B, `tests/test_pcc.cpp`

**Interfaces:**
- Consumes: Tasks 5–7.
- Produces:
  - `class SlabPanel : QWidget` — shows `Slab i (<near>–<far>)`, length, per counted class `final` with −/+ and the auto value greyed when different; buttons **Add joint**, **Delete joint ▾** (this slab's two joints), **Same joint ▾** (with the neighbouring joint), **Restore fragment ▾** (fragments seen in the slab's range), **Mark reviewed ✓** (Enter; moves to the next unreviewed slab), **Flag…**, **Reset slab to AI** (drops adjustments); the non-modal "Added <class> – count it? [+1]" after an Add/SAM/paste of a counted class on this slab's frames; signals for each.
  - Canvas `Tool::Joint`: two clicks draw a line (clamped to the image) → signal `joint_drawn(Line)`; dragging a manual joint's line moves it → `joint_moved(QString key, Line)` (becomes a keyframe on the current frame). AI joints are not draggable.
  - MainWindow keeps a per-video `QUndoStack` of `JointEdits` snapshots (undo/redo for joint edits when the canvas has no pending polygon edit), recomputes `JointSet`/`slabs_of`/`auto_counts` after every joint edit, calls `ReviewState::set_edits`, refreshes tree/panel, and re-selects the slab now covering the viewed frame.
  - `QString render_slab_image(const Video&, const JointSet&, const SlabDef&, const Polygons& human_or_ai, int video_frame, const QString& review_dir);` → writes `review/slabs/slab_<key with | → _>.jpg` (exported frame whose slab middle is nearest the image centre, polygons and the slab's joint lines drawn, 640×640) and returns the path relative to the video folder. Save (Ctrl+S, frame change, slab change, close) writes `review_status.json`, `joints_reviewed.json`, new slab images and `slabs_reviewed.csv`.
- [ ] **Step 1: Failing tests:** `SlabImage.WritesImageForNewSlab` (manual joint splitting slab 5 → file exists, readable, 640×640); `ui_smoke` part B: on slab 5 press + on `Piece` → panel shows auto+1 and `slabs_reviewed.csv` row 5 `Piece` = auto+1 after save; Joint tool two clicks across the lane on a frame of slab 5 → tree lists 12 slabs, new slabs marked "changed – recheck", `review/slabs/` has 2 images referenced from `slabs_reviewed.csv`; undo → 11 slabs; Delete joint `J6` while viewing slab 5 → 10 slabs, view on slab `J5|J7` (Review Focus 2); Mark reviewed → status file has `reviewed` and the tree advances; a presence file of "bob" written into the video → reopening shows the read-only banner and Add joint is disabled.
- [ ] **Step 2:** build + `ctest -R "SlabImage|dr_ui_smoke"` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `ctest --test-dir cpp/review_app/build` → all pass; `make test` (Python) → all pass.
- [ ] **Step 5: Commit** `git add cpp/review_app/src && git commit -m "PCC Review: slab panel, counts and joint editing"`

---

### Task 9: Packaging, docs and end-to-end check

**Files:** Create `cpp/review_app/README.md`, `cpp/review_app/review_app_install_guide.md` (Windows) and `…_macos.md` (adapted from the old guides: names, paths, presets, models, expiry, "open `output/<project>` from the shared folder"); Modify `CMakePresets.json` (names/paths), `CMakeLists.txt` install rules (`PccReview`, models), `pcc_core/README.md` (new "Review app" section: what reviewers do, files in `review/`, then `make deliver`), `implement/mtc-pcc-ai-deploy-plan.md` (status).

- [ ] **Step 1:** `cmake --install cpp/review_app/build --prefix /tmp/claude-1000/s/826439023382/scratchpad/pccreview-dist` → `PccReview`, `sam_probe`, `models/` present; `…/sam_probe cpp/review_app/tests/data/pcc_clip/GX010225_cropped/labels/images/GX010225_cropped_f000300.jpg 320,400` prints a polygon and the device.
- [ ] **Step 2:** End-to-end on a copy: `cp -r output/joints_test /tmp/claude-1000/s/826439023382/scratchpad/e2e/output/` then open it in `PccReview`, split slab 5 with a manual joint, +1 a count, mark two slabs reviewed, save, quit; `venv/bin/python generate-pcc-deliverables.py -p joints_test --output-root …/e2e/output --deliverables-root …/e2e/deliverables --kmz` → prints `reviewed GX010225_cropped: 2/12 slabs`, 12 slabs in the bundle, no image-link errors.
- [ ] **Step 3:** `ctest --test-dir cpp/review_app/build` and `make test` → all pass.
- [ ] **Step 4: Commit** `git add cpp/review_app/README.md cpp/review_app/*.md cpp/review_app/CMakePresets.json cpp/review_app/CMakeLists.txt pcc_core/README.md implement/mtc-pcc-ai-deploy-plan.md && git commit -m "PCC Review: packaging and docs"`
- [ ] **Step 5:** Hand-off to the user: build on a Windows PC (`cmake --preset windows`, SAM on DirectML) and a MacBook (`cmake --preset macos`) following the guides; these can't be run from WSL.
