# Joint-based slabs (pcc_core) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `pcc_core` divides slabs by transverse joints (slab = span between two consecutive joints) and writes the joint list, per-frame joint positions and per-frame GPS that the review app (Part 2) will edit.

**Architecture:** Pure rules in a new `pcc_core/joints.py` (joint geometry, joint list, slabs, distress assignment). A new `pcc_core/joint_run.py` collects per-frame observations during `process_video`, applies the rules at the end, writes `joints.csv`, `joint_frames.csv`, `gps.csv`, and renders slab overlays in a short second pass over the video. `process_video` branches on the new config `slab_mode: joints | tracker`; `tracker` is today's behaviour, unchanged.

**Tech Stack:** Python 3.12, numpy, OpenCV, supervision, pytest (`make test`; real model: `make test-slow`).

**Spec:** `docs/superpowers/specs/2026-12-12-pcc-review-app-design.md` (Part 1)

## Global Constraints
- `slab_mode` default `joints`; `tracker` reproduces today's output exactly (`test_legacy_mode_matches_v7_exactly` passes with `slab_mode='tracker'`).
- New config `min_joint_frames: 7` (frames at `reference_fps`), added to `FRAME_THRESHOLDS` so it scales like the others.
- Joint = Transverse_joint track(s) seen on **more than** `min_joint_frames` processed frames; shorter tracks are fragments (written to `joint_frames.csv` with blank `joint_id`, not used).
- Joints ordered by last-seen frame; tie → the one lower in the image (larger y) first. `joint_id` 0..n-1 in that order.
- Slab k = joints k (near) and k+1 (far); `slab_id` = k; `entrance_frame` = first frame joint k is seen, `exit_frame` = last frame joint k+1 is seen. Slabs before the first / after the last joint are not written.
- Distress → slab: per frame, the slab whose two joints bracket the centroid (joint y evaluated at the distress x); majority over the distress's frames; ignored if outside the left/right longitudinal joints on more than half of the frames where both are seen. Counted with the unchanged `count_slab_distresses`.
- All frame numbers written to CSVs are **original video frames** (`processed * frame_stride`), as in `slabs.csv` today. Coordinates are in imgsz×imgsz model space.
- `slabs.csv` columns unchanged (`CSV_COLUMNS`).
- New files per video: `joints.csv` (`joint_id,track_ids,first_frame,last_frame,frames_seen,kind`; `track_ids` `;`-joined; `kind` = `ai`), `joint_frames.csv` (`video_frame,joint_id,track_id,x_left,y_left,x_right,y_right`, 1 decimal), `gps.csv` (`video_frame,time_s,lat,lon`; lat/lon blank without GPS). `run.json` gains `slab_mode`.
- `configs/default.yaml`: `slab_mode: joints`, `min_joint_frames: 7`, `label_every: 3`.
- In joints mode `detections.csv`'s `slab_id` column is left blank (the app derives slabs itself).

## Review Focus
1. A video with 0 or 1 joints → `slabs.csv` with only the header, `joints.csv` still written, no crash. (Task 5 test)
2. Frame stride > 1 (60/120 fps) → every frame number in the four CSVs is a video frame; thresholds scaled. (Task 5 test)
3. Video without GPS → `gps.csv` rows with blank lat/lon, `slabs.csv` blank coordinates. (Task 5 test)
4. A Transverse_joint mask that is a narrow vertical blob (x extent < 2 px) → a horizontal line, no fit failure. (Task 2 test)
5. Two tracks merged into one joint that both appear on the same frame → `y_at` averages them. (Task 3 test)

---

### Task 1: Config `slab_mode`, `min_joint_frames`, CLI flag

**Files:**
- Modify: `pcc_core/config.py`, `configs/default.yaml`, `pcc_core/cli.py`
- Test: `tests/test_slab_mode.py` (new)

**Interfaces:**
- Produces: `PipelineConfig.slab_mode: str = 'joints'`, `PipelineConfig.min_joint_frames: int = 7` (in `FRAME_THRESHOLDS`); `load_config` raises `ValueError` mentioning `slab_mode` for values other than `joints`/`tracker`; CLI `run --slab-mode {joints,tracker}` → `cfg_kwargs['slab_mode']`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from pcc_core.cli import build_parser
from pcc_core.config import PipelineConfig, load_config

def test_slab_mode_defaults_to_joints():
    assert PipelineConfig().slab_mode == 'joints'
    assert load_config().slab_mode == 'joints'

def test_bad_slab_mode_rejected():
    with pytest.raises(ValueError, match='slab_mode'):
        load_config(slab_mode='lanes')

def test_min_joint_frames_scales_with_processed_fps():
    assert load_config().min_joint_frames == 7
    assert PipelineConfig(frame_stride=1).for_video(60.0).min_joint_frames == 14
    assert PipelineConfig().for_video(60.0).min_joint_frames == 7   # auto stride 2 -> 30 fps

def test_default_yaml_keeps_every_third_label_frame():
    assert load_config().label_every == 3

def test_cli_slab_mode_flag():
    args = build_parser().parse_args(['run', '-i', 'x.mp4', '--slab-mode', 'tracker'])
    assert args.slab_mode == 'tracker'
```

- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_slab_mode.py -v` — expected: FAIL (`slab_mode` unknown).
- [ ] **Step 3: Implement.** Add the two fields after `min_num_frames_for_distress`, add `'min_joint_frames'` to `FRAME_THRESHOLDS`, validate `slab_mode` in `load_config`. YAML: add `slab_mode: joints` + comment, `min_joint_frames: 7` under the lifetimes block, change `label_every: 1` → `3`. CLI: `r.add_argument('--slab-mode', choices=['joints', 'tracker'], help='how slabs are divided (config default: joints)')`, pass `slab_mode=args.slab_mode` in `cfg_kwargs`. In `cmd_run.done()`, a video also counts as unfinished when `cfg.slab_mode == 'joints'` and `joints.csv` is missing (so old tracker outputs are redone).
- [ ] **Step 4: Run** `venv/bin/python -m pytest -v` — expected: all pass (pipeline ignores `slab_mode` until Task 5).
- [ ] **Step 5: Commit** `git add pcc_core/config.py configs/default.yaml pcc_core/cli.py tests/test_slab_mode.py && git commit -m "Add slab_mode and min_joint_frames config"`

---

### Task 2: Joint geometry (`mask_center_line`, `Joint.y_at`)

**Files:**
- Create: `pcc_core/joints.py`
- Modify: `pcc_core/legacy_tracking.py` (`extract_distress_data` adds `'line'` to each Transverse_joint entry)
- Test: `tests/test_joints.py` (new)

**Interfaces:**
- Produces:
  - `Line = tuple[float, float, float, float]` (x_left, y_left, x_right, y_right)
  - `mask_center_line(mask: np.ndarray) -> Line | None` — `None` for an empty mask; least-squares `y = a·x + b` over the mask pixels, endpoints at the min/max mask column; if the column extent is < 2 px, a horizontal line at the mean y.
  - `line_y(line: Line, x: float) -> float` — y of the line at x, extended linearly beyond its ends; a line with `x_right - x_left < 1` returns the mean of its two y.
  - `@dataclass JointObs: frame: int; track_id: int; line: Line` (frame = processed index)
  - `@dataclass Joint: joint_id: int; track_ids: list[int]; obs: list[JointObs]` with properties `first_frame`, `last_frame`, `frames_seen` (distinct frames) and `y_at(frame: int, x: float) -> float`.
  - Transverse_joint entries in `FrameDetections.data['Transverse_joint']` gain `'line': Line | None`.

`y_at` rule (the tests don't fully determine it): per frame, the mean of `line_y` over that frame's observations; between observed frames, linear interpolation; before the first / after the last observed frame, linear extrapolation with the slope of a degree-1 fit over the first / last ≤ 5 observed frames (constant if only one frame).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from pcc_core.joints import Joint, JointObs, line_y, mask_center_line

def test_mask_center_line_tilted():
    m = np.zeros((640, 640), bool)
    for x in range(100, 500):
        y = int(round(200 + 0.1 * (x - 100)))
        m[y - 2:y + 3, x] = True
    xl, yl, xr, yr = mask_center_line(m)
    assert (xl, xr) == (100, 499)   # yl/yr come from a fit: compare with a tolerance
    assert abs(yl - 200) < 1.5 and abs(yr - 239.9) < 1.5

def test_mask_center_line_narrow_blob_is_horizontal():
    m = np.zeros((640, 640), bool)
    m[300:320, 200] = True
    assert mask_center_line(m) == (200, 309.5, 200, 309.5)

def test_mask_center_line_empty():
    assert mask_center_line(np.zeros((10, 10), bool)) is None

def test_line_y_at_x_and_beyond():
    assert line_y((0, 100, 600, 160), 300) == 130
    assert line_y((0, 100, 600, 160), 900) == 190

def _j(frames_y):
    return Joint(0, [5], [JointObs(f, 5, (0, y, 640, y)) for f, y in frames_y])

def test_y_at_interpolates_between_frames():
    assert _j([(10, 100), (20, 200)]).y_at(15, 320) == 150

def test_y_at_extrapolates_outside_seen_frames():
    j = _j([(10, 100), (20, 200)])
    assert j.y_at(30, 320) == pytest.approx(300) and j.y_at(0, 320) == pytest.approx(0)

def test_y_at_single_frame_is_constant():
    assert _j([(10, 100)]).y_at(50, 0) == 100
```

- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_joints.py -v` — expected: FAIL (module missing).
- [ ] **Step 3: Implement** the interfaces above in `pcc_core/joints.py` (no imports from `legacy_tracking`); in `extract_distress_data` set `'line': mask_center_line(mask)` on the Transverse_joint dict (import from `.joints`).
- [ ] **Step 4: Run** `venv/bin/python -m pytest -v` — expected: all pass.
- [ ] **Step 5: Commit** `git add pcc_core/joints.py pcc_core/legacy_tracking.py tests/test_joints.py && git commit -m "Add joint centre lines and joint position interpolation"`

---

### Task 3: Joint list (`build_joints`)

**Files:** Modify `pcc_core/joints.py`; Test `tests/test_joints.py`

**Interfaces:**
- Consumes: `JointObs`, `Joint` (Task 2); `PipelineConfig.min_joint_frames`, `similar_y_limit_px`, `max_jt_misses` (the **resolved** config, already scaled).
- Produces: `build_joints(obs: list[JointObs], cfg: PipelineConfig) -> tuple[list[Joint], list[int]]` — (joints ordered with `joint_id` 0..n-1, fragment track ids sorted).

Merge rule (union-find over the non-fragment tracks A, B), evaluated at x = `cfg.imgsz / 2`:
- they share frames and the mean |y_A − y_B| over the shared frames < `similar_y_limit_px`; or
- B starts 1..`max_jt_misses` frames after A ends and |A.y_at(B.first_frame) − y_B(B.first_frame)| < 2 × `similar_y_limit_px` (and the same with A and B swapped).

- [ ] **Step 1: Write the failing tests**

```python
from pcc_core.config import PipelineConfig
from pcc_core.joints import build_joints

CFG = PipelineConfig()   # min_joint_frames 7, similar_y_limit_px 20, max_jt_misses 8, imgsz 640

def _track(tid, frames, y_of):
    return [JointObs(f, tid, (0, y_of(f), 640, y_of(f))) for f in frames]

def test_short_tracks_are_fragments():
    joints, frags = build_joints(_track(1, range(0, 20), lambda f: 100 + 10 * f)
                                 + _track(2, range(0, 7), lambda f: 400.0), CFG)
    assert [j.track_ids for j in joints] == [[1]] and frags == [2]

def test_overlapping_duplicate_tracks_merge_and_average():
    obs = _track(1, range(0, 30), lambda f: 100 + 10 * f) + _track(2, range(10, 40), lambda f: 106 + 10 * f)
    (j,), _ = build_joints(obs, CFG)
    assert j.track_ids == [1, 2] and (j.first_frame, j.last_frame) == (0, 39)
    assert j.y_at(20, 320) == 303          # mean of 300 and 306 on a shared frame

def test_overlapping_far_apart_tracks_stay_separate():
    obs = _track(1, range(0, 30), lambda f: 100 + 10 * f) + _track(2, range(10, 40), lambda f: 10 * f - 100)
    assert len(build_joints(obs, CFG)[0]) == 2

def test_track_continuation_merges_within_max_jt_misses():
    obs = _track(1, range(0, 20), lambda f: 100 + 10 * f) + _track(2, range(24, 41), lambda f: 100 + 10 * f)
    assert len(build_joints(obs, CFG)[0]) == 1

def test_long_gap_does_not_merge():
    obs = _track(1, range(0, 20), lambda f: 100 + 10 * f) + _track(2, range(32, 50), lambda f: 100 + 10 * f)
    assert len(build_joints(obs, CFG)[0]) == 2

def test_order_by_last_seen_then_lower_in_image():
    obs = (_track(7, range(0, 30), lambda f: 10 * f)          # last 29, y 290
           + _track(8, range(0, 30), lambda f: 200 + 10 * f)  # last 29, y 490 -> nearer, first
           + _track(9, range(0, 20), lambda f: 300 + 10 * f)) # last 19 -> first of all
    joints, _ = build_joints(obs, CFG)
    assert [j.track_ids for j in joints] == [[9], [8], [7]] and [j.joint_id for j in joints] == [0, 1, 2]
```

- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_joints.py -v` — expected: the new tests FAIL.
- [ ] **Step 3: Implement** `build_joints` per the rule above; `track_ids` sorted ascending.
- [ ] **Step 4: Run** `venv/bin/python -m pytest tests/test_joints.py -v` — expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Build the transverse joint list from joint tracks" -- pcc_core/joints.py tests/test_joints.py`

---

### Task 4: Slabs and distress assignment

**Files:** Modify `pcc_core/joints.py`; Test `tests/test_joints.py`

**Interfaces:**
- Consumes: `Joint` (Tasks 2–3); `count_slab_distresses` from `pcc_core/counting.py` (unchanged).
- Produces:
  - `@dataclass JointSlab: slab_id: int; near: int; far: int; entrance_frame: int; exit_frame: int` (joint ids; processed frames)
  - `build_slabs(joints: list[Joint]) -> list[JointSlab]`
  - `@dataclass DistressObs: frame: int; track_id: int; cls: str; x: float; y: float`
  - `@dataclass LaneObs: frame: int; left_x: float | None; right_x: float | None`
  - `assign_distresses(joints: list[Joint], slabs: list[JointSlab], distress: list[DistressObs], lanes: list[LaneObs]) -> dict[int, list[dict]]` — slab_id → distress dicts in the format `count_slab_distresses` reads: `{'class', 'id', 'first_seen_frame', 'last_seen_frame', 'center_x', 'center'}`, centre = the observation on the last seen frame. Distresses are keyed by `(track_id, cls)`. Every slab id is a key (empty list allowed).

Bracketing on frame f for a distress at (x, y): slab k if `joints[k].y_at(f, x) >= y > joints[k+1].y_at(f, x)` (first k that matches); frames with no bracketing slab cast no vote. Winner = most votes, tie → smaller k; no votes → not assigned.

- [ ] **Step 1: Write the failing tests**

```python
from pcc_core.counting import count_slab_distresses
from pcc_core.joints import DistressObs, LaneObs, assign_distresses, build_slabs

def _three_joints():   # y = 100 + 10f - 200i; joint 0 nearest
    obs = []
    for i in range(3):
        obs += _track(i + 1, [f for f in range(60) if 0 <= 100 + 10 * f - 200 * i < 640],
                      lambda f, i=i: 100 + 10 * f - 200 * i)
    return build_joints(obs, CFG)[0]

def test_slabs_between_consecutive_joints():
    joints = _three_joints()
    s = build_slabs(joints)
    assert [(x.slab_id, x.near, x.far) for x in s] == [(0, 0, 1), (1, 1, 2)]
    assert (s[0].entrance_frame, s[0].exit_frame) == (0, 59) and (s[1].entrance_frame, s[1].exit_frame) == (10, 59)

def test_no_slab_with_fewer_than_two_joints():
    assert build_slabs([]) == [] and build_slabs(_three_joints()[:1]) == []

def test_distress_assigned_by_bracketing_joints():
    joints = _three_joints(); slabs = build_slabs(joints)
    d = [DistressObs(f, 10, 'Patch-M', 300, 10 * f) for f in range(0, 60)]
    out = assign_distresses(joints, slabs, d, [])
    assert [x['id'] for x in out[0]] == [10] and out[1] == []
    assert (out[0][0]['first_seen_frame'], out[0][0]['last_seen_frame'], out[0][0]['center']) == (0, 59, 590)
    assert count_slab_distresses(out[0], CFG)['Patch-M'] == 1

def test_majority_wins_for_distress_crossing_a_joint():
    joints = _three_joints(); slabs = build_slabs(joints)
    d = ([DistressObs(f, 11, 'Spalling-L', 300, 10 * f - 150) for f in range(30, 36)]     # slab 1 (6 frames)
         + [DistressObs(f, 11, 'Spalling-L', 300, 10 * f - 50) for f in range(36, 40)])   # slab 0 (4 frames)
    out = assign_distresses(joints, slabs, d, [])
    assert [x['id'] for x in out[1]] == [11] and out[0] == []

def test_distress_outside_lane_is_ignored():
    joints = _three_joints(); slabs = build_slabs(joints)
    d = [DistressObs(f, 12, 'Patch-L', 50, 10 * f) for f in range(0, 20)]
    lanes = [LaneObs(f, 100.0, 500.0) for f in range(0, 20)]
    assert assign_distresses(joints, slabs, d, lanes) == {0: [], 1: []}

def test_distress_beyond_last_joint_is_not_assigned():
    joints = _three_joints(); slabs = build_slabs(joints)
    d = [DistressObs(f, 13, 'Patch-L', 300, 5.0) for f in range(40, 56)]   # joint 2 is at y = 100..250: above it
    assert assign_distresses(joints, slabs, d, []) == {0: [], 1: []}
```

- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_joints.py -v` — expected: new tests FAIL.
- [ ] **Step 3: Implement** `build_slabs` and `assign_distresses` per the interfaces and rule above.
- [ ] **Step 4: Run** `venv/bin/python -m pytest tests/test_joints.py -v` — expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Divide slabs by joints and assign distresses by position" -- pcc_core/joints.py tests/test_joints.py`

---

### Task 5: Pipeline integration (`joint_run.py`, outputs)

**Files:**
- Create: `pcc_core/joint_run.py`
- Modify: `pcc_core/pipeline.py`, `tests/test_pipeline.py` (existing tests pinned to `slab_mode='tracker'`), `tests/test_regression.py` (`load_config(..., slab_mode='tracker')`)
- Test: `tests/test_joint_pipeline.py` (new)

**Interfaces:**
- Consumes: Tasks 2–4; `FrameDetections` (`data['Transverse_joint']` entries with `id`, `line`; `data['distress']` entries with `id`, `class`, `center_x`, `center`; `data['Longitudinal_joint-Left'/'-Right']['centroids'][i]['center_x']`); `GpsTrack.at`; `count_slab_distresses`.
- Produces:
  - `class JointRecorder: __init__(self, keep_polygons: bool)`, `add(self, fd: FrameDetections, processed: int) -> None` (lane: `left_x` = max of left centroids' x, `right_x` = min of right centroids' x; a Transverse_joint without `line` → horizontal line at its `center_y` from 0 to imgsz; with `keep_polygons`, stores `labels.mask_to_polygon` of every detection mask with its class name, per frame), `finish(self, cfg) -> JointResult`.
  - `@dataclass JointResult: joints: list[Joint]; fragments: list[int]; slabs: list[JointSlab]; distresses: dict[int, list[dict]]; obs: list[JointObs]; polygons: dict[int, list[tuple[str, np.ndarray]]]`
  - `write_joint_csvs(out_dir: Path, result: JointResult, stride: int) -> None` (`joints.csv`, `joint_frames.csv`)
  - `write_gps_csv(path: Path, processed_frames: int, stride: int, fps: float, track: GpsTrack) -> None`
  - `_CsvRows.add_values(slab_id, entry_frame, exit_frame, distresses, overlay_rel)` (processed frames in); the existing `add(slab, rel)` calls it.
  - `process_video` in joints mode: no `SlabTracker`, `JointRecorder.add` every processed frame, `labels.write(..., slabs=[])`, at the end one row per `JointSlab` (overlay `''` until Task 6), the three new CSVs, `run.json['slab_mode']`.

- [ ] **Step 1: Write the failing tests** (`tests/test_joint_pipeline.py`; reuse `_make_video`, `_rows` from `tests/test_pipeline.py` by import)

```python
class FakeJointDetector:
    """Three joints moving down 10 px/frame (y = 100 + 10f - 200i), a 3-frame fragment, lane 100..500,
    Patch-M between joints 0-1, Spalling-L between joints 1-2, Patch-L outside the lane."""
    def __init__(self, joints=3): self.n = joints
    def __call__(self, frame, f):
        data = empty_detection_data()
        for side, x in (('Longitudinal_joint-Left', 100.0), ('Longitudinal_joint-Right', 500.0)):
            data[side]['centroids'].append({'center_x': x, 'center_y': 300.0})
        for i in range(self.n):
            y = 100 + 10 * f - 200 * i
            if 0 <= y < 640:
                data['Transverse_joint'].append({'id': i + 1, 'center_y': y, 'center_x': 300.0, 'line': (100, y, 500, y)})
        if f in (5, 6, 7):
            data['Transverse_joint'].append({'id': 99, 'center_y': 300.0, 'center_x': 300.0, 'line': (100, 300, 500, 300)})
        for tid, cls, x, y in ((10, 'Patch-M', 300.0, 10.0 * f), (11, 'Spalling-L', 300.0, 10.0 * f - 200),
                               (12, 'Patch-L', 50.0, 10.0 * f)):
            if 0 <= y < 640:
                data['distress'].append({'center_x': x, 'center': y, 'id': tid, 'class': cls,
                                         'first_seen_frame': f, 'last_seen_frame': f, 'status': 'active'})
        return FrameDetections(np.zeros((640, 640, 3), np.uint8), sv.Detections.empty(), data, [], 640)

def test_joint_mode_writes_joint_based_slabs(tmp_path):
    video = tmp_path / 'clip.mp4'; _make_video(video, n=60)
    out = tmp_path / 'out'
    rows = _rows(process_video(video, out, PipelineConfig(save_overlays=False), detector=FakeJointDetector()))
    assert [(r['slab_id'], r['entrance_frame'], r['exit_frame']) for r in rows] == [('0', '0', '59'), ('1', '10', '59')]
    assert rows[0]['Patch-M'] == '1' and rows[1]['Spalling-L'] == '1'
    assert all(r['Patch-L'] == '0' for r in rows)
    assert rows[0]['entry_lat'] == ''                                       # no GPS in the fake video
    joints = _rows(out / 'joints.csv')
    assert [(j['joint_id'], j['track_ids'], j['kind']) for j in joints] == [('0', '1', 'ai'), ('1', '2', 'ai'), ('2', '3', 'ai')]
    frag = [r for r in _rows(out / 'joint_frames.csv') if r['track_id'] == '99']
    assert len(frag) == 3 and all(r['joint_id'] == '' for r in frag)
    gps = _rows(out / 'gps.csv')
    assert len(gps) == 60 and gps[0]['lat'] == '' and gps[30]['time_s'] == '1.000'
    assert json.loads((out / 'run.json').read_text())['slab_mode'] == 'joints'

def test_joint_mode_uses_video_frames_with_stride(tmp_path):
    video = tmp_path / 'clip.mp4'; _make_video(video, n=120, fps=60.0)
    rows = _rows(process_video(video, tmp_path / 'out', PipelineConfig(save_overlays=False), detector=FakeJointDetector()))
    assert rows[0]['exit_frame'] == '118'
    assert _rows(tmp_path / 'out' / 'joints.csv')[0]['last_frame'] == '106'   # processed 53 -> video 106

def test_joint_mode_with_one_joint_writes_header_only(tmp_path):
    video = tmp_path / 'clip.mp4'; _make_video(video, n=60)
    out = tmp_path / 'out'
    assert _rows(process_video(video, out, PipelineConfig(save_overlays=False), detector=FakeJointDetector(joints=1))) == []
    assert len(_rows(out / 'joints.csv')) == 1
```
Also change every `PipelineConfig(...)` in `tests/test_pipeline.py` to pass `slab_mode='tracker'`.

- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_joint_pipeline.py -v` — expected: FAIL (no `joints.csv`, tracker rows).
- [ ] **Step 3: Implement** `pcc_core/joint_run.py` and the `process_video` branch per the interfaces. Keep the tracker path byte-for-byte the same.
- [ ] **Step 4: Run** `venv/bin/python -m pytest -v` — expected: all pass (74 old + new).
- [ ] **Step 5: Commit** `git add pcc_core/joint_run.py pcc_core/pipeline.py tests/test_joint_pipeline.py tests/test_pipeline.py tests/test_regression.py && git commit -m "Write joint-based slabs, joint list, joint frames and GPS per frame"`

---

### Task 6: Slab overlays in joints mode

**Files:**
- Modify: `pcc_core/detect.py` (module function `preprocess(frame, cfg) -> tuple[np.ndarray, int]`; `Detector.preprocess` calls it), `pcc_core/joint_run.py`, `pcc_core/pipeline.py`
- Test: `tests/test_joint_pipeline.py`

**Interfaces:**
- Consumes: `JointResult` (Task 5) with `polygons` kept when `cfg.save_overlays`; `display_size`, `write_jpeg` from `pcc_core/overlay.py`.
- Produces: `best_overlay_frame(result: JointResult, slab: JointSlab, center_y: float) -> int` — processed frame in `[entrance, exit]` that has recorded observations, minimising `|(near.y_at(f, imgsz/2) + far.y_at(f, imgsz/2)) / 2 − center_y|`; `render_slab_overlays(video: Path, out_dir: Path, cfg, result, fps: float, track: GpsTrack, disp: tuple[int, int]) -> dict[int, str]` (slab_id → `slabs/slab_NNNN.jpg`). It seeks each chosen video frame (`CAP_PROP_POS_FRAMES`), applies `preprocess`, draws the stored polygons (class colour outline + name), every joint line on that frame (the slab's two joints thicker, labelled `J<id>`), and `Slab <id>`, resizes to `disp`, writes with the GPS at that frame.

- [ ] **Step 1: Write the failing test**

```python
def test_joint_mode_writes_one_overlay_per_slab(tmp_path):
    video = tmp_path / 'clip.mp4'; _make_video(video, n=60)
    out = tmp_path / 'out'
    rows = _rows(process_video(video, out, PipelineConfig(save_overlays=True), detector=FakeJointDetector()))
    assert [r['overlay_image'] for r in rows] == ['slabs/slab_0000.jpg', 'slabs/slab_0001.jpg']
    assert all(cv2.imread(str(out / r['overlay_image'])) is not None for r in rows)

def test_best_overlay_frame_centres_the_slab():
    # slab 0 middle y = 10f; closest to 320 at f = 32
    rec, det = JointRecorder(keep_polygons=False), FakeJointDetector()
    for f in range(60):
        rec.add(det(None, f), f)
    result = rec.finish(PipelineConfig().for_video(30.0))
    assert best_overlay_frame(result, result.slabs[0], 320) == 32
```

- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_joint_pipeline.py -v` — expected: the two new tests FAIL.
- [ ] **Step 3: Implement** per the interfaces; call `render_slab_overlays` from `process_video` in joints mode when `cfg.save_overlays`.
- [ ] **Step 4: Run** `venv/bin/python -m pytest -v` — expected: all pass.
- [ ] **Step 5: Commit** `git add pcc_core/detect.py pcc_core/joint_run.py pcc_core/pipeline.py tests/test_joint_pipeline.py && git commit -m "Render slab overlays for joint-based slabs"`

---

### Task 7: Docs and real-model check on the test clip

**Files:** Modify `pcc_core/README.md` (sections 3 and 4: slabs come from transverse joints; new files `joints.csv`, `joint_frames.csv`, `gps.csv`; `--slab-mode tracker` for the old tracker; `label_every` default 3 → "a 20 s clip gives about 220 frames"; `detections.csv` slab_id blank in joints mode), `implement/mtc-pcc-ai-deploy-plan.md` (status line).

- [ ] **Step 1:** `make test` — expected: all pass.
- [ ] **Step 2:** `make test-slow` — expected: `test_legacy_mode_matches_v7_exactly` PASS (tracker mode unchanged).
- [ ] **Step 3:** `./pcc run -i data/Alameda2025-11-02/GX010225_cropped.mp4 -p test --save-labels --force`, then print `joints.csv` (ids, track ids, frames) and the slab count, next to the tracker's 14 slabs. Expected: about 13 joints → about 12 slabs; tracks 64/65 either merged or listed as two joints (report which). Open 3–4 `slabs/slab_*.jpg` to check the joint lines sit on the joints.
- [ ] **Step 4:** Show the user the joint list, slab count and a few overlays, and ask them to compare with what they see in the video before Part 2.
- [ ] **Step 5: Commit** `git add pcc_core/README.md implement/mtc-pcc-ai-deploy-plan.md && git commit -m "Document joint-based slabs"`
