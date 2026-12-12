# PCC Deliverables Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `generate-pcc-deliverables.py -p <project>` copies `output/<project>/` results into a client bundle `deliverables/<project>/` with a multi-zoom Google Earth map (star → line → slab icons) and an optional KMZ.

**Architecture:** `pcc_core/kml.py` builds KML text from plain data (videos → slab points) and writes the KMZ; `pcc_core/deliverables.py` finds finished videos, copies files, rebuilds `all_slabs.csv`, writes README, calls the KML builder, and holds the CLI. `generate-pcc-deliverables.py` is a 3-line wrapper.

**Tech Stack:** Python stdlib (`csv`, `zipfile`, `shutil`, `xml.sax.saxutils`, `xml.etree` in tests), OpenCV for KMZ resizing, pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-pcc-deliverables-design.md`

The project is not a git repo: skip commit steps.

## Global Constraints
- Slab popup image = the existing `<video>/slabs/slab_XXXX.jpg`, unchanged; no pipeline change.
- One star per video. `.kml` always; `.kmz` only with `--kmz`, images 960 px wide.
- `labels/` excluded by default; `--include-labels` copies it. `process.log`, `run.json` never copied.
- Slab position = `exit_lat`, `exit_lon`. Line = slab exit points ordered by `exit_time_s`. Star = middle point of that ordered list (`points[len//2]`).
- Worst severity over the 15 `-L/-M/-H` columns of `DISTRESS_COLUMNS` (`Piece` ignored): `none` green `ff00ff00`, `L` yellow `ff00ffff`, `M` orange `ff0080ff`, `H` red `ff0000ff` (KML aabbggrr).
- Region = square of side `region_m` (default 1000 m) centred on the star. Lod: star `0..line_px`, line `line_px..slab_px`, slabs `slab_px..-1`. Defaults `line_px=256`, `slab_px=2048`.
- Icons: star `http://maps.google.com/mapfiles/kml/shapes/star.png`; slab `http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png` tinted by severity. Line colour `ffffaa00`, width 4.
- Existing destination → refuse unless `--force` (then `rmtree` and rebuild). `--dry-run` writes nothing.

## Review Focus
1. A video whose slabs have blank lat/lon (no GPS) → its files are still delivered; no map features for it; warning lists it. Rows with partially blank GPS are skipped individually.
2. A video with exactly one GPS slab → star + one slab placemark, no LineString (needs ≥ 2 points).
3. A slab whose overlay image is missing (run with `--no-overlays`) → slab placemark without `<img>`, warning; href check doesn't fail on it.
4. A project with zero finished videos (or a missing `output/<project>/`) → exit code 1 with a clear message, nothing written.
5. Video folder names containing `&`, `<` or spaces → KML text escaped, `<img src>` percent-encoded (`urllib.parse.quote`), file still resolves.

---

### Task 1: KML builder — `pcc_core/kml.py`

**Files:** Create `pcc_core/kml.py`; Test `tests/test_kml.py`

**Interfaces — Produces:**
- `@dataclass SlabPoint`: `video: str`, `slab_id: int`, `exit_time_s: float`, `lat: float`, `lon: float`, `counts: dict[str, int]`, `image: str | None` (path relative to bundle root, POSIX).
- `@dataclass VideoTrack`: `name: str`, `slabs: list[SlabPoint]` (only slabs with GPS).
- `worst_severity(counts: dict[str, int]) -> str` → `'none' | 'L' | 'M' | 'H'`.
- `build_kml(title: str, videos: list[VideoTrack], *, href=lambda s: s.image, line_px=256, slab_px=2048, region_m=1000.0) -> str`. Structure: Document(name=title) > 6 Styles (`star`, `slab-none`, `slab-L`, `slab-M`, `slab-H`, `line`) > one Folder per video (name = video) containing: Placemark `star` (Region Lod 0..line_px), Placemark `line` (Region line_px..slab_px, omitted if < 2 slabs), Folder `slabs` (Region slab_px..-1) with one Placemark per slab named `Slab <id>`, `styleUrl #slab-<sev>`, description CDATA = video, slab id, `t = <exit_time_s> s`, HTML table of non-zero counts, then `<img src='<quoted href>' style='max-width:960px'>` when `href(s)` is not None. Videos with no slabs are skipped.
- `verify_kml_image_hrefs(kml_text: str, root: Path) -> list[str]` — moved logic from `util/build_project_deliverables.py` (takes text, unquotes hrefs); returns missing hrefs.

- [ ] **Step 1: Write failing tests** in `tests/test_kml.py` (helper `_track(name, n)` makes n SlabPoints along a line near 37.776, -122.295, images `"<name>/slabs/slab_000i.jpg"`):
  - `test_worst_severity`: `{}`→`'none'`, `{'Piece': 3}`→`'none'`, `{'Patch-L':1}`→`'L'`, `{'Patch-L':1,'Spalling-H':1}`→`'H'`.
  - `test_kml_structure`: two tracks (3 and 2 slabs) → parse with ElementTree; 2 video Folders; per folder exactly 1 Point placemark styled `#star`, 1 LineString with 3 resp. 2 coordinates, slab placemarks 3 resp. 2; star Lod `minLodPixels=0,maxLodPixels=256`, line `256/2048`, slabs folder `2048/-1`.
  - `test_slab_position_and_style`: slab placemark coordinates == `lon,lat,0` of its SlabPoint; a slab with `Linear_cracking-M: 1` has `styleUrl #slab-M`.
  - `test_line_ordered_by_exit_time`: SlabPoints given out of order → LineString coordinates in `exit_time_s` order; star at the middle one.
  - `test_single_slab_no_line`: one slab → no LineString, star + 1 slab placemark (Review Focus 2).
  - `test_no_image_no_img_tag`: `image=None` → description has no `<img` (Review Focus 3).
  - `test_escaping_and_quoted_href`: video `"A&B <1>"`, image `"A&B <1>/slabs/slab 0.jpg"` → KML parses; href is percent-encoded; `verify_kml_image_hrefs` resolves it when the file exists under tmp_path and reports it when absent (Review Focus 5).
  - `test_custom_lod_and_href`: `line_px=100, slab_px=500, href=lambda s: 'images/x.jpg'` → those values appear.
- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_kml.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** `pcc_core/kml.py`. Region box: `dlat = region_m/2/111320`, `dlon = region_m/2/(111320*cos(radians(lat)))` around the star.
- [ ] **Step 4: Run** the same command → all PASS.

### Task 2: KMZ writer

**Files:** Modify `pcc_core/kml.py`; Test `tests/test_kml.py`

**Interfaces — Produces:** `write_kmz(kmz_path: Path, title: str, videos: list[VideoTrack], bundle_root: Path, *, width=960, quality=85, **lod) -> int` (returns bytes written). Zip (deflated) with `doc.kml` = `build_kml(..., href=lambda s: f"images/{s.image}")` and each existing image resized to `width` px (keep aspect; don't upscale), JPEG `quality`, stored at `images/<s.image>`.

- [ ] **Step 1: Failing test** `test_write_kmz`: tmp bundle with two 1280×584 JPEGs referenced by a track → zip namelist contains `doc.kml` and both `images/...` entries; decoded image width == 960; every `<img src>` in `doc.kml` (unquoted) is in the namelist; return value == file size.
- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_kml.py::test_write_kmz -v` → FAIL.
- [ ] **Step 3: Implement** with `cv2.imread` / `cv2.resize(INTER_AREA)` / `cv2.imencode`; skip missing images.
- [ ] **Step 4: Run** `venv/bin/python -m pytest tests/test_kml.py -v` → PASS.

### Task 3: Bundle + CLI — `pcc_core/deliverables.py`, `generate-pcc-deliverables.py`, `make deliver`

**Files:** Create `pcc_core/deliverables.py`; Modify `generate-pcc-deliverables.py`, `makefile`; Test `tests/test_deliverables.py`

**Interfaces:**
- Consumes: `SlabPoint`, `VideoTrack`, `build_kml`, `write_kmz`, `verify_kml_image_hrefs` (Tasks 1–2); `pcc_core.cli.merge_csvs(csv_paths, out_path) -> int`; `pcc_core.config.DISTRESS_COLUMNS`.
- Produces:
  - `load_video_results(video_dir: Path) -> list[dict]` — rows of `<video_dir>/slabs.csv` (the plug-in point for reviewed results later).
  - `video_track(video_dir: Path, rows: list[dict]) -> VideoTrack` — GPS rows only; `image = f"{video_dir.name}/{row['overlay_image']}"` if that file exists, else None.
  - `build_deliverables(project: str, *, output_root=Path('output'), deliverables_root=Path('deliverables'), kmz=False, include_labels=False, force=False, dry_run=False, line_px=256, slab_px=2048) -> Summary` — raises `DeliverablesError` (exit 1) for missing project / no finished videos / existing dest without force.
  - `@dataclass Summary`: `dest: Path`, `videos: list[str]`, `skipped: list[str]` (no `slabs.csv`), `no_gps: list[str]`, `missing_images: int`, `slabs: int`, `kml: Path | None`, `kmz: Path | None`, `kmz_bytes: int`, `bundle_bytes: int`.
  - `main(argv: list[str] | None = None) -> int` — argparse flags exactly as in the spec's Command section (`-p/--project` required); prints the summary; returns 0, or 1 on `DeliverablesError` or a failed href check.
- Bundle steps: for each `output/<project>/<video>/` with `slabs.csv` (sorted by name): copy `slabs.csv`, `slabs/` (if present), `labels/` (if `include_labels` and present). Rebuild `all_slabs.csv` with `merge_csvs` over the delivered `slabs.csv` files. Write `README.txt` (sections: What's here; Opening the map — `.kml` in Google Earth Pro keeping the folder together, `.kmz` in Google Earth Web or Pro; Zoom levels and icon colours; CSV columns — same table as `pcc_core/README.md` §3). Write `<project>.kml`; run `verify_kml_image_hrefs` against the bundle; with `kmz`, write `<project>.kmz`.

- [ ] **Step 1: Failing tests** in `tests/test_deliverables.py`. Fixture `project(tmp_path)` builds `output/P/` with two videos from `output/test/GX010225_cropped` (copy `slabs.csv`, three `slabs/*.jpg`, a 2-file `labels/`, `process.log`, `run.json`; trim slabs.csv to those three rows) as `V1` and `V2`, plus `V3/` with only `process.log` (failed). Tests:
  - `test_bundle_contents`: delivers V1, V2; `skipped == ['V3']`; dest has `README.txt`, `P.kml`, `all_slabs.csv` (6 rows, `overlay_image` starts with `V1/` or `V2/` and the file exists), each video's `slabs.csv` and `slabs/`; no `process.log`, `run.json`, `labels/`, no `P.kmz`.
  - `test_include_labels`: `include_labels=True` → `V1/labels/` copied.
  - `test_kmz_flag`: `kmz=True` → `P.kmz` exists, `summary.kmz_bytes > 0`.
  - `test_existing_dest_needs_force`: second run raises `DeliverablesError`; with `force=True` succeeds and stale files in dest are gone.
  - `test_dry_run_writes_nothing`: dest does not exist after `dry_run=True`; summary lists V1, V2.
  - `test_no_gps_video`: blank lat/lon in V2's slabs.csv → V2 files delivered, `no_gps == ['V2']`, KML has one video Folder (Review Focus 1).
  - `test_missing_overlay`: delete one image in V1 → `missing_images == 1`, build succeeds (Review Focus 3).
  - `test_no_finished_videos` and `test_missing_project`: raise `DeliverablesError`; `main([...])` returns 1 (Review Focus 4).
  - `test_main_cli`: `main(['-p','P','--output-root',..,'--deliverables-root',..,'--kmz'])` returns 0.
- [ ] **Step 2: Run** `venv/bin/python -m pytest tests/test_deliverables.py -v` → FAIL.
- [ ] **Step 3: Implement** `pcc_core/deliverables.py`; fill `generate-pcc-deliverables.py` with a shebang, docstring (usage examples), `sys.path` insert of its own dir, and `sys.exit(main())`; add to `makefile`:
  ```make
  deliver:
  	@test -n "$(PROJECT)" || { echo "usage: make deliver PROJECT=name [ARGS='--kmz --include-labels --force']"; exit 2; }
  	venv/bin/python generate-pcc-deliverables.py --project $(PROJECT) $(ARGS)
  ```
- [ ] **Step 4: Run** `venv/bin/python -m pytest -v` → all tests (old and new) PASS.

### Task 4: Docs and real run

**Files:** Modify `pcc_core/README.md` (new §"Deliverables for clients" after §4, and code-map rows for `kml.py`, `deliverables.py`), `implement/mtc-pcc-ai-deploy-plan.md` (status line + how-to-run block).

- [ ] **Step 1:** Write the README section: command table (`make deliver PROJECT=…`, `--kmz`, `--include-labels`, `--force`, `-n`, LOD flags), the bundle tree from the spec, zoom levels and colours, KMZ size guide (~1.4 MB per 20 s clip at 960 px).
- [ ] **Step 2: Real run** `venv/bin/python generate-pcc-deliverables.py -p test --kmz --force` → exit 0; prints 1 video, 14 slabs, KML + KMZ paths and sizes; `find deliverables/test | head` shows the spec's tree; `unzip -l deliverables/test/test.kmz` lists `doc.kml` + 14 images.
- [ ] **Step 3:** Hand to the user for the visual check in Google Earth Pro (`.kml`) and Web (`.kmz`): star → line → slabs when zooming in; slab click shows image; adjust `--lod-line-px` / `--lod-slab-px` defaults if needed.
