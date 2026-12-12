# Design: PCC deliverables — client bundle + multi-zoom KML (approved 2026-12-11)

## Context
`pcc_core` writes per-video results to `output/<project>/` (`all_slabs.csv`, `<video>/slabs.csv`, `<video>/slabs/slab_XXXX.jpg` with GPS EXIF, `process.log`, `run.json`, optional `labels/`). The user needs a client-ready copy in `deliverables/<project>/` plus a Google Earth file that shows:
- **regional zoom**: one star per video
- **city zoom**: one line per video
- **street zoom**: one icon per slab; clicking it shows the slab's overlay image

A later review app will QC and correct results; it needs the labels and will feed corrected results into this same delivery step.

The old `util/build_results_kml.py` / `util/build_project_deliverables.py` target the legacy `outputimages/<site>/Results*/` layout and don't fit; only small pieces are reused.

## Decisions (from the user)
- Slab popup image = existing `slabs/slab_XXXX.jpg` overlay, unchanged. No pcc_core pipeline change.
- One star per video.
- `.kml` always built; `.kmz` only with `--kmz`, containing 960 px-wide JPEG copies (~100 KB each, ~1.4 MB per 20 s clip).
- Labels are for the internal review app: excluded by default; `--include-labels` copies each video's `labels/`.

## My calls (correctable)
- Logic lives in `pcc_core/deliverables.py` (bundle) and `pcc_core/kml.py` (KML/KMZ); `generate-pcc-deliverables.py` is a thin wrapper (a hyphenated file can't be imported by tests or the review app). Add `make deliver PROJECT=...`.
- Slab icon position = slab's **exit** lat/lon (slab is nearest the camera when it leaves view; entry GPS is the car's position while the slab is still far ahead).
- Slab icon colour = worst severity on the slab: green (none), yellow (L), orange (M), red (H); `Piece` alone doesn't count as a distress.
- Popup = video, slab id, time in video, table of non-zero distress counts, then the image.
- Video line = slab exit points ordered by exit time; star at the line's middle point. Videos without GPS: no map features, listed as a warning.
- Zoom switching via KML `<Region>`/`<Lod>` on a fixed-size square (default 1 km) centred on each video, so thresholds don't depend on clip length. Defaults (tunable flags `--lod-line-px`, `--lod-slab-px`): star while box < 256 px, line 256–2048 px, slabs > 2048 px. Tuned by eye in Google Earth Pro on the Alameda project.
- Client bundle omits `process.log` and `run.json` (internal); adds a short `README.txt` explaining files, CSV columns and how to open the map.
- Videos without `slabs.csv` (failed/unfinished) are skipped and listed. Existing destination → refuse unless `--force` (replaces it).

## Output layout
```
deliverables/<project>/
  README.txt
  <project>.kml               # links to <video>/slabs/*.jpg (relative), Google Earth Pro
  <project>.kmz               # only with --kmz: doc.kml + images/ at 960 px
  all_slabs.csv               # rebuilt from the copied per-video slabs.csv; overlay_image paths still valid
  <video>/slabs.csv
  <video>/slabs/slab_XXXX.jpg
  <video>/labels/...          # only with --include-labels
```

## Command
```
venv/bin/python generate-pcc-deliverables.py -p <project> [--output-root output] [--deliverables-root deliverables]
    [--kmz] [--include-labels] [--force] [-n/--dry-run] [--lod-line-px 256] [--lod-slab-px 2048]
make deliver PROJECT=Alameda2025-11-02 ARGS="--kmz"
```
Prints: videos delivered/skipped, slabs, map features, bundle size, KMZ size.

## Files
- `pcc_core/deliverables.py` (new): find video dirs with `slabs.csv`, plan copies, copy, rebuild `all_slabs.csv`, write README, call KML builder, run link check. Reads results through one function (`load_video_results`) so the review app's corrected results can plug in later.
- `pcc_core/kml.py` (new): `build_kml(rows, ...) -> str`, `write_kmz(...)` (resizes with cv2, writes zip with `doc.kml` + `images/`), styles, Regions. Use `xml.sax.saxutils.escape` and CDATA like `util/build_results_kml.py:build_kml_string`.
- `generate-pcc-deliverables.py` (currently empty): argparse wrapper → `pcc_core.deliverables.main`.
- Reuse `verify_kml_image_hrefs` from `util/build_project_deliverables.py` (move to `pcc_core/kml.py` and import it from the old location, or just call it).
- `makefile`: `deliver` target. `pcc_core/README.md`: new "Deliverables" section. `implement/mtc-pcc-ai-deploy-plan.md`: status line.
- `docs/superpowers/specs/2026-12-11-pcc-deliverables-design.md`: this design written down (first implementation step).
- `tests/test_deliverables.py`, `tests/test_kml.py` (new).

## Non-goals
Changing the slab overlay images; the review app; reviewed-results handling (only the plug-in point); removing the old `util/` scripts; StreetSaver export.

## Verification
1. `make test`: new tests build a bundle from a small fixture copied from `output/test/` into `tmp_path` and check:
   - the files are copied and `process.log`, `run.json` and `labels/` are left out by default
   - `--include-labels` copies `labels/`
   - the KML parses, and has one star, one line and N slab placemarks per video, each with the expected Region/Lod
   - every `<img src>` in the KML resolves
   - the KMZ holds `doc.kml` plus images that are 960 px wide, and its hrefs resolve inside the zip
   - a video with no `slabs.csv` is skipped
   - an existing destination is refused without `--force`
2. Real run: `venv/bin/python generate-pcc-deliverables.py -p test --kmz --force`; inspect the tree and sizes.
3. User opens `deliverables/test/test.kml` in Google Earth Pro and the `.kmz` in Google Earth Web, then zooms out, in and in again: star → line → slab icons; clicks a slab to see the image. Adjust the LOD defaults if the switch points feel wrong.
