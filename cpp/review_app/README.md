# PCC Review (C++)

Desktop app (Qt 6 Widgets, Windows and macOS; Linux for development) to review the concrete (PCC) slab results
of `pcc_core` slab by slab before they go to the client. It is built from DistressReview
(`lnx-mtc-distress-id/cpp/review_app`): same canvas, polygon tools, **SAM tool** (SAM 2.1 through ONNX Runtime,
GPU with CPU fallback), **Polygon Delete**, undo, copy/paste, AI vs Human split view, sign-in and expiry.

Design: [docs/superpowers/specs/2026-12-12-pcc-review-app-design.md](../../docs/superpowers/specs/2026-12-12-pcc-review-app-design.md).

## What a reviewer does

1. Run the pipeline in joints mode with label export: `./pcc run -i <videos> --save-labels` (every 3rd frame is
   exported by default). Put `output/<project>` in the shared folder.
2. Open `output/<project>` in PCC Review. The left panel lists the videos and their slabs (a slab is the stretch
   between two transverse joints), with a GPS length estimate; slabs over the long-slab length (Settings,
   default 30 ft) get ⚠ and the *Long* filter. The dropdown right of *Show* lists the reviewers named on the
   slabs: pick one to see only the slabs that reviewer last marked reviewed, flagged, or changed the counts of
   (together with the *Show* choice, e.g. *Flagged* + a name).
3. Pick a slab. The scrubber steps (← →) or plays (**P**) through the slab's exported frames; it opens on the
   frame where the slab is most centred. The slab's two joints are drawn in yellow (dashed = estimated where the
   model didn't detect it on that frame; drawn on the bottom/top row once passed / before seen).
4. Fix the joints (right panel, all undoable with Ctrl+Alt+Z):
   - **Add / move joint** (**J**): click the two ends of a missed or fake joint across the lane. On the other
     frames it keeps its place between the neighbouring joints (dashed). Once it is placed on two or more frames
     it moves like an AI joint: exact on those frames, in a straight line between them, carried on beyond them,
     and seen (for the slab's frames) from the first to the last; place it where it enters and leaves. Where
     any joint is off on a frame (an AI joint too, also one still waiting on the top or bottom row), turn on
     **J** and drag it there: its line moves it, an end handle tilts it. Each drag places the joint on that frame
     (solid line). **Keyframes** lists the slab's placed frames, goes to one, or removes one (not the frame where
     a joint was drawn: drag it there instead). With **J** on, right-click any joint line on the frame (not only
     the slab's) to delete it, remove its keyframe on this frame, or make a drawn joint the *same joint as*
     another one on the frame (its keyframes move there).
   - **Transverse_joint polygons move their joint**: adding, pasting or editing one places the matching joint
     on its centre line on that frame: the joint whose position (seen, or carried on from where it was seen)
     is closest, if close enough; else it adds a joint. The status bar says which; Ctrl+Alt+Z undoes it.
   - **Delete joint**: a false joint, the two slabs beside it become one.
   - **Same joint**: two joints that are one joint tracked twice.
   - **Restore fragment**: a joint the AI saw too briefly to use.
   Slabs whose joints changed show *changed – recheck*; their counts and status start again from auto.
5. Check the counts: each counted class shows the auto count (the pipeline's rule on the new joints) and −/+ to
   correct it. Adding a polygon of a counted class offers *+1* for the slab.
   **Divided slab** under the counts is computed from them (MTC manual), with no −/+. A slab with 4 or more Piece
   and at least one Linear_cracking or Corner_break is divided. Its severity comes from the number of pieces and
   the severity with the most cracks (Linear_cracking + Corner_break; a tie counts as the higher):

   | Most cracks | 4–5 pieces | 6–8 | more than 8 |
   |---|---|---|---|
   | L | L | L | M |
   | M | L | M | H |
   | H | M | H | H |

   To change it, correct the Piece or crack counts. It is saved as the `Divided_slab-H/L/M` columns (1 for the
   slab's level). A medium or high divided slab is a **shattered slab**: no other distress is counted for it, so
   `slabs_reviewed.csv` has 0 for every other count except Piece. The panel still shows the real counts.
6. Fix polygons as in DistressReview (SAM, Polygon Delete, Add, Edit, Paste to Next Frames…); they are saved
   per frame for retraining (*File › Export Training Labels…*, below) and never change the counts directly (a
   Transverse_joint polygon moves its joint, step 4). A Transverse_joint polygon added, pasted or changed also
   removes its area from the Longitudinal_joint-Left/Right polygons it overlaps, splitting one it crosses (hidden
   polygons are left alone); one Ctrl+Z undoes both.
   Where polygons overlap, click the same spot again to select the next one underneath (then back to the top
   one); **Shift+H** hides the selected polygon, **Ctrl+Shift+H** shows it again. **H** hides all polygons and
   joint lines to see the bare pavement (an edit or a click with the Joint tool shows them again). **Merge** joins selected
   polygons of one class that overlap or touch. **Clean Pieces** divides every Piece on the frame that a
   Linear_cracking or Transverse_joint polygon crosses into its parts (the crack area removed between them;
   slivers under 3% of the piece or 100 px² dropped). A piece a crack only enters, or lies inside, is left as
   it is, and so are cracks, joints and corner breaks. Ctrl+Z undoes it. It offers *+1* for Piece; the count
   doesn't change by itself.
7. **Mark reviewed** (**R**) moves to the next unreviewed slab; **Flag** (**F**) asks for a second opinion.
8. Back on the Linux machine: `make deliver PROJECT=<project>` ships the reviewed slabs.

## Training labels

*File › Export Training Labels…* copies the frames whose polygons a reviewer corrected into one folder for
retraining. The dialog asks for two folders:

- **Export from**: a video folder, a project (`output/<project>`, the open project by default), or a folder of
  projects such as `output/`. No project needs to be open. The folder and all its subfolders, at any depth,
  are searched for video folders with `review/labels_reviewed/`; those need no `slabs.csv`. Hidden folders,
  folder links and the frame folders (`labels/`, `images/`, `slabs/`, `review/`) are skipped. Under the
  folder the dialog shows how many corrected frames it found, and Export stays off when there are none.
- **Export to**: the dataset folder.

Every frame with a `review/labels_reviewed/` file is exported (anyone's, as synced), whether or not its slab
is marked reviewed. Frames nobody edited are left out. Videos another reviewer has open are included (the
export only reads them). Your current frame is saved first.

```
<folder>/images/<video>_f<frame>.jpg   the 640×640 frame (labels/images/)
<folder>/labels/<video>_f<frame>.txt   the corrected polygons, YOLO-seg; empty = every polygon was deleted
<folder>/data.yaml                     path: . / train: images / val: images, the 19 PCC classes
```

Files of the same name in the folder are replaced and other files kept, so exporting again to the same
folder updates it. A label file whose image is missing is skipped and listed. When two projects have the
same video, the second one's frames get `__<project folder>` added to the name. Split it into train/valid, or
merge it into a `data/segment_vNN` set, before training.

*File › Open Training Labels Folder…* opens such a folder (or its `images/` or `labels/` folder) to review and
correct its labels before training. The left dock lists its frames with their polygon count (✓ reviewed,
✎ edited) and the progress; *Show* narrows it to the frames edited, unedited, reviewed, unreviewed, empty, or
with a given class, and the user filter next to it to the frames one person edited or reviewed (combined with
*Show*); Left / Right step through the frames shown. Every polygon tool works (SAM too); there is
no AI layer, slabs or joints. *Mark Frame Reviewed* (R, Ctrl+Enter, or the button under the list) saves the
frame, marks it reviewed and goes to the next unreviewed one; saving an edit marks the frame edited and
reviewed. Edits are saved to the folder's `labels/<frame>.txt` (when changing frames, on Save and on quit), never
to the project; the marks (who, when) go to the folder's `training_review.json`, which training ignores. When
Export replaces a label that was changed in the folder, that frame's marks are removed. An image without a label file is an empty frame; a label file without its image is listed and not
shown. *File › Open Project Folder…* returns to the slab view. Because exporting again replaces files of the
same name, Export first lists the label files in the folder that differ from the project's version (corrected
there) and asks before replacing them.

A video one reviewer has open is read-only for everyone else (their name is shown); different videos can be
reviewed at the same time.

## Files

Everything the app writes is in `<video>/review/`; the AI's files are never changed.

| | |
|---|---|
| `review_status.json` | per slab (`<near joint>\|<far joint>`): status, flag + comment, reviewer, time, count changes; frames edited |
| `joints_reviewed.json` | joint edits (deleted, same, promoted fragments, manual joints with keyframes, AI joints placed on frames) and an edit log |
| `slabs_reviewed.csv` | the reviewed slabs, the columns of `slabs.csv` (with `Divided_slab-H/L/M` after `Corner_break-M`, added if an older `slabs.csv` lacks them; a shattered slab, Divided_slab-M/H, has 0 for every other count but Piece); the deliverables step uses it |
| `slabs/slab_<near>_<far>.jpg` | images of slabs made by joint edits |
| `labels_reviewed/<video>_f<frame>.txt` | corrected polygons (YOLO-seg), only frames you changed |
| `review_presence/` | who has the video open |

Joint keys: `J<n>` AI joint (`joints.csv`), `T<track>` restored fragment, `M<n>` drawn by a reviewer. With no
changes, `slabs_reviewed.csv` is identical to `slabs.csv`, apart from the Divided_slab columns an older `slabs.csv` lacks and the shattered-slab rule (the app recomputes the pipeline's slabs and counts
from `joint_frames.csv`, `distress_frames.csv` and `lane_frames.csv`; `Joints.NoEditsReproduceSlabsCsv` checks it).

## SAM: models and devices

The app loads three ONNX files per model, the same files as DistressReview. They are made once with
`cpp/tools/export_sam2_to_onnx.py` in the `lnx-mtc-distress-id` repository (not in git here):

```bash
cp ~/lnx-mtc-distress-id/cpp/review_app/models/sam2.1_*.{onnx,json} cpp/review_app/models/
```

(To make them from the `.pt` weights, see "SAM: models and devices" in that repository's
`cpp/review_app/README.md`.) The export writes `sam2.1_b.encoder.onnx` (~280 MB), `.decoder_multi.onnx`, `.decoder_single.onnx`, and `.json`
to `cpp/review_app/models/`. The app looks for them in *File › Settings › Model folder*, then in `models\` next
to the executable, then in `cpp/review_app/models` of a source checkout.

| Setting | |
|---|---|
| Model | *Auto* uses base+ when it is installed, else tiny. Tiny encodes about 2× faster on the CPU. |
| Device | *Auto* tries the GPU and falls back to the CPU; *GPU* does the same but shows the status in amber when it fell back; *CPU only* skips the GPU. |

The status bar shows which device SAM is using. Hover it to see why the GPU was skipped, if it was.
Measured on the sample `combine0` frame (1200×1200 px region) with an RTX 6000 Ada and a 32-core CPU:

| | encode (once per view) | per click |
|---|---|---|
| base+, GPU (CUDA) | 0.16 s | 20 ms |
| base+, CPU | 1.7 s | 60 ms |
| tiny, CPU | 0.9 s | 60 ms |
| base+, Mac CPU (M2 Max) | 1.55 s | 22 ms |
| tiny, Mac CPU (M2 Max) | 0.73 s | 19 ms |

Laptop CPUs are slower, maybe 3–4× for the encode. Encoding runs in the background, and the view stays responsive.

On a Mac there is no GPU option. ONNX Runtime's CoreML provider takes only parts of the SAM 2.1 encoder
(142 separate pieces), so on an M2 Max it encoded 5–20× slower than the CPU and took ~16 s to load. On
the decoders, CoreML's GPU path aborts the process (an MPSGraph assertion in the prompt-point concat).

The *SAM detail* slider on the edit toolbar (keys **[** / **]**, levels 1 Rough … 5 Fine, default 3)
sets how the mask becomes a polygon: keep the largest region, fill holes, close notches (radius 8/4/2/1/0
px), then simplify (tolerance 7/4/2.5/1.5/0.75 px). It re-shapes the current preview live, and it is the
same table and code as DistressReview, checked by `SamDetail.IdenticalToPythonAtEveryLevel`.

Only SAM 2.1 is supported. SAM 3 has no reliable ONNX export yet.

## Expiry

A build stops working after `DR_EXPIRES_ON=YYYY-MM-DD`, which the `windows` and `macos` presets in
`CMakePresets.json` set to 2027-05-31. When `DR_EXPIRES_ON` is empty, it stops `DR_VALID_DAYS` (default
365) days after the date cmake configured it. `DR_VALID_DAYS=0` means it never expires, and `DR_EXPIRY_CONTACT` sets who the
message points to. An offline guard refuses to start when the PC clock is more than 2 days behind the
latest date seen. It keeps HMAC-signed records in QSettings and in the app-data folder, keyed per
machine, and also reads the review dates in opened `review_status.json` files. See
[src/core/expiry.h](src/core/expiry.h) and the install guide. `DR_ALLOW_DATE_OVERRIDE=ON` (testing only)
lets `DISTRESS_REVIEW_TODAY=YYYY-MM-DD` fake today's date.

## Build on Windows (MSVC + vcpkg)

For step-by-step packaging, and for installing the app on other PCs, see
[review_app_install_guide.md](review_app_install_guide.md).

Prerequisites: Visual Studio 2022 with the C++ workload, and [vcpkg](https://github.com/microsoft/vcpkg)
with `VCPKG_ROOT` set.

```bat
cd cpp\review_app
powershell -ExecutionPolicy Bypass -File tools\fetch_windows_deps.ps1   & REM ONNX Runtime (DirectML) + DirectML.dll
cmake --preset windows                                                  & REM vcpkg builds Qt 6 + OpenCV (first time: long)
cmake --build --preset windows
ctest --test-dir build\windows -C Release
build\windows\Release\PccReview.exe D:\Dropbox\PCC\output\Alameda2025-11-02
```

To package it, run `cmake --install build\windows --config Release --prefix dist\PccReview`. The
folder gets the exe, the Qt/OpenCV/ONNX Runtime/DirectML DLLs, and `models\` with the exported ONNX files.
Zip `dist\PccReview` as `PccReview_<yyyy-M-d_HHmm>.zip` to share it (about 400 MB with base+; the
install guide has the command). No Python is needed on the target PC.

## Build on macOS

Apple Silicon, macOS 14 or newer: Homebrew Qt (`qtbase`), OpenCV 4.12 built from source as static
libraries, and the macOS ONNX Runtime 1.20.0 (CPU), into a `PccReview.app` bundle.
[review_app_install_guide_macos.md](review_app_install_guide_macos.md) has every step. In short:

```bash
cd cpp/review_app
cmake --preset macos                # Qt from /opt/homebrew, OpenCV in ../third_party/opencv4-macos,
cmake --build --preset macos        #   ONNX Runtime in ../third_party/onnxruntime-osx
ctest --test-dir build/macos
open build/macos/PccReview.app
cmake --install build/macos --prefix dist   # dist/PccReview.app with Qt, ONNX Runtime and models inside
```

On a MacBook, two-finger scroll pans, pinch or ⌘ + scroll zooms, and the delete key (Backspace)
deletes the selected polygons. While you are drawing, it removes the last point, as it does elsewhere.

## Build on Linux / WSL

```bash
cd cpp/review_app
# Qt 6 without root, into third_party/qt (or install qt6-base-dev and drop CMAKE_PREFIX_PATH)
python3 -m venv /tmp/aqt && /tmp/aqt/bin/pip install aqtinstall
/tmp/aqt/bin/aqt install-qt linux desktop 6.8.3 linux_gcc_64 -O third_party/qt --archives qtbase icu
sudo apt install libopencv-dev libxcb-cursor0   # libxcb-cursor0: Qt's X11 plugin needs it to open windows
# no sudo? put the library next to Qt's own (Qt's X11 plugin looks there first):
#   apt download libxcb-cursor0 && dpkg -x libxcb-cursor0_*.deb /tmp/xcbc
#   cp -a /tmp/xcbc/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0* third_party/qt/6.8.3/gcc_64/lib/
cmake --preset linux        # uses ../third_party/onnxruntime
# on this machine third_party/qt and ../third_party/onnxruntime link to lnx-mtc-distress-id's copies
cmake --build --preset linux -j
ctest --test-dir build
./build/PccReview ../../output/joints_test
```

With the GPU build of ONNX Runtime in `cpp/third_party/onnxruntime`, SAM uses CUDA. The executables'
RPATH points at the cuDNN/cuBLAS libraries in the repo venvs' `nvidia-*` pip packages.

## App icon

`resources/` holds the generated icon (`app.ico` for Windows, `app.icns` for macOS, PNGs for the
window icon). It is a light concrete road cut into slabs by joints, so it can't be confused with the
AC Distress Review icon (dark asphalt with lane paint). The files are committed, so builds don't need Python. To change the design, edit
`tools/make_icon.py` and run `venv/bin/python cpp/review_app/tools/make_icon.py` from the repo root.

## Tests and tools

`tests/` is git-ignored in this repository (like the Python tests); CMake builds the tests only when it exists.

- `dr_tests` (GoogleTest): ported DistressReview tests (label I/O, Polygon Delete, Merge, presence, expiry, SAM) and
  the PCC tests on `tests/data/pcc_clip` (a copy of a test clip's output with frames 252–360): project loading,
  joint rules (parity with the pipeline), joint edits, review state, slab images, training label export.
- `dr_ui_smoke` opens a copy of `tests/data/pcc_clip` in the real window on Qt's offscreen platform and clicks
  through it: slab, frames, Polygon Delete, Add + undo, split view, SAM, count +1, Add Joint, undo, Delete
  joint, Mark reviewed, Export Training Labels, Open Training Labels Folder (edit, save, filter, back to the
  project), read-only lock. `dr_ui_smoke <screenshot dir> [project dir]` keeps screenshots and the
  reviewed project.
- `sam_probe <image> x,y[,label]... [--device cpu|gpu] [--model sam2.1_t]`: SAM from the command line.

## Layout

| | |
|---|---|
| `src/core/` | `project` (a video folder), `joints` (port of `pcc_core/joints.py` + joint edits), `review_state`, `slab_image`, `training_export`, `classes` (19 PCC classes); from DistressReview: `label_io`, `polygon_ops`, `compare`, `geometry`, `presence`, `expiry`, `pyfmt` |
| `src/sam/` | SAM 2.1 engine and geometry (from DistressReview) |
| `src/ui/` | `main_window`, `slab_tree`, `slab_panel`, `frame_scrubber`, `dialogs`; from DistressReview: `canvas` (+ joint lines and the Joint tool), `polygon_item`, `sam_worker` |
| `tools/` | `sam_probe`, `fetch_windows_deps.ps1`, `make_icon.py` |
