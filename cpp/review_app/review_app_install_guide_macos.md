# PCC Review (C++) on macOS: install guide

PCC Review is the desktop app for reviewing the concrete (PCC) slab results of `pcc_core`, slab by slab:
the transverse joints that divide the slabs, the per-slab distress counts, and the AI's polygons. The C++ version runs on a Mac with **no Python installed**. Its Segment
Anything (SAM) tool runs on the Mac's processor: on an M2 Max it prepares a view in about 1.5 s, and then
each click takes about 20 ms.

There are two parts:

- **Part A — build the package.** Done once, on one Mac. It produces `PccReview.app` in a zip.
- **Part B — install on any Mac.** Unzip the app and open it. Most people only need this part.

For Windows, see [review_app_install_guide.md](review_app_install_guide.md).

---

## Part B — install on any Mac

### Requirements

| | |
|---|---|
| macOS | 14 Sonoma or newer (to be exact: the macOS version of the Mac that built the package, or newer) |
| Processor | the same kind as the Mac that built the package. A build made on an Apple Silicon Mac (M1 or newer) runs only on Apple Silicon Macs. Intel Macs need a package built on an Intel Mac. |
| Disk | about 550 MB |
| RAM | 8 GB or more recommended (tall stitched frames are large) |
| Admin rights | not needed if you install into `~/Applications` |

### Steps

1. Get the zip (`PccReview_<date>_<time>.zip`, for example `PccReview_2026-10-9_1630.zip`) from whoever built
   it (Part A).
2. Double-click the zip in Finder. It unpacks to `PccReview.app`.
3. Drag `PccReview.app` to **Applications**, or to `~/Applications` if you have no admin rights.
4. Open it. The app is not signed by Apple, so the first launch is blocked:
   - **macOS 15 Sequoia and newer:** macOS says *"PccReview" Not Opened* or *Apple could not verify…*.
     Click **Done**, open **System Settings › Privacy & Security**, scroll down to *"PccReview" was
     blocked…*, click **Open Anyway**, and confirm with your password.
   - **macOS 13–14:** right-click (or Control-click) the app, choose **Open**, then **Open** again.

   You only need to do this once. To skip it, run this in Terminal instead:
   ```bash
   xattr -dr com.apple.quarantine /Applications/PccReview.app
   ```
5. Optional: drag the app from Applications to the Dock.

Each time the app starts it asks **Who is reviewing?** Pick your name from the list or type it. Several
people can share one Mac or account; use *File › Switch User* (⌘ Shift U) to hand over without
restarting. The name is stored with every review and with every polygon you add or change. Then use *File › Open* to pick a project folder: `output/<project>`
from the shared folder (Dropbox, OneDrive or a network drive), made by `pcc_core` with `--save-labels`.

Keyboard shortcuts that use **Ctrl** on Windows use **⌘ Command** on a Mac. The menus show the Mac keys.

### Trackpad and keyboard on a MacBook

| | |
|---|---|
| Pan | two-finger scroll, or Space + drag |
| Zoom | pinch, or ⌘ + two-finger scroll; a mouse wheel zooms too. Two-finger double-tap fits the frame to the window |
| Right-click (finish a polygon, remove a vertex, SAM − point) | two-finger click, or Control-click |
| Delete the selected polygons | the **delete** key (⌫). While you are drawing a polygon or placing SAM points it removes the last point instead, as on Windows |
| Full screen | ⌃⌘F, or F12 |
| F1–F3 (display modes), F11 (all shortcuts) | hold **fn** and press the key. To use F-keys without fn, turn on *System Settings › Keyboard › Keyboard Shortcuts… › Function Keys › Use F1, F2, etc. keys as standard function keys* |

### Check that SAM works

1. Open a project, pick a slab, press **M** (SAM tool), and click on a distress.
2. The bottom-right of the status bar shows which device SAM is using:
   - `SAM 2.1 base+ • CPU • … ms`. On a Mac, SAM always runs on the processor. Apple's GPU (CoreML) was
     tested: it was 5 to 20 times slower for this model and could crash the app. The first click on a
     new view takes a second or two; later clicks are instant.
3. *PCC Review › Settings* (or *File › Settings*) › *Segment Anything* lets you pick:
   - **Model:** *SAM 2.1 tiny* is about twice as fast on a CPU, with slightly rougher outlines.
   - **Device:** *Auto* (default) or *CPU only*. Both use the CPU on a Mac.

### What's in the app

`PccReview.app` is a folder that Finder shows as one file. Right-click it and choose
**Show Package Contents** to look inside:

| | |
|---|---|
| `Contents/MacOS/PccReview` | the app |
| `Contents/MacOS/models/sam2.1_*.onnx`, `.json` | the SAM model files |
| `Contents/MacOS/sam_probe` | a command-line SAM test, for troubleshooting only |
| `Contents/Frameworks/`, `Contents/PlugIns/` | Qt, OpenCV and ONNX Runtime libraries |

### Where your data goes

- Reviews are written **into each video folder's `review` folder**: `review_status.json` (slab status, flags,
  count changes), `joints_reviewed.json` (joint edits), `slabs_reviewed.csv`, `slabs/` (images of slabs you
  created) and `labels_reviewed/` (frames whose polygons you changed). The AI results are never changed.
- One person reviews a video at a time: if someone else has it open, it opens read-only with their name.
- Personal settings (reviewer name, window layout, options) are stored in
  `~/Library/Preferences/com.mtc.PCC Review.plist`.
- The licence/expiry record is in `~/Library/Application Support/MTC/PCC Review/`.
- Windows and Mac copies of the app read and write the same files, so a team can share project
  folders (for example on a network drive) across all of them.

### Update or uninstall

- **Update:** quit the app, drag the old `PccReview.app` to the Trash, and put the new one in its place.
  Your reviews are in the project folders and your settings are in `~/Library`, so neither is lost. You
  may have to do the first-launch step (step 4) again.
- **Uninstall:** drag the app to the Trash. To also remove the settings, run in Terminal:
  ```bash
  defaults delete "com.mtc.PCC Review"
  rm -rf ~/Library/"Application Support/MTC/PCC Review"
  ```

### Troubleshooting

| Problem | Fix |
|---|---|
| *"PccReview" is damaged and can't be opened. You should move it to the Trash.* | macOS says this for an unsigned app that still has the download quarantine flag, or whose signature broke. Run `xattr -dr com.apple.quarantine /Applications/PccReview.app`. If it still happens, the package was not signed in Part A step 6; ask for a new one. |
| *"PccReview" cannot be opened because Apple cannot check it for malicious software* | See Part B step 4. |
| *You can't use this version of the application with this version of macOS*, or *bad CPU type* | The package was built for the other kind of Mac (Apple Silicon vs Intel). Get a package built on your kind of Mac. |
| The SAM button is greyed out, or "SAM model not found" | `Contents/MacOS/models/` is missing or incomplete. It needs `sam2.1_b.encoder.onnx`, `sam2.1_b.decoder_multi.onnx`, `sam2.1_b.decoder_single.onnx` (or the `sam2.1_t` set). You can also point *Settings › Model folder* at a folder that has them. |
| SAM outlines have too many points, ragged edges or holes | Move the *SAM detail* slider on the toolbar toward *Rough* (or press **[**); the preview updates immediately. **]** or moving it toward *Fine* follows the mask more closely. Holes are always filled. |
| SAM is slow | Preparing a new view takes a second or two (longer on an older or smaller Mac); clicks after that are fast. Choose *SAM 2.1 tiny* in Settings, or zoom in so a smaller region is prepared. |
| The F-keys change the volume or brightness instead | Hold **fn**, or turn on standard function keys (see *Trackpad and keyboard on a MacBook*). |
| Two-finger scrolling zooms instead of panning | The app sees a mouse, not a trackpad. Use a two-finger drag on the trackpad itself, or Space + drag. |
| The app can't open a project folder on the Desktop, in Documents or on a network drive | macOS asks once whether PCC Review may access that folder. If you clicked *Don't Allow*, turn it on in *System Settings › Privacy & Security › Files and Folders*. |
| "This version of PCC Review expired on …" | The package has reached its expiry date. Get a new package from the person named in the message and replace the app (see *Update or uninstall*). |
| "The date on this Mac (…) is earlier than the date PCC Review was last used …" | The clock is wrong. Open *System Settings › General › Date & Time*, turn on *Set time and date automatically*, then start the app again. |
| "PCC Review's license data on this PC was modified" | Contact the person who gave you the app. |
| Test SAM without the UI | In Terminal: `/Applications/PccReview.app/Contents/MacOS/sam_probe ~/path/to/image.jpg 600,600 --device gpu`. It prints the device used, timings, and the result. |

---

## Part A — build the package (once, on a Mac)

This needs a Mac with internet access and about 10 GB free. Homebrew provides ready-built Qt; OpenCV is
built from source (a few minutes). The first build takes about 30 minutes, most of it downloading. Build
on the kind of Mac you are building for: an Apple Silicon Mac makes a package for Apple Silicon Macs.
Build on the **oldest macOS** you need to support: Homebrew's Qt only runs on the macOS version it was
installed on, or newer.

### 1. Install the tools

1. **Xcode Command Line Tools** (the Apple C++ compiler). In Terminal:
   ```bash
   xcode-select --install
   ```
   Click **Install** in the window that opens. The full Xcode app is not needed.
2. **Homebrew**, the package manager. Follow the one-line install on <https://brew.sh>, then run the two
   `echo … >> ~/.zprofile` / `eval …` lines it prints at the end so `brew` is on your PATH.
3. **CMake, Ninja, Qt 6 and Git:**
   ```bash
   brew install cmake ninja qtbase git
   ```
   Check: `cmake --version` shows 3.21 or newer, and `ls /opt/homebrew/lib/cmake/Qt6` lists files.
   Don't install Homebrew's `opencv`: it is OpenCV 5, and the app needs OpenCV 4 (step 4).

### 2. Get the source and the SAM model files

```bash
cd ~
git clone https://github.com/dxc-lnx/lnx-pcc-mtc-dis-id.git
```

The app needs the SAM 2.1 ONNX files made by `cpp/tools/export_sam2_to_onnx.py` in the `lnx-mtc-distress-id`
repository (the DistressReview app uses the same files). They are not in git (about
300 MB for base+, 140 MB for tiny). Copy them from the Linux machine's `cpp/review_app/models/` into
`~/lnx-pcc-mtc-dis-id/cpp/review_app/models/` (AirDrop,
USB drive or cloud storage):

```
sam2.1_b.encoder.onnx  sam2.1_b.decoder_multi.onnx  sam2.1_b.decoder_single.onnx  sam2.1_b.json
sam2.1_t.encoder.onnx  sam2.1_t.decoder_multi.onnx  sam2.1_t.decoder_single.onnx  sam2.1_t.json   (optional)
```

The `.pt` and `.npz` files there are not needed. To create the ONNX files again instead, see "SAM:
models and devices" in [README.md](README.md).

### 3. Get ONNX Runtime

The same version as on Linux, 1.20.0. Don't use Homebrew's `onnxruntime`: it fails to load the SAM model.

```bash
cd ~/lnx-pcc-mtc-dis-id/cpp/third_party
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.20.0/onnxruntime-osx-arm64-1.20.0.tgz
tar xzf onnxruntime-osx-arm64-1.20.0.tgz
mv onnxruntime-osx-arm64-1.20.0 onnxruntime-osx
```

On an Intel Mac, use `onnxruntime-osx-x86_64-1.20.0.tgz` instead. Check: the folder
`onnxruntime-osx/lib/` contains `libonnxruntime.dylib`.

### 4. Build OpenCV 4

The app uses OpenCV 4, like the Windows and Linux builds, so that quantities and exports match
exactly. Homebrew has no ready-built OpenCV 4 for recent macOS, so build the three parts the app uses.
This takes a few minutes and makes static libraries, so nothing extra goes into the app:

```bash
mkdir -p ~/lnx-pcc-mtc-dis-id/cpp/third_party/opencv_src_macos
cd ~/lnx-pcc-mtc-dis-id/cpp/third_party/opencv_src_macos
curl -L -o opencv-4.12.0.tar.gz https://github.com/opencv/opencv/archive/refs/tags/4.12.0.tar.gz
tar xzf opencv-4.12.0.tar.gz
cmake -S opencv-4.12.0 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$(pwd)/../opencv4-macos" -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 \
  -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew -DBUILD_SHARED_LIBS=OFF -DBUILD_LIST=core,imgproc,imgcodecs \
  -DWITH_ADE=OFF -DBUILD_opencv_gapi=OFF \
  -DBUILD_ZLIB=ON -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_TIFF=ON \
  -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF -DWITH_IMGCODEC_HDR=OFF \
  -DWITH_AVIF=OFF -DWITH_JPEGXL=OFF -DWITH_FFMPEG=OFF -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF \
  -DWITH_EIGEN=OFF -DWITH_PROTOBUF=OFF -DWITH_LAPACK=OFF -DBUILD_opencv_python3=OFF -DBUILD_opencv_java=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_apps=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
  -DBUILD_DOCS=OFF -DENABLE_FAST_MATH=OFF
cmake --build build
cmake --install build
```

Check: `~/lnx-pcc-mtc-dis-id/cpp/third_party/opencv4-macos/lib/` contains `libopencv_core.a`. This step
is needed only once per Mac.

### 5. Build

```bash
cd ~/lnx-pcc-mtc-dis-id/cpp/review_app
cmake --preset macos
cmake --build --preset macos
```

Optional check before packaging (runs the unit tests and a scripted UI test on the test clip in
`cpp/review_app/tests/data/pcc_clip`, if that folder is present; `tests/` is not in git, copy it from the Linux
machine; without it the tests are not built):

```bash
ctest --test-dir build/macos --output-on-failure
```

To try the app without packaging it: `open build/macos/PccReview.app`.

### Expiry date

Each package stops working **after 2027-05-31** (the `macos` preset in `CMakePresets.json` sets
`DR_EXPIRES_ON`). After that, the
app shows "This version of PCC Review expired on …" and closes. Reviews already saved are not
affected. *Help › About* in the app shows the exact date.

| Command | Effect |
|---|---|
| `cmake --preset macos -DDR_EXPIRES_ON=2027-12-31` | expires after a different date |
| `cmake --preset macos -DDR_EXPIRES_ON= -DDR_VALID_DAYS=180` | expires 180 days after today |
| `cmake --preset macos -DDR_VALID_DAYS=0 -DDR_EXPIRES_ON=` | never expires |
| `cmake --preset macos -DDR_EXPIRY_CONTACT="Ding Cheng (ding.cheng@...)"` | who the expiry message tells people to contact |

These values are remembered in `build/macos`, except `DR_EXPIRES_ON`, which the preset sets back to
2027-05-31 on every configure (pass `-DDR_EXPIRES_ON=...` each time for a different date). **The build date is taken when cmake configures**, so
always re-run `cmake --preset macos` before building a package to hand out. The clock protections are
the same as on Windows (see the Windows guide); on a Mac, an administrator resets them by deleting
`~/Library/Application Support/MTC/PCC Review/` and the `cpp_lic` keys in the settings plist.

### 6. Package

```bash
cd ~/lnx-pcc-mtc-dis-id/cpp/review_app
rm -rf dist/PccReview.app
cmake --install build/macos --prefix dist
codesign --force --deep --sign - dist/PccReview.app
ditto -c -k --keepParent dist/PccReview.app "dist/PccReview_$(date +%Y-%-m-%-d_%H%M).zip"
```

- `cmake --install` copies Qt and ONNX Runtime into `Contents/Frameworks/` (OpenCV is built into the
  app) and the models into `Contents/MacOS/models/`. It prints `ERROR: Cannot resolve rpath
  "@rpath/QtSvg.framework/…"` twice. That is expected: the SVG icon plugin it refers to is removed right
  after, because the app uses no SVG icons (the Windows package has none either).
- `codesign --sign -` is an *ad-hoc* signature. It is free and needs no Apple account. Apple Silicon Macs
  refuse to run code with no signature at all, and copying the libraries in breaks their original
  signatures, so this step is required.
- Use `ditto`, not `zip` or Finder's *Compress*: it keeps the symbolic links inside the Qt frameworks.
  Without them the app is several times larger or reports it is damaged.

Check the package before sending it out: move the zip to another folder (or another Mac), unzip it,
follow Part B, and run through "Check that SAM works". `codesign --verify --deep --strict
dist/PccReview.app` should print nothing. `PccReview_<date>_<time>.zip` is what you hand to people
for Part B.

### Rebuild summary (after code changes, or for a new expiry period)

```bash
cd ~/lnx-pcc-mtc-dis-id
git pull
cd cpp/review_app
cmake --preset macos
cmake --build --preset macos
rm -rf dist/PccReview.app
cmake --install build/macos --prefix dist
codesign --force --deep --sign - dist/PccReview.app
ditto -c -k --keepParent dist/PccReview.app "dist/PccReview_$(date +%Y-%-m-%-d_%H%M).zip"
```

Always run `cmake --preset macos`: it sets the build date that the expiry period counts from. If the SAM
models changed, copy the new ones into `cpp/review_app/models/` first.

### Optional: no Gatekeeper warning

The first-launch step in Part B is there because the app is not signed with an Apple Developer ID. To
remove it, join the Apple Developer Program ($99/year). Then sign with
`codesign --force --deep --options runtime --timestamp --sign "Developer ID Application: <name>"`,
submit the zip with `xcrun notarytool submit … --wait`, and run `xcrun stapler staple` on the app before
zipping it again. A signed and notarized app opens with a double-click on any Mac.
