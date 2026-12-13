# PCC Review: File › Open Training Labels Folder…

## Context
File › Export Training Labels… copies reviewed frames into a flat YOLO-seg folder (`images/<stem>.jpg`, `labels/<stem>.txt`, `data.yaml`). There is no way to look through that dataset and fix bad polygons before retraining. The user wants a new menu item right after Export, **Open Training Labels Folder…**, which opens such a folder and lets them review, edit and correct every label in it.

Decisions made with the user:
- **Fixes are saved in the training folder only** (`labels/<stem>.txt`). Nothing is written back to the project.
- Because a re-export replaces same-named files, **Export warns** before replacing label files whose contents differ from the project's version.
- **Approach A:** a dataset view inside the main window that reuses the existing canvas, tools, SAM, clipboard and shortcuts. (B, a separate window, was rejected because it duplicates the editing UI.)

After approval, save this design as `docs/superpowers/specs/2026-12-13-training-labels-review-design.md` (commit by path), then implement.

## What the user sees (my calls, to correct at approval)
- **File menu:** Open Project Folder…, Save, Export Training Labels…, **Open Training Labels Folder…**, …
- **Picking a folder:** the picker starts at the last opened training folder, else `export_dir`. The folder must contain `images/`. If `images/` or `labels/` itself is picked, its parent folder is used.
  - An image with no label file shows as an empty frame. Saving it creates the label file.
  - A label file with no image is not shown and is reported in a message.
- **Left dock** ("Training labels", in place of the slab tree): a Show filter (All / Edited / Empty / With class: <each of the 19 classes>) and a list of `stem (N polygons)`. Frames saved this session get a ✎ mark. Clicking a row opens that frame.
- **Centre:** the same canvas in Human mode only, with the header "Training label (editable)". The AI and AI-vs-Human modes are disabled.
- **Under the canvas:** the frame scrubber steps through the frames that pass the filter. Left/Right/P work as they do now.
- **All edit tools work:** Select/Add/Edit/Polygon Delete, SAM, SAM Region, To SAM, merge, change class, reduce vertices, Clean Pieces, copy/cut/paste/duplicate, hide polygons, visible classes and undo.
- **Hidden or disabled:** the slab panel dock, the Review menu (slabs, joints, Mark Reviewed, Flag), the Joint tool, joint undo, Paste to Next Frames, the "count it?" prompt and the joint-follows-polygon logic.
- **Saving:** on frame change, Ctrl+S, close, and when switching to a project. It uses the atomic `write_labels(labels/<stem>.txt)`. No presence lock and no review_status.json are involved.
- **Title and status bar:** `Training labels: <folder> • frame i/n • <stem>`.
- **Leaving the view:** Open Project Folder… (or a restart) returns to the normal slab view.
- **After an export into the open training folder,** that folder's list is reloaded.

## Implementation

### Core (testable): `src/core/training_export.{h,cpp}`
1. `struct TrainingSet { QString dir; QStringList stems; QStringList missing_images; }` and `TrainingSet load_training_set(const QString& dir)`:
   - Stems are the `images/*.jpg` files, sorted.
   - `missing_images` lists label files whose image is missing.
   - It throws `std::runtime_error` when there is no `images/` folder.
   - It also normalizes a picked `images/` or `labels/` folder to its parent.
   - Add `image_path(stem)` and `label_path(stem)` helpers.
2. Factor the export naming loop in `export_training_labels` (the `used` / `__<project>` / `__N` logic) into an internal `plan_export(items)` that returns (item, out name). `export_training_labels` keeps its current behaviour.
3. `QStringList changed_export_targets(const QString& root, const QString& out_dir)` returns the files in `out_dir/labels/` that exist and whose bytes differ from the source label that Export would copy over them.

### Main window: `src/ui/main_window.{h,cpp}`
- New members: `std::optional<TrainingSet> training_`, `QSet<QString> training_edited_`, `TrainingList* training_list_`, `QMenu* review_menu_`, `QAction* a_open_training_`.
- New helpers: `bool training_mode() const`, and `QString current_image_path() const` for both modes. Use the helper in `on_sam_prompt` ([main_window.cpp:1064](src/ui/main_window.cpp#L1064)) and in `load_ai_pane`.
- `build_actions()`: add `a_open_training_` after `a_export_training_` ([main_window.cpp:304](src/ui/main_window.cpp#L304)). `build_menus()` adds it to the File list after `a_export_training_` ([main_window.cpp:442](src/ui/main_window.cpp#L442)) and keeps the Review menu pointer.
- `open_training_dialog()` and a public `open_training(const QString& dir)`, which tests can call:
  1. `save_current()` and `leave_presence()`.
  2. Clear `entries_`, `states_` and `root_`, and set `video_ = slab_ = frame_ = -1`.
  3. Run the same expiry gate as `open_path` with no review dates.
  4. Load the set, swap the left dock's widget to `training_list_`, hide `panel_dock_` and the Review menu, and force `set_mode(DisplayMode::Human)`.
  5. Fill the list, set the scrubber frames to the indexes that pass the filter, and show the first frame.
  6. Warn about `missing_images`.
  7. Remember `settings_["training_dir"]`.
- `open_path()`: leaving training mode resets `training_`, swaps the dock back to `tree_`, and shows the panel and Review menu again.
- **Branches that today return early because there is no video:**
  - `show_frame` loads `canvas_->load(set.image_path(stem), image_scale, {}, read_labels(set.label_path(stem)), keep)`. It skips joint lines and the AI pane, and in training mode `frame_` is the dataset index.
  - `save_current` writes `set.label_path(stem)` when dirty, adds the stem to `training_edited_`, refreshes the row's count and ✎ mark, and does not call `save_review`.
  - `update_status_line` shows the training title and status.
  - `update_enabled` disables the AI and Both modes, `a_paste_next_`, `a_add_joint_`, joint undo/redo, `a_review_`, `a_flag_` and prev/next slab.
  - `check_added_polygons`, `follow_joint_polygons` and the `panel_->show_count_prompt` call in `clean_pieces` return early in training mode.
- `export_training_dialog()` ([main_window.cpp:889](src/ui/main_window.cpp#L889)):
  - Before the existing "already has N files" question, call `changed_export_targets(from, out)`. If it isn't empty, show a warning: "N label file(s) in <out> differ from the project's version (probably corrected there); exporting replaces them. Continue?" It lists the first 5 names and defaults to No.
  - After a successful export, if `out` is the open training folder, reload it.

### New widget: `src/ui/training_list.{h,cpp}`
- Follows the `SlabTree` pattern ([slab_tree.h](src/ui/slab_tree.h)): a `QComboBox` filter plus a `QListWidget`.
- API: `set_frames(stems, counts, classes_per_frame)`, `set_row(i, count, classes, edited)`, `set_current(i)`, `std::vector<int> visible() const`.
- Signals: `frame_activated(int)` and `filter_changed()`. On `filter_changed()` the main window resets the scrubber frames.
- Add it to the `dr_ui` sources in [CMakeLists.txt](CMakeLists.txt).

### Tests
- **gtest** (`tests/test_pcc.cpp`, next to the training-labels tests at line ~732):
  - `load_training_set`: sorted stems, an image with no label gives an empty frame, a label with no image goes into `missing_images`, an `images/` pick is normalized to its parent, and a missing `images/` throws.
  - `changed_export_targets`: empty after a fresh export, lists a target after it is edited, and the names match the `__<project>` collision naming.
- **UI smoke** (`tests/ui_smoke.cpp`, after the Export Training Labels block at line ~214):
  1. Check that the "Open Training Labels Folder…" action exists and comes right after Export in the File menu.
  2. Call `w->open_training(out)`. Check that the canvas has the exported polygons, the Review menu is hidden and the AI mode is disabled.
  3. Delete a polygon, trigger "Next Frame" (or Save), and check that `out/labels/<stem>.txt` changed and the project's `review/labels_reviewed` file did not.
  4. Check that `changed_export_targets(root, out)` now lists it.
  5. Save a screenshot to `shots/ui_training_labels.png`.
  6. Call `open_path(root)` and check that the slab tree and Review menu are back.

## Verification
- Build and run the tests: `cmake --build build -j && (cd build && ctest --output-on-failure)`. Both `dr_tests` and `dr_ui_smoke` must pass. The smoke test runs offscreen.
- Check by hand in the app on WSL (`build/PccReview`):
  1. Export from a project, then use File › Open Training Labels Folder… on the output.
  2. Step through frames with Left/Right, fix a polygon with Add/Edit/SAM, and check that the ✎ mark and file contents change.
  3. Try each filter.
  4. Re-export into the same folder and confirm the warning lists the edited file.
  5. Open the project again and check that the slab view is back.
