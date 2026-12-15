// Main window: slab tree (left), frame scrubber + canvas (centre, optional AI vs Human split), menus and toolbars
// (polygon tools and SAM from DistressReview), and the per-video review state.
#pragma once

#include "core/expiry.h"
#include "core/joints.h"
#include "core/project.h"
#include "core/review_state.h"
#include "core/training_export.h"
#include "ui/canvas.h"
#include "ui/dialogs.h"

#include <QHash>
#include <QKeySequence>
#include <QMainWindow>
#include <QSet>
#include <QSettings>

#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

class QAction;
class QActionGroup;
class QComboBox;
class QDoubleSpinBox;
class QDockWidget;
class QLabel;
class QMenu;
class QSlider;
class QSplitter;
class QUndoStack;

namespace dr {

class FrameScrubber;
class SamService;
class SlabPanel;
class SlabTree;
class TrainingList;

class MainWindow : public QMainWindow {
  Q_OBJECT

 public:
  explicit MainWindow(const QString& open_path = QString());
  ~MainWindow() override;

  // for tests
  Canvas* canvas() const { return canvas_; }
  SlabTree* tree() const { return tree_; }
  FrameScrubber* scrubber() const { return scrubber_; }
  SlabPanel* panel() const { return panel_; }
  const Video* video() const;
  const JointSet* joints() const;
  const std::vector<SlabDef>* slabs() const;
  int current_slab() const { return slab_; }
  int current_frame() const { return frame_; }
  bool read_only() const;
  bool ai_canvas_visible() const;
  void select_slab(int video, int slab);
  // slab review (also the slab panel's buttons)
  void adjust_count(const QString& cls, int delta);
  void delete_joint(const QString& key);
  void same_joint(const QString& a, const QString& b);
  void restore_fragment(int track);
  void add_joint(const Line& line);  // drawn on the current frame
  void move_joint(const QString& key, const Line& line);
  void remove_keyframe(const QString& key, int video_frame);  // not where it was drawn
  // A drawn joint's keyframes go to `into` (its own keyframe wins on a frame both have), then it is removed
  void merge_drawn(const QString& from, const QString& into);
  void joint_menu(const QString& key, const QPoint& global_pos);  // right-click on a joint line (Joint tool)
  void go_to_frame(int video_frame);  // in the current slab, else a slab of the frame (one with a drawn joint first)
  void mark_reviewed();
  // Training labels view: save, mark the frame reviewed, go to the next unreviewed frame the filter shows (R)
  void mark_frame_reviewed();
  const TrainingReview* training_review() const { return training_review_ ? &*training_review_ : nullptr; }
  void flag_slab();
  void reset_slab();
  // Saves the current frame, then copies the reviewed label files and their images of the video folders under
  // `from` (a video, a project or a folder of projects) to out_dir (File › Export Training Labels…).
  // Throws std::runtime_error when the frame can't be saved or a file copied.
  TrainingExport export_training(const QString& from, const QString& out_dir,
                                 const std::function<bool(int, int)>& progress = {});
  // File › Open Training Labels Folder…: shows an exported folder's frames (images/, labels/) for correcting; edits
  // are saved to its labels/<stem>.txt. Opening a project returns to the slab view. False (with a message) when
  // the folder has no images/.
  bool open_training(const QString& dir);
  void open_path(const QString& path);  // a project (File › Open Project Folder…)
  bool training_mode() const { return training_.has_value(); }
  TrainingList* training_list() const { return training_list_; }
  QString current_image_path() const;  // the frame on the canvas ('' = none)

 protected:
  void closeEvent(QCloseEvent* event) override;

 private:
  using Clip = std::vector<std::pair<int, Points>>;  // (cls, normalized pts)

  // One opened video: its review state, joint edits and the slabs they give
  struct VideoState {
    std::unique_ptr<ReviewState> review;
    JointEdits edits;
    std::unique_ptr<JointSet> joints;
    std::vector<SlabDef> slabs;
    std::vector<QHash<QString, int>> autos;
    QUndoStack* joint_undo = nullptr;
    QHash<QString, QString> new_images;  // slab key -> review/slabs/... (rendered when saved)
    bool locked = false;
    QString locked_by;
  };

  // construction
  QWidget* build_centre();
  void build_docks();
  QAction* act(const QString& text, std::function<void()> slot = nullptr, const QList<QKeySequence>& keys = {},
               const QString& tip = QString(), bool checkable = false);
  void build_actions();
  void build_menus();
  void build_toolbars();
  void build_statusbar();
  void connect_signals();

  // project / video / slab / frame
  void startup(const QString& open_path);
  bool sign_in(bool startup);
  void set_reviewer(const QString& name);
  void open_dialog();
  VideoState* state() const;
  VideoState& ensure_state(int video);
  void recompute(int video);           // joints, slabs and auto counts from the edits
  void refresh_tree(int video);
  void show_frame(int video_frame);
  bool is_dirty() const;
  bool save_current();                 // the frame's polygons
  bool save_review();                  // review state, new slab images, slabs_reviewed.csv
  void export_training_dialog();
  void open_training_dialog();
  void leave_training();              // back to the slab view (opening a project)
  void refresh_training_row(int i);   // its count, classes and ✎ from the canvas (current frame) or the file
  void update_training_progress();
  // The scrubber steps through the frames the list's filter shows; then shows `go_to`, else the current frame, else
  // the nearest one shown
  void reset_training_frames(int go_to = -1);
  void step_slab(int direction);
  void update_presence(bool heartbeat);
  void leave_presence();
  void update_status_line();

  // modes / tools
  void set_mode(DisplayMode mode);
  void load_ai_pane();
  void sync_view(Canvas* src, Canvas* dst);
  SamService* ensure_sam();
  void on_sam_prompt();
  void toggle_sam_region();
  void to_sam();
  void on_sam_status(const QString& text);
  void on_sam_error(const QString& text);
  void on_detail(int level);
  void set_tool(Tool tool);
  void set_current_class(int cls_id);
  void on_class_visibility();
  void update_enabled();
  void update_undo_actions();
  bool require_editable();

  // editing
  void delete_selected();
  void merge_selected();
  void clean_pieces();
  void select_all();
  void change_class();
  void reduce_vertices();
  void on_canvas_changed();

  // clipboard
  void copy_selected();
  void cut_selected();
  Clip clip_polys() const;
  Polygons make_pasted(const Clip& clip, cv::Point2d offset = {0, 0}) const;
  void paste(bool at_cursor);
  void duplicate_selected();
  void paste_to_next_frames();

  // slab review
  void apply_edits(const JointEdits& edits, const QString& text);  // pushes an undoable joint edit
  void set_edits(const JointEdits& edits);                           // applies one (undo/redo)
  void refresh_panel();
  void check_added_polygons();
  void follow_joint_polygons();  // an added or changed Transverse_joint polygon places its joint on the frame
  void open_settings();
  void about();
  void check_expiry();

  QSettings settings_;
  QString reviewer_;
  QString root_;
  std::vector<ProjectEntry> entries_;
  std::vector<std::unique_ptr<VideoState>> states_;  // by entry, created when a video is first opened
  int video_ = -1, slab_ = -1, frame_ = -1;
  Clip clip_;
  double long_slab_ft_ = 30;
  bool sam_ok_ = false;
  QString sam_reason_;
  SamSettings sam_cfg_;
  SamService* sam_ = nullptr;
  int sam_req_ = 0;
  std::optional<std::pair<QString, Crop>> sam_crop_;
  bool syncing_ = false;
  expiry::Config expiry_cfg_ = expiry::build_config();
  QString presence_dir_, presence_reviewer_;
  std::optional<TrainingSet> training_;   // the training labels view; frame_ is then an index into its stems
  std::optional<TrainingReview> training_review_;  // its edited / reviewed marks (training_review.json)
  DisplayMode mode_before_training_ = DisplayMode::Human;
  bool panel_was_visible_ = true;

  Canvas* canvas_;
  Canvas* ai_canvas_;
  QWidget* ai_pane_ = nullptr;
  QLabel* human_header_ = nullptr;
  QSplitter* split_ = nullptr;
  FrameScrubber* scrubber_;
  SlabTree* tree_;
  TrainingList* training_list_ = nullptr;
  SlabPanel* panel_ = nullptr;
  QLabel* banner_;
  QDockWidget *tree_dock_ = nullptr, *panel_dock_ = nullptr;
  QSlider* fill_slider_ = nullptr;
  QSlider* detail_slider_ = nullptr;
  QComboBox* class_box_ = nullptr;
  QDoubleSpinBox* simplify_box_ = nullptr;
  QLabel* mode_banner_ = nullptr;
  QLabel *sb_slab_ = nullptr, *sb_zoom_ = nullptr, *sb_cursor_ = nullptr, *sb_dirty_ = nullptr, *sb_sam_ = nullptr,
         *sb_user_ = nullptr;

  QAction *a_open_, *a_save_, *a_export_training_, *a_open_training_, *a_settings_, *a_quit_, *a_switch_user_;
  QAction *a_prev_frame_, *a_next_frame_, *a_play_, *a_prev_slab_, *a_next_slab_;
  QAction *a_add_joint_, *a_undo_joint_, *a_redo_joint_, *a_review_, *a_flag_;
  QSet<qint64> known_uids_;  // human polygons already on the frame (for the "count it?" prompt)
  QHash<qint64, Points> joint_polys_;  // the frame's Transverse_joint polygons as last seen (to spot changes)
  QAction *a_undo_, *a_redo_, *a_copy_, *a_cut_, *a_paste_, *a_paste_cursor_, *a_paste_next_, *a_duplicate_,
      *a_merge_, *a_clean_pieces_, *a_reduce_vertices_, *a_delete_, *a_change_class_, *a_select_all_, *a_hide_selected_,
      *a_show_hidden_, *a_rougher_, *a_finer_;
  QActionGroup* tool_group_;
  QAction *a_tool_select_, *a_tool_add_, *a_tool_edit_, *a_tool_sam_, *a_tool_erase_, *a_sam_region_, *a_to_sam_;
  QActionGroup* mode_group_;
  QHash<int, QAction*> a_mode_;
  QAction *a_zoom_in_, *a_zoom_out_, *a_fit_, *a_actual_, *a_keep_view_, *a_labels_, *a_show_polys_, *a_shortcuts_;
  QList<QAction*> edit_actions_, frame_actions_;
  QHash<int, QAction*> class_actions_;
};

}  // namespace dr
