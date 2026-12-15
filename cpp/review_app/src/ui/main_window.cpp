#include "ui/main_window.h"

#include "core/classes.h"
#include "core/label_io.h"
#include "core/polygon_ops.h"
#include "core/presence.h"
#include "sam/sam_engine.h"
#include "ui/frame_scrubber.h"
#include "core/slab_image.h"
#include "core/training_export.h"
#include "ui/sam_worker.h"
#include "ui/slab_panel.h"
#include "ui/slab_tree.h"
#include "ui/training_list.h"

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QClipboard>
#include <QCloseEvent>
#include <QDateTime>
#include <QComboBox>
#include <QDir>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QInputDialog>
#include <QMenu>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMenuBar>
#include <QMessageBox>
#include <QProgressDialog>
#include <QScreen>
#include <QScrollBar>
#include <QShortcut>
#include <QSlider>
#include <QSplitter>
#include <QStackedWidget>
#include <QStandardPaths>
#include <QStatusBar>
#include <QTimer>
#include <QToolBar>
#include <QUndoCommand>
#include <QUndoStack>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dr {

namespace {

const QString kClipboardTag = QStringLiteral("distress-review-polygons");  // same payload as DistressReview

QString mode_label(DisplayMode m) {
  switch (m) {
    case DisplayMode::Ai: return QStringLiteral("AI only");
    case DisplayMode::Both: return QStringLiteral("AI vs Human");
    case DisplayMode::Human: return QStringLiteral("Human only");
  }
  return {};
}

QString normalize_device(const QString& d) {
  if (d == u"cuda") return kSamDeviceGpu;
  if (d == kSamDeviceGpu || d == kSamDeviceCpu) return d;
  return kSamDeviceAuto;
}

std::pair<cv::Point2d, cv::Point2d> bounds(const Points& pts) {
  cv::Point2d lo = pts[0], hi = pts[0];
  for (const auto& p : pts) {
    lo.x = std::min(lo.x, p.x), lo.y = std::min(lo.y, p.y);
    hi.x = std::max(hi.x, p.x), hi.y = std::max(hi.y, p.y);
  }
  return {lo, hi};
}

// Labels are standard YOLO: x by the image width, y by its height
std::pair<double, double> image_scale(double w, double h) { return {w, h}; }

QComboBox* class_combo(int current) {
  auto* combo = new QComboBox;
  for (const auto& c : pcc_classes()) {
    QPixmap swatch(12, 12);
    swatch.fill(c.color);
    combo->addItem(QIcon(swatch), QStringLiteral("%1  %2").arg(c.id).arg(c.name), c.id);
  }
  combo->setCurrentIndex(std::max(0, combo->findData(current)));
  return combo;
}

// The human layer of a frame: its reviewed labels if any, else a copy of the AI labels
Polygons human_polygons(const Video& v, int video_frame, const Polygons& ai) {
  const QString reviewed = v.reviewed_label_path(video_frame);
  if (QFileInfo::exists(reviewed)) return read_labels(reviewed);
  Polygons out;
  for (const Polygon& p : ai) out.push_back(p.copy());
  return out;
}

// One joint edit on the video's joint-edit undo stack: before/after snapshots of the edits
class JointEditCommand : public QUndoCommand {
 public:
  JointEditCommand(JointEdits before, JointEdits after, const QString& text, std::function<void(const JointEdits&)> apply)
      : QUndoCommand(text), before_(std::move(before)), after_(std::move(after)), apply_(std::move(apply)) {}
  void redo() override { apply_(after_); }
  void undo() override { apply_(before_); }

 private:
  JointEdits before_, after_;
  std::function<void(const JointEdits&)> apply_;
};

bool is_ai_slab(const QString& key) {
  static const QRegularExpression re(QStringLiteral(R"(^J(\d+)\|J(\d+)$)"));
  const auto m = re.match(key);
  return m.hasMatch() && m.captured(2).toInt() == m.captured(1).toInt() + 1;
}

// A slab the reviewer's joint edits changed: new joints, or a joint placed on some frames
bool slab_changed(const SlabDef& s, const JointEdits& e) {
  return !is_ai_slab(s.key()) || e.placed.count(s.near) || e.placed.count(s.far);
}

// The joint's line on a frame: a keyframe of a drawn joint, else a placed frame of an AI joint or fragment
void set_joint_line(JointEdits& e, const QString& key, int frame, const Line& line) {
  std::vector<Keyframe>* keys = nullptr;
  if (key.startsWith(u'M')) {
    for (ManualJoint& m : e.manual) {
      if (m.key == key) keys = &m.keys;
    }
    if (!keys) return;
  } else {
    keys = &e.placed[key];
  }
  const auto it = std::find_if(keys->begin(), keys->end(), [frame](const Keyframe& k) { return k.frame == frame; });
  if (it != keys->end()) {
    it->line = line;
  } else {
    keys->push_back({frame, line});
  }
}

}  // namespace

MainWindow::MainWindow(const QString& open_path)
    : settings_(QStandardPaths::isTestModeEnabled() ? QSettings::IniFormat : QSettings::NativeFormat, QSettings::UserScope,
                QStringLiteral("MTC"), QStringLiteral("PccReview")) {
  reviewer_ = settings_.value("reviewer", "").toString();
  long_slab_ft_ = settings_.value("long_slab_ft", 30.0).toDouble();
  sam_cfg_.model = settings_.value("cpp_sam_model", kSamModelAuto).toString();
  sam_cfg_.models_dir = settings_.value("cpp_sam_models_dir", "").toString();
  sam_cfg_.device = normalize_device(settings_.value("sam_device", kSamDeviceAuto).toString());
  std::tie(sam_ok_, sam_reason_) = sam_available(sam_cfg_.models_dir);

  canvas_ = new Canvas;
  ai_canvas_ = new Canvas;
  ai_canvas_->set_mode(DisplayMode::Ai);
  scrubber_ = new FrameScrubber;
  tree_ = new SlabTree;
  tree_->set_long_threshold(long_slab_ft_);
  training_list_ = new TrainingList;
  panel_ = new SlabPanel;
  setCentralWidget(build_centre());
  build_docks();
  build_actions();
  build_menus();
  build_toolbars();
  build_statusbar();
  connect_signals();

  const int alpha = settings_.value("fill_alpha", 60).toInt();
  canvas_->set_fill_alpha(alpha);
  ai_canvas_->set_fill_alpha(alpha);
  fill_slider_->setValue(alpha);
  set_mode(mode_from_key(settings_.value("display_mode", "human").toString()));
  set_tool(Tool::Select);
  setWindowTitle(QStringLiteral("PCC Review"));
  setMinimumSize(640, 400);
  const QByteArray geo = settings_.value("geometry").toByteArray();
  if (geo.isEmpty() || !restoreGeometry(geo)) {
    const QRect avail = (screen() ? screen() : QApplication::primaryScreen())->availableGeometry();
    resize(static_cast<int>(avail.width() * 0.85), static_cast<int>(avail.height() * 0.85));
  }
  const QByteArray st = settings_.value("window_state").toByteArray();
  if (!st.isEmpty()) restoreState(st);
  update_enabled();

  QTimer::singleShot(0, this, [this, open_path] { startup(open_path); });
  if (expiry_cfg_.expires_on) {
    auto* expiry_timer = new QTimer(this);
    connect(expiry_timer, &QTimer::timeout, this, &MainWindow::check_expiry);
    expiry_timer->start(60 * 60 * 1000);
  }
  auto* presence_timer = new QTimer(this);
  connect(presence_timer, &QTimer::timeout, this, [this] { update_presence(true); });
  presence_timer->start(presence::kHeartbeatSec * 1000);
}

// Children (the canvases and their undo stacks) are deleted after this window's members; stop their signals
// first, or deleting an undo stack (it clears itself and emits indexChanged) calls into destroyed state.
MainWindow::~MainWindow() {
  for (Canvas* c : {canvas_, ai_canvas_}) {
    c->undo_stack()->disconnect(this);
    c->disconnect(this);
    c->horizontalScrollBar()->disconnect(this);
    c->verticalScrollBar()->disconnect(this);
  }
  scrubber_->disconnect(this);
  tree_->disconnect(this);
  training_list_->disconnect(this);
  panel_->disconnect(this);
}

// ---- accessors ------------------------------------------------------------------------------------------------

const Video* MainWindow::video() const {
  return video_ >= 0 && video_ < static_cast<int>(entries_.size()) ? entries_[video_].video.get() : nullptr;
}

MainWindow::VideoState* MainWindow::state() const {
  return video_ >= 0 && video_ < static_cast<int>(states_.size()) ? states_[video_].get() : nullptr;
}

const JointSet* MainWindow::joints() const { return state() ? state()->joints.get() : nullptr; }
const std::vector<SlabDef>* MainWindow::slabs() const { return state() ? &state()->slabs : nullptr; }
bool MainWindow::read_only() const { return state() && state()->locked; }
bool MainWindow::ai_canvas_visible() const { return ai_pane_ && ai_pane_->isVisible(); }

// ---- construction ---------------------------------------------------------------------------------------------

// read-only banner; AI (left, read only) | reviewed (right, editable); frame scrubber
QWidget* MainWindow::build_centre() {
  auto pane = [](Canvas* canvas, const QString& title, const QString& color, QLabel** header_out) {
    auto* w = new QWidget;
    auto* lay = new QVBoxLayout(w);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(0);
    auto* header = new QLabel(title);
    header->setAlignment(Qt::AlignCenter);
    header->setStyleSheet(QStringLiteral("background:%1; color:white; font-weight:bold; padding:3px;").arg(color));
    lay->addWidget(header);
    lay->addWidget(canvas, 1);
    if (header_out) *header_out = header;
    return w;
  };
  ai_pane_ = pane(ai_canvas_, QStringLiteral("AI result (read-only)"), QStringLiteral("#8a5a00"), nullptr);
  QWidget* human_pane = pane(canvas_, QStringLiteral("Reviewed (editable)"), QStringLiteral("#1f6f3a"), &human_header_);
  split_ = new QSplitter(Qt::Horizontal);
  split_->addWidget(ai_pane_);
  split_->addWidget(human_pane);
  split_->setChildrenCollapsible(false);
  banner_ = new QLabel;
  banner_->setObjectName(QStringLiteral("read_only_banner"));
  banner_->setStyleSheet(QStringLiteral("background:#b3261e; color:white; font-weight:bold; padding:4px;"));
  banner_->setAlignment(Qt::AlignCenter);
  banner_->hide();
  auto* w = new QWidget;
  auto* lay = new QVBoxLayout(w);
  lay->setContentsMargins(0, 0, 0, 0);
  lay->setSpacing(0);
  lay->addWidget(banner_);
  lay->addWidget(split_, 1);
  lay->addWidget(scrubber_);
  return w;
}

void MainWindow::build_docks() {
  tree_dock_ = new QDockWidget(QStringLiteral("Videos and slabs"), this);
  tree_dock_->setObjectName("slab_tree_dock");
  auto* left = new QStackedWidget;  // the slab tree, or the training list in the training labels view
  left->addWidget(tree_);
  left->addWidget(training_list_);
  tree_dock_->setWidget(left);
  addDockWidget(Qt::LeftDockWidgetArea, tree_dock_);
  panel_dock_ = new QDockWidget(QStringLiteral("Slab"), this);
  panel_dock_->setObjectName("slab_panel_dock");
  panel_dock_->setWidget(panel_);
  addDockWidget(Qt::RightDockWidgetArea, panel_dock_);
  resizeDocks({tree_dock_, panel_dock_}, {300, 320}, Qt::Horizontal);
}

QAction* MainWindow::act(const QString& text, std::function<void()> slot, const QList<QKeySequence>& keys,
                         const QString& tip, bool checkable) {
  auto* a = new QAction(text, this);
  if (!keys.isEmpty()) a->setShortcuts(keys);
  if (!tip.isEmpty()) {
    a->setStatusTip(tip);
    a->setToolTip(keys.isEmpty() ? tip
                                 : QStringLiteral("%1 (%2)").arg(tip, a->shortcut().toString(QKeySequence::NativeText)));
  }
  a->setCheckable(checkable);
  if (slot) connect(a, &QAction::triggered, this, [slot] { slot(); });
  return a;
}

void MainWindow::build_actions() {
  using KS = QKeySequence;
  // File
  a_open_ = act(QStringLiteral("&Open Project Folder…"), [this] { open_dialog(); }, {KS::Open},
                QStringLiteral("Open output/<project> (or one video folder)"));
  a_save_ = act(QStringLiteral("&Save"), [this] { save_current(); }, {KS::Save},
                QStringLiteral("Save this frame's polygons and the review"));
  a_export_training_ = act(QStringLiteral("&Export Training Labels…"), [this] { export_training_dialog(); }, {},
                           QStringLiteral("Copy the frames with corrected polygons in a folder you choose, with their "
                                          "images, into a YOLO-seg folder for retraining"));
  a_open_training_ = act(QStringLiteral("Open &Training Labels Folder…"), [this] { open_training_dialog(); }, {},
                         QStringLiteral("Review, edit and correct the labels of an exported training folder "
                                        "(images/, labels/); edits are saved in that folder"));
  a_settings_ = act(QStringLiteral("Se&ttings…"), [this] { open_settings(); }, {KS("Ctrl+,")});
  a_switch_user_ = act(QStringLiteral("S&witch User…"), [this] { sign_in(false); }, {KS("Ctrl+Shift+U")},
                       QStringLiteral("Change the name saved with new edits and reviews"));
  a_quit_ = act(QStringLiteral("&Quit"), [this] { close(); }, {KS::Quit});
  // Navigation
  a_prev_frame_ = act(QStringLiteral("Previous Frame"), [this] { scrubber_->step(-1); }, {KS("Left")},
                      QStringLiteral("Previous frame of the slab"));
  a_next_frame_ = act(QStringLiteral("Next Frame"), [this] { scrubber_->step(+1); }, {KS("Right")},
                      QStringLiteral("Next frame of the slab"));
  a_play_ = act(QStringLiteral("Play / Pause"), [this] { scrubber_->set_playing(!scrubber_->playing()); }, {KS("P")},
                QStringLiteral("Play the slab's frames"));
  a_prev_slab_ = act(QStringLiteral("Previous Slab"), [this] { step_slab(-1); }, {KS("PgUp")});
  a_next_slab_ = act(QStringLiteral("Next Slab"), [this] { step_slab(+1); }, {KS("PgDown")});
  // Edit (own undo/redo actions, disabled in the read-only AI view)
  a_undo_ = act(QStringLiteral("&Undo"), [this] { canvas_->undo_stack()->undo(); }, {KS::Undo});
  a_redo_ = act(QStringLiteral("&Redo"), [this] { canvas_->undo_stack()->redo(); }, {KS("Ctrl+Y"), KS("Ctrl+Shift+Z")});
  a_copy_ = act(QStringLiteral("&Copy"), [this] { copy_selected(); }, {KS::Copy}, QStringLiteral("Copy selected polygons"));
  a_cut_ = act(QStringLiteral("Cu&t"), [this] { cut_selected(); }, {KS::Cut});
  a_paste_ = act(QStringLiteral("&Paste (same position)"), [this] { paste(false); }, {KS::Paste});
  a_paste_cursor_ = act(QStringLiteral("Paste at &Cursor"), [this] { paste(true); }, {KS("Ctrl+Shift+V")});
  a_paste_next_ = act(QStringLiteral("Paste to &Next Frames…"), [this] { paste_to_next_frames(); }, {},
                      QStringLiteral("Paste the copied polygons into the following frames of this slab"));
  a_clean_pieces_ = act(QStringLiteral("Clean &Pieces"), [this] { clean_pieces(); }, {},
                        QStringLiteral("Divide Piece polygons along the cracks and transverse joints that cross them"));
  a_merge_ = act(QStringLiteral("&Merge"), [this] { merge_selected(); }, {},
                 QStringLiteral("Merge the selected polygons that have the same class and overlap or touch"));
  a_duplicate_ = act(QStringLiteral("&Duplicate"), [this] { duplicate_selected(); }, {KS("Ctrl+D")});
  a_delete_ = act(QStringLiteral("&Delete"), [this] { delete_selected(); },
#ifdef Q_OS_MACOS
                  {KS("Delete"), KS("Backspace")},
#else
                  {KS("Delete")},
#endif
                  QStringLiteral("Delete selected polygons"));
  a_change_class_ = act(QStringLiteral("Change C&lass…"), [this] { change_class(); }, {KS("C")},
                        QStringLiteral("Change the class of selected polygons"));
  a_reduce_vertices_ = act(QStringLiteral("Reduce &Vertices"), [this] { reduce_vertices(); }, {KS("V")},
                           QStringLiteral("Simplify the selected polygons (V again to simplify more)"));
  a_select_all_ = act(QStringLiteral("Select &All"), [this] { select_all(); }, {KS::SelectAll});
  a_hide_selected_ = act(QStringLiteral("&Hide Selected"), [this] { canvas_->hide_selected(); }, {KS("Shift+H")},
                         QStringLiteral("Hide the selected polygons on this frame (view only)"));
  a_show_hidden_ = act(QStringLiteral("Show Hi&dden"), [this] { canvas_->show_hidden(); }, {KS("Ctrl+Shift+H")});
  a_rougher_ = act(QStringLiteral("SAM Outline &Rougher"), [this] { detail_slider_->setValue(detail_slider_->value() - 1); },
                   {KS("[")});
  a_finer_ = act(QStringLiteral("SAM Outline &Finer"), [this] { detail_slider_->setValue(detail_slider_->value() + 1); },
                 {KS("]")});
  // Tools
  tool_group_ = new QActionGroup(this);
  a_tool_select_ = act(QStringLiteral("Select"), [this] { set_tool(Tool::Select); }, {KS("S")},
                       QStringLiteral("Select polygons"), true);
  a_tool_add_ = act(QStringLiteral("Add"), [this] { set_tool(Tool::Add); }, {KS("A")}, QStringLiteral("Draw a new polygon"),
                    true);
  a_tool_edit_ = act(QStringLiteral("Edit"), [this] { set_tool(Tool::Edit); }, {KS("E")},
                     QStringLiteral("Drag vertices / polygons; Shift+click edge adds vertex; right-click vertex removes it"),
                     true);
  a_tool_sam_ = act(QStringLiteral("SAM"), [this] { set_tool(Tool::Sam); }, {KS("M")},
                    QStringLiteral("Segment Anything: left-click the distress (+), right-click background (−), "
                                   "C / Enter to accept"),
                    true);
  if (!sam_ok_) a_tool_sam_->setToolTip(sam_reason_);
  a_tool_erase_ = act(QStringLiteral("Polygon Delete"), [this] { set_tool(Tool::Erase); }, {KS("X")},
                      QStringLiteral("Draw a polygon: the parts of all visible polygons inside it are deleted "
                                     "(C / Enter / right-click closes it)"),
                      true);
  a_add_joint_ = act(QStringLiteral("Add Joint"), [this] { set_tool(Tool::Joint); }, {KS("J")},
                     QStringLiteral("Draw a missed (or fake) transverse joint: click its two ends; drag a drawn joint "
                                    "to adjust it on this frame"),
                     true);
  for (QAction* a : {a_tool_select_, a_tool_add_, a_tool_edit_, a_tool_sam_, a_tool_erase_, a_add_joint_})
    tool_group_->addAction(a);
  a_undo_joint_ = act(QStringLiteral("Undo Joint Edit"), [this] { if (state()) state()->joint_undo->undo(); },
                      {KS("Ctrl+Alt+Z")});
  a_redo_joint_ = act(QStringLiteral("Redo Joint Edit"), [this] { if (state()) state()->joint_undo->redo(); },
                      {KS("Ctrl+Alt+Y")});
  a_review_ = act(QStringLiteral("Mark Slab Reviewed"), [this] { training_ ? mark_frame_reviewed() : mark_reviewed(); },
                  {KS("R"), KS("Ctrl+Return"), KS("Ctrl+Enter")},
                  QStringLiteral("Save, mark this slab reviewed and go to the next unreviewed one"));
  a_flag_ = act(QStringLiteral("Flag Slab…"), [this] { flag_slab(); }, {KS("F")},
                QStringLiteral("Flag this slab for a second opinion"));
  a_sam_region_ = act(QStringLiteral("SAM &Region"), [this] { toggle_sam_region(); }, {KS("G")},
                      QStringLiteral("Draw a region, then SAM finds distresses only inside it"), true);
  a_to_sam_ = act(QStringLiteral("To SAM"), [this] { to_sam(); }, {KS("T")},
                  QStringLiteral("Turn the selected polygon into a SAM preview"));
  // Display modes
  mode_group_ = new QActionGroup(this);
  const std::pair<DisplayMode, const char*> modes[] = {{DisplayMode::Ai, "F1"}, {DisplayMode::Both, "F2"},
                                                       {DisplayMode::Human, "F3"}};
  for (const auto& [mode, key] : modes) {
    const DisplayMode m = mode;
    QAction* a = act(mode_label(mode), [this, m] { set_mode(m); }, {KS(key)}, QString(), true);
    mode_group_->addAction(a);
    a_mode_[static_cast<int>(mode)] = a;
  }
  // View
  a_zoom_in_ = act(QStringLiteral("Zoom &In"), [this] { canvas_->zoom_in(); }, {KS("+"), KS("="), KS("Ctrl++")});
  a_zoom_out_ = act(QStringLiteral("Zoom &Out"), [this] { canvas_->zoom_out(); }, {KS("-"), KS("Ctrl+-")});
  a_fit_ = act(QStringLiteral("&Fit to Window"), [this] { canvas_->fit(); }, {KS("Ctrl+0")});
  a_actual_ = act(QStringLiteral("&Actual Size (100%)"), [this] { canvas_->actual_size(); }, {KS("Ctrl+1")});
  a_keep_view_ = act(QStringLiteral("&Keep Zoom When Changing Frame"), nullptr, {}, QString(), true);
  a_keep_view_->setChecked(settings_.value("keep_view", true).toBool());
  a_labels_ = act(QStringLiteral("Show Class &Labels"), nullptr, {KS("L")}, QString(), true);
  a_labels_->setChecked(true);
  connect(a_labels_, &QAction::toggled, this, [this](bool c) {
    canvas_->set_show_labels(c);
    ai_canvas_->set_show_labels(c);
  });
  a_show_polys_ = act(QStringLiteral("&Hide Polygons"), nullptr, {KS("H")},
                      QStringLiteral("Hide / show all polygons and joint lines to see the bare pavement"), true);
  connect(a_show_polys_, &QAction::toggled, this, [this](bool hide) { canvas_->set_polygons_visible(!hide); });
  a_shortcuts_ = act(QStringLiteral("&Keyboard Shortcuts"), [this] { ShortcutsDialog(this).exec(); }, {KS("F11")});

  edit_actions_ = {a_cut_, a_paste_, a_paste_cursor_, a_paste_next_, a_duplicate_, a_delete_, a_change_class_,
                   a_reduce_vertices_, a_clean_pieces_, a_tool_add_, a_tool_edit_, a_tool_erase_, a_add_joint_, a_review_,
                   a_flag_};
  frame_actions_ = {a_save_, a_prev_frame_, a_next_frame_, a_play_, a_prev_slab_, a_next_slab_, a_copy_, a_select_all_};
  frame_actions_ += edit_actions_;

  for (int d = 0; d < 10; ++d) {
    auto* sc = new QShortcut(QKeySequence(QString::number(d)), this);
    connect(sc, &QShortcut::activated, this, [this, d] { set_current_class(d); });
  }
}

void MainWindow::build_menus() {
  QMenuBar* mb = menuBar();
  auto add_all = [](QMenu* m, std::initializer_list<QAction*> actions) {
    for (QAction* a : actions) {
      if (a) {
        m->addAction(a);
      } else {
        m->addSeparator();
      }
    }
  };
  QMenu* m = mb->addMenu(QStringLiteral("&File"));
  add_all(m, {a_open_, a_save_, a_export_training_, a_open_training_, nullptr, a_switch_user_, nullptr, a_settings_, nullptr, a_quit_});
  m = mb->addMenu(QStringLiteral("&Edit"));
  add_all(m, {a_undo_, a_redo_, nullptr, a_cut_, a_copy_, a_paste_, a_paste_cursor_, a_paste_next_, a_duplicate_, nullptr,
              a_delete_, a_change_class_, a_reduce_vertices_, a_merge_, a_clean_pieces_, a_select_all_, a_hide_selected_, a_show_hidden_,
              nullptr, a_tool_select_, a_tool_add_, a_tool_edit_, a_tool_erase_, a_tool_sam_, a_sam_region_, a_to_sam_,
              a_rougher_, a_finer_});
  m = mb->addMenu(QStringLiteral("&View"));
  add_all(m, {a_mode_[int(DisplayMode::Ai)], a_mode_[int(DisplayMode::Both)], a_mode_[int(DisplayMode::Human)], nullptr,
              a_zoom_in_, a_zoom_out_, a_fit_, a_actual_, a_keep_view_, nullptr, a_show_polys_, a_labels_});
  QMenu* cm = m->addMenu(QStringLiteral("Visible &Classes"));
  QSet<int> hidden;
  for (const QString& x : settings_.value("hidden_classes", "").toString().split(u',', Qt::SkipEmptyParts)) {
    hidden.insert(x.toInt());
  }
  for (const auto& c : pcc_classes()) {
    auto* a = new QAction(QStringLiteral("%1  %2").arg(c.id).arg(c.name), this);
    a->setCheckable(true);
    a->setChecked(!hidden.contains(c.id));
    connect(a, &QAction::toggled, this, [this](bool) { on_class_visibility(); });
    cm->addAction(a);
    class_actions_[c.id] = a;
  }
  canvas_->set_hidden_classes(hidden);
  ai_canvas_->set_hidden_classes(hidden);
  m->addSeparator();
  m->addAction(tree_dock_->toggleViewAction());
  m->addAction(panel_dock_->toggleViewAction());
  m = mb->addMenu(QStringLiteral("&Review"));
  add_all(m, {a_prev_frame_, a_next_frame_, a_play_, nullptr, a_prev_slab_, a_next_slab_, nullptr, a_review_, a_flag_,
              nullptr, a_add_joint_, a_undo_joint_, a_redo_joint_});
  m = mb->addMenu(QStringLiteral("&Help"));
  m->addAction(a_shortcuts_);
  m->addAction(QStringLiteral("&About"), this, [this] { about(); });
}

void MainWindow::build_toolbars() {
  auto* tb = new QToolBar(QStringLiteral("Display"));
  tb->setObjectName("display_toolbar");
  tb->setToolButtonStyle(Qt::ToolButtonTextOnly);
  addToolBar(tb);
  tb->addWidget(new QLabel(QStringLiteral(" View: ")));
  for (DisplayMode m : {DisplayMode::Ai, DisplayMode::Both, DisplayMode::Human}) tb->addAction(a_mode_[int(m)]);
  tb->addSeparator();
  tb->addWidget(new QLabel(QStringLiteral(" Fill ")));
  fill_slider_ = new QSlider(Qt::Horizontal);
  fill_slider_->setRange(0, 200);
  fill_slider_->setFixedWidth(80);
  tb->addWidget(fill_slider_);
  tb->addSeparator();
  for (QAction* a : {a_zoom_out_, a_zoom_in_, a_fit_, a_actual_, a_show_polys_}) tb->addAction(a);
  a_zoom_in_->setIconText(QStringLiteral("Zoom +"));
  a_zoom_out_->setIconText(QStringLiteral("Zoom −"));
  a_fit_->setIconText(QStringLiteral("Fit"));
  a_actual_->setIconText(QStringLiteral("100%"));
  tb->addSeparator();
  tb->addAction(a_delete_);
  tb->addAction(a_merge_);
  tb->addAction(a_clean_pieces_);
  auto* spacer = new QWidget;
  spacer->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
  tb->addWidget(spacer);
  mode_banner_ = new QLabel;
  tb->addWidget(mode_banner_);

  addToolBarBreak();
  tb = new QToolBar(QStringLiteral("Edit"));
  tb->setObjectName("edit_toolbar");
  tb->setToolButtonStyle(Qt::ToolButtonTextOnly);
  addToolBar(tb);
  tb->addWidget(new QLabel(QStringLiteral(" Tool: ")));
  for (QAction* a : {a_tool_select_, a_tool_add_, a_tool_edit_, a_tool_erase_, a_tool_sam_, a_sam_region_, a_to_sam_,
                     a_add_joint_})
    tb->addAction(a);
  tb->addWidget(new QLabel(QStringLiteral(" SAM detail: Rough ")));
  detail_slider_ = new QSlider(Qt::Horizontal);
  detail_slider_->setObjectName("sam_detail_slider");
  detail_slider_->setRange(1, 5);
  detail_slider_->setPageStep(1);
  detail_slider_->setTickPosition(QSlider::TicksBelow);
  detail_slider_->setFixedWidth(90);
  detail_slider_->setValue(settings_.value("sam_detail", kDefaultSamDetail).toInt());
  tb->addWidget(detail_slider_);
  tb->addWidget(new QLabel(QStringLiteral("Fine ")));
  tb->addSeparator();
  tb->addWidget(new QLabel(QStringLiteral(" New polygon class: ")));
  class_box_ = class_combo(settings_.value("current_class", class_id_by_name("Piece")).toInt());
  class_box_->setToolTip(QStringLiteral("Class for new polygons (keys 0–9)"));
  tb->addWidget(class_box_);
  tb->addSeparator();
  for (QAction* a : {a_change_class_, a_reduce_vertices_}) tb->addAction(a);
  simplify_box_ = new QDoubleSpinBox;
  simplify_box_->setRange(0.5, 50);
  simplify_box_->setSingleStep(0.5);
  simplify_box_->setDecimals(1);
  simplify_box_->setSuffix(QStringLiteral(" px"));
  simplify_box_->setToolTip(QStringLiteral("Reduce Vertices tolerance (image px)"));
  simplify_box_->setValue(settings_.value("simplify_px", 2.0).toDouble());
  connect(simplify_box_, &QDoubleSpinBox::valueChanged, this, [this](double v) { settings_.setValue("simplify_px", v); });
  tb->addWidget(simplify_box_);
  tb->addSeparator();
  for (QAction* a : {a_copy_, a_paste_, a_paste_cursor_, a_undo_, a_redo_}) tb->addAction(a);
  a_undo_->setIconText(QStringLiteral("Undo"));
  a_redo_->setIconText(QStringLiteral("Redo"));
}

void MainWindow::build_statusbar() {
  QStatusBar* sb = statusBar();
  sb_slab_ = new QLabel;
  sb_zoom_ = new QLabel;
  sb_cursor_ = new QLabel;
  sb_dirty_ = new QLabel;
  sb_sam_ = new QLabel;
  sb_user_ = new QLabel;
  sb_user_->setToolTip(QStringLiteral("Reviewer (File › Switch User, Ctrl+Shift+U)"));
  for (QLabel* w : {sb_user_, sb_sam_, sb_dirty_, sb_cursor_, sb_zoom_, sb_slab_}) sb->addPermanentWidget(w);
}

void MainWindow::connect_signals() {
  Canvas* c = canvas_;
  connect(c, &Canvas::changed, this, &MainWindow::on_canvas_changed);
  connect(c, &Canvas::polygons_visibility_changed, this, [this](bool visible) {
    ai_canvas_->set_polygons_visible(visible);
    a_show_polys_->blockSignals(true);
    a_show_polys_->setChecked(!visible);
    a_show_polys_->blockSignals(false);
  });
  connect(c, &Canvas::selection_changed, this, [this] { update_enabled(); });
  connect(c, &Canvas::zoom_changed, this, [this](double z) { sb_zoom_->setText(QStringLiteral("Zoom %1%").arg(z * 100, 0, 'f', 0)); });
  for (Canvas* cv : {canvas_, ai_canvas_}) {
    connect(cv, &Canvas::cursor_moved, this, [this](double x, double y) {
      sb_cursor_->setText(QStringLiteral("x %1, y %2 px").arg(x, 0, 'f', 0).arg(y, 0, 'f', 0));
    });
    connect(cv, &Canvas::message, this, [this](const QString& m) { statusBar()->showMessage(m, 6000); });
  }
  connect(c, &Canvas::sam_prompt_changed, this, &MainWindow::on_sam_prompt);
  connect(c, &Canvas::sam_region_mode_changed, a_sam_region_, &QAction::setChecked);
  connect(c, &Canvas::sam_accepted, this, [this] { set_tool(Tool::Select); });
  connect(c->undo_stack(), &QUndoStack::cleanChanged, this,
          [this](bool) { sb_dirty_->setText(is_dirty() ? QStringLiteral("● unsaved edits") : QString()); });
  connect(c->undo_stack(), &QUndoStack::indexChanged, this, [this](int) { update_undo_actions(); });
  connect(class_box_, &QComboBox::currentIndexChanged, this, [this](int) {
    const int cid = class_box_->currentData().toInt();
    canvas_->set_current_class(cid);
    settings_.setValue("current_class", cid);
  });
  canvas_->set_current_class(class_box_->currentData().toInt());
  connect(detail_slider_, &QSlider::valueChanged, this, &MainWindow::on_detail);
  canvas_->set_sam_detail(detail_slider_->value());
  connect(fill_slider_, &QSlider::valueChanged, this, [this](int v) {
    canvas_->set_fill_alpha(v);
    ai_canvas_->set_fill_alpha(v);
  });
  for (auto [src, dst] : {std::pair{canvas_, ai_canvas_}, std::pair{ai_canvas_, canvas_}}) {
    Canvas* a = src;
    Canvas* b = dst;
    connect(a, &Canvas::zoom_changed, this, [this, a, b](double) { sync_view(a, b); });
    connect(a->horizontalScrollBar(), &QScrollBar::valueChanged, this, [this, a, b](int) { sync_view(a, b); });
    connect(a->verticalScrollBar(), &QScrollBar::valueChanged, this, [this, a, b](int) { sync_view(a, b); });
    connect(a, &Canvas::cursor_moved, this, [this, b](double x, double y) {
      if (canvas_->mode() == DisplayMode::Both) b->show_ghost_cursor(x, y);
    });
    connect(a, &Canvas::cursor_left, b, &Canvas::hide_ghost_cursor);
  }
  connect(tree_, &SlabTree::slab_activated, this, &MainWindow::select_slab);
  connect(canvas_, &Canvas::joint_drawn, this, &MainWindow::add_joint);
  connect(canvas_, &Canvas::joint_moved, this, &MainWindow::move_joint);
  connect(canvas_, &Canvas::joint_context, this, &MainWindow::joint_menu);
  connect(canvas_, &Canvas::changed, this, &MainWindow::check_added_polygons);
  // queued: placing the joint reloads the canvas, which must not happen inside its own signal
  connect(canvas_, &Canvas::changed, this, &MainWindow::follow_joint_polygons, Qt::QueuedConnection);
  connect(panel_, &SlabPanel::adjust, this, &MainWindow::adjust_count);
  connect(panel_, &SlabPanel::add_joint, this, [this] { set_tool(Tool::Joint); });
  connect(panel_, &SlabPanel::delete_joint, this, &MainWindow::delete_joint);
  connect(panel_, &SlabPanel::same_joint, this, &MainWindow::same_joint);
  connect(panel_, &SlabPanel::restore_fragment, this, &MainWindow::restore_fragment);
  connect(panel_, &SlabPanel::remove_keyframe, this, &MainWindow::remove_keyframe);
  connect(panel_, &SlabPanel::go_to_frame, this, &MainWindow::go_to_frame);
  connect(panel_, &SlabPanel::mark_reviewed, this, &MainWindow::mark_reviewed);
  connect(panel_, &SlabPanel::flag, this, &MainWindow::flag_slab);
  connect(panel_, &SlabPanel::reset_slab, this, &MainWindow::reset_slab);
  connect(scrubber_, &FrameScrubber::frame_changed, this, &MainWindow::show_frame);
  connect(training_list_, &TrainingList::frame_activated, this, [this](int i) {
    if (training_list_->accepts(i)) scrubber_->set_current(i);
  });
  connect(training_list_, &TrainingList::filter_changed, this, [this] { reset_training_frames(); });
  connect(training_list_, &TrainingList::mark_reviewed, this, &MainWindow::mark_frame_reviewed);
}

// ---- startup / project ----------------------------------------------------------------------------------------

void MainWindow::startup(const QString& open_path) {
  if (!sign_in(true)) {
    close();
    return;
  }
  const QString path = !open_path.isEmpty() ? open_path : settings_.value("last_root").toString();
  if (!path.isEmpty() && QFileInfo(path).isDir()) {
    this->open_path(path);
  } else {
    statusBar()->showMessage(QStringLiteral("File › Open to choose a project folder (output/<project>)."));
  }
}

bool MainWindow::sign_in(bool startup) {
  if (!startup) save_current();
  QString current = reviewer_;
  if (current.isEmpty()) current = qEnvironmentVariable("USERNAME", qEnvironmentVariable("USER"));
  SignInDialog dlg(recent_reviewers(settings_), current, startup, this);
  if (!dlg.exec()) return false;
  set_reviewer(dlg.value());
  return true;
}

void MainWindow::set_reviewer(const QString& name) {
  reviewer_ = name;
  remember_reviewer(settings_, name);
  canvas_->set_user(name);
  sb_user_->setText(QStringLiteral("User: %1").arg(name));
  update_presence(true);
}

void MainWindow::open_dialog() {
  QString start = settings_.value("last_root").toString();
  if (start.isEmpty()) start = QDir::homePath();
  const QString path = QFileDialog::getExistingDirectory(this, QStringLiteral("Open project folder"), start);
  if (!path.isEmpty()) open_path(path);
}

void MainWindow::open_path(const QString& path) {
  save_current();
  QApplication::setOverrideCursor(Qt::WaitCursor);
  std::vector<ProjectEntry> entries = open_project(path);
  QApplication::restoreOverrideCursor();
  if (expiry_cfg_.expires_on) {
    QStringList status_files;
    for (const auto& e : entries) status_files << QDir(e.dir).filePath(QStringLiteral("review/review_status.json"));
    const expiry::Result r = expiry::check(expiry::default_store(), expiry_cfg_, expiry::newest_review_date(status_files));
    if (r.blocks()) {
      QMessageBox::critical(this, QStringLiteral("PCC Review"), expiry::message(r, expiry_cfg_));
      if (r.status != expiry::Status::ClockBack) close();
      return;
    }
  }
  if (entries.empty()) {
    QMessageBox::warning(this, QStringLiteral("No videos found"),
                         QStringLiteral("No video results (folders with slabs.csv) were found in:\n%1").arg(path));
    return;
  }
  leave_training();
  leave_presence();
  entries_ = std::move(entries);
  states_.clear();
  states_.resize(entries_.size());
  video_ = slab_ = frame_ = -1;
  root_ = path;
  settings_.setValue("last_root", path);
  QStringList names, errors;
  for (const auto& e : entries_) {
    names << QDir(e.dir).dirName();
    errors << e.error;
  }
  tree_->set_videos(names, errors);
  int first_video = -1, first_slab = -1;
  for (int v = 0; v < static_cast<int>(entries_.size()); ++v) {
    if (!entries_[v].video) continue;
    VideoState& st = ensure_state(v);
    if (first_video < 0 && !st.slabs.empty()) first_video = v, first_slab = 0;
    for (int s = 0; s < static_cast<int>(st.slabs.size()) && first_slab <= 0 && first_video == v; ++s) {
      if (st.review->status(st.slabs[s].key()).status != QStringLiteral("reviewed")) {
        first_slab = s;
        break;
      }
    }
  }
  if (first_video >= 0) select_slab(first_video, std::max(0, first_slab));
  statusBar()->showMessage(QStringLiteral("Opened %1 video(s) from %2.").arg(entries_.size()).arg(path), 8000);
  update_enabled();
}

MainWindow::VideoState& MainWindow::ensure_state(int v) {
  if (!states_[v]) {
    auto st = std::make_unique<VideoState>();
    const Video& vid = *entries_[v].video;
    st->review = std::make_unique<ReviewState>(vid.dir, vid.run.stride);
    st->edits = st->review->edits();
    st->joint_undo = new QUndoStack(this);
    states_[v] = std::move(st);
    recompute(v);
  }
  return *states_[v];
}

void MainWindow::recompute(int v) {
  VideoState& st = *states_[v];
  const Video& vid = *entries_[v].video;
  st.joints = std::make_unique<JointSet>(vid, st.edits);
  st.slabs = slabs_of(*st.joints);
  st.autos = auto_counts(vid, *st.joints, st.slabs);
  refresh_tree(v);
  if (v == video_) refresh_panel();
}

void MainWindow::refresh_tree(int v) {
  const VideoState* st = states_[v].get();
  if (!st) return;
  const Video& vid = *entries_[v].video;
  std::vector<SlabRow> rows;
  for (const SlabDef& s : st->slabs) {
    const SlabStatus status = st->review->status(s.key());
    rows.push_back({s.near, s.far, slab_length_ft(vid, *st->joints, s), status.status == QStringLiteral("reviewed"),
                    status.flagged, !st->review->adjustments(s.key()).isEmpty(), slab_changed(s, st->edits),
                    status.reviewer});
  }
  tree_->set_slabs(v, rows);
}

void MainWindow::select_slab(int v, int s) {
  if (v < 0 || v >= static_cast<int>(entries_.size()) || !entries_[v].video) return;
  if (v != video_) {
    if (!save_current()) return;
    // entering a video: read its review from disk again, another reviewer (or this one on another computer)
    // may have changed it since it was loaded; its joint-edit undo history starts over
    if (states_[v]) {
      states_[v]->joint_undo->deleteLater();
      states_[v].reset();
    }
  }
  VideoState& st = ensure_state(v);
  if (s < 0 || s >= static_cast<int>(st.slabs.size())) return;
  if (!save_current()) return;
  if (v != video_) {
    save_review();
    leave_presence();
    video_ = v;
    update_presence(true);
  }
  slab_ = s;
  const Video& vid = *entries_[v].video;
  const SlabDef& slab = st.slabs[s];
  QString note;
  const std::vector<int> frames =
      slab_frames(vid.frames, vid.video_frame(slab.entrance_frame), vid.video_frame(slab.exit_frame), &note);
  const int keep = frame_;
  scrubber_->blockSignals(true);
  scrubber_->set_frames(frames, vid.run.fps / vid.run.stride / vid.run.label_every, note);
  // stay on the frame when the new slab has it, else start where the slab is most centred
  if (keep >= 0 && std::find(frames.begin(), frames.end(), keep) != frames.end()) {
    scrubber_->set_current(keep);
  } else if (!frames.empty()) {
    scrubber_->set_current(best_slab_frame(vid, *st.joints, slab, frames));
  }
  scrubber_->blockSignals(false);
  frame_ = -1;  // force a reload: the slab's joint lines differ
  show_frame(scrubber_->current());
  tree_->set_current(v, s);
  refresh_panel();
  update_status_line();
  update_enabled();
}

void MainWindow::step_slab(int direction) {
  const VideoState* st = state();
  if (!st) return;
  for (int s = slab_ + direction; s >= 0 && s < static_cast<int>(st->slabs.size()); s += direction) {
    if (tree_->accepts(video_, s)) {
      select_slab(video_, s);
      return;
    }
  }
  statusBar()->showMessage(QStringLiteral("No more slabs in this direction."), 3000);
}

void MainWindow::show_frame(int vf) {
  if (training_) {
    if (vf < 0 || vf >= training_->stems.size()) return;
    if (vf != frame_) {
      if (!save_current()) {
        scrubber_->blockSignals(true);
        scrubber_->set_current(frame_);
        scrubber_->blockSignals(false);
        return;
      }
      const QString& stem = training_->stems[vf];
      const bool keep = a_keep_view_->isChecked() && canvas_->has_image();
      canvas_->load(training_->image_path(stem), image_scale, {}, read_labels(training_->label_path(stem)), keep);
      known_uids_.clear();
      joint_polys_.clear();
      frame_ = vf;
      sam_crop_.reset();
    }
    training_list_->set_current(vf);
    update_status_line();
    update_enabled();
    canvas_->setFocus();
    return;
  }
  const Video* vid = video();
  VideoState* st = state();
  if (!vid || !st || vf < 0) return;
  if (vf != frame_) {
    if (!save_current()) return;
    const Polygons ai = read_labels(vid->ai_label_path(vf));
    const bool keep = a_keep_view_->isChecked() && canvas_->has_image();
    canvas_->load(vid->image_path(vf), image_scale, ai, human_polygons(*vid, vf, ai), keep);
    known_uids_.clear();
    joint_polys_.clear();
    const int joint_cls = class_id_by_name(QStringLiteral("Transverse_joint"));
    for (const Polygon& p : canvas_->human()) {
      known_uids_.insert(p.uid);
      if (p.cls == joint_cls) joint_polys_.insert(p.uid, p.pts);
    }
    frame_ = vf;
    sam_crop_.reset();
    load_ai_pane();
  }
  const SlabDef* slab = slab_ >= 0 && slab_ < static_cast<int>(st->slabs.size()) ? &st->slabs[slab_] : nullptr;
  canvas_->set_joint_lines(joint_lines(*vid, *st->joints, slab, vid->processed(vf)));
  if (canvas_->mode() == DisplayMode::Both) ai_canvas_->set_joint_lines(joint_lines(*vid, *st->joints, slab, vid->processed(vf)));
  update_status_line();
  update_enabled();
  canvas_->setFocus();
}

bool MainWindow::is_dirty() const { return frame_ >= 0 && !canvas_->undo_stack()->isClean(); }

bool MainWindow::save_current() {
  if (training_) {
    if (!is_dirty()) return true;
    const QString& stem = training_->stems[frame_];
    try {
      write_labels(training_->label_path(stem), canvas_->human());
    } catch (const std::exception& e) {
      QMessageBox::critical(this, QStringLiteral("Save failed"),
                            QStringLiteral("Could not save %1:\n%2").arg(training_->label_path(stem), QString::fromUtf8(e.what())));
      return false;
    }
    canvas_->undo_stack()->setClean();
    try {
      training_review_->mark_edited(stem, reviewer_);
    } catch (const std::exception& e) {  // the label is saved; only its mark is not
      QMessageBox::warning(this, QStringLiteral("Save failed"), QString::fromUtf8(e.what()));
    }
    refresh_training_row(frame_);
    update_training_progress();
    sb_dirty_->clear();
    return true;
  }
  const Video* vid = video();
  VideoState* st = state();
  if (!vid || !st) return true;
  if (is_dirty() && !st->locked) {
    try {
      write_labels(vid->reviewed_label_path(frame_), canvas_->human());
      st->review->note_frame_edited(frame_);
    } catch (const std::exception& e) {
      QMessageBox::critical(this, QStringLiteral("Save failed"),
                            QStringLiteral("Could not save %1:\n%2").arg(vid->reviewed_label_path(frame_), QString::fromUtf8(e.what())));
      return false;
    }
    canvas_->undo_stack()->setClean();
  }
  return save_review();
}

bool MainWindow::save_review() {
  const Video* vid = video();
  VideoState* st = state();
  if (!vid || !st || st->locked || st->review->empty() || !st->review->modified()) return true;
  try {
    // images for the slabs the reviewer's joint edits made (AI slabs keep the pipeline's image)
    for (const SlabDef& s : st->slabs) {
      if (!slab_changed(s, st->edits) || (st->new_images.contains(s.key()) &&
                                  QFileInfo::exists(QDir(vid->dir).filePath(st->new_images.value(s.key())))))
        continue;
      const std::vector<int> frames =
          slab_frames(vid->frames, vid->video_frame(s.entrance_frame), vid->video_frame(s.exit_frame), nullptr);
      const int f = best_slab_frame(*vid, *st->joints, s, frames);
      if (f < 0) continue;
      const Polygons ai = read_labels(vid->ai_label_path(f));
      st->new_images.insert(s.key(), render_slab_image(*vid, *st->joints, s, human_polygons(*vid, f, ai), f));
    }
    st->review->save();
    write_slabs_reviewed(*vid, *st->joints, st->slabs, st->autos, *st->review, st->new_images,
                         QDir(vid->review_dir()).filePath(QStringLiteral("slabs_reviewed.csv")));
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("Save failed"), QString::fromUtf8(e.what()));
    return false;
  }
  return true;
}

TrainingExport MainWindow::export_training(const QString& from, const QString& out_dir,
                                           const std::function<bool(int, int)>& progress) {
  if (!save_current()) throw std::runtime_error("The current frame could not be saved.");
  return export_training_labels(from, out_dir, progress);
}

void MainWindow::export_training_dialog() {
  if (!save_current()) return;  // so the open frame's edits are counted
  const QString start_from = !root_.isEmpty() ? root_ : settings_.value("export_from").toString();
  ExportTrainingDialog pick(start_from, settings_.value("export_dir").toString(), this);
  if (pick.exec() != QDialog::Accepted) return;
  const QString from = pick.from(), out = pick.to();
  settings_.setValue("export_from", from);
  settings_.setValue("export_dir", out);
  const QStringList changed = changed_export_targets(from, out);
  const qsizetype existing = QDir(QDir(out).filePath("images")).entryList(QDir::Files).size() +
                             QDir(QDir(out).filePath("labels")).entryList(QDir::Files).size();
  if (!changed.isEmpty()) {
    QStringList names;
    for (const QString& f : changed.mid(0, 5)) names << QFileInfo(f).fileName();
    if (changed.size() > 5) names << QStringLiteral("…");
    if (QMessageBox::warning(this, QStringLiteral("Export Training Labels"),
                             QStringLiteral("%1 label file(s) in %2 differ from the project's version, most likely "
                                            "corrected in the training folder. Exporting replaces them with the "
                                            "project's version:\n%3\n\nContinue?")
                                 .arg(changed.size())
                                 .arg(QDir::toNativeSeparators(out), names.join('\n')),
                             QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes) {
      return;
    }
  } else if (existing > 0 &&
      QMessageBox::question(this, QStringLiteral("Export Training Labels"),
                            QStringLiteral("%1 already has %2 file(s) in images/ and labels/. Files with the same name "
                                           "will be replaced, the others kept.\n\nContinue?")
                                .arg(QDir::toNativeSeparators(out))
                                .arg(existing)) != QMessageBox::Yes) {
    return;
  }
  QProgressDialog dlg(QStringLiteral("Exporting training labels…"), QStringLiteral("Cancel"), 0, 0, this);
  dlg.setWindowModality(Qt::WindowModal);
  dlg.setMinimumDuration(500);
  TrainingExport r;
  try {
    r = export_training(from, out, [&dlg](int i, int n) {
      dlg.setMaximum(n);
      dlg.setValue(i);
      return dlg.wasCanceled();
    });
  } catch (const std::exception& e) {
    dlg.reset();
    QMessageBox::critical(this, QStringLiteral("Export failed"), QString::fromUtf8(e.what()));
    return;
  }
  dlg.reset();
  QString msg = QStringLiteral("Exported %1 frame(s) from %2 video(s) in\n%3\nto\n%4")
                    .arg(r.frames)
                    .arg(r.videos)
                    .arg(QDir::toNativeSeparators(from), QDir::toNativeSeparators(out));
  if (r.canceled) msg = QStringLiteral("Canceled. ") + msg;
  if (!r.missing_images.isEmpty()) {
    msg += QStringLiteral("\n\n%1 label file(s) skipped (image missing):\n%2")
               .arg(r.missing_images.size())
               .arg(r.missing_images.mid(0, 5).join('\n'));
    if (r.missing_images.size() > 5) msg += QStringLiteral("\n…");
  }
  QMessageBox::information(this, QStringLiteral("Export Training Labels"), msg);
  if (training_ && QDir(out).absolutePath() == training_->dir) open_training(training_->dir);  // show what changed
}

QString MainWindow::current_image_path() const {
  if (frame_ < 0) return QString();
  if (training_) return training_->image_path(training_->stems.value(frame_));
  const Video* vid = video();
  return vid ? vid->image_path(frame_) : QString();
}

void MainWindow::open_training_dialog() {
  QString start = settings_.value("training_dir").toString();
  if (start.isEmpty()) start = settings_.value("export_dir").toString();
  if (start.isEmpty()) start = QDir::homePath();
  const QString path = QFileDialog::getExistingDirectory(this, QStringLiteral("Open training labels folder"), start);
  if (!path.isEmpty()) open_training(path);
}

bool MainWindow::open_training(const QString& dir) {
  const QString title = QStringLiteral("Open Training Labels Folder");
  TrainingSet set;
  try {
    set = load_training_set(dir);
  } catch (const std::exception& e) {
    QMessageBox::warning(this, title, QString::fromUtf8(e.what()));
    return false;
  }
  if (set.stems.isEmpty()) {
    QMessageBox::warning(this, title,
                         QStringLiteral("No images (images/*.jpg) in %1.").arg(QDir::toNativeSeparators(set.dir)));
    return false;
  }
  if (!save_current()) return false;
  if (expiry_cfg_.expires_on) {
    const expiry::Result r = expiry::check(expiry::default_store(), expiry_cfg_);
    if (r.blocks()) {
      QMessageBox::critical(this, QStringLiteral("PCC Review"), expiry::message(r, expiry_cfg_));
      if (r.status != expiry::Status::ClockBack) close();
      return false;
    }
  }
  scrubber_->set_playing(false);
  if (!training_) {  // leaving the slab view: no video is open any more
    mode_before_training_ = canvas_->mode();
    panel_was_visible_ = panel_dock_->isVisible();
    leave_presence();
    banner_->hide();
    for (auto& st : states_) {
      if (st) st->joint_undo->deleteLater();
    }
    states_.clear();
    entries_.clear();
    root_.clear();
    video_ = slab_ = -1;
    tree_->set_videos({}, {});
  }
  frame_ = -1;
  training_ = std::move(set);
  training_review_.emplace(training_->dir);
  settings_.setValue("training_dir", training_->dir);
  static_cast<QStackedWidget*>(tree_dock_->widget())->setCurrentWidget(training_list_);
  tree_dock_->setWindowTitle(QStringLiteral("Training labels"));
  panel_dock_->hide();
  // the Review menu keeps the frame items and Mark Frame Reviewed (and so its R shortcut)
  for (QAction* a : {a_prev_slab_, a_next_slab_, a_flag_, a_add_joint_, a_undo_joint_, a_redo_joint_}) a->setVisible(false);
  a_review_->setText(QStringLiteral("Mark Frame Reviewed"));
  a_review_->setStatusTip(QStringLiteral("Save, mark this frame reviewed and go to the next unreviewed one"));
  set_mode(DisplayMode::Human);
  training_list_->set_frames(training_->stems);
  for (int i = 0; i < training_->stems.size(); ++i) refresh_training_row(i);
  update_training_progress();
  reset_training_frames();
  if (scrubber_->current() < 0) show_frame(0);  // the filter shows none: still open the first frame
  statusBar()->showMessage(QStringLiteral("Opened %1 training frame(s) from %2. Edits are saved in its labels/ folder.")
                               .arg(training_->stems.size())
                               .arg(QDir::toNativeSeparators(training_->dir)),
                           8000);
  if (!training_->missing_images.isEmpty()) {
    QString msg = QStringLiteral("%1 label file(s) have no image in images/ and are not shown:\n%2")
                      .arg(training_->missing_images.size())
                      .arg(training_->missing_images.mid(0, 5).join('\n'));
    if (training_->missing_images.size() > 5) msg += QStringLiteral("\n…");
    QMessageBox::information(this, title, msg);
  }
  update_enabled();
  return true;
}

void MainWindow::leave_training() {
  if (!training_) return;
  scrubber_->set_playing(false);
  training_.reset();
  training_review_.reset();
  frame_ = -1;
  training_list_->set_frames({});
  static_cast<QStackedWidget*>(tree_dock_->widget())->setCurrentWidget(tree_);
  tree_dock_->setWindowTitle(QStringLiteral("Videos and slabs"));
  if (panel_was_visible_) panel_dock_->show();
  for (QAction* a : {a_prev_slab_, a_next_slab_, a_flag_, a_add_joint_, a_undo_joint_, a_redo_joint_}) a->setVisible(true);
  a_review_->setText(QStringLiteral("Mark Slab Reviewed"));
  a_review_->setStatusTip(QStringLiteral("Save, mark this slab reviewed and go to the next unreviewed one"));
  set_mode(mode_before_training_);
  sb_slab_->clear();
  setWindowTitle(QStringLiteral("PCC Review"));
}

void MainWindow::refresh_training_row(int i) {
  if (!training_ || i < 0 || i >= training_->stems.size()) return;
  const QString& stem = training_->stems[i];
  const Polygons polys = i == frame_ ? canvas_->human() : read_labels(training_->label_path(stem));
  QSet<int> classes;
  for (const Polygon& p : polys) classes.insert(p.cls);
  training_list_->set_row(i, static_cast<int>(polys.size()), classes, training_review_->edited(stem),
                          training_review_->reviewed(stem), training_review_->users(stem));
}

void MainWindow::update_training_progress() {
  if (!training_) return;
  int reviewed = 0, edited = 0;
  for (const QString& s : std::as_const(training_->stems)) {
    reviewed += training_review_->reviewed(s);
    edited += training_review_->edited(s);
  }
  training_list_->set_progress(reviewed, edited, static_cast<int>(training_->stems.size()));
}

void MainWindow::mark_frame_reviewed() {
  if (!training_ || frame_ < 0 || !require_editable()) return;
  if (!save_current()) return;
  const int cur = frame_;
  try {
    training_review_->mark_reviewed(training_->stems[cur], reviewer_);
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("Save failed"), QString::fromUtf8(e.what()));
    return;
  }
  refresh_training_row(cur);
  update_training_progress();
  const int n = static_cast<int>(training_->stems.size());
  int next = -1;
  for (int k = 1; k <= n && next < 0; ++k) {  // the next unreviewed frame the filter shows (wrapping)
    const int i = (cur + k) % n;
    if (training_list_->accepts(i) && !training_review_->reviewed(training_->stems[i])) next = i;
  }
  reset_training_frames(next);
  if (next < 0) {
    update_status_line();
    statusBar()->showMessage(QStringLiteral("Every frame shown is reviewed."), 6000);
  }
}

void MainWindow::reset_training_frames(int go_to) {
  if (!training_) return;
  const std::vector<int> frames = training_list_->visible();
  const int keep = go_to >= 0 ? go_to : frame_;
  scrubber_->blockSignals(true);
  scrubber_->set_frames(frames, 5, frames.empty() ? QStringLiteral("no frame matches the filter") : QString(),
                        training_->stems);
  if (keep >= 0) scrubber_->set_current(keep);  // the frame, else the nearest one the filter shows
  scrubber_->blockSignals(false);
  if (scrubber_->current() >= 0) show_frame(scrubber_->current());
}

// Announce this reviewer in the video's review/review_presence; a video someone else has open is read-only.
void MainWindow::update_presence(bool heartbeat) {
  VideoState* st = state();
  const Video* vid = video();
  if (!st || !vid || reviewer_.isEmpty()) return;
  const QString dir = vid->review_dir();
  if (dir != presence_dir_ || reviewer_ != presence_reviewer_) {
    leave_presence();
    QString who;
    st->locked = is_locked_by_other(vid->dir, reviewer_, &who);
    st->locked_by = who;
    presence_dir_ = dir;
    presence_reviewer_ = reviewer_;
    heartbeat = true;
  }
  banner_->setVisible(st->locked);
  banner_->setText(QStringLiteral("Read-only: %1 has this video open. You can look, but not edit.").arg(st->locked_by));
  if (heartbeat && !st->locked) presence::touch(dir, reviewer_, presence::this_host());
  update_enabled();
}

void MainWindow::leave_presence() {
  if (!presence_dir_.isEmpty()) presence::leave(presence_dir_, presence_reviewer_, presence::this_host());
  presence_dir_.clear();
}

void MainWindow::update_status_line() {
  if (training_) {
    const QString stem = frame_ >= 0 ? training_->stems.value(frame_) : QString();
    sb_slab_->setText(QStringLiteral("Training labels: %1 • frame %2 / %3 • %4")
                          .arg(QDir::toNativeSeparators(training_->dir))
                          .arg(frame_ + 1)
                          .arg(training_->stems.size())
                          .arg(stem));
    if (const QString mark = training_review_->describe(stem); !mark.isEmpty()) {
      sb_slab_->setText(sb_slab_->text() + QStringLiteral(" • ") + mark);
    }
    setWindowTitle(QStringLiteral("%1 — %2 — Training labels — PCC Review").arg(stem, QDir(training_->dir).dirName()));
    return;
  }
  const Video* vid = video();
  const VideoState* st = state();
  if (!vid || !st || slab_ < 0 || slab_ >= static_cast<int>(st->slabs.size())) {
    sb_slab_->clear();
    return;
  }
  const SlabDef& s = st->slabs[slab_];
  sb_slab_->setText(QStringLiteral("%1 • slab %2 (%3–%4) • frame %5")
                        .arg(vid->name)
                        .arg(slab_)
                        .arg(s.near, s.far)
                        .arg(frame_));
  setWindowTitle(QStringLiteral("%1 — slab %2 — PCC Review").arg(vid->name).arg(slab_));
}

// ---- modes / tools --------------------------------------------------------------------------------------------

void MainWindow::set_mode(DisplayMode mode) {
  if (canvas_->is_drafting()) canvas_->finish_draft();
  a_mode_[int(mode)]->setChecked(true);
  canvas_->set_mode(mode);
  if (!training_) settings_.setValue("display_mode", mode_key(mode));
  const bool split = mode == DisplayMode::Both;
  ai_pane_->setVisible(split);
  human_header_->setVisible(split);
  if (split) {
    split_->setSizes({1, 1});
    load_ai_pane();
  }
  if (mode == DisplayMode::Ai) {
    a_tool_select_->setChecked(true);
    mode_banner_->setText(QStringLiteral("<b style=\"color:#e08000\">AI view – read-only</b> "));
  } else if (mode == DisplayMode::Both) {
    mode_banner_->setText(QStringLiteral("<span style=\"color:gray\">Left: AI • Right: reviewed • </span>"
                                         "<span style=\"color:#00b43c\">+ added</span> "
                                         "<span style=\"color:#ff8c00\">✎ edited</span> "
                                         "<span style=\"color:#e61e1e\">× deleted (left)</span> "));
  } else if (training_) {
    mode_banner_->setText(QStringLiteral("<b style=\"color:#1f6f3a\">Training labels (editable)</b> "));
  } else {
    mode_banner_->setText(QStringLiteral("<b>Human (reviewed) view</b> "));
  }
  update_enabled();
}

void MainWindow::load_ai_pane() {
  const Video* vid = video();
  if (training_ || !vid || frame_ < 0 || canvas_->mode() != DisplayMode::Both || !canvas_->has_image()) return;
  ai_canvas_->set_compare_human(&canvas_->human());
  const QPixmap pix = canvas_->pixmap();
  ai_canvas_->load(vid->image_path(frame_), image_scale, canvas_->ai(), {}, false, &pix);
  if (const VideoState* st = state()) {
    const SlabDef* slab = slab_ >= 0 ? &st->slabs[slab_] : nullptr;
    ai_canvas_->set_joint_lines(joint_lines(*vid, *st->joints, slab, vid->processed(frame_)));
  }
  QTimer::singleShot(0, this, [this] { sync_view(canvas_, ai_canvas_); });
}

void MainWindow::sync_view(Canvas* src, Canvas* dst) {
  if (syncing_ || canvas_->mode() != DisplayMode::Both || !dst->has_image()) return;
  syncing_ = true;
  dst->setTransform(src->transform());
  dst->centerOn(src->mapToScene(src->viewport()->rect().center()));
  dst->update_smoothing();
  syncing_ = false;
}

SamService* MainWindow::ensure_sam() {
  if (!sam_) {
    sam_ = new SamService(this);
    connect(sam_, &SamService::status, this, &MainWindow::on_sam_status);
    connect(sam_, &SamService::error, this, &MainWindow::on_sam_error);
    connect(sam_, &SamService::mask_ready, canvas_, &Canvas::set_sam_result);
  }
  sam_->configure(sam_cfg_.model, sam_cfg_.models_dir, sam_cfg_.device);
  return sam_;
}

void MainWindow::toggle_sam_region() {
  const bool on = a_sam_region_->isChecked();
  if (on && canvas_->tool() != Tool::Sam) {
    set_tool(Tool::Sam);
    if (canvas_->tool() != Tool::Sam) {
      a_sam_region_->setChecked(false);
      return;
    }
  }
  canvas_->set_sam_region_mode(on);
}

void MainWindow::to_sam() {
  if (!require_editable()) return;
  const QSet<qint64> uids = canvas_->selected_uids();
  if (uids.size() != 1) {
    statusBar()->showMessage(QStringLiteral("To SAM: select exactly one polygon first."), 5000);
    return;
  }
  set_tool(Tool::Sam);
  if (canvas_->tool() != Tool::Sam) return;
  canvas_->start_to_sam(*uids.begin());
}

void MainWindow::on_sam_prompt() {
  Points pts;
  std::vector<int> labels;
  cv::Rect2d visible;
  canvas_->sam_prompt(&pts, &labels, &visible);
  const QString image = current_image_path();
  if (image.isEmpty() || pts.empty()) return;
  const QSize sz = canvas_->img_size();
  if (!sam_crop_ || sam_crop_->first != image || !crop_contains(sam_crop_->second, pts)) {
    sam_crop_ = std::make_pair(image, choose_crop(sz.width(), sz.height(), visible, pts));
  }
  canvas_->sam_request_id = ++sam_req_;
  SamRequest req;
  req.req_id = sam_req_;
  req.image_path = image;
  req.crop = sam_crop_->second;
  req.points = pts;
  req.labels = labels;
  ensure_sam()->submit(req);
}

void MainWindow::on_detail(int level) {
  canvas_->set_sam_detail(level);
  settings_.setValue("sam_detail", level);
}

void MainWindow::on_sam_status(const QString& text) {
  sb_sam_->setStyleSheet(QString());
  const QString info = sam_ ? sam_->device_info() : QString();
  if (sam_cfg_.device == kSamDeviceGpu && info.contains(QStringLiteral("GPU unavailable"))) {
    sb_sam_->setStyleSheet(QStringLiteral("color: #c06000;"));
  }
  sb_sam_->setText(text);
  sb_sam_->setToolTip(info);
}

void MainWindow::on_sam_error(const QString& text) {
  sb_sam_->setStyleSheet(QStringLiteral("color: #d03030;"));
  sb_sam_->setText(QStringLiteral("SAM error"));
  sb_sam_->setToolTip(text);
  statusBar()->showMessage(text, 10000);
}

void MainWindow::set_tool(Tool tool) {
  if (tool != Tool::Select && read_only()) {
    require_editable();
    a_tool_select_->setChecked(true);
    return;
  }
  if (tool == Tool::Sam && !sam_ok_) {
    std::tie(sam_ok_, sam_reason_) = sam_available(sam_cfg_.models_dir);
    if (!sam_ok_) {
      QMessageBox::information(this, QStringLiteral("SAM model not found"), sam_reason_);
      set_tool(Tool::Select);
      return;
    }
    update_enabled();
  }
  if (tool == Tool::Sam) ensure_sam()->preload();
  if (!canvas_->set_tool(tool)) {
    a_tool_select_->setChecked(true);
    return;
  }
  switch (tool) {
    case Tool::Select: a_tool_select_->setChecked(true); break;
    case Tool::Add: a_tool_add_->setChecked(true); break;
    case Tool::Edit: a_tool_edit_->setChecked(true); break;
    case Tool::Sam: a_tool_sam_->setChecked(true); break;
    case Tool::Erase: a_tool_erase_->setChecked(true); break;
    case Tool::Joint:
      a_add_joint_->setChecked(true);
      statusBar()->showMessage(QStringLiteral("Joint: click the two ends of the joint, across the lane."), 6000);
      break;
  }
}

void MainWindow::set_current_class(int cls_id) {
  const int idx = class_box_->findData(cls_id);
  if (idx >= 0) class_box_->setCurrentIndex(idx);
}

void MainWindow::on_class_visibility() {
  QSet<int> hidden;
  QStringList ids;
  for (const auto& c : pcc_classes()) {
    if (!class_actions_[c.id]->isChecked()) {
      hidden.insert(c.id);
      ids << QString::number(c.id);
    }
  }
  settings_.setValue("hidden_classes", ids.join(u','));
  canvas_->set_hidden_classes(hidden);
  ai_canvas_->set_hidden_classes(hidden);
}

void MainWindow::update_enabled() {
  const bool has_frame = frame_ >= 0;
  for (QAction* a : std::as_const(frame_actions_)) a->setEnabled(has_frame);
  const bool editable = has_frame && canvas_->mode() != DisplayMode::Ai && !read_only();
  for (QAction* a : std::as_const(edit_actions_)) a->setEnabled(editable);
  a_tool_sam_->setEnabled(editable && sam_ok_);
  a_sam_region_->setEnabled(editable && sam_ok_);
  a_to_sam_->setEnabled(editable && sam_ok_);
  const qsizetype n_sel = canvas_->selected_uids().size();
  a_merge_->setEnabled(editable && n_sel >= 2);
  a_hide_selected_->setEnabled(has_frame && n_sel >= 1);
  a_show_hidden_->setEnabled(has_frame && !canvas_->hidden_uids().isEmpty());
  const VideoState* st = state();
  const bool joint_edit = has_frame && st && !st->locked;
  a_undo_joint_->setEnabled(joint_edit && st->joint_undo->canUndo());
  a_redo_joint_->setEnabled(joint_edit && st->joint_undo->canRedo());
  // the training labels view has polygons only: no AI layer, slabs, joints or review
  a_mode_[int(DisplayMode::Ai)]->setEnabled(!training_);
  a_mode_[int(DisplayMode::Both)]->setEnabled(!training_);
  if (training_) {
    for (QAction* a : {a_paste_next_, a_add_joint_, a_flag_, a_prev_slab_, a_next_slab_}) a->setEnabled(false);
  }
  update_undo_actions();
}

void MainWindow::update_undo_actions() {
  QUndoStack* st = canvas_->undo_stack();
  const bool editable = frame_ >= 0 && canvas_->mode() != DisplayMode::Ai && !read_only();
  a_undo_->setEnabled(editable && st->canUndo());
  a_redo_->setEnabled(editable && st->canRedo());
  a_undo_->setText(QStringLiteral("&Undo %1").arg(st->undoText()).trimmed());
  a_redo_->setText(QStringLiteral("&Redo %1").arg(st->redoText()).trimmed());
}

bool MainWindow::require_editable() {
  if (read_only()) {
    statusBar()->showMessage(QStringLiteral("Read-only: %1 has this video open.").arg(state()->locked_by), 5000);
    return false;
  }
  if (canvas_->mode() == DisplayMode::Ai) {
    statusBar()->showMessage(QStringLiteral("AI view is read-only. Press F3 (Human) or F2 (AI vs Human) to edit."), 5000);
    return false;
  }
  return frame_ >= 0;
}

// ---- editing --------------------------------------------------------------------------------------------------

void MainWindow::delete_selected() {
  if (require_editable() && !canvas_->delete_selected()) statusBar()->showMessage(QStringLiteral("Nothing selected."), 3000);
}

void MainWindow::merge_selected() {
  if (!require_editable()) return;
  if (canvas_->selected_uids().size() < 2) {
    statusBar()->showMessage(QStringLiteral("Select two or more polygons to merge (Ctrl+click)."), 4000);
    return;
  }
  const MergeResult r = canvas_->merge_selected();
  statusBar()->showMessage(r.changed() ? QStringLiteral("Merged %1 polygons into %2.").arg(r.merged).arg(r.groups)
                                       : QStringLiteral("Nothing to merge: different classes, or not touching."),
                           5000);
}

void MainWindow::clean_pieces() {
  if (!require_editable()) return;
  const PieceCleanResult r = canvas_->clean_pieces();
  if (!r.changed()) {
    statusBar()->showMessage(QStringLiteral("Nothing to clean: no visible crack or transverse joint divides a piece."), 5000);
    return;
  }
  statusBar()->showMessage(QStringLiteral("Clean pieces: %1 piece(s) divided into %2. Ctrl+Z undoes it.")
                               .arg(r.divided)
                               .arg(r.parts),
                           6000);
  if (!training_) panel_->show_count_prompt(QStringLiteral("Piece"));  // the Piece count comes from the pipeline: offer +1
}

void MainWindow::select_all() {
  QSet<qint64> uids;
  for (const auto& p : canvas_->human()) uids.insert(p.uid);
  canvas_->select_uids(uids);
}

void MainWindow::reduce_vertices() {
  if (!require_editable()) return;
  if (canvas_->selected_uids().isEmpty()) {
    statusBar()->showMessage(QStringLiteral("Select polygon(s) first, then Reduce Vertices (V)."), 3000);
    return;
  }
  const auto [before, after] = canvas_->reduce_vertices_selected(simplify_box_->value());
  statusBar()->showMessage(after < before ? QStringLiteral("Vertices %1 → %2.").arg(before).arg(after)
                                          : QStringLiteral("Already minimal (%1 vertices).").arg(after),
                           4000);
}

void MainWindow::change_class() {
  if (canvas_->is_drafting()) {
    canvas_->finish_draft();
    return;
  }
  if (canvas_->is_sam_pending()) {
    canvas_->accept_sam();
    return;
  }
  if (!require_editable()) return;
  const Polygons sel = canvas_->selected_polys();
  if (sel.empty()) {
    statusBar()->showMessage(QStringLiteral("Select polygon(s) first."), 3000);
    return;
  }
  QStringList names;
  int cur = 0;
  const auto& classes = pcc_classes();
  for (int i = 0; i < static_cast<int>(classes.size()); ++i) {
    names << QStringLiteral("%1  %2").arg(classes[i].id).arg(classes[i].name);
    if (classes[i].id == sel[0].cls) cur = i;
  }
  bool ok = false;
  const QString choice = QInputDialog::getItem(this, QStringLiteral("Change class"),
                                               QStringLiteral("New class for %1 polygon(s):").arg(sel.size()), names, cur,
                                               false, &ok);
  if (ok) canvas_->set_class_selected(classes[names.indexOf(choice)].id);
}

void MainWindow::on_canvas_changed() {
  if (canvas_->mode() == DisplayMode::Both) ai_canvas_->set_compare_human(&canvas_->human());
  sb_dirty_->setText(is_dirty() ? QStringLiteral("● unsaved edits") : QString());
  update_enabled();
}

// ---- clipboard ------------------------------------------------------------------------------------------------

void MainWindow::copy_selected() {
  const Polygons sel = canvas_->selected_polys();
  if (sel.empty()) {
    statusBar()->showMessage(QStringLiteral("Select polygon(s) to copy."), 3000);
    return;
  }
  clip_.clear();
  QJsonArray items;
  for (const auto& p : sel) {
    clip_.emplace_back(p.cls, p.pts);
    QJsonArray pts;
    for (const auto& q : p.pts) pts.append(QJsonArray{q.x, q.y});
    items.append(QJsonObject{{"cls", p.cls}, {"pts", pts}});
  }
  QApplication::clipboard()->setText(
      QString::fromUtf8(QJsonDocument(QJsonObject{{kClipboardTag, items}}).toJson(QJsonDocument::Compact)));
  statusBar()->showMessage(QStringLiteral("Copied %1 polygon(s).").arg(sel.size()), 3000);
}

void MainWindow::cut_selected() {
  if (!require_editable()) return;
  copy_selected();
  if (!clip_.empty()) canvas_->delete_selected();
}

MainWindow::Clip MainWindow::clip_polys() const {
  if (!clip_.empty()) return clip_;
  Clip clip;
  const QJsonDocument doc = QJsonDocument::fromJson(QApplication::clipboard()->text().toUtf8());
  const QJsonValue items = doc.object().value(kClipboardTag);
  if (!items.isArray()) return {};
  for (const QJsonValue& v : items.toArray()) {
    const QJsonObject o = v.toObject();
    Points pts;
    for (const QJsonValue& q : o.value("pts").toArray()) {
      const QJsonArray a = q.toArray();
      if (a.size() != 2) return {};
      pts.emplace_back(a[0].toDouble(), a[1].toDouble());
    }
    if (!o.value("cls").isDouble() || pts.empty()) return {};
    clip.emplace_back(o.value("cls").toInt(), pts);
  }
  return clip;
}

// New polygons from clipboard entries, shifted by `offset` and kept inside the image as a group.
Polygons MainWindow::make_pasted(const Clip& clip, cv::Point2d offset) const {
  if (clip.empty()) return {};
  std::vector<Points> moved;
  Points all;
  for (const auto& [cls, pts] : clip) {
    Points m;
    for (const auto& p : pts) m.push_back(p + offset);
    all.insert(all.end(), m.begin(), m.end());
    moved.push_back(std::move(m));
  }
  const cv::Point2d shift = inside_shift(all, 1.0, 1.0);
  Polygons out;
  for (size_t i = 0; i < clip.size(); ++i) {
    Points shifted;
    for (const auto& p : moved[i]) shifted.push_back(p + shift);
    Polygon p;
    p.cls = clip[i].first;
    p.pts = fit_inside(shifted, 1.0, 1.0);
    p.source = kSourcePasted;
    p.user = reviewer_;
    out.push_back(std::move(p));
  }
  return out;
}

void MainWindow::paste(bool at_cursor) {
  if (!require_editable()) return;
  const Clip clip = clip_polys();
  if (clip.empty()) {
    statusBar()->showMessage(QStringLiteral("Clipboard is empty – copy polygon(s) first (Ctrl+C)."), 3000);
    return;
  }
  cv::Point2d offset(0, 0);
  if (at_cursor) {
    Points all;
    for (const auto& [cls, pts] : clip) all.insert(all.end(), pts.begin(), pts.end());
    const auto [lo, hi] = bounds(all);
    offset = canvas_->last_cursor_norm() - (lo + hi) * 0.5;
  }
  Polygons polys = make_pasted(clip, offset);
  const size_t n = polys.size();
  canvas_->add_polygons(std::move(polys), QStringLiteral("Paste %1 polygon(s)").arg(n));
  if (canvas_->tool() == Tool::Add) set_tool(Tool::Edit);
}

void MainWindow::duplicate_selected() {
  if (!require_editable()) return;
  const Polygons sel = canvas_->selected_polys();
  if (sel.empty()) return;
  Clip clip;
  for (const auto& p : sel) clip.emplace_back(p.cls, p.pts);
  const auto [sx, sy] = canvas_->scale_xy();
  canvas_->add_polygons(make_pasted(clip, {20 / sx, 20 / sy}), QStringLiteral("Duplicate"));
}

// Paste into the following exported frames of this slab, straight to their reviewed label files
void MainWindow::paste_to_next_frames() {
  if (training_ || !require_editable()) return;
  const Clip clip = clip_polys();
  if (clip.empty()) {
    statusBar()->showMessage(QStringLiteral("Clipboard is empty – copy polygon(s) first."), 3000);
    return;
  }
  const std::vector<int>& frames = scrubber_->frames();
  const auto it = std::find(frames.begin(), frames.end(), frame_);
  const int remaining = it == frames.end() ? 0 : static_cast<int>(frames.end() - it) - 1;
  if (remaining <= 0) {
    statusBar()->showMessage(QStringLiteral("This is the slab's last frame."), 3000);
    return;
  }
  bool ok = false;
  const int n = QInputDialog::getInt(this, QStringLiteral("Paste to next frames"),
                                     QStringLiteral("Paste %1 polygon(s) at the same position into how many of the "
                                                    "slab's following frames?")
                                         .arg(clip.size()),
                                     1, 1, remaining, 1, &ok);
  if (!ok) return;
  save_current();
  const Video& vid = *video();
  const auto [sx, sy] = canvas_->scale_xy();  // the video's frames share one image size
  try {
    for (auto f = it + 1; f != it + 1 + n; ++f) {
      const Polygons ai = read_labels(vid.ai_label_path(*f));
      Polygons human = human_polygons(vid, *f, ai);
      QSet<qint64> pasted;
      for (auto& p : make_pasted(clip)) {
        pasted.insert(p.uid);
        human.push_back(std::move(p));
      }
      cut_longitudinal_joints(human, pasted, sx, sy, reviewer_);  // as on the canvas: Transverse_joint cuts them
      write_labels(vid.reviewed_label_path(*f), human);
      state()->review->note_frame_edited(*f);
    }
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("Paste failed"), QString::fromUtf8(e.what()));
    return;
  }
  save_review();
  statusBar()->showMessage(QStringLiteral("Pasted into the next %1 frame(s).").arg(n), 6000);
}

// ---- slab review: counts, status, joint edits ------------------------------------------------------------------

void MainWindow::refresh_panel() {
  const Video* vid = video();
  const VideoState* st = state();
  if (!vid || !st || slab_ < 0 || slab_ >= static_cast<int>(st->slabs.size())) {
    panel_->clear();
    return;
  }
  const SlabDef& s = st->slabs[slab_];
  const JointSet& js = *st->joints;
  SlabPanelData d;
  d.index = slab_;
  d.slab = s;
  d.length_ft = slab_length_ft(*vid, js, s);
  d.autos = st->autos[slab_];
  d.finals = final_counts(d.autos, st->review->adjustments(s.key()));
  d.status = st->review->status(s.key());
  d.deletable = {s.near, s.far};
  const int a = js.index_of(s.near), b = js.index_of(s.far);
  const auto track_joint = [&](int i) { return i >= 0 && i < js.size() && js.kind(i) != QStringLiteral("manual"); };
  if (track_joint(a) && track_joint(a - 1)) d.same_options << qMakePair(js.key(a - 1), s.near);
  if (track_joint(a) && track_joint(b)) d.same_options << qMakePair(s.near, s.far);
  if (track_joint(b) && track_joint(b + 1)) d.same_options << qMakePair(s.far, js.key(b + 1));
  QSet<int> frags;
  for (const JointObs& o : vid->joint_obs) {
    if (o.frame >= s.entrance_frame && o.frame <= s.exit_frame && !vid->ai_joint_of.contains({o.frame, o.track_id}) &&
        std::find(st->edits.promoted.begin(), st->edits.promoted.end(), o.track_id) == st->edits.promoted.end())
      frags.insert(o.track_id);
  }
  d.fragments = QList<int>(frags.begin(), frags.end());
  std::sort(d.fragments.begin(), d.fragments.end());
  for (const ManualJoint& m : st->edits.manual) {
    if ((m.key != s.near && m.key != s.far) || m.keys.empty()) continue;
    ManualKeys mk{m.key, vid->video_frame(m.keys.front().frame), {}};
    for (const Keyframe& k : m.keys) mk.frames << vid->video_frame(k.frame);
    std::sort(mk.frames.begin(), mk.frames.end());
    d.keyframes << mk;
  }
  for (const QString& key : {s.near, s.far}) {
    const auto pl = st->edits.placed.find(key);
    if (pl == st->edits.placed.end() || pl->second.empty()) continue;
    ManualKeys mk{key, -1, {}};
    for (const Keyframe& k : pl->second) mk.frames << vid->video_frame(k.frame);
    std::sort(mk.frames.begin(), mk.frames.end());
    d.keyframes << mk;
  }
  d.editable = !st->locked;
  panel_->set_data(d);
}

void MainWindow::adjust_count(const QString& cls, int delta) {
  VideoState* st = state();
  if (!st || slab_ < 0 || st->locked) return;
  const SlabDef& s = st->slabs[slab_];
  st->review->adjust(s.key(), cls, delta, st->autos[slab_].value(cls), reviewer_);
  refresh_panel();
  refresh_tree(video_);
  save_review();
}

void MainWindow::reset_slab() {
  VideoState* st = state();
  if (!st || slab_ < 0 || st->locked) return;
  st->review->reset_adjustments(st->slabs[slab_].key());
  refresh_panel();
  refresh_tree(video_);
  save_review();
}

void MainWindow::mark_reviewed() {
  VideoState* st = state();
  if (!st || slab_ < 0 || !require_editable()) return;
  if (!save_current()) return;
  const QString key = st->slabs[slab_].key();
  SlabStatus status = st->review->status(key);
  status.status = QStringLiteral("reviewed");
  status.reviewer = reviewer_;
  status.time = QDateTime::currentDateTime().toString(Qt::ISODate);
  st->review->set_status(key, status);
  save_review();
  refresh_tree(video_);
  const int n = static_cast<int>(st->slabs.size());
  for (int i = 1; i <= n; ++i) {  // the next unreviewed slab after this one (wrapping)
    const int s = (slab_ + i) % n;
    if (st->review->status(st->slabs[s].key()).status != QStringLiteral("reviewed") && tree_->accepts(video_, s)) {
      select_slab(video_, s);
      return;
    }
  }
  refresh_panel();
  statusBar()->showMessage(QStringLiteral("Every slab of %1 is reviewed.").arg(video()->name), 6000);
}

void MainWindow::flag_slab() {
  VideoState* st = state();
  if (!st || slab_ < 0 || !require_editable()) return;
  const QString key = st->slabs[slab_].key();
  SlabStatus status = st->review->status(key);
  FlagDialog dlg(status.comment, this);
  if (!dlg.exec()) return;
  status.flagged = dlg.flagged();
  status.comment = dlg.flagged() ? dlg.comment() : QString();
  status.reviewer = reviewer_;
  status.time = QDateTime::currentDateTime().toString(Qt::ISODate);
  st->review->set_status(key, status);
  save_review();
  refresh_tree(video_);
  refresh_panel();
}

void MainWindow::apply_edits(const JointEdits& edits, const QString& text) {
  VideoState* st = state();
  if (!st || !require_editable()) return;
  const int v = video_;
  st->joint_undo->push(new JointEditCommand(st->edits, edits, text, [this, v](const JointEdits& e) {
    if (v != video_) select_slab(v, 0);
    set_edits(e);
  }));
  update_enabled();
}

void MainWindow::set_edits(const JointEdits& edits) {
  VideoState* st = state();
  const Video* vid = video();
  if (!st || !vid) return;
  const QString old_key = slab_ >= 0 && slab_ < static_cast<int>(st->slabs.size()) ? st->slabs[slab_].key() : QString();
  st->edits = edits;
  recompute(video_);
  QSet<QString> live;
  for (const SlabDef& s : st->slabs) live.insert(s.key());
  st->review->set_edits(edits, live, reviewer_);
  st->new_images.clear();  // re-rendered on save
  // stay on the edited slab: the slab that kept the old slab's near joint (or far joint) in place, preferring one
  // that covers the viewed frame; else any slab covering the frame
  const QString old_near = old_key.section(QLatin1Char('|'), 0, 0), old_far = old_key.section(QLatin1Char('|'), 1, 1);
  const int p = vid->processed(frame_);
  int pick = -1, best = -1;
  for (int i = 0; i < static_cast<int>(st->slabs.size()); ++i) {
    const SlabDef& s = st->slabs[i];
    const bool covers = s.entrance_frame <= p && p <= s.exit_frame;
    const bool kept = !old_key.isEmpty() && (s.near == old_near || s.far == old_far);
    const int score = (kept ? 2 : 0) + (covers ? 1 : 0);
    if (score > best && score > 0) pick = i, best = score;
  }
  if (pick < 0) pick = std::clamp(slab_, 0, static_cast<int>(st->slabs.size()) - 1);
  slab_ = -1;
  if (pick >= 0) select_slab(video_, pick);
  save_review();
  update_enabled();
}

void MainWindow::add_joint(const Line& line) {
  VideoState* st = state();
  if (!st || frame_ < 0 || !require_editable()) return;
  JointEdits e = st->edits;
  const QString key = QStringLiteral("M%1").arg(e.next_manual++);
  e.manual.push_back({key, {{video()->processed(frame_), line}}});
  set_tool(Tool::Select);
  apply_edits(e, QStringLiteral("Add joint %1").arg(key));
  statusBar()->showMessage(QStringLiteral("Joint %1 added. Ctrl+Alt+Z undoes it.").arg(key), 6000);
}

void MainWindow::move_joint(const QString& key, const Line& line) {
  VideoState* st = state();
  if (!st || frame_ < 0 || !require_editable()) return;
  JointEdits e = st->edits;
  set_joint_line(e, key, video()->processed(frame_), line);
  apply_edits(e, QStringLiteral("Move joint %1 frame %2").arg(key).arg(frame_));
}

void MainWindow::remove_keyframe(const QString& key, int video_frame) {
  VideoState* st = state();
  if (!st || !video() || !require_editable()) return;
  JointEdits e = st->edits;
  const int p = video()->processed(video_frame);
  bool removed = false;
  for (ManualJoint& m : e.manual) {
    if (m.key != key || m.keys.size() < 2) continue;
    const auto it = std::find_if(m.keys.begin() + 1, m.keys.end(), [p](const Keyframe& k) { return k.frame == p; });
    if (it != m.keys.end()) m.keys.erase(it), removed = true;
  }
  if (const auto pl = e.placed.find(key); pl != e.placed.end()) {
    auto& keys = pl->second;
    const auto it = std::find_if(keys.begin(), keys.end(), [p](const Keyframe& k) { return k.frame == p; });
    if (it != keys.end()) keys.erase(it), removed = true;
    if (keys.empty()) e.placed.erase(pl);
  }
  if (!removed) {
    statusBar()->showMessage(QStringLiteral("%1 has no keyframe to remove on frame %2.").arg(key).arg(video_frame), 4000);
    return;
  }
  apply_edits(e, QStringLiteral("Remove keyframe %1 frame %2").arg(key).arg(video_frame));
}

void MainWindow::merge_drawn(const QString& from, const QString& into) {
  VideoState* st = state();
  if (!st || !require_editable() || from == into || !from.startsWith(u'M')) return;
  const JointSet& js = *st->joints;
  const int target = js.index_of(into);
  if (target < 0) return;
  JointEdits e = st->edits;
  const auto it = std::find_if(e.manual.begin(), e.manual.end(), [&](const ManualJoint& m) { return m.key == from; });
  if (it == e.manual.end()) return;
  const std::vector<Keyframe> keys = it->keys;
  e.manual.erase(it);
  for (const Keyframe& k : keys) {
    if (!js.detected(target, k.frame)) set_joint_line(e, into, k.frame, k.line);  // its own line wins
  }
  apply_edits(e, QStringLiteral("%1 is the same joint as %2").arg(from, into));
  statusBar()->showMessage(QStringLiteral("%1 merged into %2. Ctrl+Alt+Z undoes it.").arg(from, into), 6000);
}

void MainWindow::joint_menu(const QString& key, const QPoint& global_pos) {
  VideoState* st = state();
  const Video* vid = video();
  if (!st || !vid || frame_ < 0) return;
  const JointSet& js = *st->joints;
  if (js.index_of(key) < 0) return;
  const int vf = frame_, p = vid->processed(vf);
  const bool editable = !st->locked;
  auto* menu = new QMenu(this);
  menu->setObjectName(QStringLiteral("joint_menu"));
  menu->setAttribute(Qt::WA_DeleteOnClose);
  menu->setToolTipsVisible(true);
  menu->addAction(QStringLiteral("Delete joint %1").arg(key), this, [this, key] { delete_joint(key); })->setEnabled(editable);
  // its keyframe (drawn joint) or placed frame (AI joint) on this frame
  bool here = false, drawn_here = false;
  for (const ManualJoint& m : st->edits.manual) {
    if (m.key != key) continue;
    for (const Keyframe& k : m.keys) here = here || k.frame == p;
    drawn_here = !m.keys.empty() && m.keys.front().frame == p;
  }
  if (const auto pl = st->edits.placed.find(key); pl != st->edits.placed.end()) {
    for (const Keyframe& k : pl->second) here = here || k.frame == p;
  }
  if (here) {
    QAction* rm = menu->addAction(QStringLiteral("Remove keyframe on frame %1").arg(vf), this,
                                  [this, key, vf] { remove_keyframe(key, vf); });
    rm->setEnabled(editable && !drawn_here);
    if (drawn_here) rm->setToolTip(QStringLiteral("Where the joint was drawn: delete the joint, or drag it here"));
  }
  if (key.startsWith(u'M')) {  // a drawn joint can join another joint drawn on this frame
    QMenu* same = menu->addMenu(QStringLiteral("Same joint as"));
    const SlabDef* slab = slab_ >= 0 && slab_ < static_cast<int>(st->slabs.size()) ? &st->slabs[slab_] : nullptr;
    QStringList others;
    for (const JointDraw& j : joint_lines(*vid, js, slab, p)) {
      if (j.key != key && !others.contains(j.key)) others << j.key;
    }
    for (const QString& o : others) same->addAction(o, this, [this, key, o] { merge_drawn(key, o); });
    same->setEnabled(editable && !others.isEmpty());
  }
  menu->popup(global_pos);
}

void MainWindow::go_to_frame(int video_frame) {
  const VideoState* st = state();
  const Video* vid = video();
  if (!st || !vid) return;
  const auto& cur = scrubber_->frames();
  if (std::find(cur.begin(), cur.end(), video_frame) == cur.end()) {
    // another slab: one with a drawn joint, else any, whose frames have it
    int pick = -1;
    for (int pass = 0; pass < 2 && pick < 0; ++pass) {
      for (int i = 0; i < static_cast<int>(st->slabs.size()) && pick < 0; ++i) {
        const SlabDef& s = st->slabs[i];
        if (pass == 0 && !s.near.startsWith(u'M') && !s.far.startsWith(u'M')) continue;
        const std::vector<int> fs =
            slab_frames(vid->frames, vid->video_frame(s.entrance_frame), vid->video_frame(s.exit_frame), nullptr);
        if (std::find(fs.begin(), fs.end(), video_frame) != fs.end()) pick = i;
      }
    }
    if (pick < 0) {
      statusBar()->showMessage(QStringLiteral("Frame %1 is in no slab's frames.").arg(video_frame), 4000);
      return;
    }
    select_slab(video_, pick);
  }
  scrubber_->set_current(video_frame);
}

void MainWindow::delete_joint(const QString& key) {
  VideoState* st = state();
  if (!st || !require_editable()) return;
  JointEdits e = st->edits;
  if (key.startsWith(u'M')) {
    e.manual.erase(std::remove_if(e.manual.begin(), e.manual.end(), [&](const ManualJoint& m) { return m.key == key; }),
                   e.manual.end());
  } else {
    e.deleted.insert(key);
  }
  apply_edits(e, QStringLiteral("Delete joint %1").arg(key));
}

void MainWindow::same_joint(const QString& a, const QString& b) {
  VideoState* st = state();
  if (!st || !require_editable()) return;
  JointEdits e = st->edits;
  QStringList* group = nullptr;
  for (QStringList& g : e.same) {
    if (g.contains(a) || g.contains(b)) group = &g;
  }
  if (group) {
    for (const QString& k : {a, b}) {
      if (!group->contains(k)) group->append(k);
    }
  } else {
    e.same.push_back({a, b});
  }
  apply_edits(e, QStringLiteral("%1 and %2 are one joint").arg(a, b));
}

void MainWindow::restore_fragment(int track) {
  VideoState* st = state();
  if (!st || !require_editable()) return;
  JointEdits e = st->edits;
  e.promoted.push_back(track);
  apply_edits(e, QStringLiteral("Restore fragment %1").arg(track));
}

// "Count it?" after the reviewer adds a polygon (Add, SAM, paste) of a counted class
void MainWindow::check_added_polygons() {
  QString cls;
  QSet<qint64> now;
  for (const Polygon& p : canvas_->human()) {
    now.insert(p.uid);
    if (!known_uids_.contains(p.uid) &&
        (p.source == kSourceAdded || p.source == kSourceSam || p.source == kSourcePasted) && class_get(p.cls).counted)
      cls = class_get(p.cls).name;
  }
  known_uids_ = now;
  if (!cls.isEmpty() && !training_) panel_->show_count_prompt(cls);
}

// A Transverse_joint polygon the reviewer added, pasted or changed: its centre line becomes its joint's line on
// this frame (the matching joint, else a new drawn joint). Ctrl+Alt+Z undoes it like any joint edit.
void MainWindow::follow_joint_polygons() {
  VideoState* st = state();
  const Video* vid = video();
  const int cls = class_id_by_name(QStringLiteral("Transverse_joint"));
  if (!st || !vid || frame_ < 0 || cls < 0) return;
  QHash<qint64, Points> now;
  std::vector<Line> lines;
  for (const Polygon& p : canvas_->human()) {
    if (p.cls != cls) continue;
    now.insert(p.uid, p.pts);
    const auto it = joint_polys_.constFind(p.uid);
    if (p.user.isEmpty() || (it != joint_polys_.constEnd() && *it == p.pts)) continue;  // untouched or unchanged
    const auto l = polygon_center_line(p.pts, vid->run.imgsz);
    if (l && l->xr - l->xl >= 10) lines.push_back(*l);
  }
  joint_polys_ = now;
  if (lines.empty() || st->locked) return;
  const int p = vid->processed(frame_);
  JointEdits e = st->edits;
  QStringList what;
  for (const Line& l : lines) {
    const QString key = match_joint_polygon(JointSet(*vid, e), p, l);
    if (key.isEmpty()) {
      const QString m = QStringLiteral("M%1").arg(e.next_manual++);
      e.manual.push_back({m, {{p, l}}});
      what << QStringLiteral("new joint %1").arg(m);
    } else {
      set_joint_line(e, key, p, l);
      what << key;
    }
  }
  apply_edits(e, QStringLiteral("Joint from Transverse_joint polygon: %1").arg(what.join(QStringLiteral(", "))));
  statusBar()->showMessage(QStringLiteral("Transverse_joint polygon on frame %1: %2 placed there. Ctrl+Alt+Z undoes it.")
                               .arg(frame_)
                               .arg(what.join(QStringLiteral(", "))),
                           8000);
}

// ---- settings / about -----------------------------------------------------------------------------------------

void MainWindow::open_settings() {
  SettingsDialog dlg(reviewer_, long_slab_ft_, sam_cfg_, sam_ ? sam_->device_info() : QString(), this);
  if (!dlg.exec()) return;
  if (!dlg.reviewer().isEmpty()) set_reviewer(dlg.reviewer());
  long_slab_ft_ = dlg.long_slab_ft();
  settings_.setValue("long_slab_ft", long_slab_ft_);
  tree_->set_long_threshold(long_slab_ft_);
  sam_cfg_ = dlg.sam_settings();
  settings_.setValue("cpp_sam_model", sam_cfg_.model);
  settings_.setValue("cpp_sam_models_dir", sam_cfg_.models_dir);
  settings_.setValue("sam_device", sam_cfg_.device);
  std::tie(sam_ok_, sam_reason_) = sam_available(sam_cfg_.models_dir);
  if (sam_) sam_->configure(sam_cfg_.model, sam_cfg_.models_dir, sam_cfg_.device);
  update_enabled();
}

void MainWindow::check_expiry() {
  const expiry::Result r = expiry::check(expiry::default_store(), expiry_cfg_);
  if (!r.blocks()) return;
  save_current();
  QMessageBox::critical(this, QStringLiteral("PCC Review"), expiry::message(r, expiry_cfg_));
  close();
}

void MainWindow::about() {
  QMessageBox::about(this, QStringLiteral("PCC Review"),
                     QStringLiteral("<b>PCC Review</b><br><br>Review PCC slab results slab by slab: transverse joints, "
                                    "per-slab distress counts and the AI's polygons.<br><br>The AI's files are never "
                                    "modified; the review is written to review/ in each video folder.<br><br>%1")
                         .arg(expiry::message(expiry::Result{}, expiry_cfg_).toHtmlEscaped()));
}

void MainWindow::closeEvent(QCloseEvent* event) {
  if (!save_current()) {
    if (QMessageBox::question(this, QStringLiteral("Quit"), QStringLiteral("Saving failed. Quit anyway and lose edits?")) !=
        QMessageBox::Yes) {
      event->ignore();
      return;
    }
  }
  settings_.setValue("geometry", saveGeometry());
  settings_.setValue("window_state", saveState());
  settings_.setValue("keep_view", a_keep_view_->isChecked());
  settings_.setValue("fill_alpha", canvas_->fill_alpha());
  scrubber_->set_playing(false);
  leave_presence();
  if (sam_) sam_->stop();
  QMainWindow::closeEvent(event);
}

}  // namespace dr
