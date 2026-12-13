#include "ui/dialogs.h"

#include "core/classes.h"
#include "core/training_export.h"
#include "sam/sam_engine.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProgressDialog>
#include <QPushButton>
#include <QSettings>
#include <QTableWidget>
#include <QTextBrowser>
#include <QVBoxLayout>

#include <algorithm>

namespace dr {

namespace {

const char* kShortcutsHtml = R"(
<h3>Slabs &amp; frames</h3>
<table cellpadding=3>
<tr><td><b>→ / ←</b></td><td>Next / previous frame of the slab</td></tr>
<tr><td><b>P</b></td><td>Play / pause the slab's frames</td></tr>
<tr><td><b>PgDown / PgUp</b></td><td>Next / previous slab</td></tr>
<tr><td><b>R</b> or <b>Ctrl+Enter</b></td><td>Mark the slab reviewed and go to the next unreviewed one</td></tr>
<tr><td><b>F</b></td><td>Flag / unflag the slab with a comment</td></tr>
<tr><td><b>Ctrl+S</b></td><td>Save (also saved when you change frame or slab)</td></tr>
<tr><td><b>Ctrl+Shift+U</b></td><td>Switch user</td></tr>
</table>
<h3>Joints (the slab panel)</h3>
<table cellpadding=3>
<tr><td><b>J</b></td><td>Joint tool: click the two ends of a missed (or fake) transverse joint on this frame; drag a drawn joint's line to adjust it on any frame</td></tr>
<tr><td>Panel</td><td>Delete joint (a false joint: two slabs become one), Same joint (two tracks of one joint), Restore fragment</td></tr>
<tr><td><b>Ctrl+Alt+Z / Ctrl+Alt+Y</b></td><td>Undo / redo a joint edit</td></tr>
</table>
<h3>Display modes</h3>
<table cellpadding=3>
<tr><td><b>F1</b></td><td>AI only (read-only)</td></tr>
<tr><td><b>F2</b></td><td>AI vs Human side by side (AI left, read-only; reviewed right, editable)</td></tr>
<tr><td><b>F3</b></td><td>Human only (reviewed polygons)</td></tr>
<tr><td><b>L</b> / <b>H</b></td><td>Class labels / hide all polygons</td></tr>
<tr><td><b>Shift+H</b> / <b>Ctrl+Shift+H</b></td><td>Hide the selected polygons / show them again</td></tr>
</table>
<h3>Polygon tools</h3>
<table cellpadding=3>
<tr><td><b>S</b></td><td>Select (drag a box for several; Ctrl+click adds or removes one)</td></tr>
<tr><td><b>A</b></td><td>Add polygon: click points; <b>C</b> / double-click / Enter / right-click closes it</td></tr>
<tr><td><b>E</b></td><td>Edit: drag vertices or the polygon; Shift+click an edge adds a vertex; right-click a vertex removes it</td></tr>
<tr><td><b>M</b></td><td>SAM: left-click the distress (+), right-click background (−); Tab cycles masks; <b>[</b> / <b>]</b> rougher / finer; <b>C</b> / Enter accepts</td></tr>
<tr><td><b>G</b> / <b>T</b></td><td>SAM Region / To SAM (selected polygon becomes the SAM preview)</td></tr>
<tr><td><b>X</b></td><td>Polygon Delete: draw around an area; every visible polygon loses the part inside it</td></tr>
<tr><td><b>Del</b> (Mac: <b>delete ⌫</b>)</td><td>Delete selected polygons</td></tr>
<tr><td><b>C</b> / <b>V</b></td><td>Change class / reduce vertices of the selected polygons</td></tr>
<tr><td><b>0–9</b></td><td>Class id for new polygons (toolbar list for 10–18)</td></tr>
<tr><td><b>Ctrl+Z / Ctrl+Y</b></td><td>Undo / redo polygon edits (per frame)</td></tr>
<tr><td><b>Ctrl+C / Ctrl+X / Ctrl+V / Ctrl+Shift+V / Ctrl+D</b></td><td>Copy / cut / paste / paste at cursor / duplicate; Edit › Paste to Next Frames</td></tr>
</table>
<h3>Zoom &amp; pan</h3>
<table cellpadding=3>
<tr><td><b>Wheel</b>, <b>+ / −</b>, <b>Ctrl+0</b>, <b>Ctrl+1</b></td><td>Zoom, fit, 100%</td></tr>
<tr><td><b>Middle-drag</b> or <b>Space+drag</b></td><td>Pan (trackpad: two-finger scroll, pinch to zoom)</td></tr>
</table>
)";

}  // namespace

// ---- settings ---------------------------------------------------------------------------------------

SettingsDialog::SettingsDialog(const QString& reviewer, double long_slab_ft, const SamSettings& sam,
                               const QString& sam_device_info, QWidget* parent)
    : QDialog(parent) {
  setWindowTitle(QStringLiteral("Settings"));
  reviewer_ = new QLineEdit(reviewer);
  long_ft_ = new QDoubleSpinBox;
  long_ft_->setRange(5, 200);
  long_ft_->setSuffix(QStringLiteral(" ft"));
  long_ft_->setDecimals(0);
  long_ft_->setValue(long_slab_ft);
  long_ft_->setToolTip(QStringLiteral("Slabs longer than this (GPS estimate) get a warning mark and the Long filter"));
  auto* form = new QFormLayout;
  form->addRow(QStringLiteral("Reviewer name:"), reviewer_);
  form->addRow(QStringLiteral("Long slab over:"), long_ft_);
  // Segment Anything
  sam_model_ = new QComboBox;
  sam_model_->addItem(QStringLiteral("Auto (SAM 2.1 base+ if installed, else tiny)"), kSamModelAuto);
  sam_model_->addItem(QStringLiteral("SAM 2.1 base+ (best quality)"), kSamModelBase);
  sam_model_->addItem(QStringLiteral("SAM 2.1 tiny (faster on CPU)"), kSamModelTiny);
  sam_model_->setCurrentIndex(std::max(0, sam_model_->findData(sam.model)));
  sam_dir_ = new QLineEdit(sam.models_dir);
  sam_dir_->setPlaceholderText(QStringLiteral("default: 'models' next to the app"));
  auto* browse = new QPushButton(QStringLiteral("Browse…"));
  connect(browse, &QPushButton::clicked, this, [this] {
    const QString d = QFileDialog::getExistingDirectory(this, QStringLiteral("Folder with the SAM .onnx files"),
                                                        sam_dir_->text());
    if (!d.isEmpty()) sam_dir_->setText(d);
  });
  auto* dir_row = new QHBoxLayout;
  dir_row->addWidget(sam_dir_, 1);
  dir_row->addWidget(browse);
  sam_device_ = new QComboBox;
  sam_device_->addItem(QStringLiteral("Auto (GPU if available, else CPU)"), kSamDeviceAuto);
#ifdef _WIN32
  sam_device_->addItem(QStringLiteral("GPU (DirectML), CPU if it fails"), kSamDeviceGpu);
#elif defined(__APPLE__)
  // No GPU entry: CoreML is slower than the CPU for SAM 2.1 (see SamEngine::load)
#else
  sam_device_->addItem(QStringLiteral("GPU (CUDA), CPU if it fails"), kSamDeviceGpu);
#endif
  sam_device_->addItem(QStringLiteral("CPU only"), kSamDeviceCpu);
  sam_device_->setCurrentIndex(std::max(0, sam_device_->findData(sam.device)));
  form->addRow(new QLabel(QStringLiteral("<b>Segment Anything (SAM tool, key M)</b>")));
  auto [ok, reason] = sam_available(sam.models_dir);
  if (!ok) {
    auto* warn = new QLabel(reason);
    warn->setWordWrap(true);
    warn->setStyleSheet(QStringLiteral("color: #c06000;"));
    form->addRow(warn);
  }
  form->addRow(QStringLiteral("Model:"), sam_model_);
  form->addRow(QStringLiteral("Model folder:"), dir_row);
  form->addRow(QStringLiteral("Device:"), sam_device_);
  if (!sam_device_info.isEmpty()) {
    auto* info = new QLabel(QStringLiteral("In use: ") + sam_device_info);
    info->setWordWrap(true);
    info->setStyleSheet(QStringLiteral("color: gray;"));
    form->addRow(QString(), info);
  }
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addLayout(form);
  lay->addWidget(buttons);
}

QString SettingsDialog::reviewer() const { return reviewer_->text().trimmed(); }

double SettingsDialog::long_slab_ft() const { return long_ft_->value(); }

SamSettings SettingsDialog::sam_settings() const {
  return {sam_model_->currentData().toString(), sam_dir_->text().trimmed(), sam_device_->currentData().toString()};
}

// ---- sign in ----------------------------------------------------------------------------------------

namespace {
const QString kRecentKey = QStringLiteral("recent_reviewers");
constexpr int kMaxRecent = 8;
}  // namespace

QStringList recent_reviewers(const QSettings& settings) {
  const QVariant v = settings.value(kRecentKey);
  const QStringList raw = v.typeId() == QMetaType::QStringList ? v.toStringList() : v.toString().split(u'\n');
  QStringList out;
  for (const QString& n : raw) {
    if (!n.trimmed().isEmpty()) out << n.trimmed();
  }
  return out;
}

void remember_reviewer(QSettings& settings, const QString& name) {
  QStringList names{name};
  for (const QString& n : recent_reviewers(settings)) {
    if (n != name) names << n;
  }
  settings.setValue(kRecentKey, names.mid(0, kMaxRecent).join(u'\n'));
  settings.setValue("reviewer", name);
}

SignInDialog::SignInDialog(const QStringList& recent, const QString& current, bool startup, QWidget* parent)
    : QDialog(parent) {
  setWindowTitle(startup ? QStringLiteral("PCC Review – sign in") : QStringLiteral("Switch user"));
  auto* text = new QLabel(QStringLiteral("<b>Who is reviewing?</b><br>Your name is saved with every polygon you add "
                                         "or change and with every slab you mark reviewed."));
  text->setWordWrap(true);
  name_ = new QComboBox;
  name_->setEditable(true);
  name_->setInsertPolicy(QComboBox::NoInsert);
  name_->addItems(recent);
  name_->setCurrentText(!current.isEmpty() ? current : (recent.isEmpty() ? QString() : recent.first()));
  name_->lineEdit()->setPlaceholderText(QStringLiteral("Your name or initials"));
  name_->lineEdit()->selectAll();
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  buttons->button(QDialogButtonBox::Ok)->setText(startup ? QStringLiteral("Start reviewing") : QStringLiteral("Switch"));
  if (startup) buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("Quit"));
  connect(buttons, &QDialogButtonBox::accepted, this, [this] {
    if (!value().isEmpty()) {
      accept();
    } else {
      name_->setFocus();
    }
  });
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addWidget(text);
  lay->addWidget(name_);
  lay->addWidget(buttons);
  resize(380, sizeHint().height());
}

QString SignInDialog::value() const { return name_->currentText().trimmed(); }

// ---- flag -------------------------------------------------------------------------------------------

FlagDialog::FlagDialog(const QString& comment, QWidget* parent) : QDialog(parent) {
  setWindowTitle(QStringLiteral("Flag slab for a second opinion"));
  flagged_ = new QCheckBox(QStringLiteral("Flagged"));
  // Checked by default: pressing F means "flag this"; uncheck to clear an existing flag
  flagged_->setChecked(true);
  comment_ = new QLineEdit(comment);
  comment_->setPlaceholderText(QStringLiteral("Why? e.g. \"is the crack across the slab a joint?\""));
  auto* form = new QFormLayout;
  form->addRow(flagged_);
  form->addRow(QStringLiteral("Comment:"), comment_);
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addLayout(form);
  lay->addWidget(buttons);
}

bool FlagDialog::flagged() const { return flagged_->isChecked(); }
QString FlagDialog::comment() const { return comment_->text().trimmed(); }

// ---- shortcuts ----------------------------------------------------------------------------------------

ExportTrainingDialog::ExportTrainingDialog(const QString& from, const QString& to, QWidget* parent) : QDialog(parent) {
  setWindowTitle(QStringLiteral("Export Training Labels"));
  setMinimumWidth(560);
  auto folder_row = [this](QLineEdit* edit, const QString& title) {
    auto* browse = new QPushButton(QStringLiteral("Browse…"));
    connect(browse, &QPushButton::clicked, this, [this, edit, title] {
      const QString d = QFileDialog::getExistingDirectory(this, title, edit->text());
      if (d.isEmpty()) return;
      edit->setText(QDir::toNativeSeparators(d));
      if (edit == from_) rescan();
    });
    auto* row = new QHBoxLayout;
    row->addWidget(edit, 1);
    row->addWidget(browse);
    return row;
  };
  from_ = new QLineEdit(QDir::toNativeSeparators(from));
  from_->setPlaceholderText(QStringLiteral("a video folder, a project (output/<project>) or a folder of projects"));
  to_ = new QLineEdit(QDir::toNativeSeparators(to));
  to_->setPlaceholderText(QStringLiteral("gets images/, labels/ and data.yaml"));
  summary_ = new QLabel;
  summary_->setObjectName(QStringLiteral("export_summary"));
  auto* form = new QFormLayout;
  form->addRow(QStringLiteral("Export from:"), folder_row(from_, QStringLiteral("Export training labels from")));
  form->addRow(QString(), summary_);
  form->addRow(QStringLiteral("Export to:"), folder_row(to_, QStringLiteral("Export training labels to")));
  auto* note = new QLabel(QStringLiteral("Frames with corrected polygons (review/labels_reviewed) in the folder and "
                                         "its subfolders, up to 3 levels down, with their images."));
  note->setWordWrap(true);
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  ok_ = buttons->button(QDialogButtonBox::Ok);
  ok_->setText(QStringLiteral("Export"));
  connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  connect(from_, &QLineEdit::editingFinished, this, [this] { rescan(); });
  connect(to_, &QLineEdit::textChanged, this, [this] { update_ok(); });
  auto* lay = new QVBoxLayout(this);
  lay->addLayout(form);
  lay->addWidget(note);
  lay->addWidget(buttons);
  rescan();
}

QString ExportTrainingDialog::from() const { return QDir::fromNativeSeparators(from_->text().trimmed()); }
QString ExportTrainingDialog::to() const { return QDir::fromNativeSeparators(to_->text().trimmed()); }
QString ExportTrainingDialog::summary() const { return summary_->text(); }
bool ExportTrainingDialog::can_export() const { return ok_->isEnabled(); }

void ExportTrainingDialog::rescan() {
  frames_ = 0;
  if (from().isEmpty()) {
    summary_->setText(QStringLiteral("Choose the folder to export from."));
  } else if (!QFileInfo(from()).isDir()) {
    summary_->setText(QStringLiteral("Folder not found."));
  } else {
    QApplication::setOverrideCursor(Qt::WaitCursor);
    const TrainingSource s = scan_training_source(from());
    QApplication::restoreOverrideCursor();
    frames_ = s.frames;
    QString text = s.frames ? QStringLiteral("%1 corrected frame(s) in %2 video(s)").arg(s.frames).arg(s.videos)
                            : QStringLiteral("No corrected frames found here.");
    if (!s.missing_images.isEmpty()) text += QStringLiteral(" (%1 without an image, skipped)").arg(s.missing_images.size());
    summary_->setText(text);
  }
  update_ok();
}

void ExportTrainingDialog::update_ok() { ok_->setEnabled(frames_ > 0 && !to().isEmpty()); }

ShortcutsDialog::ShortcutsDialog(QWidget* parent) : QDialog(parent) {
  setWindowTitle(QStringLiteral("Keyboard shortcuts"));
  resize(620, 700);
  auto* text = new QTextBrowser;
  text->setHtml(QString::fromUtf8(kShortcutsHtml));
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addWidget(text);
  lay->addWidget(buttons);
}

}  // namespace dr
