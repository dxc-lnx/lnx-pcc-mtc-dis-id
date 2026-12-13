#include "ui/slab_panel.h"

#include "core/classes.h"

#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QTextDocument>
#include <QToolButton>
#include <QVBoxLayout>

#include <cmath>

namespace dr {

SlabPanel::SlabPanel(QWidget* parent) : QWidget(parent) {
  title_ = new QLabel;
  title_->setStyleSheet(QStringLiteral("font-weight: bold; font-size: 14px;"));
  info_ = new QLabel;
  status_ = new QLabel;
  status_->setWordWrap(true);

  auto* joints = new QGroupBox(QStringLiteral("Joints"));
  add_joint_ = new QPushButton(QStringLiteral("Add / move joint (J)"));
  add_joint_->setToolTip(QStringLiteral(
      "On this frame: click two ends to add a missed joint; drag any joint line to move it, or an end to tilt it;\n"
      "right-click a joint line to delete it, remove its keyframe here, or make it the same joint as another.\n"
      "Adding or editing a Transverse_joint polygon also moves its joint here."));
  delete_ = new QToolButton;
  delete_->setText(QStringLiteral("Delete joint"));
  delete_->setPopupMode(QToolButton::InstantPopup);
  delete_->setToolTip(QStringLiteral("A false joint: the two slabs beside it become one"));
  same_ = new QToolButton;
  same_->setText(QStringLiteral("Same joint"));
  same_->setPopupMode(QToolButton::InstantPopup);
  same_->setToolTip(QStringLiteral("Two joints that are one joint tracked twice"));
  fragment_ = new QToolButton;
  fragment_->setText(QStringLiteral("Restore fragment"));
  fragment_->setPopupMode(QToolButton::InstantPopup);
  fragment_->setToolTip(QStringLiteral("A joint the AI saw too briefly to use: make it a joint"));
  keyframes_ = new QToolButton;
  keyframes_->setText(QStringLiteral("Keyframes"));
  keyframes_->setPopupMode(QToolButton::InstantPopup);
  keyframes_->setToolTip(QStringLiteral(
      "Frames where you placed this slab's joints (solid line). Elsewhere a joint follows its detections and placed "
      "frames; a joint drawn on one frame only keeps its place between the neighbouring joints (dashed). With the Joint tool (J) on, drag its line to move it or an end to tilt it, or edit its "
      "Transverse_joint polygon: that adds a keyframe."));
  auto* jl = new QGridLayout(joints);
  jl->addWidget(add_joint_, 0, 0);
  jl->addWidget(delete_, 0, 1);
  jl->addWidget(same_, 1, 0);
  jl->addWidget(fragment_, 1, 1);
  jl->addWidget(keyframes_, 2, 0);
  connect(add_joint_, &QPushButton::clicked, this, &SlabPanel::add_joint);

  auto* counts = new QGroupBox(QStringLiteral("Distress counts (auto from the joints, then your −/+)"));
  grid_ = new QGridLayout(counts);
  grid_->setVerticalSpacing(1);
  int row = 0;
  for (const QString& cls : counted_columns()) {
    auto* name = new QLabel(cls);
    auto* value = new QLabel(QStringLiteral("0"));
    value->setMinimumWidth(24);
    value->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    auto* minus = new QToolButton;
    minus->setText(QStringLiteral("−"));
    auto* plus = new QToolButton;
    plus->setText(QStringLiteral("+"));
    auto* aut = new QLabel;
    aut->setStyleSheet(QStringLiteral("color: gray;"));
    grid_->addWidget(name, row, 0);
    grid_->addWidget(value, row, 1);
    grid_->addWidget(minus, row, 2);
    grid_->addWidget(plus, row, 3);
    grid_->addWidget(aut, row, 4);
    value_.insert(cls, value);
    auto_.insert(cls, aut);
    count_buttons_ << minus << plus;
    connect(minus, &QToolButton::clicked, this, [this, cls] { emit adjust(cls, -1); });
    connect(plus, &QToolButton::clicked, this, [this, cls] { emit adjust(cls, +1); });
    ++row;
  }
  divided_ = new QLabel;
  divided_->setTextFormat(Qt::RichText);
  divided_->setToolTip(QStringLiteral(
      "Computed from the counts above (MTC manual): a slab with 4 or more Piece and at least one Linear_cracking or "
      "Corner_break is divided. Its severity comes from the number of pieces and the severity with the most cracks "
      "(Linear_cracking + Corner_break; a tie counts as the higher):\n"
      "  most cracks L: 4-5 pieces L, 6-8 L, more than 8 M\n"
      "  most cracks M: 4-5 pieces L, 6-8 M, more than 8 H\n"
      "  most cracks H: 4-5 pieces M, 6-8 H, more than 8 H\n"
      "Change it with the Piece and crack counts. Saved as the Divided_slab-H/L/M columns.\n"
      "A medium or high divided slab is a shattered slab (a major structural distress): no other distress is counted "
      "for it, so slabs_reviewed.csv has 0 for every other count except Piece. The counts above stay as they are."));
  grid_->addWidget(divided_, row, 0, 1, 5);

  prompt_ = new QWidget;
  auto* pl = new QHBoxLayout(prompt_);
  pl->setContentsMargins(0, 0, 0, 0);
  prompt_text_ = new QLabel;
  prompt_button_ = new QPushButton(QStringLiteral("+1"));
  pl->addWidget(prompt_text_, 1);
  pl->addWidget(prompt_button_);
  prompt_->hide();
  connect(prompt_button_, &QPushButton::clicked, this, [this] {
    prompt_->hide();
    if (!prompt_cls_.isEmpty()) emit adjust(prompt_cls_, +1);
  });

  reviewed_ = new QPushButton(QStringLiteral("✓ Mark reviewed (R)"));
  reviewed_->setToolTip(QStringLiteral("Mark this slab reviewed and go to the next unreviewed one"));
  flag_ = new QPushButton(QStringLiteral("⚑ Flag… (F)"));
  reset_ = new QPushButton(QStringLiteral("Reset counts to auto"));
  connect(reviewed_, &QPushButton::clicked, this, &SlabPanel::mark_reviewed);
  connect(flag_, &QPushButton::clicked, this, &SlabPanel::flag);
  connect(reset_, &QPushButton::clicked, this, &SlabPanel::reset_slab);
  auto* bottom = new QHBoxLayout;
  bottom->addWidget(reviewed_);
  bottom->addWidget(flag_);

  auto* lay = new QVBoxLayout(this);
  lay->addWidget(title_);
  lay->addWidget(info_);
  lay->addWidget(status_);
  lay->addWidget(joints);
  lay->addWidget(counts);
  lay->addWidget(prompt_);
  lay->addWidget(reset_);
  lay->addLayout(bottom);
  lay->addStretch(1);
  clear();
}

void SlabPanel::clear() {
  data_ = {};
  title_->setText(QStringLiteral("No slab selected"));
  info_->clear();
  status_->clear();
  prompt_->hide();
  setEnabled(false);
}

void SlabPanel::set_data(const SlabPanelData& d) {
  if (d.slab.key() != data_.slab.key() || d.index != data_.index) prompt_->hide();  // the prompt belongs to its slab
  data_ = d;
  setEnabled(true);
  title_->setText(QStringLiteral("Slab %1   (%2 – %3)").arg(d.index).arg(d.slab.near, d.slab.far));
  info_->setText(std::isnan(d.length_ft) ? QStringLiteral("length: no GPS")
                                         : QStringLiteral("length ~%1 ft (GPS estimate)").arg(d.length_ft, 0, 'f', 0));
  QString st = d.status.status == QStringLiteral("reviewed")
                   ? QStringLiteral("<b style='color:#1f8f3a'>✓ reviewed</b> by %1 %2").arg(d.status.reviewer, d.status.time)
                   : QStringLiteral("not reviewed");
  if (d.status.flagged) {
    st += QStringLiteral("<br><b style='color:#dc2828'>⚑ flagged</b> %1").arg(d.status.comment.toHtmlEscaped());
  }
  status_->setText(st);
  for (const QString& cls : counted_columns()) {
    const int a = d.autos.value(cls), f = d.finals.value(cls);
    value_[cls]->setText(QString::number(f));
    value_[cls]->setStyleSheet(f != a ? QStringLiteral("font-weight: bold; color: #c06000;") : QString());
    auto_[cls]->setText(f != a ? QStringLiteral("(auto %1)").arg(a) : QString());
  }
  {
    const QString level = divided_level(d.finals), auto_level = divided_level(d.autos);
    const auto n = [&](const char* cls, const QString& sev) { return d.finals.value(QString::fromLatin1(cls) + sev); };
    const QString why = QStringLiteral("%1 pieces; cracks L %2 · M %3 · H %4")
                            .arg(d.finals.value(QStringLiteral("Piece")))
                            .arg(n("Linear_cracking-", "L") + n("Corner_break-", "L"))
                            .arg(n("Linear_cracking-", "M") + n("Corner_break-", "M"))
                            .arg(n("Linear_cracking-", "H") + n("Corner_break-", "H"));
    QString text = QStringLiteral("Divided slab: <b>%1</b>&nbsp; <span style='color: gray;'>(%2)</span>")
                       .arg(level.isEmpty() ? QStringLiteral("no") : level, why);
    if (level != auto_level)
      text += QStringLiteral(" <span style='color: #c06000;'>(auto %1)</span>").arg(auto_level.isEmpty() ? QStringLiteral("no") : auto_level);
    if (level == QStringLiteral("M") || level == QStringLiteral("H"))
      text += QStringLiteral("<br><span style='color: #c06000;'>shattered: only Divided slab and Piece go in the CSV</span>");
    divided_->setText(text);
  }
  for (QToolButton* b : std::as_const(count_buttons_)) b->setEnabled(d.editable);
  for (QWidget* w : {static_cast<QWidget*>(add_joint_), static_cast<QWidget*>(reviewed_), static_cast<QWidget*>(flag_),
                     static_cast<QWidget*>(reset_)})
    w->setEnabled(d.editable);

  auto* del = new QMenu(this);
  for (const QString& k : d.deletable) del->addAction(QStringLiteral("Delete %1").arg(k), this, [this, k] { emit delete_joint(k); });
  delete_->setMenu(del);
  delete_->setEnabled(d.editable && !d.deletable.isEmpty());
  auto* same = new QMenu(this);
  for (const auto& [a, b] : d.same_options)
    same->addAction(QStringLiteral("%1 and %2 are one joint").arg(a, b), this, [this, a, b] { emit same_joint(a, b); });
  same_->setMenu(same);
  same_->setEnabled(d.editable && !d.same_options.isEmpty());
  auto* frag = new QMenu(this);
  for (int t : d.fragments) frag->addAction(QStringLiteral("Track %1").arg(t), this, [this, t] { emit restore_fragment(t); });
  fragment_->setMenu(frag);
  fragment_->setEnabled(d.editable && !d.fragments.isEmpty());
  auto* keys = new QMenu(this);
  keys->setToolTipsVisible(true);
  for (const ManualKeys& mk : d.keyframes) {
    keys->addSection(mk.key);
    for (int f : mk.frames) {
      QMenu* sub = keys->addMenu(f == mk.drawn ? QStringLiteral("Frame %1 (drawn)").arg(f) : QStringLiteral("Frame %1").arg(f));
      const QString k = mk.key;
      sub->addAction(QStringLiteral("Go to frame"), this, [this, f] { emit go_to_frame(f); });
      QAction* rm = sub->addAction(QStringLiteral("Remove keyframe"), this, [this, k, f] { emit remove_keyframe(k, f); });
      rm->setEnabled(d.editable && f != mk.drawn);
      if (f == mk.drawn) rm->setToolTip(QStringLiteral("Where the joint was drawn: drag it on this frame to adjust it"));
      sub->setToolTipsVisible(true);
    }
  }
  keyframes_->setMenu(keys);
  keyframes_->setEnabled(!d.keyframes.isEmpty());
}

bool SlabPanel::prompt_visible() const { return !prompt_->isHidden(); }

QString SlabPanel::divided_text() const {
  QTextDocument doc;
  doc.setHtml(divided_->text());
  return doc.toPlainText();
}

void SlabPanel::show_count_prompt(const QString& cls) {
  if (!data_.editable || !counted_columns().contains(cls)) return;
  prompt_cls_ = cls;
  prompt_text_->setText(QStringLiteral("Added %1 – count it on this slab?").arg(cls));
  prompt_->show();
}

}  // namespace dr
