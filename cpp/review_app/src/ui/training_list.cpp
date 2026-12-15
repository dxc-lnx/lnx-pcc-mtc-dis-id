#include "ui/training_list.h"

#include "core/classes.h"
#include "ui/slab_tree.h"  // kUserFilterAll

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QListWidget>
#include <QPushButton>
#include <QVBoxLayout>

#include <algorithm>

namespace dr {

namespace {

enum Filter { kAll = -1, kEdited = -2, kUnedited = -3, kReviewed = -4, kUnreviewed = -5, kEmpty = -6 };  // >= 0: a class

}  // namespace

TrainingList::TrainingList(QWidget* parent) : QWidget(parent) {
  filter_ = new QComboBox;
  filter_->addItem(QStringLiteral("All frames"), int(kAll));
  filter_->addItem(QStringLiteral("Edited"), int(kEdited));
  filter_->addItem(QStringLiteral("Unedited"), int(kUnedited));
  filter_->addItem(QStringLiteral("Reviewed"), int(kReviewed));
  filter_->addItem(QStringLiteral("Unreviewed"), int(kUnreviewed));
  filter_->addItem(QStringLiteral("Empty (no polygons)"), int(kEmpty));
  for (const auto& c : pcc_classes()) filter_->addItem(QStringLiteral("With %1  %2").arg(c.id).arg(c.name), c.id);
  filter_->setToolTip(QStringLiteral("Show only these frames; Left / Right step through the ones shown"));
  user_ = new QComboBox;
  user_->addItem(kUserFilterAll);
  user_->setToolTip(QStringLiteral("Show only the frames this person edited or reviewed"));
  user_->setSizeAdjustPolicy(QComboBox::AdjustToContents);
  list_ = new QListWidget;
  list_->setUniformItemSizes(true);
  progress_ = new QLabel;
  review_ = new QPushButton(QStringLiteral("✓ Mark Reviewed (R)"));
  review_->setToolTip(QStringLiteral("Save, mark this frame reviewed and go to the next unreviewed one"));
  review_->setFocusPolicy(Qt::NoFocus);
  auto* top = new QHBoxLayout;
  top->addWidget(new QLabel(QStringLiteral("Show:")));
  top->addWidget(filter_, 1);
  top->addWidget(user_, 1);
  auto* lay = new QVBoxLayout(this);
  lay->setContentsMargins(2, 2, 2, 2);
  lay->addLayout(top);
  lay->addWidget(list_, 1);
  lay->addWidget(progress_);
  lay->addWidget(review_);
  connect(review_, &QPushButton::clicked, this, &TrainingList::mark_reviewed);
  connect(filter_, &QComboBox::currentIndexChanged, this, [this](int) {
    apply_filter();
    emit filter_changed();
  });
  connect(user_, &QComboBox::currentIndexChanged, this, [this](int) {
    if (updating_) return;
    user_choice_ = user_->currentText();
    apply_filter();
    emit filter_changed();
  });
  connect(list_, &QListWidget::currentRowChanged, this, [this](int row) {
    if (!updating_ && row >= 0) emit frame_activated(row);
  });
}

void TrainingList::set_frames(const QStringList& stems) {
  updating_ = true;
  list_->clear();
  stems_ = stems;
  rows_.assign(stems.size(), {});
  for (int i = 0; i < stems.size(); ++i) {
    list_->addItem(QString());
    update_text(i);
  }
  update_users();
  apply_filter();
  updating_ = false;
}

void TrainingList::set_row(int i, int count, const QSet<int>& classes, bool edited, bool reviewed,
                           const QStringList& users) {
  if (i < 0 || i >= static_cast<int>(rows_.size())) return;
  rows_[i] = {count, classes, edited, reviewed, users};
  update_text(i);
  for (const QString& u : users) {
    if (user_->findText(u) < 0) {
      update_users();
      break;
    }
  }
  list_->setRowHidden(i, !accepts(i));
}

// Everyone named on a frame, sorted, after "All users"; the chosen one stays chosen while it is listed
void TrainingList::update_users() {
  QStringList names;
  for (const Row& r : rows_) {
    for (const QString& u : r.users) {
      if (!names.contains(u)) names << u;
    }
  }
  names.sort(Qt::CaseInsensitive);
  names.prepend(kUserFilterAll);
  QStringList now;
  for (int i = 0; i < user_->count(); ++i) now << user_->itemText(i);
  if (now == names) return;
  const bool was = updating_;
  updating_ = true;
  user_->clear();
  user_->addItems(names);
  user_->setCurrentIndex(std::max(0, static_cast<int>(names.indexOf(user_choice_))));
  updating_ = was;
}

void TrainingList::set_progress(int reviewed, int edited, int total) {
  progress_->setText(QStringLiteral("Reviewed %1 / %2  •  edited %3").arg(reviewed).arg(total).arg(edited));
}

void TrainingList::set_current(int i) {
  updating_ = true;
  list_->setCurrentRow(i);
  if (QListWidgetItem* item = list_->item(i)) list_->scrollToItem(item);
  updating_ = false;
}

bool TrainingList::accepts(int i) const {
  if (i < 0 || i >= static_cast<int>(rows_.size())) return false;
  const Row& r = rows_[i];
  const QString user = user_->currentText();
  if (user != kUserFilterAll && !r.users.contains(user)) return false;
  const int f = filter_->currentData().toInt();
  switch (f) {
    case kAll: return true;
    case kEdited: return r.edited;
    case kUnedited: return !r.edited;
    case kReviewed: return r.reviewed;
    case kUnreviewed: return !r.reviewed;
    case kEmpty: return r.count == 0;
    default: return r.classes.contains(f);
  }
}

std::vector<int> TrainingList::visible() const {
  std::vector<int> out;
  for (int i = 0; i < static_cast<int>(rows_.size()); ++i) {
    if (accepts(i)) out.push_back(i);
  }
  return out;
}

void TrainingList::apply_filter() {
  for (int i = 0; i < list_->count(); ++i) list_->setRowHidden(i, !accepts(i));
}

void TrainingList::update_text(int i) {
  QListWidgetItem* item = list_->item(i);
  if (!item) return;
  const Row& r = rows_[i];
  item->setText(QStringLiteral("%1 %2 %3   (%4)")
                    .arg(r.reviewed ? QStringLiteral("✓") : QStringLiteral("  "),
                         r.edited ? QStringLiteral("✎") : QStringLiteral("  "), stems_[i])
                    .arg(r.count));
  QFont f = item->font();
  f.setBold(r.edited);
  item->setFont(f);
}

}  // namespace dr
