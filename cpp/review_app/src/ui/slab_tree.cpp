#include "ui/slab_tree.h"

#include <QBrush>
#include <QComboBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace dr {

namespace {

QString row_text(int i, const SlabRow& r, double long_ft) {
  QString mark = r.flagged ? QStringLiteral("⚑ ") : r.reviewed ? QStringLiteral("✓ ") : QStringLiteral("   ");
  QString len = std::isnan(r.length_ft) ? QString() : QStringLiteral("  ~%1 ft").arg(r.length_ft, 0, 'f', 0);
  if (!std::isnan(r.length_ft) && r.length_ft > long_ft) len += QStringLiteral(" ⚠");
  QString extra;
  if (r.changed && !r.reviewed) extra += QStringLiteral("  changed – recheck");
  if (r.adjusted) extra += QStringLiteral("  ✎");
  return QStringLiteral("%1slab %2   %3–%4%5%6").arg(mark).arg(i).arg(r.near, r.far, len, extra);
}

}  // namespace

SlabTree::SlabTree(QWidget* parent) : QWidget(parent) {
  filter_ = new QComboBox;
  filter_->addItems({kSlabFilterAll, kSlabFilterUnreviewed, kSlabFilterReviewed, kSlabFilterFlagged, kSlabFilterLong});
  filter_->setToolTip(QStringLiteral("Show only these slabs (Long: over the long-slab length in Settings)"));
  user_ = new QComboBox;
  user_->addItem(kUserFilterAll);
  user_->setToolTip(QStringLiteral("Show only the slabs this reviewer last marked reviewed, flagged or changed the "
                                   "counts of"));
  user_->setSizeAdjustPolicy(QComboBox::AdjustToContents);
  tree_ = new QTreeWidget;
  tree_->setHeaderHidden(true);
  tree_->setColumnCount(1);
  tree_->header()->setStretchLastSection(true);
  auto* top = new QHBoxLayout;
  top->addWidget(new QLabel(QStringLiteral("Show:")));
  top->addWidget(filter_, 1);
  top->addWidget(user_, 1);
  auto* lay = new QVBoxLayout(this);
  lay->setContentsMargins(2, 2, 2, 2);
  lay->addLayout(top);
  lay->addWidget(tree_, 1);
  connect(filter_, &QComboBox::currentIndexChanged, this, [this](int) { apply_filter(); });
  connect(user_, &QComboBox::currentIndexChanged, this, [this](int) {
    if (!updating_) apply_filter();
  });
  connect(tree_, &QTreeWidget::currentItemChanged, this, [this](QTreeWidgetItem* item, QTreeWidgetItem*) {
    if (updating_ || !item || !item->parent()) return;
    emit slab_activated(tree_->indexOfTopLevelItem(item->parent()), item->parent()->indexOfChild(item));
  });
}

void SlabTree::set_videos(const QStringList& names, const QStringList& errors) {
  updating_ = true;
  tree_->clear();
  rows_.assign(names.size(), {});
  update_users();
  for (int i = 0; i < names.size(); ++i) {
    auto* item = new QTreeWidgetItem(tree_, {names[i]});
    if (!errors.value(i).isEmpty()) {
      item->setText(0, names[i] + QStringLiteral("  (not reviewable)"));
      item->setToolTip(0, errors[i]);
      item->setForeground(0, QBrush(Qt::gray));
      item->setFlags(item->flags() & ~Qt::ItemIsSelectable);
    }
  }
  updating_ = false;
}

void SlabTree::set_slabs(int video, const std::vector<SlabRow>& rows) {
  QTreeWidgetItem* top = tree_->topLevelItem(video);
  if (!top) return;
  updating_ = true;
  const QTreeWidgetItem* cur = tree_->currentItem();
  const int cur_slab = cur && cur->parent() == top ? top->indexOfChild(const_cast<QTreeWidgetItem*>(cur)) : -1;
  rows_[video] = rows;
  while (top->childCount() > static_cast<int>(rows.size())) delete top->takeChild(top->childCount() - 1);
  while (top->childCount() < static_cast<int>(rows.size())) new QTreeWidgetItem(top);
  int reviewed = 0;
  for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
    top->child(i)->setText(0, row_text(i, rows[i], long_ft_));
    reviewed += rows[i].reviewed;
  }
  QString name = top->text(0).section(QStringLiteral("  "), 0, 0);
  top->setText(0, QStringLiteral("%1  %2/%3 reviewed").arg(name).arg(reviewed).arg(rows.size()));
  top->setExpanded(true);
  if (cur_slab >= 0 && cur_slab < top->childCount()) tree_->setCurrentItem(top->child(cur_slab));
  update_users();
  updating_ = false;
  apply_filter();
}

// The reviewers named on any slab, sorted, after "All users"; the chosen one stays chosen while it is listed
void SlabTree::update_users() {
  QStringList names;
  for (const auto& video : rows_) {
    for (const SlabRow& r : video) {
      if (!r.reviewer.isEmpty() && !names.contains(r.reviewer)) names << r.reviewer;
    }
  }
  names.sort(Qt::CaseInsensitive);
  names.prepend(kUserFilterAll);
  QStringList now;
  for (int i = 0; i < user_->count(); ++i) now << user_->itemText(i);
  if (now == names) return;
  const QString chosen = user_->currentText();
  const bool was = updating_;
  updating_ = true;
  user_->clear();
  user_->addItems(names);
  user_->setCurrentIndex(std::max(0, static_cast<int>(names.indexOf(chosen))));
  updating_ = was;
}

QTreeWidgetItem* SlabTree::slab_item(int video, int slab) const {
  QTreeWidgetItem* top = tree_->topLevelItem(video);
  return top && slab >= 0 && slab < top->childCount() ? top->child(slab) : nullptr;
}

void SlabTree::set_current(int video, int slab) {
  if (QTreeWidgetItem* it = slab_item(video, slab)) {
    updating_ = true;
    tree_->setCurrentItem(it);
    tree_->scrollToItem(it);
    updating_ = false;
  }
}

void SlabTree::set_long_threshold(double ft) {
  long_ft_ = ft;
  for (int v = 0; v < static_cast<int>(rows_.size()); ++v) set_slabs(v, rows_[v]);
}

bool SlabTree::accepts(int video, int slab) const {
  if (video < 0 || video >= static_cast<int>(rows_.size()) || slab < 0 || slab >= static_cast<int>(rows_[video].size()))
    return false;
  const SlabRow& r = rows_[video][slab];
  const QString user = user_->currentText();
  if (user != kUserFilterAll && r.reviewer != user) return false;
  const QString f = filter_->currentText();
  if (f == kSlabFilterUnreviewed) return !r.reviewed;
  if (f == kSlabFilterReviewed) return r.reviewed;
  if (f == kSlabFilterFlagged) return r.flagged;
  if (f == kSlabFilterLong) return !std::isnan(r.length_ft) && r.length_ft > long_ft_;
  return true;
}

void SlabTree::apply_filter() {
  for (int v = 0; v < tree_->topLevelItemCount(); ++v) {
    QTreeWidgetItem* top = tree_->topLevelItem(v);
    for (int s = 0; s < top->childCount(); ++s) top->child(s)->setHidden(!accepts(v, s));
  }
}

}  // namespace dr
