// Left dock: the project's videos and their slabs, with review status, a GPS length hint (⚠ over the long-slab
// threshold), per-video progress, a status filter and a reviewer filter. Videos that can't be reviewed are greyed with the reason.
#pragma once

#include <QString>
#include <QStringList>
#include <QWidget>

#include <vector>

class QComboBox;
class QTreeWidget;
class QTreeWidgetItem;

namespace dr {

struct SlabRow {
  QString near, far;          // joint keys
  double length_ft = 0;       // NaN without GPS
  bool reviewed = false, flagged = false, adjusted = false, changed = false;
  QString reviewer;           // who last marked it reviewed, flagged it or changed its counts ('' = nobody)
};

inline const QString kSlabFilterAll = QStringLiteral("All");
inline const QString kSlabFilterUnreviewed = QStringLiteral("Unreviewed");
inline const QString kSlabFilterReviewed = QStringLiteral("Reviewed");
inline const QString kSlabFilterFlagged = QStringLiteral("Flagged");
inline const QString kSlabFilterLong = QStringLiteral("Long");
inline const QString kUserFilterAll = QStringLiteral("All users");

class SlabTree : public QWidget {
  Q_OBJECT

 public:
  explicit SlabTree(QWidget* parent = nullptr);
  QTreeWidget* tree() const { return tree_; }

  // One entry per video; a non-empty error greys it out (tooltip = the error)
  void set_videos(const QStringList& names, const QStringList& errors);
  void set_slabs(int video, const std::vector<SlabRow>& rows);
  void set_current(int video, int slab);
  void set_long_threshold(double ft);
  bool accepts(int video, int slab) const;  // the slab passes both filters (Show and user)
  QComboBox* user_filter() const { return user_; }  // "All users", then every reviewer named on a slab

 signals:
  void slab_activated(int video, int slab);

 private:
  void apply_filter();
  void update_users();
  QTreeWidgetItem* slab_item(int video, int slab) const;
  QComboBox* filter_;
  QComboBox* user_;
  QTreeWidget* tree_;
  std::vector<std::vector<SlabRow>> rows_;
  double long_ft_ = 30;
  bool updating_ = false;
};

}  // namespace dr
