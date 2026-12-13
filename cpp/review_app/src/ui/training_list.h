// Left dock in the training labels view (File › Open Training Labels Folder…): the folder's frames with their
// polygon count (✎ = saved this session) and a Show filter: all, edited, empty, or those with a given class.
#pragma once

#include <QSet>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <vector>

class QComboBox;
class QListWidget;

namespace dr {

class TrainingList : public QWidget {
  Q_OBJECT

 public:
  explicit TrainingList(QWidget* parent = nullptr);
  QComboBox* filter() const { return filter_; }
  QListWidget* list() const { return list_; }

  void set_frames(const QStringList& stems);  // every row empty, not edited; the filter is kept
  void set_row(int i, int count, const QSet<int>& classes, bool edited);
  void set_current(int i);                    // selects the row (no frame_activated)
  bool accepts(int i) const;                  // the frame passes the filter
  std::vector<int> visible() const;           // frames that pass the filter, in order

 signals:
  void frame_activated(int i);
  void filter_changed();

 private:
  struct Row {
    int count = 0;
    QSet<int> classes;
    bool edited = false;
  };
  void apply_filter();
  void update_text(int i);
  QComboBox* filter_;
  QListWidget* list_;
  QStringList stems_;
  std::vector<Row> rows_;
  bool updating_ = false;
};

}  // namespace dr
