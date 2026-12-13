// Right dock: the selected slab — its two joints, GPS length, per-class counts (auto from the joints, then the
// reviewer's −/+), review status, and the joint edits (add / delete / same joint / restore fragment).
#pragma once

#include "core/joints.h"
#include "core/review_state.h"

#include <QHash>
#include <QList>
#include <QPair>
#include <QString>
#include <QWidget>

class QGridLayout;
class QLabel;
class QPushButton;
class QToolButton;

namespace dr {

// A drawn (manual) joint's keyframes: the frames where the reviewer placed it, as video frames
struct ManualKeys {
  QString key;
  int drawn = -1;      // where it was drawn (fixes its neighbours; not removable)
  QList<int> frames;   // sorted, drawn included
};

struct SlabPanelData {
  int index = -1;
  SlabDef slab;
  double length_ft = 0;                       // NaN without GPS
  QHash<QString, int> autos, finals;          // counted class -> count
  SlabStatus status;
  QStringList deletable;                      // the slab's joints
  QList<QPair<QString, QString>> same_options;  // (joint, neighbour) pairs that can be marked the same joint
  QList<int> fragments;                       // fragment tracks seen in the slab's frames
  QList<ManualKeys> keyframes;                // the slab's drawn joints
  bool editable = true;
};

class SlabPanel : public QWidget {
  Q_OBJECT

 public:
  explicit SlabPanel(QWidget* parent = nullptr);
  void set_data(const SlabPanelData& data);
  void clear();
  int auto_count(const QString& cls) const { return data_.autos.value(cls); }
  int shown_count(const QString& cls) const { return data_.finals.value(cls); }
  // "Added <class> – count it? [+1]" after the reviewer adds a polygon of a counted class
  void show_count_prompt(const QString& cls);
  bool prompt_visible() const;
  // The read-only divided-slab row, e.g. "Divided slab: M  (6 pieces; cracks L 0 · M 2 · H 0)"
  QString divided_text() const;

 signals:
  void adjust(const QString& cls, int delta);
  void add_joint();
  void delete_joint(const QString& key);
  void same_joint(const QString& a, const QString& b);
  void restore_fragment(int track);
  void go_to_frame(int video_frame);
  void remove_keyframe(const QString& key, int video_frame);
  void mark_reviewed();
  void flag();
  void reset_slab();

 private:
  SlabPanelData data_;
  QLabel *title_, *info_, *status_;
  QGridLayout* grid_;
  QHash<QString, QLabel*> value_, auto_;
  QLabel* divided_;
  QList<QToolButton*> count_buttons_;
  QPushButton *add_joint_, *reviewed_, *flag_, *reset_;
  QToolButton *delete_, *same_, *fragment_, *keyframes_;
  QWidget* prompt_;
  QLabel* prompt_text_;
  QPushButton* prompt_button_;
  QString prompt_cls_;
};

}  // namespace dr
