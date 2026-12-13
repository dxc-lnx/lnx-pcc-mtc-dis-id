// Frame scrubber under the canvas: the selected slab's exported frames, with a slider, previous/next and
// play/pause at the exported frame rate (processed fps / label_every) times a speed factor.
#pragma once

#include <QString>
#include <QStringList>
#include <QWidget>

#include <vector>

class QComboBox;
class QLabel;
class QSlider;
class QTimer;
class QToolButton;

namespace dr {

class FrameScrubber : public QWidget {
  Q_OBJECT

 public:
  explicit FrameScrubber(QWidget* parent = nullptr);

  // Video frames to step through (sorted), the playback rate in frames per second, and a note shown instead
  // of the range when there is one (e.g. "no exported frame in this slab").
  // `names` (by frame value) are shown instead of "frame N" when given (the training labels view: frames are the
  // folder's indexes, names its stems).
  void set_frames(const std::vector<int>& frames, double fps, const QString& note = QString(),
                  const QStringList& names = QStringList());
  const std::vector<int>& frames() const { return frames_; }
  int current() const;  // video frame, -1 when empty
  void set_current(int video_frame);  // nearest frame of the list; emits frame_changed when it changes
  bool step(int direction);           // false at the ends
  void set_playing(bool playing);
  bool playing() const;

 signals:
  void frame_changed(int video_frame);

 private:
  void show_index(int i, bool emit_change);
  std::vector<int> frames_;
  int index_ = -1;
  double fps_ = 10;
  QString note_;
  QStringList names_;
  QToolButton *prev_, *next_, *play_;
  QSlider* slider_;
  QLabel* label_;
  QComboBox* speed_;
  QTimer* timer_;
};

}  // namespace dr
