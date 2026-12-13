#include "ui/frame_scrubber.h"

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QSlider>
#include <QTimer>
#include <QToolButton>

#include <algorithm>
#include <cmath>

namespace dr {

FrameScrubber::FrameScrubber(QWidget* parent) : QWidget(parent) {
  prev_ = new QToolButton;
  prev_->setText(QStringLiteral("◀"));
  prev_->setToolTip(QStringLiteral("Previous frame (←)"));
  next_ = new QToolButton;
  next_->setText(QStringLiteral("▶"));
  next_->setToolTip(QStringLiteral("Next frame (→)"));
  play_ = new QToolButton;
  play_->setText(QStringLiteral("Play"));
  play_->setCheckable(true);
  play_->setToolTip(QStringLiteral("Play / pause the slab's frames (Space)"));
  slider_ = new QSlider(Qt::Horizontal);
  slider_->setRange(0, 0);
  label_ = new QLabel;
  label_->setMinimumWidth(220);
  speed_ = new QComboBox;
  for (double s : {0.5, 1.0, 2.0, 4.0}) speed_->addItem(QStringLiteral("%1×").arg(s), s);
  speed_->setCurrentIndex(1);
  speed_->setToolTip(QStringLiteral("Playback speed"));
  timer_ = new QTimer(this);
  auto* lay = new QHBoxLayout(this);
  lay->setContentsMargins(4, 2, 4, 2);
  for (QWidget* w : {static_cast<QWidget*>(prev_), static_cast<QWidget*>(next_), static_cast<QWidget*>(play_),
                     static_cast<QWidget*>(speed_)})
    lay->addWidget(w);
  lay->addWidget(slider_, 1);
  lay->addWidget(label_);
  connect(prev_, &QToolButton::clicked, this, [this] { step(-1); });
  connect(next_, &QToolButton::clicked, this, [this] { step(+1); });
  connect(slider_, &QSlider::valueChanged, this, [this](int v) { show_index(v, true); });
  connect(play_, &QToolButton::toggled, this, &FrameScrubber::set_playing);
  connect(speed_, &QComboBox::currentIndexChanged, this, [this](int) { set_playing(playing()); });
  connect(timer_, &QTimer::timeout, this, [this] {
    if (!step(+1)) set_playing(false);
  });
}

void FrameScrubber::set_frames(const std::vector<int>& frames, double fps, const QString& note,
                               const QStringList& names) {
  set_playing(false);
  frames_ = frames;
  names_ = names;
  fps_ = fps > 0 ? fps : 10;
  note_ = note;
  index_ = -1;
  slider_->blockSignals(true);
  slider_->setRange(0, std::max(0, static_cast<int>(frames_.size()) - 1));
  slider_->blockSignals(false);
  show_index(frames_.empty() ? -1 : 0, false);
}

int FrameScrubber::current() const { return index_ >= 0 ? frames_[index_] : -1; }

void FrameScrubber::set_current(int video_frame) {
  if (frames_.empty()) return;
  int best = 0;
  for (int i = 0; i < static_cast<int>(frames_.size()); ++i) {
    if (std::abs(frames_[i] - video_frame) < std::abs(frames_[best] - video_frame)) best = i;
  }
  show_index(best, true);
}

bool FrameScrubber::step(int direction) {
  const int i = index_ + direction;
  if (i < 0 || i >= static_cast<int>(frames_.size())) return false;
  show_index(i, true);
  return true;
}

void FrameScrubber::set_playing(bool on) {
  play_->blockSignals(true);
  play_->setChecked(on);
  play_->setText(on ? QStringLiteral("Pause") : QStringLiteral("Play"));
  play_->blockSignals(false);
  if (!on) {
    timer_->stop();
    return;
  }
  const double rate = fps_ * speed_->currentData().toDouble();
  timer_->start(std::max(10, static_cast<int>(std::lround(1000.0 / rate))));
}

bool FrameScrubber::playing() const { return timer_->isActive(); }

void FrameScrubber::show_index(int i, bool emit_change) {
  const bool changed = i != index_;
  index_ = i;
  slider_->blockSignals(true);
  slider_->setValue(std::max(0, i));
  slider_->blockSignals(false);
  prev_->setEnabled(i > 0);
  next_->setEnabled(i >= 0 && i + 1 < static_cast<int>(frames_.size()));
  if (i < 0) {
    label_->setText(note_.isEmpty() ? QStringLiteral("no frames") : note_);
  } else {
    const int f = frames_[i];
    label_->setText(QStringLiteral("%1  (%2 / %3)%4")
                        .arg(f >= 0 && f < static_cast<int>(names_.size()) ? names_[f] : QStringLiteral("frame %1").arg(f))
                        .arg(i + 1)
                        .arg(frames_.size())
                        .arg(note_.isEmpty() ? QString() : QStringLiteral("  ⚠ ") + note_));
  }
  label_->setToolTip(note_);
  if (changed && emit_change && i >= 0) emit frame_changed(frames_[i]);
}

}  // namespace dr
