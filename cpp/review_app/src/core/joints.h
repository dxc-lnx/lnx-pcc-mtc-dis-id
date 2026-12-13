// Joint-based slabs, as pcc_core/joints.py computes them, plus the reviewer's joint edits.
// A slab is the span between two consecutive transverse joints (road order, nearest first). With no edits this
// reproduces the pipeline's slabs.csv exactly (frames and counts); the edits are:
//   deleted   joint keys removed (a false joint: its two slabs become one)
//   same      groups of joint keys that are one joint (tracks of one joint)
//   promoted  fragment track ids made into joints ("T<id>")
//   manual    joints drawn by the reviewer ("M<n>"), placed between their neighbouring joints
// Joint keys: AI joint "J<joint_id>", promoted fragment "T<track>", manual "M<n>". Frames are processed frames.
#pragma once

#include "core/label_io.h"
#include "core/project.h"

#include <QHash>
#include <QSet>
#include <QString>
#include <QStringList>

#include <map>
#include <optional>
#include <vector>

namespace dr {

// y of the line at x, extended beyond its ends (pcc_core.joints.line_y).
double line_y(const Line& line, double x);

// One joint from its detections (pcc_core.joints.Joint): per frame y = a*x + b (several detections on a frame
// averaged); interpolated between observed frames, extrapolated (degree-1 fit over the first/last 5 observed
// frames) outside them.
class TrackJoint {
 public:
  TrackJoint() = default;
  explicit TrackJoint(std::vector<JointObs> obs);
  const std::vector<JointObs>& obs() const { return obs_; }
  int first_frame() const { return fs_.front(); }
  int last_frame() const { return fs_.back(); }
  double y_at(int frame, double x) const;
  std::optional<Line> line_on(int frame) const;  // its detection on that frame (the first, if several)

 private:
  std::vector<JointObs> obs_;
  std::vector<int> fs_;
  std::vector<double> a_, b_;
  bool fit_ = false;
  double head_[4] = {}, tail_[4] = {};  // slope/intercept of a, then of b, against the frame
};

struct Keyframe {
  int frame;  // processed frame
  Line line;  // image px
};

struct ManualJoint {
  QString key;                 // "M<n>"
  std::vector<Keyframe> keys;  // keys[0]: where it was drawn; more are added by dragging it on other frames
};

struct JointEdits {
  QSet<QString> deleted;
  std::vector<QStringList> same;
  std::vector<int> promoted;
  std::vector<ManualJoint> manual;
  int next_manual = 1;
  // AI joints and fragments ("J<n>", "T<n>") placed by the reviewer on given frames (dragged with the Joint tool,
  // or from a Transverse_joint polygon): each replaces the detections of that frame
  std::map<QString, std::vector<Keyframe>> placed;
  bool operator==(const JointEdits& o) const;
};

class JointSet {
 public:
  JointSet(const Video& video, const JointEdits& edits);
  int size() const { return static_cast<int>(joints_.size()); }
  QString key(int i) const { return joints_[i].key; }
  QString kind(int i) const { return joints_[i].kind; }  // "ai" | "fragment" | "manual"
  // Positions from its own lines (AI and fragment detections, placed frames, or a drawn joint's 2+ keyframes):
  // first/last are where it was seen. Else a drawn joint with one keyframe, kept between its neighbours.
  bool tracked(int i) const { return joints_[i].track >= 0; }
  int anchor_frame(int i) const;  // a drawn joint with one keyframe: its frame; else -1
  double vmax() const { return vmax_; }  // how fast joints move down the image here (px per frame, 95th pct)
  int first_frame(int i) const { return joints_[i].first; }
  int last_frame(int i) const { return joints_[i].last; }
  double y_at(int i, int frame, double x) const;
  std::optional<Line> detected(int i, int frame) const;  // a detection (or a manual keyframe) on that frame
  int index_of(const QString& key) const;
  // The joint's usual left/right ends (median of its lines' ends), for drawing it where it isn't detected.
  std::pair<double, double> ends(int i) const;

 private:
  struct Manual {
    ManualJoint def;
    int near = -1, far = -1;  // neighbours (indices into track_) or -1
  };
  struct Entry {
    QString key, kind;
    int track = -1;   // index into track_
    int manual = -1;  // index into manual_
    int first = 0, last = 0;
  };
  double manual_y(const Manual& m, int frame, double x) const;
  std::vector<TrackJoint> track_;
  std::vector<Manual> manual_;
  std::vector<Entry> joints_;  // road order
  double cx_ = 320;
  double vmax_ = 15;
};

struct SlabDef {
  QString near, far;   // joint keys
  int entrance_frame;  // first frame the near joint is seen
  int exit_frame;      // last frame the far joint is seen
  QString key() const { return near + QLatin1Char('|') + far; }
};

std::vector<SlabDef> slabs_of(const JointSet& joints);

// Centre line of a Transverse_joint polygon (normalized points) in imgsz px, as pcc_core.joints.mask_center_line
// fits the detector's mask: least squares over the filled polygon's pixels. Nothing for an empty polygon.
std::optional<Line> polygon_center_line(const Points& normalized, int imgsz);

// The joint a Transverse_joint line on `frame` belongs to, or empty when it is a joint of its own: the nearest
// joint in view when close; above every joint in view, the next joint to come into view (if the line is above
// where that joint is first seen); below them all, the last joint passed (if below where it was last seen).
QString match_joint_polygon(const JointSet& joints, int frame, const Line& line);

// Per slab (same order as `slabs`): counted class name -> count, by the pipeline's rules (distress -> slab by
// bracketing majority, lane filter at the distress's height, tracks split at gaps, count_slab_distresses).
std::vector<QHash<QString, int>> auto_counts(const Video& video, const JointSet& joints,
                                             const std::vector<SlabDef>& slabs);

struct JointDraw {
  QString key;
  Line line;
  QString how;           // "detected" | "estimated" | "edge"
  bool on_slab = false;  // one of the selected slab's two joints
};

// Joint lines to draw on `frame` (pcc_core.joint_run.slab_joint_lines): every joint detected there; the slab's
// own joints when not ("edge": bottom row once passed, top row before seen; "estimated" in between); other
// joints only missed on this frame ("estimated"). Every line is extended to the lane edges.
std::vector<JointDraw> joint_lines(const Video& video, const JointSet& joints, const SlabDef* slab, int frame);

}  // namespace dr
