// A pcc_core video result folder (joints mode, --save-labels) as the review app reads it:
//   run.json             fps, frame stride, resolved thresholds
//   slabs.csv            the AI's slabs (one row per slab)
//   joints.csv           the AI's transverse joints; joint_frames.csv: every joint detection (fragments too)
//   distress_frames.csv  every distress detection; lane_frames.csv: longitudinal joint pieces per frame
//   gps.csv              GPS at every processed frame
//   labels/              exported frames (images/, labels/, data.yaml), every label_every-th processed frame
// The CSVs give video frames; the joint rules work in processed frames (video_frame / stride).
#pragma once

#include <QHash>
#include <QPair>
#include <QString>
#include <QStringList>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace dr {

struct RunInfo {
  double fps = 30;
  int stride = 1;
  int label_every = 1;
  int imgsz = 640;
  int min_num_frames_for_distress = 7;
  int similar_x_limit_px = 20;
  int similar_y_limit_px = 20;
  int max_distress_misses = 7;
  bool legacy_dedupe_y_bug = false;
};

struct Line {
  double xl = 0, yl = 0, xr = 0, yr = 0;
};

struct JointObs {
  int frame;  // processed frame
  int track_id;
  Line line;
};

struct DistressObs {
  int frame;  // processed frame
  int track_id;
  QString cls;
  double x, y;
};

struct LanePiece {  // a longitudinal joint piece: x = a*y + b for y in [y_min, y_max]
  double a, b, y_min, y_max;
};

struct LaneObs {
  std::vector<LanePiece> left, right;
  std::optional<double> left_x, right_x;  // innermost joint centroid x (fallback when a side has no piece)
};

struct CsvTable {
  QStringList columns;
  std::vector<QHash<QString, QString>> rows;
};

// Reads a CSV written by Python's csv module (no quoted fields). Throws std::runtime_error naming the path.
CsvTable read_csv(const QString& path);

struct Video {
  QString name, dir;
  RunInfo run;
  QStringList class_names;                // labels/data.yaml, by class id
  std::vector<int> frames;                // exported video frames (labels/images), sorted
  std::vector<JointObs> joint_obs;        // every transverse joint detection, fragments included
  QHash<QPair<int, int>, int> ai_joint_of;  // (processed frame, track id) -> AI joint id; absent = fragment
  int ai_joints = 0;
  std::vector<DistressObs> distress;
  QHash<int, LaneObs> lanes;                         // processed frame -> lane
  QHash<int, std::pair<double, double>> gps;         // video frame -> (lat, lon); absent = no GPS there
  CsvTable ai_slabs;                                 // slabs.csv

  QString stem(int video_frame) const;               // <name>_f000123
  QString image_path(int video_frame) const;
  QString ai_label_path(int video_frame) const;
  QString reviewed_label_path(int video_frame) const;
  QString review_dir() const;
  int processed(int video_frame) const { return video_frame / run.stride; }
  int video_frame(int processed_frame) const { return processed_frame * run.stride; }
};

// Throws std::runtime_error saying which file is missing and why.
std::unique_ptr<Video> load_video(const QString& dir);

struct ProjectEntry {
  QString dir;
  std::unique_ptr<Video> video;  // null when it can't be reviewed
  QString error;
};

// The exported frames (video frames) to show for a slab spanning video frames lo..hi: those in the range, or
// when there are none (a short slab, --label-every > 1) the nearest one (ties: the lower) and a `note` saying so.
std::vector<int> slab_frames(const std::vector<int>& frames, int lo, int hi, QString* note);

// Every subfolder of `root` with a slabs.csv (or `root` itself when it has one), sorted by name.
std::vector<ProjectEntry> open_project(const QString& root);

}  // namespace dr
