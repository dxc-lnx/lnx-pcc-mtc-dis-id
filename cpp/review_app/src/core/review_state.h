// The reviewer's work on one video, in <video>/review/ (the AI's files are never modified):
//   review_status.json   {"version": 1, "slabs": {"<near>|<far>": {status, flagged, comment, reviewer, time,
//                         adjust: {class: delta}}}, "frames_edited": [video frames]}
//   joints_reviewed.json {"version": 1, "deleted": [...], "same": [[...]], "promoted": [track ids],
//                         "manual": [{"key", "keys": [{"frame", "xl", "yl", "xr", "yr"}]}], "next_manual": n,
//                         "log": [{"time", "reviewer", "what"}]}   (frames are video frames on disk)
//   slabs_reviewed.csv   the reviewed slabs, the columns and formats of slabs.csv (plus Divided_slab-H/L/M when an
//                        older slabs.csv lacks them)
// Saving re-reads review_status.json and merges per slab key, so another writer's entries are kept.
#pragma once

#include "core/joints.h"
#include "core/project.h"

#include <QHash>
#include <QJsonArray>
#include <QSet>
#include <QString>

#include <vector>

namespace dr {

struct SlabStatus {
  QString status = QStringLiteral("unreviewed");  // "unreviewed" | "reviewed"
  bool flagged = false;
  QString comment, reviewer, time;
};

struct LogEntry {
  QString time, reviewer, what;
};

class ReviewState {
 public:
  // stride: video frames per processed frame (keyframes are processed frames in memory, video frames on disk)
  explicit ReviewState(const QString& video_dir, int stride = 1);

  JointEdits edits() const { return edits_; }
  QHash<QString, int> adjustments(const QString& slab_key) const;
  SlabStatus status(const QString& slab_key) const;
  QSet<int> edited_frames() const { return frames_; }
  const std::vector<LogEntry>& log() const { return log_; }
  QString status_path() const;
  bool empty() const;  // nothing reviewed, adjusted, edited or flagged yet
  bool modified() const { return modified_; }  // changed since loaded or saved
  QString joints_path() const;

  // New joint edits; slabs whose key is not in `live_slab_keys` lose their status and adjustments (logged).
  void set_edits(const JointEdits& edits, const QSet<QString>& live_slab_keys, const QString& reviewer);
  // Adds `delta` to the slab's adjustment for `cls`, keeping auto_count + adjustment >= 0.
  void adjust(const QString& slab_key, const QString& cls, int delta, int auto_count, const QString& reviewer);
  void reset_adjustments(const QString& slab_key);
  void set_status(const QString& slab_key, const SlabStatus& status);
  void note_frame_edited(int video_frame);
  // Writes both files (atomic). Throws std::runtime_error when a file can't be written.
  void save();

 private:
  struct Slab {
    SlabStatus status;
    QHash<QString, int> adjust;
  };
  void load();
  void add_log(const QString& reviewer, const QString& what);
  QString dir_;
  int stride_;
  JointEdits edits_;
  std::vector<LogEntry> log_;
  QHash<QString, Slab> slabs_;
  QSet<QString> dirty_, dropped_;  // slab keys changed / removed since loading
  QSet<int> frames_;
  bool modified_ = false;
  QHash<QString, Slab> dropped_slabs_;  // review of slabs a joint edit removed (restored if they come back)
};

// Another reviewer (or this reviewer on another computer) has the video open: a fresh presence file in
// <video>/review/review_presence. `who` gets their name.
bool is_locked_by_other(const QString& video_dir, const QString& reviewer, QString* who);

// GPS distance in feet between where the slab's near and far joints were last seen (car positions); NaN
// without GPS. A rough slab length: those two moments are one slab length apart.
double slab_length_ft(const Video& video, const JointSet& joints, const SlabDef& slab);

// slabs_reviewed.csv: one row per slab (slab_id = its index), the columns and number formats of slabs.csv,
// counts = auto + adjustment; Divided_slab-H/L/M from the final counts (inserted after Corner_break-M when the
// AI's slabs.csv predates them); a shattered slab (Divided_slab-M/H) writes 0 for every other count but Piece
// (shattered_counts). overlay_image: the AI slab's image when the slab is an AI slab (J<k>|J<k+1>),
// else new_images[slab key] (relative to the video folder), else empty.
void write_slabs_reviewed(const Video& video, const JointSet& joints, const std::vector<SlabDef>& slabs,
                          const std::vector<QHash<QString, int>>& auto_counts, const ReviewState& state,
                          const QHash<QString, QString>& new_images, const QString& path);

// The final count of each counted class for one slab (auto + adjustment, never below 0), and the Divided_slab-H/L/M
// columns from those counts (1 for the slab's divided_level, else 0).
QHash<QString, int> final_counts(const QHash<QString, int>& auto_count, const QHash<QString, int>& adjustment);

}  // namespace dr
