// Training labels: the frames whose polygons a reviewer corrected (<video>/review/labels_reviewed/<stem>.txt), with
// their 640x640 images (<video>/labels/images/<stem>.jpg), collected from a source folder (a video folder, a
// project, or a folder of projects) into one YOLO-seg dataset folder:
//   <out>/images/<stem>.jpg   <out>/labels/<stem>.txt   <out>/data.yaml (the 19 PCC classes)
#pragma once

#include <QHash>
#include <QString>
#include <QStringList>

#include <functional>

namespace dr {

// Video folders with review/labels_reviewed/: `root` itself, else any folder below it, at any depth (a video
// folder is not searched further). Hidden folders, folder links and labels/, images/, slabs/ and review/ are
// skipped. Sorted by path.
QStringList find_reviewed_video_dirs(const QString& root);

struct TrainingSource {
  int frames = 0;              // frames that would be exported (label file with its image)
  int videos = 0;              // videos with at least one of them
  QStringList missing_images;  // label files whose image is missing (they would be skipped)
};

// What export_training_labels(root, ...) would copy, without copying.
TrainingSource scan_training_source(const QString& root);

struct TrainingExport {
  int frames = 0;              // frames exported (image + label)
  int videos = 0;              // videos with at least one exported frame
  QStringList missing_images;  // reviewed label files skipped because their image is missing (paths)
  bool canceled = false;
};

// Every label file in the reviewed video folders under `root` (find_reviewed_video_dirs), in path order then name
// order. Its image and the label file are copied as they are; an empty label file (every polygon deleted) is kept
// as a frame with nothing on it. Files already in out_dir with the same name are replaced, others are kept; a
// replaced label that differed loses its marks in out_dir/training_review.json (TrainingReview). A stem
// seen twice (the same video in two projects) gets "__<project folder>" added (then "__2", "__3", ...). progress(i, n) runs before each frame
// and returns true to cancel; frames copied so far stay and data.yaml is still written. Throws std::runtime_error
// when a file can't be copied or written.
TrainingExport export_training_labels(const QString& root, const QString& out_dir,
                                      const std::function<bool(int, int)>& progress = {});

// The data.yaml text: relative paths (path: ., train/val: images) and the class names by id, as pcc_core writes it.
QString training_data_yaml();

// Label files in out_dir/labels/ that export_training_labels(root, out_dir) would replace and whose bytes differ
// from the project's label (most likely corrected in the training folder). Paths, in export order.
QStringList changed_export_targets(const QString& root, const QString& out_dir);

// A training labels folder (an export) opened for review (File › Open Training Labels Folder…). Its frames are the
// images; a frame without a label file has no polygons, and saving it creates the file.
struct TrainingSet {
  QString dir;                 // absolute
  QStringList stems;           // images/*.jpg, sorted
  QStringList missing_images;  // labels/*.txt without their image (not shown)
  QString image_path(const QString& stem) const;
  QString label_path(const QString& stem) const;
};

// `dir` may also be its images/ or labels/ folder (then its parent is used). Throws std::runtime_error when there is
// no images/ folder.
TrainingSet load_training_set(const QString& dir);

// Per-frame marks of a training labels folder, kept in <dir>/training_review.json:
//   {"frames": {"<stem>": {"edited_by", "edited_at", "reviewed_by", "reviewed_at"}}}
// Saving an edit marks a frame edited and reviewed; Mark Frame Reviewed marks it reviewed. Every change reads the file
// again and replaces only that frame's entry, so two reviewers on one folder keep each other's marks.
class TrainingReview {
 public:
  explicit TrainingReview(const QString& dir);  // a missing file: nothing marked
  QString path() const;
  bool edited(const QString& stem) const;
  bool reviewed(const QString& stem) const;
  QString describe(const QString& stem) const;  // "edited by Ann 2026-12-14 10:30", "reviewed by …" or ''
  QStringList users(const QString& stem) const;  // who edited it, then who reviewed it (once each)
  int edited_count() const;
  int reviewed_count() const;
  // These write the file; throw std::runtime_error when it can't be written
  void mark_edited(const QString& stem, const QString& who);
  void mark_reviewed(const QString& stem, const QString& who);
  void forget(const QStringList& stems);

 private:
  struct Mark {
    QString edited_by, edited_at, reviewed_by, reviewed_at;
  };
  void load();
  void change(const std::function<void(QHash<QString, Mark>&)>& apply);
  QString dir_;
  QHash<QString, Mark> marks_;
};

}  // namespace dr
