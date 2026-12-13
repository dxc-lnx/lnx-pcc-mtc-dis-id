// Training labels: the frames whose polygons a reviewer corrected (<video>/review/labels_reviewed/<stem>.txt), with
// their 640x640 images (<video>/labels/images/<stem>.jpg), collected from a source folder (a video folder, a
// project, or a folder of projects) into one YOLO-seg dataset folder:
//   <out>/images/<stem>.jpg   <out>/labels/<stem>.txt   <out>/data.yaml (the 19 PCC classes)
#pragma once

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
// as a frame with nothing on it. Files already in out_dir with the same name are replaced, others are kept. A stem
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

}  // namespace dr
