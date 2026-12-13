// Training labels: the frames whose polygons a reviewer corrected (review/labels_reviewed/<stem>.txt), with their
// 640x640 images, collected into one YOLO-seg dataset folder:
//   <out>/images/<video>_f<frame>.jpg   <out>/labels/<video>_f<frame>.txt   <out>/data.yaml (the 19 PCC classes)
#pragma once

#include "core/project.h"

#include <QString>
#include <QStringList>

#include <functional>
#include <vector>

namespace dr {

struct TrainingExport {
  int frames = 0;              // frames exported (image + label)
  int videos = 0;              // videos with at least one exported frame
  QStringList missing_images;  // reviewed label files skipped because their image is missing (paths)
  bool canceled = false;
};

// Every label file in each video's review/labels_reviewed/ (read from disk, so other reviewers' synced work is
// included), in video order then name order. Its image (labels/images/<stem>.jpg) and the label file are copied
// as they are; an empty label file (every polygon deleted) is kept as a frame with nothing on it. Files already in
// out_dir with the same name are replaced, others are kept. A stem seen twice gets "__<video folder>" added.
// progress(i, n) runs before each frame and returns true to cancel; frames copied so far stay and data.yaml is
// still written. Throws std::runtime_error when a file can't be copied or written.
TrainingExport export_training_labels(const std::vector<const Video*>& videos, const QString& out_dir,
                                      const std::function<bool(int, int)>& progress = {});

// The data.yaml text: relative paths (path: ., train/val: images) and the class names by id, as pcc_core writes it.
QString training_data_yaml();

}  // namespace dr
