// Images for slabs the reviewer created (split or merged by joint edits): the exported frame where the slab is
// most centred, with the frame's polygons and the slab's two joints drawn, like the pipeline's slab images.
#pragma once

#include "core/joints.h"
#include "core/label_io.h"
#include "core/project.h"

#include <QString>

#include <vector>

namespace dr {

// Of `video_frames`, the one where the slab's middle (between its two joints, at the centre column) is closest
// to the image centre. -1 when `video_frames` is empty.
int best_slab_frame(const Video& video, const JointSet& joints, const SlabDef& slab, const std::vector<int>& video_frames);

// Writes <video dir>/review/slabs/slab_<near>_<far>.jpg (dir = `video_dir`, defaults to the video's) and returns
// its path relative to the video folder. Throws std::runtime_error when the frame can't be read or written.
QString render_slab_image(const Video& video, const JointSet& joints, const SlabDef& slab, const Polygons& polygons,
                          int video_frame, const QString& video_dir = QString());

}  // namespace dr
