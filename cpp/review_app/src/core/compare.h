// AI vs human layer comparison: which human polygons are unchanged, modified, reclassified or added, and which
// AI polygons were deleted (drives the polygon styles in the Both / AI vs Human views). From DistressReview's qa.
#pragma once

#include "core/label_io.h"

#include <QHash>
#include <QString>

#include <vector>

namespace dr {

enum class EditStatus { Unchanged, Modified, Reclassified, Added, Deleted };

// 'unchanged', 'modified', ... (the keys used in review_status.json "edits")
QString edit_status_name(EditStatus s);

// IoU of two normalized polygons, by rasterizing their joint bounding box at `res` px.
double polygon_iou(const Points& a, const Points& b, int res = 256);

struct EditResult {
  QHash<qint64, EditStatus> status;  // by human polygon uid
  std::vector<int> deleted;          // AI polygon indices nobody claims
};

// Classify each human polygon and find deleted AI polygons. Uses each human polygon's `origin`
// when present (exact); reviewer-drawn polygons ('added'/'pasted'/'sam') are always ADDED; other
// polygons without an origin fall back to IoU matching against unclaimed AI polygons.
EditResult edit_status(const Polygons& ai, const Polygons& human, double iou_thr = 0.5);

}  // namespace dr
