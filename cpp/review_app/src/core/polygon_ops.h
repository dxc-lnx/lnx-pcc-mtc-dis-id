// Polygon tools on a frame's label polygons: Polygon Delete (cut a drawn region out of every polygon) and
// Merge (union overlapping same-class polygons). From DistressReview's patch_clean.
#pragma once

#include "core/label_io.h"

#include <QSet>
#include <QString>

namespace dr {

struct TrimResult {
  int trimmed = 0;  // polygons cut back (possibly split into several)
  int removed = 0;  // polygons that were entirely inside the region
  bool changed() const { return trimmed || removed; }
};

// Polygon Delete tool: remove the part of every polygon inside `region` (normalized points), except classes in
// `skip` and polygons whose uid is in `skip_uids` (hidden on the canvas). sx, sy = image px per normalized unit.
// Trimmed polygons are re-traced and may split (same cls/origin/source, new uid, user = `user`); a hole becomes
// a keyhole. Untouched polygons are kept exactly (same points and uid).
TrimResult polygon_delete(Polygons& polys, const Points& region, double sx, double sy, const QString& user,
                          const QSet<int>& skip = {}, const QSet<qint64>& skip_uids = {});

// Merge tool: among the polygons whose uid is in `uids`, every group with the same cls that overlaps or touches
// (shares an edge or a vertex; directly or through a chain: A-B and B-C make one group) becomes a single polygon,
// the union of the group (1 px seams between touching pieces filled). A gap keeps polygons apart. The merged polygon is a copy (new uid) of the group's first member
// that has an AI origin, else of its first member, and takes that member's place; holes become keyholes.
// Every other polygon is kept exactly (same points and uid).
struct MergeResult {
  int merged = 0;         // polygons absorbed into merged ones
  int groups = 0;         // merged polygons produced
  QSet<qint64> new_uids;  // uids of the merged polygons
  bool changed() const { return groups > 0; }
};
MergeResult merge_overlapping(Polygons& polys, const QSet<qint64>& uids, double sx, double sy);

// Clean Pieces: a Piece that Linear_cracking-L/M/H or Transverse_joint polygons divide into two or more significant
// parts (each at least 100 px^2 and 3% of the piece's area) is replaced by those parts, the cutters' area removed
// and smaller slivers dropped; each part is a copy (new uid, user = `user`) of the piece and takes its place in
// order. A piece the cutters only notch, hole or miss is kept exactly, as are all other polygons (the cutters too).
// Classes in `skip` and polygons whose uid is in `skip_uids` (hidden on the canvas) neither cut nor get cut.
struct PieceCleanResult {
  int divided = 0;        // pieces replaced by their parts
  int parts = 0;          // parts they were divided into
  QSet<qint64> new_uids;  // uids of the parts
  bool changed() const { return divided > 0; }
};
PieceCleanResult clean_pieces(Polygons& polys, double sx, double sy, const QString& user, const QSet<int>& skip = {},
                              const QSet<qint64>& skip_uids = {});

// Transverse_joint polygons whose uid is in `cutter_uids` remove their area from every Longitudinal_joint-Left /
// -Right polygon they overlap (beyond the 1 px edge band); a longitudinal joint they cross splits into its parts
// (each a copy with a new uid, user = `user`, in its place). Classes in `skip` and uids in `skip_uids` (hidden on
// the canvas) neither cut nor get cut. Every other polygon is kept exactly (same points and uid).
TrimResult cut_longitudinal_joints(Polygons& polys, const QSet<qint64>& cutter_uids, double sx, double sy,
                                   const QString& user, const QSet<int>& skip = {},
                                   const QSet<qint64>& skip_uids = {});

}  // namespace dr
