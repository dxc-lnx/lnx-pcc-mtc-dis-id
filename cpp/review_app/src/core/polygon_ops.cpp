#include "core/polygon_ops.h"

#include "core/geometry.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <optional>

namespace dr {

namespace {

constexpr int kMinOverlapPx = 5;     // smaller overlaps (past the 1 px edge band) are left alone
constexpr double kTraceEpsPx = 1.0;  // approxPolyDP tolerance for re-traced outlines
constexpr double kMinPieceArea = 4;  // px^2; smaller pieces are dropped

cv::Rect pixel_bounds(const Points& pts, double sx, double sy) {
  double x0 = pts[0].x, x1 = x0, y0 = pts[0].y, y1 = y0;
  for (const auto& p : pts) {
    x0 = std::min(x0, p.x), x1 = std::max(x1, p.x);
    y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
  }
  const int l = static_cast<int>(std::floor(x0 * sx)) - 2, t = static_cast<int>(std::floor(y0 * sy)) - 2;
  const int r = static_cast<int>(std::ceil(x1 * sx)) + 3, b = static_cast<int>(std::ceil(y1 * sy)) + 3;
  return {l, t, r - l, b - t};
}

// `p` minus `cutters`. nullopt when they don't overlap (p stays as it is); otherwise the remaining pieces,
// empty when nothing is left.
std::optional<std::vector<Points>> cut(const Polygon& p, const std::vector<const Points*>& cutters, double sx,
                                       double sy) {
  if (p.pts.size() < 3) return std::nullopt;
  const cv::Rect roi = pixel_bounds(p.pts, sx, sy);
  bool any = false;
  for (const Points* c : cutters) any = any || (c->size() >= 3 && (pixel_bounds(*c, sx, sy) & roi).area() > 0);
  if (!any) return std::nullopt;

  cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8U), cutter = mask.clone();
  fill_points(mask, p.pts, sx, sy, roi.tl(), 255);
  for (const Points* c : cutters) fill_points(cutter, *c, sx, sy, roi.tl(), 255);
  // Both sides of a shared edge rasterize the boundary pixels, so measure against the cutters shrunk by 1 px
  cv::Mat core;
  cv::erode(cutter, core, cv::Mat::ones(3, 3, CV_8U));
  if (cv::countNonZero(mask & core) < kMinOverlapPx) return std::nullopt;
  mask.setTo(0, cutter);

  const auto to_norm = [&](cv::Point q) { return cv::Point2d((q.x + roi.x) / sx, (q.y + roi.y) / sy); };
  return mask_to_rings(mask, kTraceEpsPx, kMinPieceArea, to_norm);
}

// Replace each polygon by its pieces (nullopt = keep as is); pieces get a new uid and `user`.
TrimResult apply_pieces(Polygons& polys, std::vector<std::optional<std::vector<Points>>>& pieces,
                              const QString& user) {
  TrimResult res;
  Polygons out;
  out.reserve(polys.size());
  for (size_t i = 0; i < polys.size(); ++i) {
    if (!pieces[i]) {
      out.push_back(std::move(polys[i]));
      continue;
    }
    if (pieces[i]->empty()) {
      ++res.removed;
      continue;
    }
    ++res.trimmed;
    for (auto& pts : *pieces[i]) {
      Polygon q = polys[i].copy();
      q.pts = std::move(pts);
      q.user = user;
      out.push_back(std::move(q));
    }
  }
  polys = std::move(out);
  return res;
}

}  // namespace

TrimResult polygon_delete(Polygons& polys, const Points& region, double sx, double sy, const QString& user,
                                const QSet<int>& skip, const QSet<qint64>& skip_uids) {
  std::vector<std::optional<std::vector<Points>>> pieces(polys.size());
  if (region.size() >= 3) {
    for (size_t i = 0; i < polys.size(); ++i) {
      if (skip.contains(polys[i].cls) || skip_uids.contains(polys[i].uid)) continue;
      pieces[i] = cut(polys[i], {&region}, sx, sy);
    }
  }
  return apply_pieces(polys, pieces, user);
}

namespace {

// Overlapping or touching: the two rasterized polygons share a pixel or have neighbouring pixels (a shared edge
// or vertex, allowing for rounding). An empty pixel between them everywhere keeps them apart.
bool touches(const Points& a, const Points& b, double sx, double sy) {
  cv::Rect ra = pixel_bounds(a, sx, sy);
  ra = {ra.x - 1, ra.y - 1, ra.width + 2, ra.height + 2};
  const cv::Rect roi = ra & pixel_bounds(b, sx, sy);
  if (roi.area() <= 0) return false;
  cv::Mat ma = cv::Mat::zeros(roi.size(), CV_8U), mb = ma.clone();
  fill_points(ma, a, sx, sy, roi.tl(), 255);
  fill_points(mb, b, sx, sy, roi.tl(), 255);
  cv::dilate(ma, ma, cv::Mat::ones(3, 3, CV_8U));
  return cv::countNonZero(ma & mb) > 0;
}

}  // namespace

MergeResult merge_overlapping(Polygons& polys, const QSet<qint64>& uids, double sx, double sy) {
  MergeResult res;
  std::vector<size_t> cand;
  for (size_t i = 0; i < polys.size(); ++i) {
    if (uids.contains(polys[i].uid) && polys[i].pts.size() >= 3) cand.push_back(i);
  }
  // Union-find over the overlapping same-class pairs
  std::vector<size_t> parent(cand.size());
  std::iota(parent.begin(), parent.end(), 0);
  const std::function<size_t(size_t)> find = [&](size_t x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
  for (size_t a = 0; a < cand.size(); ++a) {
    for (size_t b = a + 1; b < cand.size(); ++b) {
      const Polygon &p = polys[cand[a]], &q = polys[cand[b]];
      if (p.cls != q.cls || find(a) == find(b)) continue;
      if (touches(p.pts, q.pts, sx, sy)) parent[find(b)] = find(a);  // root = the group's first member
    }
  }
  std::vector<std::vector<size_t>> groups(cand.size());  // by root; members in `polys` order
  for (size_t a = 0; a < cand.size(); ++a) groups[find(a)].push_back(cand[a]);

  std::vector<std::optional<Polygon>> replace(polys.size());  // at the kept member's index
  std::vector<bool> drop(polys.size(), false);
  for (const auto& g : groups) {
    if (g.size() < 2) continue;
    cv::Rect roi = pixel_bounds(polys[g[0]].pts, sx, sy);
    for (size_t i : g) roi |= pixel_bounds(polys[i].pts, sx, sy);
    cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8U);
    for (size_t i : g) fill_points(mask, polys[i].pts, sx, sy, roi.tl(), 255);
    const auto to_norm = [&](cv::Point q) { return cv::Point2d((q.x + roi.x) / sx, (q.y + roi.y) / sy); };
    std::vector<Points> rings = mask_to_rings(mask, kTraceEpsPx, kMinPieceArea, to_norm);
    if (rings.size() != 1) {
      // touching pieces may meet only diagonally or along a hairline: close those seams, then trace again
      cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U));
      rings = mask_to_rings(mask, kTraceEpsPx, kMinPieceArea, to_norm);
    }
    if (rings.size() != 1) continue;  // not expected for a touching group: leave it alone
    size_t keep = g[0];
    for (size_t i : g) {
      if (polys[i].origin) {
        keep = i;
        break;
      }
    }
    Polygon merged = polys[keep].copy();
    merged.pts = std::move(rings[0]);
    res.new_uids.insert(merged.uid);
    for (size_t i : g) drop[i] = true;
    replace[keep] = std::move(merged);
    res.merged += static_cast<int>(g.size());
    ++res.groups;
  }
  if (!res.changed()) return res;
  Polygons out;
  out.reserve(polys.size());
  for (size_t i = 0; i < polys.size(); ++i) {
    if (replace[i]) {
      out.push_back(std::move(*replace[i]));
    } else if (!drop[i]) {
      out.push_back(std::move(polys[i]));
    }
  }
  polys = std::move(out);
  return res;
}

}  // namespace dr
