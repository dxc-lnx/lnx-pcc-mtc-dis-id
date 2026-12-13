#include "core/joints.h"

#include "core/classes.h"
#include "core/geometry.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace dr {

namespace {

constexpr int kExtrapFrames = 5;  // observed frames used for the slope when extrapolating (joints.py)
constexpr double kMinPiecePx = 10;  // joints.py _MIN_PIECE_PX: margin when matching lane pieces to a height

// numpy.polyfit(x, y, 1) as plain least squares: (slope, intercept)
std::pair<double, double> fit_line(const std::vector<int>& x, const std::vector<double>& y, size_t from, size_t to) {
  const double n = static_cast<double>(to - from);
  double xm = 0, ym = 0;
  for (size_t i = from; i < to; ++i) xm += x[i], ym += y[i];
  xm /= n, ym /= n;
  double sxy = 0, sxx = 0;
  for (size_t i = from; i < to; ++i) {
    sxy += (x[i] - xm) * (y[i] - ym);
    sxx += (x[i] - xm) * (x[i] - xm);
  }
  const double a = sxx > 0 ? sxy / sxx : 0.0;
  return {a, ym - a * xm};
}

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// joints.py edge_at: the lane-edge piece to use at height y
std::optional<std::pair<double, double>> edge_at(const std::vector<LanePiece>& pieces, double y, bool left) {
  if (pieces.empty()) return std::nullopt;
  const LanePiece* best = nullptr;
  for (const LanePiece& p : pieces) {
    if (p.y_min - kMinPiecePx <= y && y <= p.y_max + kMinPiecePx) {
      const double x = p.a * y + p.b;
      if (!best || (left ? x > best->a * y + best->b : x < best->a * y + best->b)) best = &p;
    }
  }
  if (!best) {
    double bd = 0;
    for (const LanePiece& p : pieces) {
      const double d = std::min(std::fabs(y - p.y_min), std::fabs(y - p.y_max));
      if (!best || d < bd) best = &p, bd = d;
    }
  }
  return std::make_pair(best->a, best->b);
}

// joints.py lane_bounds: x of the lane's left and right edges at height y
std::pair<std::optional<double>, std::optional<double>> lane_bounds(const LaneObs* lane, double y) {
  if (!lane) return {};
  std::optional<double> lo = lane->left_x, hi = lane->right_x;
  if (auto e = edge_at(lane->left, y, true)) lo = e->first * y + e->second;
  if (auto e = edge_at(lane->right, y, false)) hi = e->first * y + e->second;
  return {lo, hi};
}

// joints.py extend_to_lane
Line extend_to_lane(const Line& line, const LaneObs* lane) {
  if (!lane) return line;
  const double ymid = (line.yl + line.yr) / 2;
  const auto le = edge_at(lane->left, ymid, true), re = edge_at(lane->right, ymid, false);
  const double m = line.xr - line.xl >= 1 ? (line.yr - line.yl) / (line.xr - line.xl) : 0.0;
  const double c = (line.yl + line.yr) / 2 - m * (line.xl + line.xr) / 2;
  const auto meet = [&](const std::optional<std::pair<double, double>>& e, double x0) {
    if (!e || std::fabs(1 - e->first * m) < 1e-6) return x0;
    return (e->first * c + e->second) / (1 - e->first * m);
  };
  const double nl = meet(le, line.xl), nr = meet(re, line.xr);
  if (nl >= nr) return line;
  return {nl, m * nl + c, nr, m * nr + c};
}

int key_rank(const QString& key) {  // J before T before M, then by number
  const int kind = key.startsWith(u'J') ? 0 : key.startsWith(u'T') ? 1 : 2;
  return kind * 10000000 + key.mid(1).toInt();
}

}  // namespace

double line_y(const Line& l, double x) {
  if (l.xr - l.xl < 1) return (l.yl + l.yr) / 2;
  return l.yl + (l.yr - l.yl) * (x - l.xl) / (l.xr - l.xl);
}

bool JointEdits::operator==(const JointEdits& o) const {
  const auto same_keys = [](const std::vector<Keyframe>& a, const std::vector<Keyframe>& b) {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); ++k) {
      const Line &p = a[k].line, &q = b[k].line;
      if (a[k].frame != b[k].frame || p.xl != q.xl || p.yl != q.yl || p.xr != q.xr || p.yr != q.yr) return false;
    }
    return true;
  };
  if (deleted != o.deleted || same != o.same || promoted != o.promoted || next_manual != o.next_manual ||
      manual.size() != o.manual.size() || placed.size() != o.placed.size())
    return false;
  for (size_t i = 0; i < manual.size(); ++i) {
    if (manual[i].key != o.manual[i].key || !same_keys(manual[i].keys, o.manual[i].keys)) return false;
  }
  for (auto a = placed.begin(), b = o.placed.begin(); a != placed.end(); ++a, ++b) {
    if (a->first != b->first || !same_keys(a->second, b->second)) return false;
  }
  return true;
}

// ---- TrackJoint ----------------------------------------------------------------------------------------------

TrackJoint::TrackJoint(std::vector<JointObs> obs) : obs_(std::move(obs)) {
  std::map<int, std::pair<std::vector<double>, std::vector<double>>> by_frame;
  for (const JointObs& o : obs_) {
    const Line& l = o.line;
    double a = 0, b = (l.yl + l.yr) / 2;
    if (l.xr - l.xl >= 1) {
      a = (l.yr - l.yl) / (l.xr - l.xl);
      b = l.yl - (l.yr - l.yl) / (l.xr - l.xl) * l.xl;
    }
    by_frame[o.frame].first.push_back(a);
    by_frame[o.frame].second.push_back(b);
  }
  for (const auto& [f, ab] : by_frame) {
    double sa = 0, sb = 0;
    for (double v : ab.first) sa += v;
    for (double v : ab.second) sb += v;
    fs_.push_back(f);
    a_.push_back(sa / ab.first.size());
    b_.push_back(sb / ab.second.size());
  }
  if (fs_.size() > 1) {
    fit_ = true;
    const size_t n = fs_.size(), k = std::min<size_t>(kExtrapFrames, n);
    auto [ha, hia] = fit_line(fs_, a_, 0, k);
    auto [hb, hib] = fit_line(fs_, b_, 0, k);
    auto [ta, tia] = fit_line(fs_, a_, n - k, n);
    auto [tb, tib] = fit_line(fs_, b_, n - k, n);
    head_[0] = ha, head_[1] = hia, head_[2] = hb, head_[3] = hib;
    tail_[0] = ta, tail_[1] = tia, tail_[2] = tb, tail_[3] = tib;
  }
}

double TrackJoint::y_at(int frame, double x) const {
  if (!fit_) return a_[0] * x + b_[0];
  if (frame < fs_.front() || frame > fs_.back()) {
    const double* f = frame < fs_.front() ? head_ : tail_;
    return (f[0] * frame + f[1]) * x + f[2] * frame + f[3];
  }
  const size_t i = std::lower_bound(fs_.begin(), fs_.end(), frame) - fs_.begin();
  if (fs_[i] == frame) return a_[i] * x + b_[i];
  const double t = static_cast<double>(frame - fs_[i - 1]) / (fs_[i] - fs_[i - 1]);
  return ((1 - t) * a_[i - 1] + t * a_[i]) * x + (1 - t) * b_[i - 1] + t * b_[i];
}

std::optional<Line> TrackJoint::line_on(int frame) const {
  for (const JointObs& o : obs_) {
    if (o.frame == frame) return o.line;
  }
  return std::nullopt;
}

// ---- JointSet ------------------------------------------------------------------------------------------------

JointSet::JointSet(const Video& v, const JointEdits& e) : cx_(v.run.imgsz / 2.0) {
  // AI joints and promoted fragments, by key
  std::map<QString, std::vector<JointObs>> obs;
  std::map<QString, QString> kind;
  for (const JointObs& o : v.joint_obs) {
    const auto it = v.ai_joint_of.constFind({o.frame, o.track_id});
    if (it != v.ai_joint_of.constEnd()) {
      const QString key = QStringLiteral("J%1").arg(*it);
      obs[key].push_back(o);
      kind[key] = QStringLiteral("ai");
    } else if (std::find(e.promoted.begin(), e.promoted.end(), o.track_id) != e.promoted.end()) {
      const QString key = QStringLiteral("T%1").arg(o.track_id);
      obs[key].push_back(o);
      kind[key] = QStringLiteral("fragment");
    }
  }
  // same-joint groups: the group takes its first key (J before T, then by number)
  for (QStringList group : e.same) {
    group.erase(std::remove_if(group.begin(), group.end(), [&](const QString& k) { return !obs.count(k); }),
                group.end());
    if (group.size() < 2) continue;
    std::sort(group.begin(), group.end(), [](const QString& a, const QString& b) { return key_rank(a) < key_rank(b); });
    auto& into = obs[group[0]];
    for (int i = 1; i < group.size(); ++i) {
      into.insert(into.end(), obs[group[i]].begin(), obs[group[i]].end());
      obs.erase(group[i]);
    }
    std::stable_sort(into.begin(), into.end(), [](const JointObs& a, const JointObs& b) {
      return a.frame != b.frame ? a.frame < b.frame : a.track_id < b.track_id;
    });
  }
  for (const QString& k : e.deleted) obs.erase(k);
  // the reviewer's lines replace the detections of their frames (a key merged into a same-joint group: the group)
  for (const auto& [key, frames] : e.placed) {
    if (e.deleted.contains(key)) continue;
    auto it = obs.find(key);
    for (const QStringList& g : e.same) {
      if (it != obs.end() || !g.contains(key)) continue;
      for (const QString& k : g) {
        if ((it = obs.find(k)) != obs.end()) break;
      }
    }
    if (it == obs.end() || it->second.empty()) continue;
    auto& list = it->second;
    const int track_id = list.front().track_id;
    for (const Keyframe& k : frames) {
      list.erase(std::remove_if(list.begin(), list.end(), [&](const JointObs& o) { return o.frame == k.frame; }),
                 list.end());
      list.push_back({k.frame, track_id, k.line});
    }
    std::stable_sort(list.begin(), list.end(), [](const JointObs& a, const JointObs& b) { return a.frame < b.frame; });
  }

  // drawn joints with 2+ keyframes: tracked from their keyframes like an AI joint from its detections
  for (const ManualJoint& mj : e.manual) {
    if (mj.keys.size() < 2 || e.deleted.contains(mj.key)) continue;
    auto& list = obs[mj.key];
    for (const Keyframe& k : mj.keys) list.push_back({k.frame, -1, k.line});
    std::stable_sort(list.begin(), list.end(), [](const JointObs& a, const JointObs& b) { return a.frame < b.frame; });
    kind[mj.key] = QStringLiteral("manual");
  }

  std::vector<Entry> tracks;
  for (auto& [key, list] : obs) {
    Entry en;
    en.key = key;
    en.kind = kind[key];
    en.track = static_cast<int>(track_.size());
    track_.emplace_back(std::move(list));
    en.first = track_.back().first_frame();
    en.last = track_.back().last_frame();
    tracks.push_back(en);
  }
  // road order, as build_joints: last seen frame, then lower in the image first; AI ids break exact ties
  std::vector<Entry> drawn;  // tracked drawn joints: they end where the reviewer stopped, not at the image bottom
  for (auto it = tracks.begin(); it != tracks.end();) {
    if (it->kind == QStringLiteral("manual")) {
      drawn.push_back(*it);
      it = tracks.erase(it);
    } else {
      ++it;
    }
  }
  std::sort(tracks.begin(), tracks.end(), [&](const Entry& a, const Entry& b) {
    if (a.last != b.last) return a.last < b.last;
    const double ya = track_[a.track].y_at(a.last, cx_), yb = track_[b.track].y_at(b.last, cx_);
    if (ya != yb) return ya > yb;
    return key_rank(a.key) < key_rank(b.key);
  });
  // each after every joint nearer than it: lower in the image on a frame both were seen, else seen before it
  std::sort(drawn.begin(), drawn.end(), [](const Entry& a, const Entry& b) { return a.first < b.first; });
  const auto nearer = [&](const Entry& t, const Entry& m) {
    const int lo = std::max(t.first, m.first), hi = std::min(t.last, m.last);
    if (lo > hi) return t.last < m.first;  // no frame in common: the one seen first
    const int f = (lo + hi) / 2;
    return track_[t.track].y_at(f, cx_) > track_[m.track].y_at(f, cx_);
  };
  for (const Entry& m : drawn) {
    size_t at = 0;
    for (size_t k = 0; k < tracks.size(); ++k) {
      if (nearer(tracks[k], m)) at = k + 1;
    }
    tracks.insert(tracks.begin() + static_cast<std::ptrdiff_t>(at), m);
  }

  // manual joints, between the nearest track joints below and above them where they were drawn
  int last_frame = 0;
  for (const JointObs& o : v.joint_obs) last_frame = std::max(last_frame, o.frame);
  for (const DistressObs& d : v.distress) last_frame = std::max(last_frame, d.frame);
  struct Placed {
    int after;  // index in `tracks` it follows (-1: before all)
    double y;
    Entry entry;
  };
  std::vector<Placed> placed;
  for (const ManualJoint& mj : e.manual) {
    if (mj.keys.size() != 1 || e.deleted.contains(mj.key)) continue;  // 2+ keyframes: tracked above
    const Keyframe& k0 = mj.keys.front();
    const double ym = line_y(k0.line, cx_);
    Manual m{mj, -1, -1};
    int near_t = -1, far_t = -1;
    double near_y = 0, far_y = 0;
    for (int t = 0; t < static_cast<int>(tracks.size()); ++t) {
      const double y = track_[tracks[t].track].y_at(k0.frame, cx_);
      if (y > ym && (near_t < 0 || y < near_y)) near_t = t, near_y = y;
      if (y < ym && (far_t < 0 || y > far_y)) far_t = t, far_y = y;
    }
    if (near_t >= 0) m.near = tracks[near_t].track;
    if (far_t >= 0) m.far = tracks[far_t].track;
    Entry en;
    en.key = mj.key;
    en.kind = QStringLiteral("manual");
    en.manual = static_cast<int>(manual_.size());
    if (near_t >= 0 && far_t >= 0) {
      const Entry &n = tracks[near_t], &f = tracks[far_t];
      const double tc = (near_y - ym) / (near_y - far_y);
      en.first = static_cast<int>(std::lround(n.first + tc * (f.first - n.first)));
      en.last = static_cast<int>(std::lround(n.last + tc * (f.last - n.last)));
    } else if (near_t >= 0) {  // beyond the farthest joint
      en.first = k0.frame;
      en.last = last_frame;
    } else if (far_t >= 0) {  // before the nearest joint
      en.first = 0;
      en.last = k0.frame;
    } else {
      en.first = en.last = k0.frame;
    }
    en.first = std::min(en.first, k0.frame), en.last = std::max(en.last, k0.frame);  // seen where it was drawn
    manual_.push_back(std::move(m));
    placed.push_back({near_t, ym, en});
  }
  // by gap, then nearer first: manual joints in one gap are compared on one common frame (their drawn y values
  // come from different frames)
  std::stable_sort(placed.begin(), placed.end(), [](const Placed& a, const Placed& b) { return a.after < b.after; });
  for (size_t g = 0; g < placed.size();) {
    size_t end = g;
    while (end < placed.size() && placed[end].after == placed[g].after) ++end;
    const int f = manual_[placed[g].entry.manual].def.keys.front().frame;
    for (size_t i = g; i < end; ++i) placed[i].y = manual_y(manual_[placed[i].entry.manual], f, cx_);
    std::stable_sort(placed.begin() + g, placed.begin() + end, [](const Placed& a, const Placed& b) { return a.y > b.y; });
    g = end;
  }
  size_t p = 0;
  for (; p < placed.size() && placed[p].after < 0; ++p) joints_.push_back(placed[p].entry);
  for (int t = 0; t < static_cast<int>(tracks.size()); ++t) {
    joints_.push_back(tracks[t]);
    for (; p < placed.size() && placed[p].after == t; ++p) joints_.push_back(placed[p].entry);
  }

  // how fast joints move down the image: 95th percentile of their frame-to-frame speed where they were seen
  std::vector<double> speeds;
  for (const TrackJoint& t : track_) {
    const auto& o = t.obs();
    for (size_t k = 1; k < o.size(); ++k) {
      if (o[k].frame == o[k - 1].frame) continue;
      speeds.push_back(std::abs(t.y_at(o[k].frame, cx_) - t.y_at(o[k - 1].frame, cx_)) / (o[k].frame - o[k - 1].frame));
    }
  }
  if (!speeds.empty()) {
    const size_t q = std::min(speeds.size() - 1, static_cast<size_t>(0.95 * speeds.size()));
    std::nth_element(speeds.begin(), speeds.begin() + q, speeds.end());
    vmax_ = std::max(1.0, speeds[q]);
  }
}

int JointSet::anchor_frame(int i) const {
  const Entry& e = joints_[i];
  return e.manual >= 0 ? manual_[e.manual].def.keys.front().frame : -1;
}

double JointSet::manual_y(const Manual& m, int frame, double x) const {
  const auto& keys = m.def.keys;
  const double xl0 = keys.front().line.xl, xr0 = keys.front().line.xr;
  // per keyframe, the parameter at the drawn line's two ends (the same x for every keyframe, so a keyframe with
  // other ends or tilt is reproduced exactly on its frame): fraction of the gap between the neighbours, or the
  // offset from the only neighbour, or the y itself
  const auto param = [&](const Keyframe& k, bool right) {
    const double xe = right ? xr0 : xl0, ye = line_y(k.line, xe);
    if (m.near >= 0 && m.far >= 0) {
      const double yn = track_[m.near].y_at(k.frame, xe), yf = track_[m.far].y_at(k.frame, xe);
      return yn != yf ? (yn - ye) / (yn - yf) : 0.5;
    }
    if (m.near >= 0) return ye - track_[m.near].y_at(k.frame, xe);
    if (m.far >= 0) return ye - track_[m.far].y_at(k.frame, xe);
    return ye;
  };
  std::vector<const Keyframe*> sorted;
  for (const Keyframe& k : keys) sorted.push_back(&k);
  std::stable_sort(sorted.begin(), sorted.end(), [](const Keyframe* a, const Keyframe* b) { return a->frame < b->frame; });
  const auto interp = [&](bool right) {
    if (frame <= sorted.front()->frame) return param(*sorted.front(), right);
    if (frame >= sorted.back()->frame) return param(*sorted.back(), right);
    for (size_t i = 1; i < sorted.size(); ++i) {
      if (frame <= sorted[i]->frame) {
        const double t = static_cast<double>(frame - sorted[i - 1]->frame) / (sorted[i]->frame - sorted[i - 1]->frame);
        return (1 - t) * param(*sorted[i - 1], right) + t * param(*sorted[i], right);
      }
    }
    return param(*sorted.back(), right);
  };
  const auto end_y = [&](double xe, double pe) {
    if (m.near >= 0 && m.far >= 0) {
      const double yn = track_[m.near].y_at(frame, xe), yf = track_[m.far].y_at(frame, xe);
      return yn - pe * (yn - yf);
    }
    if (m.near >= 0) return track_[m.near].y_at(frame, xe) + pe;
    if (m.far >= 0) return track_[m.far].y_at(frame, xe) + pe;
    return pe;
  };
  return line_y({xl0, end_y(xl0, interp(false)), xr0, end_y(xr0, interp(true))}, x);
}

double JointSet::y_at(int i, int frame, double x) const {
  const Entry& e = joints_[i];
  return e.track >= 0 ? track_[e.track].y_at(frame, x) : manual_y(manual_[e.manual], frame, x);
}

std::optional<Line> JointSet::detected(int i, int frame) const {
  const Entry& e = joints_[i];
  if (e.track >= 0) return track_[e.track].line_on(frame);
  for (const Keyframe& k : manual_[e.manual].def.keys) {
    if (k.frame == frame) return k.line;
  }
  return std::nullopt;
}

int JointSet::index_of(const QString& key) const {
  for (int i = 0; i < size(); ++i) {
    if (joints_[i].key == key) return i;
  }
  return -1;
}

std::pair<double, double> JointSet::ends(int i) const {
  const Entry& e = joints_[i];
  if (e.manual >= 0) {
    const Line& l = manual_[e.manual].def.keys.front().line;
    return {l.xl, l.xr};
  }
  std::vector<double> xl, xr;
  for (const JointObs& o : track_[e.track].obs()) xl.push_back(o.line.xl), xr.push_back(o.line.xr);
  return {median(xl), median(xr)};
}

// ---- slabs and counts ----------------------------------------------------------------------------------------

std::vector<SlabDef> slabs_of(const JointSet& js) {
  std::vector<SlabDef> out;
  for (int k = 0; k + 1 < js.size(); ++k) out.push_back({js.key(k), js.key(k + 1), js.first_frame(k), js.last_frame(k + 1)});
  return out;
}

namespace {

struct Assigned {  // a distress as count_slab_distresses reads it
  QString cls;
  int id, first, last;
  double cx, cy;
};

}  // namespace

std::vector<QHash<QString, int>> auto_counts(const Video& v, const JointSet& js, const std::vector<SlabDef>& slabs) {
  std::vector<QHash<QString, int>> counts(slabs.size());
  for (auto& c : counts) {
    for (const QString& name : counted_columns()) c.insert(name, 0);
  }
  if (slabs.empty()) return counts;
  // joints in road order: slab k lies between chain[k] and chain[k + 1]
  std::vector<int> chain{js.index_of(slabs.front().near)};
  for (const SlabDef& s : slabs) chain.push_back(js.index_of(s.far));
  const auto brackets = [&](size_t k, const DistressObs& d) {
    return js.y_at(chain[k], d.frame, d.x) >= d.y && d.y > js.y_at(chain[k + 1], d.frame, d.x);
  };
  const auto bracket = [&](const DistressObs& d) -> int {
    size_t lo = 0, hi = chain.size();
    while (lo < hi) {
      const size_t mid = (lo + hi) / 2;
      if (js.y_at(chain[mid], d.frame, d.x) < d.y) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    const long k = static_cast<long>(lo) - 1;
    if (k >= 0 && k < static_cast<long>(slabs.size()) && brackets(k, d)) return static_cast<int>(k);
    for (size_t i = 0; i < slabs.size(); ++i) {
      if (brackets(i, d)) return static_cast<int>(i);
    }
    return -1;
  };

  // tracks in order of first appearance, each split where it vanishes for more than max_distress_misses frames
  std::vector<std::pair<QString, int>> order;
  QHash<QPair<int, QString>, std::vector<const DistressObs*>> by_track;
  for (const DistressObs& d : v.distress) {
    auto& list = by_track[{d.track_id, d.cls}];
    if (list.empty()) order.push_back({d.cls, d.track_id});
    list.push_back(&d);
  }
  std::vector<std::vector<Assigned>> per_slab(slabs.size());
  for (const auto& [cls, tid] : order) {
    auto list = by_track.value({tid, cls});
    std::stable_sort(list.begin(), list.end(), [](const DistressObs* a, const DistressObs* b) { return a->frame < b->frame; });
    std::vector<std::vector<const DistressObs*>> pieces;
    for (const DistressObs* d : list) {
      if (!pieces.empty() && d->frame - pieces.back().back()->frame <= v.run.max_distress_misses) {
        pieces.back().push_back(d);
      } else {
        pieces.push_back({d});
      }
    }
    for (const auto& piece : pieces) {
      int lane_n = 0, lane_out = 0;
      std::map<int, int> votes;
      for (const DistressObs* d : piece) {
        const auto it = v.lanes.constFind(d->frame);
        const auto [lo, hi] = lane_bounds(it == v.lanes.constEnd() ? nullptr : &*it, d->y);
        if (lo && hi) {
          ++lane_n;
          lane_out += !(*lo <= d->x && d->x <= *hi);
        }
        const int k = bracket(*d);
        if (k >= 0) ++votes[k];
      }
      if (votes.empty() || (lane_n && lane_out > lane_n / 2.0)) continue;
      int best = -1;
      for (const auto& [k, n] : votes) {
        if (best < 0 || n > votes[best]) best = k;  // ties: the smaller (nearer) slab, map order
      }
      const DistressObs* last = piece.back();
      per_slab[best].push_back({cls, tid, piece.front()->frame, last->frame, last->x, last->y});
    }
  }
  // count_slab_distresses
  for (size_t s = 0; s < slabs.size(); ++s) {
    std::vector<const Assigned*> unique;
    for (const Assigned& d : per_slab[s]) {
      if (std::abs(d.last - d.first) <= v.run.min_num_frames_for_distress) continue;
      bool dup = false;
      for (const Assigned* u : unique) {
        if (u->cls != d.cls) continue;
        const double dx = std::fabs(d.cx - u->cx);
        const double dy = std::fabs(d.cy - (v.run.legacy_dedupe_y_bug ? u->cx : u->cy));
        if (u->id == d.id || (dx < v.run.similar_x_limit_px && dy < v.run.similar_y_limit_px)) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        unique.push_back(&d);
        if (counts[s].contains(d.cls)) ++counts[s][d.cls];
      }
    }
  }
  return counts;
}

// ---- Transverse_joint polygons -------------------------------------------------------------------------------

std::optional<Line> polygon_center_line(const Points& normalized, int imgsz) {
  if (normalized.size() < 3 || imgsz <= 0) return std::nullopt;
  cv::Mat mask = cv::Mat::zeros(imgsz, imgsz, CV_8U);
  fill_points(mask, normalized, imgsz, imgsz, {0, 0}, 255);
  std::vector<cv::Point> px;
  cv::findNonZero(mask, px);
  if (px.empty()) return std::nullopt;
  int x0 = px.front().x, x1 = x0;
  double sx = 0, sy = 0;
  for (const cv::Point& p : px) x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), sx += p.x, sy += p.y;
  const double n = static_cast<double>(px.size()), mx = sx / n, my = sy / n;
  if (x1 - x0 < 2) return Line{static_cast<double>(x0), my, static_cast<double>(x1), my};
  double sxx = 0, sxy = 0;
  for (const cv::Point& p : px) sxx += (p.x - mx) * (p.x - mx), sxy += (p.x - mx) * (p.y - my);
  const double a = sxy / sxx, b = my - a * mx;
  return Line{static_cast<double>(x0), a * x0 + b, static_cast<double>(x1), a * x1 + b};
}

QString match_joint_polygon(const JointSet& js, int frame, const Line& line) {
  const double cx = (line.xl + line.xr) / 2, y = line_y(line, cx);
  // tracked joints seen on this frame, top to bottom (for how close a seen joint must be)
  std::vector<double> seen;
  for (int i = 0; i < js.size(); ++i) {
    if (js.tracked(i) && js.first_frame(i) <= frame && frame <= js.last_frame(i)) seen.push_back(js.y_at(i, frame, cx));
  }
  std::sort(seen.begin(), seen.end());
  // tiers: 0 tracked and seen on this frame, 1 tracked but estimated, 2 drawn on one frame only. The first tier
  // with a joint within its tolerance wins (an estimate's tolerance grows with distance, so it must not outrank a
  // joint seen right there); within a tier, the smallest error / tolerance
  QString best;
  int best_tier = 3;
  double best_ratio = 0;
  for (int i = 0; i < js.size(); ++i) {
    double err, tol;
    int tier;
    if (js.tracked(i)) {
      const double pred = js.y_at(i, frame, cx);
      err = std::abs(pred - y);
      const bool here = js.first_frame(i) <= frame && frame <= js.last_frame(i);
      tier = here ? 0 : 1;
      if (here) {
        // seen here: within 20 px, or 30% of the gap to the next seen joint on the line's side
        tol = 20;
        const auto it = std::lower_bound(seen.begin(), seen.end(), pred);
        if (y > pred && it + 1 < seen.end() && it < seen.end()) tol = std::max(tol, 0.3 * (*(it + 1) - pred));
        if (y < pred && it > seen.begin()) tol = std::max(tol, 0.3 * (pred - *(it - 1)));
      } else {
        // estimated beyond where it was seen: the further it had to move, the less sure
        const double ref = js.y_at(i, frame < js.first_frame(i) ? js.first_frame(i) : js.last_frame(i), cx);
        tol = 20 + 0.4 * std::abs(pred - ref);
      }
    } else {
      // drawn on one frame only: no motion of its own, so lower later / higher earlier, at most vmax px a frame
      const int k = js.anchor_frame(i);
      if (k < 0) continue;
      const double dy = y - js.y_at(i, k, cx);
      if ((frame > k && dy < -5) || (frame < k && dy > 5)) continue;
      err = std::abs(dy);
      tol = js.vmax() * std::abs(frame - k) + 20;
      tier = 2;
    }
    if (err > tol) continue;
    if (tier < best_tier || (tier == best_tier && err / tol < best_ratio))
      best_tier = tier, best_ratio = err / tol, best = js.key(i);
  }
  return best;
}

// ---- drawing -------------------------------------------------------------------------------------------------

std::vector<JointDraw> joint_lines(const Video& v, const JointSet& js, const SlabDef* slab, int frame) {
  std::vector<JointDraw> out;
  const auto lit = v.lanes.constFind(frame);
  const LaneObs* lane = lit == v.lanes.constEnd() ? nullptr : &*lit;
  const double bottom = v.run.imgsz - 1;
  const double cx = v.run.imgsz / 2.0;
  for (int i = 0; i < js.size(); ++i) {
    const QString key = js.key(i);
    const bool mine = slab && (key == slab->near || key == slab->far);
    if (const auto d = js.detected(i, frame)) {
      out.push_back({key, js.kind(i) == QStringLiteral("manual") ? extend_to_lane(*d, lane) : *d,
                     QStringLiteral("detected"), mine});
      continue;
    }
    const bool inside = js.first_frame(i) <= frame && frame <= js.last_frame(i);
    if (!mine && !inside) continue;
    const auto [xl, xr] = js.ends(i);
    Line line;
    QString how = QStringLiteral("estimated");
    if (frame > js.last_frame(i) && js.tracked(i)) {
      line = {xl, bottom, xr, bottom}, how = QStringLiteral("edge");
    } else if (frame < js.first_frame(i) && js.tracked(i)) {
      line = {xl, 0, xr, 0}, how = QStringLiteral("edge");
    } else {
      line = {xl, js.y_at(i, frame, xl), xr, js.y_at(i, frame, xr)};
    }
    if (!mine && (line_y(line, cx) < 0 || line_y(line, cx) > bottom)) continue;
    out.push_back({key, extend_to_lane(line, lane), how, mine});
  }
  return out;
}

}  // namespace dr
