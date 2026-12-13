#include "core/review_state.h"

#include "core/classes.h"
#include "core/label_io.h"
#include "core/presence.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>

#include <algorithm>
#include <cmath>
#include <limits>

namespace dr {

namespace {

QJsonObject read_json(const QString& path) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly)) return {};
  return QJsonDocument::fromJson(f.readAll()).object();
}

QString now_iso() { return QDateTime::currentDateTime().toString(Qt::ISODate); }

QJsonObject slab_json(const SlabStatus& s, const QHash<QString, int>& adjust) {
  QJsonObject adj;
  for (auto it = adjust.begin(); it != adjust.end(); ++it) adj.insert(it.key(), it.value());
  return {{"status", s.status}, {"flagged", s.flagged}, {"comment", s.comment},
          {"reviewer", s.reviewer}, {"time", s.time}, {"adjust", adj}};
}

}  // namespace

ReviewState::ReviewState(const QString& video_dir, int stride) : dir_(video_dir), stride_(std::max(1, stride)) {
  load();
}

QString ReviewState::status_path() const { return QDir(dir_).filePath(QStringLiteral("review/review_status.json")); }
bool ReviewState::empty() const {
  return slabs_.isEmpty() && frames_.isEmpty() && edits_ == JointEdits{} && log_.empty();
}

QString ReviewState::joints_path() const { return QDir(dir_).filePath(QStringLiteral("review/joints_reviewed.json")); }

void ReviewState::load() {
  const QJsonObject st = read_json(status_path());
  const QJsonObject slabs = st.value(QStringLiteral("slabs")).toObject();
  for (auto it = slabs.begin(); it != slabs.end(); ++it) {
    const QJsonObject o = it.value().toObject();
    Slab s;
    s.status = {o.value("status").toString(QStringLiteral("unreviewed")), o.value("flagged").toBool(),
                o.value("comment").toString(), o.value("reviewer").toString(), o.value("time").toString()};
    const QJsonObject adj = o.value("adjust").toObject();
    for (auto a = adj.begin(); a != adj.end(); ++a) s.adjust.insert(a.key(), a.value().toInt());
    slabs_.insert(it.key(), s);
  }
  for (const auto& f : st.value(QStringLiteral("frames_edited")).toArray()) frames_.insert(f.toInt());

  const QJsonObject j = read_json(joints_path());
  for (const auto& k : j.value("deleted").toArray()) edits_.deleted.insert(k.toString());
  for (const auto& g : j.value("same").toArray()) {
    QStringList group;
    for (const auto& k : g.toArray()) group << k.toString();
    edits_.same.push_back(group);
  }
  for (const auto& t : j.value("promoted").toArray()) edits_.promoted.push_back(t.toInt());
  const auto read_keys = [this](const QJsonArray& a) {
    std::vector<Keyframe> keys;
    for (const auto& k : a) {
      const QJsonObject ko = k.toObject();
      keys.push_back({ko.value("frame").toInt() / stride_,
                      {ko.value("xl").toDouble(), ko.value("yl").toDouble(), ko.value("xr").toDouble(),
                       ko.value("yr").toDouble()}});
    }
    return keys;
  };
  for (const auto& m : j.value("manual").toArray()) {
    const QJsonObject mo = m.toObject();
    edits_.manual.push_back({mo.value("key").toString(), read_keys(mo.value("keys").toArray())});
  }
  for (const auto& p : j.value("placed").toArray()) {
    const QJsonObject po = p.toObject();
    std::vector<Keyframe> keys = read_keys(po.value("keys").toArray());
    if (!keys.empty()) edits_.placed[po.value("key").toString()] = std::move(keys);
  }
  edits_.next_manual = j.value("next_manual").toInt(1);
  for (const auto& l : j.value("log").toArray()) {
    const QJsonObject lo = l.toObject();
    log_.push_back({lo.value("time").toString(), lo.value("reviewer").toString(), lo.value("what").toString()});
  }
}

QHash<QString, int> ReviewState::adjustments(const QString& slab_key) const {
  return slabs_.value(slab_key).adjust;
}

SlabStatus ReviewState::status(const QString& slab_key) const { return slabs_.value(slab_key).status; }

void ReviewState::add_log(const QString& reviewer, const QString& what) { log_.push_back({now_iso(), reviewer, what}); }

void ReviewState::set_edits(const JointEdits& edits, const QSet<QString>& live_slab_keys, const QString& reviewer) {
  edits_ = edits;
  modified_ = true;
  add_log(reviewer, QStringLiteral("joint edit"));
  for (auto it = slabs_.begin(); it != slabs_.end();) {
    if (live_slab_keys.contains(it.key())) {
      ++it;
      continue;
    }
    add_log(reviewer, QStringLiteral("slab %1 no longer exists: status and count changes dropped").arg(it.key()));
    dropped_slabs_.insert(it.key(), it.value());
    dropped_.insert(it.key());
    dirty_.remove(it.key());
    it = slabs_.erase(it);
  }
  // a slab back again (an undone joint edit): its review comes back too
  for (const QString& k : live_slab_keys) {
    if (slabs_.contains(k) || !dropped_slabs_.contains(k)) continue;
    slabs_.insert(k, dropped_slabs_.take(k));
    add_log(reviewer, QStringLiteral("slab %1 is back: status and count changes restored").arg(k));
    dirty_.insert(k);
    dropped_.remove(k);
  }
}

void ReviewState::adjust(const QString& slab_key, const QString& cls, int delta, int auto_count,
                         const QString& reviewer) {
  Slab& s = slabs_[slab_key];
  const int value = std::max(s.adjust.value(cls) + delta, -auto_count);
  if (value) {
    s.adjust.insert(cls, value);
  } else {
    s.adjust.remove(cls);
  }
  s.status.reviewer = reviewer;
  s.status.time = now_iso();
  dirty_.insert(slab_key);
  dropped_.remove(slab_key);
  modified_ = true;
}

void ReviewState::reset_adjustments(const QString& slab_key) {
  if (!slabs_.contains(slab_key)) return;
  slabs_[slab_key].adjust.clear();
  dirty_.insert(slab_key);
  modified_ = true;
}

void ReviewState::set_status(const QString& slab_key, const SlabStatus& status) {
  slabs_[slab_key].status = status;
  dirty_.insert(slab_key);
  dropped_.remove(slab_key);
  modified_ = true;
}

void ReviewState::note_frame_edited(int video_frame) {
  if (frames_.contains(video_frame)) return;
  frames_.insert(video_frame);
  modified_ = true;
}

void ReviewState::save() {
  // review_status.json: merge with what is on disk now (another writer may have saved meanwhile)
  QJsonObject disk = read_json(status_path());
  QJsonObject slabs = disk.value(QStringLiteral("slabs")).toObject();
  for (const QString& k : dropped_) slabs.remove(k);
  for (const QString& k : dirty_) {
    const Slab s = slabs_.value(k);
    slabs.insert(k, slab_json(s.status, s.adjust));
  }
  for (auto it = slabs.begin(); it != slabs.end(); ++it) {  // keep our view in step with the merged file
    if (!dirty_.contains(it.key())) {
      const QJsonObject o = it.value().toObject();
      Slab s;
      s.status = {o.value("status").toString(QStringLiteral("unreviewed")), o.value("flagged").toBool(),
                  o.value("comment").toString(), o.value("reviewer").toString(), o.value("time").toString()};
      const QJsonObject adj = o.value("adjust").toObject();
      for (auto a = adj.begin(); a != adj.end(); ++a) s.adjust.insert(a.key(), a.value().toInt());
      slabs_.insert(it.key(), s);
    }
  }
  QSet<int> frames = frames_;
  for (const auto& f : disk.value(QStringLiteral("frames_edited")).toArray()) frames.insert(f.toInt());
  frames_ = frames;
  QList<int> sorted(frames.begin(), frames.end());
  std::sort(sorted.begin(), sorted.end());
  QJsonArray fr;
  for (int f : sorted) fr.append(f);
  const QJsonObject st{{"version", 1}, {"slabs", slabs}, {"frames_edited", fr}};
  atomic_write_text(status_path(), QString::fromUtf8(QJsonDocument(st).toJson()));

  // joints_reviewed.json: one editor per video (presence lock), written whole
  QJsonArray deleted, same, promoted, manual, placed, log;
  QStringList del(edits_.deleted.begin(), edits_.deleted.end());
  del.sort();
  for (const QString& k : del) deleted.append(k);
  for (const QStringList& g : edits_.same) same.append(QJsonArray::fromStringList(g));
  for (int t : edits_.promoted) promoted.append(t);
  const auto write_keys = [this](const std::vector<Keyframe>& ks) {
    QJsonArray keys;
    for (const Keyframe& k : ks) {
      keys.append(QJsonObject{{"frame", k.frame * stride_}, {"xl", k.line.xl}, {"yl", k.line.yl},
                              {"xr", k.line.xr}, {"yr", k.line.yr}});
    }
    return keys;
  };
  for (const ManualJoint& m : edits_.manual) manual.append(QJsonObject{{"key", m.key}, {"keys", write_keys(m.keys)}});
  for (const auto& [key, ks] : edits_.placed) placed.append(QJsonObject{{"key", key}, {"keys", write_keys(ks)}});
  for (const LogEntry& l : log_) log.append(QJsonObject{{"time", l.time}, {"reviewer", l.reviewer}, {"what", l.what}});
  const QJsonObject j{{"version", 1}, {"deleted", deleted},   {"same", same},
                      {"promoted", promoted}, {"manual", manual}, {"placed", placed},
                      {"next_manual", edits_.next_manual},
                      {"log", log}};
  atomic_write_text(joints_path(), QString::fromUtf8(QJsonDocument(j).toJson()));
  dirty_.clear();
  dropped_.clear();
  modified_ = false;
}

bool is_locked_by_other(const QString& video_dir, const QString& reviewer, QString* who) {
  const auto others = presence::others(QDir(video_dir).filePath(QStringLiteral("review")), reviewer, presence::this_host());
  if (others.isEmpty()) return false;
  if (who) *who = others.front().reviewer;
  return true;
}

double slab_length_ft(const Video& v, const JointSet& js, const SlabDef& slab) {
  const int a = js.index_of(slab.near), b = js.index_of(slab.far);
  if (a < 0 || b < 0) return std::numeric_limits<double>::quiet_NaN();
  const auto pa = v.gps.constFind(v.video_frame(js.last_frame(a)));
  const auto pb = v.gps.constFind(v.video_frame(js.last_frame(b)));
  if (pa == v.gps.constEnd() || pb == v.gps.constEnd()) return std::numeric_limits<double>::quiet_NaN();
  constexpr double kEarthM = 6371008.8, kFtPerM = 3.280839895;
  const double rad = M_PI / 180;
  const double la1 = pa->first * rad, la2 = pb->first * rad;
  const double dla = la2 - la1, dlo = (pb->second - pa->second) * rad;
  const double h = std::sin(dla / 2) * std::sin(dla / 2) + std::cos(la1) * std::cos(la2) * std::sin(dlo / 2) * std::sin(dlo / 2);
  return 2 * kEarthM * std::asin(std::sqrt(h)) * kFtPerM;
}

QHash<QString, int> final_counts(const QHash<QString, int>& auto_count, const QHash<QString, int>& adjustment) {
  QHash<QString, int> out;
  for (const QString& c : counted_columns()) out.insert(c, std::max(0, auto_count.value(c) + adjustment.value(c)));
  const QString level = divided_level(out);
  for (const QString& c : divided_columns()) out.insert(c, !level.isEmpty() && c.endsWith(u'-' + level) ? 1 : 0);
  return out;
}

void write_slabs_reviewed(const Video& v, const JointSet& js, const std::vector<SlabDef>& slabs,
                          const std::vector<QHash<QString, int>>& auto_counts, const ReviewState& state,
                          const QHash<QString, QString>& new_images, const QString& path) {
  static const QRegularExpression ai_key(QStringLiteral(R"(^J(\d+)\|J(\d+)$)"));
  QStringList cols = v.ai_slabs.columns;
  if (std::any_of(divided_columns().begin(), divided_columns().end(), [&](const QString& c) { return !cols.contains(c); })) {
    for (const QString& c : divided_columns()) cols.removeAll(c);  // a slabs.csv from before the Divided_slab columns
    const int at = cols.indexOf(QStringLiteral("Corner_break-M"));
    const int pos = at >= 0 ? at + 1 : std::max<int>(0, cols.indexOf(QStringLiteral("overlay_image")));
    for (int i = divided_columns().size() - 1; i >= 0; --i) cols.insert(pos, divided_columns()[i]);
  }
  const QString video = v.ai_slabs.rows.empty() ? v.name : v.ai_slabs.rows.front().value(QStringLiteral("video"));
  const auto coord = [&](int vf, bool lat) {
    const auto it = v.gps.constFind(vf);
    if (it == v.gps.constEnd()) return QString();
    return QString::asprintf("%.7f", lat ? it->first : it->second);
  };
  QString out = cols.join(u',') + QStringLiteral("\r\n");
  for (size_t i = 0; i < slabs.size(); ++i) {
    const SlabDef& s = slabs[i];
    const int f_in = v.video_frame(s.entrance_frame), f_out = v.video_frame(s.exit_frame);
    QHash<QString, QString> row;
    row.insert(QStringLiteral("video"), video);
    row.insert(QStringLiteral("slab_id"), QString::number(i));
    row.insert(QStringLiteral("entrance_frame"), QString::number(f_in));
    row.insert(QStringLiteral("exit_frame"), QString::number(f_out));
    row.insert(QStringLiteral("entrance_time_s"), QString::asprintf("%.3f", f_in / v.run.fps));
    row.insert(QStringLiteral("exit_time_s"), QString::asprintf("%.3f", f_out / v.run.fps));
    row.insert(QStringLiteral("entry_lat"), coord(f_in, true));
    row.insert(QStringLiteral("entry_lon"), coord(f_in, false));
    row.insert(QStringLiteral("exit_lat"), coord(f_out, true));
    row.insert(QStringLiteral("exit_lon"), coord(f_out, false));
    const QHash<QString, int> n = shattered_counts(final_counts(auto_counts[i], state.adjustments(s.key())));
    for (auto it = n.begin(); it != n.end(); ++it) row.insert(it.key(), QString::number(it.value()));
    QString image = new_images.value(s.key());
    const auto m = ai_key.match(s.key());
    if (image.isEmpty() && m.hasMatch() && m.captured(2).toInt() == m.captured(1).toInt() + 1) {  // the AI's
      const size_t k = m.captured(1).toInt();
      if (k < v.ai_slabs.rows.size()) image = v.ai_slabs.rows[k].value(QStringLiteral("overlay_image"));
    }
    row.insert(QStringLiteral("overlay_image"), image);
    QStringList cells;
    for (const QString& c : cols) cells << row.value(c);
    out += cells.join(u',') + QStringLiteral("\r\n");
  }
  atomic_write_text(path, out);
}

}  // namespace dr
