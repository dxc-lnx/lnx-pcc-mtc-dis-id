#include "core/project.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QTextStream>

#include <algorithm>
#include <stdexcept>

namespace dr {

namespace {

[[noreturn]] void fail(const QString& msg) { throw std::runtime_error(msg.toStdString()); }

QString need(const QString& dir, const QString& name, const QString& why) {
  const QString p = QDir(dir).filePath(name);
  if (!QFileInfo::exists(p)) fail(QStringLiteral("%1 missing: %2").arg(name, why));
  return p;
}

double num(const QHash<QString, QString>& row, const char* key) {
  bool ok = false;
  const double v = row.value(QString::fromLatin1(key)).toDouble(&ok);
  if (!ok) fail(QStringLiteral("bad number in column %1").arg(QString::fromLatin1(key)));
  return v;
}

int inum(const QHash<QString, QString>& row, const char* key) { return static_cast<int>(num(row, key)); }

RunInfo read_run(const QString& path) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly)) fail(QStringLiteral("cannot read %1").arg(path));
  const QJsonObject run = QJsonDocument::fromJson(f.readAll()).object();
  QJsonObject cfg = run.value(QStringLiteral("resolved_config")).toObject();
  if (cfg.isEmpty()) cfg = run.value(QStringLiteral("config")).toObject();
  RunInfo r;
  r.fps = run.value(QStringLiteral("fps")).toDouble(30);
  r.stride = std::max(1, run.value(QStringLiteral("frame_stride")).toInt(1));
  r.label_every = std::max(1, cfg.value(QStringLiteral("label_every")).toInt(1));
  r.imgsz = cfg.value(QStringLiteral("imgsz")).toInt(640);
  r.min_num_frames_for_distress = cfg.value(QStringLiteral("min_num_frames_for_distress")).toInt(7);
  r.similar_x_limit_px = cfg.value(QStringLiteral("similar_x_limit_px")).toInt(20);
  r.similar_y_limit_px = cfg.value(QStringLiteral("similar_y_limit_px")).toInt(20);
  r.max_distress_misses = cfg.value(QStringLiteral("max_distress_misses")).toInt(7);
  r.legacy_dedupe_y_bug = cfg.value(QStringLiteral("legacy_dedupe_y_bug")).toBool(false);
  return r;
}

// data.yaml written by pcc_core.labels: "names:" followed by "  <id>: <name>" lines
QStringList read_names(const QString& path) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) fail(QStringLiteral("cannot read %1").arg(path));
  QTextStream in(&f);
  QHash<int, QString> names;
  bool in_names = false;
  static const QRegularExpression item(QStringLiteral(R"(^\s+(\d+):\s*(.+?)\s*$)"));
  while (!in.atEnd()) {
    const QString line = in.readLine();
    if (line.startsWith(QStringLiteral("names:"))) {
      in_names = true;
      continue;
    }
    if (!in_names) continue;
    const auto m = item.match(line);
    if (!m.hasMatch()) break;
    names.insert(m.captured(1).toInt(), m.captured(2));
  }
  QStringList out;
  for (int i = 0; names.contains(i); ++i) out << names.value(i);
  return out;
}

}  // namespace

CsvTable read_csv(const QString& path) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) fail(QStringLiteral("cannot read %1").arg(path));
  QTextStream in(&f);
  CsvTable t;
  if (in.atEnd()) return t;
  t.columns = in.readLine().split(u',');
  while (!in.atEnd()) {
    const QString line = in.readLine();
    if (line.isEmpty()) continue;
    const QStringList cells = line.split(u',');
    QHash<QString, QString> row;
    for (int i = 0; i < t.columns.size(); ++i) row.insert(t.columns[i], cells.value(i));
    t.rows.push_back(std::move(row));
  }
  return t;
}

QString Video::stem(int video_frame) const {
  return QStringLiteral("%1_f%2").arg(name).arg(video_frame, 6, 10, QLatin1Char('0'));
}
QString Video::image_path(int vf) const { return QDir(dir).filePath(QStringLiteral("labels/images/%1.jpg").arg(stem(vf))); }
QString Video::ai_label_path(int vf) const {
  return QDir(dir).filePath(QStringLiteral("labels/labels/%1.txt").arg(stem(vf)));
}
QString Video::reviewed_label_path(int vf) const {
  return QDir(dir).filePath(QStringLiteral("review/labels_reviewed/%1.txt").arg(stem(vf)));
}
QString Video::review_dir() const { return QDir(dir).filePath(QStringLiteral("review")); }

std::unique_ptr<Video> load_video(const QString& dir) {
  if (!QFileInfo(dir).isDir()) fail(QStringLiteral("folder not found: %1").arg(dir));
  auto v = std::make_unique<Video>();
  v->dir = QDir(dir).absolutePath();
  v->name = QDir(dir).dirName();
  const QString slabs = need(dir, QStringLiteral("slabs.csv"), QStringLiteral("not processed (or it failed)"));
  const QString joints =
      need(dir, QStringLiteral("joints.csv"), QStringLiteral("made with --slab-mode tracker? re-run in joints mode"));
  const QString jframes = need(dir, QStringLiteral("joint_frames.csv"), QStringLiteral("re-run in joints mode"));
  const QString dframes =
      need(dir, QStringLiteral("distress_frames.csv"), QStringLiteral("made by an older pcc_core: re-run with --force"));
  const QString lframes =
      need(dir, QStringLiteral("lane_frames.csv"), QStringLiteral("made by an older pcc_core: re-run with --force"));
  const QString gps = need(dir, QStringLiteral("gps.csv"), QStringLiteral("re-run in joints mode"));
  const QString run = need(dir, QStringLiteral("run.json"), QStringLiteral("not processed (or it failed)"));
  const QString yaml = need(dir, QStringLiteral("labels/data.yaml"), QStringLiteral("run with --save-labels"));
  v->run = read_run(run);
  v->class_names = read_names(yaml);
  v->ai_slabs = read_csv(slabs);
  const int stride = v->run.stride;

  v->ai_joints = static_cast<int>(read_csv(joints).rows.size());
  for (const auto& r : read_csv(jframes).rows) {
    JointObs o{inum(r, "video_frame") / stride, inum(r, "track_id"),
               {num(r, "x_left"), num(r, "y_left"), num(r, "x_right"), num(r, "y_right")}};
    if (!r.value(QStringLiteral("joint_id")).isEmpty()) v->ai_joint_of.insert({o.frame, o.track_id}, inum(r, "joint_id"));
    v->joint_obs.push_back(o);
  }
  for (const auto& r : read_csv(dframes).rows) {
    v->distress.push_back({inum(r, "video_frame") / stride, inum(r, "track_id"), r.value(QStringLiteral("class")),
                           num(r, "x"), num(r, "y")});
  }
  for (const auto& r : read_csv(lframes).rows) {
    LaneObs& ln = v->lanes[inum(r, "video_frame") / stride];
    const QString side = r.value(QStringLiteral("side"));
    if (side == QStringLiteral("left_centroid")) {
      ln.left_x = num(r, "b");
    } else if (side == QStringLiteral("right_centroid")) {
      ln.right_x = num(r, "b");
    } else {
      (side == QStringLiteral("left") ? ln.left : ln.right)
          .push_back({num(r, "a"), num(r, "b"), num(r, "y_min"), num(r, "y_max")});
    }
  }
  for (const auto& r : read_csv(gps).rows) {
    if (r.value(QStringLiteral("lat")).isEmpty()) continue;
    v->gps.insert(inum(r, "video_frame"), {num(r, "lat"), num(r, "lon")});
  }
  const QString prefix = v->name + QStringLiteral("_f");
  for (const QString& f : QDir(QDir(dir).filePath(QStringLiteral("labels/images"))).entryList({QStringLiteral("*.jpg")})) {
    if (!f.startsWith(prefix)) continue;
    bool ok = false;
    const int vf = f.mid(prefix.size(), f.size() - prefix.size() - 4).toInt(&ok);
    if (ok) v->frames.push_back(vf);
  }
  std::sort(v->frames.begin(), v->frames.end());
  if (v->frames.empty()) fail(QStringLiteral("labels/images is empty: run with --save-labels"));
  return v;
}

std::vector<int> slab_frames(const std::vector<int>& frames, int lo, int hi, QString* note) {
  if (note) note->clear();
  std::vector<int> out;
  for (int f : frames) {
    if (lo <= f && f <= hi) out.push_back(f);
  }
  if (!out.empty() || frames.empty()) return out;
  int best = frames.front();
  for (int f : frames) {
    const int d = f < lo ? lo - f : f - hi, bd = best < lo ? lo - best : best - hi;
    if (d < bd) best = f;
  }
  if (note) *note = QStringLiteral("No exported frame in this slab (frames %1-%2); showing frame %3.").arg(lo).arg(hi).arg(best);
  return {best};
}

std::vector<ProjectEntry> open_project(const QString& root) {
  QStringList dirs;
  if (QFileInfo::exists(QDir(root).filePath(QStringLiteral("slabs.csv")))) {
    dirs << QDir(root).absolutePath();
  } else {
    for (const QString& d : QDir(root).entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
      if (QFileInfo::exists(QDir(root).filePath(d + QStringLiteral("/slabs.csv")))) dirs << QDir(root).filePath(d);
    }
  }
  std::vector<ProjectEntry> out;
  for (const QString& d : dirs) {
    ProjectEntry e;
    e.dir = d;
    try {
      e.video = load_video(d);
    } catch (const std::exception& ex) {
      e.error = QString::fromStdString(ex.what());
    }
    out.push_back(std::move(e));
  }
  return out;
}

}  // namespace dr
