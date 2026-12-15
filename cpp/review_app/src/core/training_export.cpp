#include "core/training_export.h"

#include "core/classes.h"
#include "core/label_io.h"

#include <QDir>
#include <QFile>
#include <QDateTime>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSet>

#include <stdexcept>
#include <vector>

namespace dr {

namespace {

const QString kReviewed = QStringLiteral("review/labels_reviewed");

void copy_file(const QString& src, const QString& dst) {
  QFile::remove(dst);
  if (!QFile::copy(src, dst)) {
    throw std::runtime_error(QStringLiteral("Could not copy %1 to %2").arg(src, dst).toStdString());
  }
}

void find_dirs(const QString& dir, QStringList& out) {
  if (QFileInfo(QDir(dir).filePath(kReviewed)).isDir()) {
    out << QDir(dir).absolutePath();
    return;
  }
  static const QSet<QString> skip = {QStringLiteral("labels"), QStringLiteral("images"), QStringLiteral("slabs"),
                                     QStringLiteral("review")};
  // folder links are not followed (no loops, no second copy of the same video)
  for (const QString& d : QDir(dir).entryList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks, QDir::Name)) {
    if (d.startsWith(u'.') || skip.contains(d)) continue;
    find_dirs(QDir(dir).filePath(d), out);
  }
}

struct Item {
  QString video_dir, label, image, stem;
};

struct Items {
  std::vector<Item> items;
  QStringList missing_images;
  int videos = 0;
};

Items collect(const QString& root) {
  Items r;
  for (const QString& vdir : find_reviewed_video_dirs(root)) {
    const QDir dir(QDir(vdir).filePath(kReviewed));
    bool any = false;
    for (const QString& name : dir.entryList({QStringLiteral("*.txt")}, QDir::Files, QDir::Name)) {
      const QString stem = QFileInfo(name).completeBaseName();
      const QString image = QDir(vdir).filePath(QStringLiteral("labels/images/%1.jpg").arg(stem));
      if (!QFileInfo::exists(image)) {
        r.missing_images << QDir::toNativeSeparators(dir.filePath(name));
        continue;
      }
      r.items.push_back({vdir, dir.filePath(name), image, stem});
      any = true;
    }
    if (any) ++r.videos;
  }
  return r;
}

// The name each item gets in the export (without extension): its stem; a stem seen twice gets "__<project folder>",
// then "__2", "__3", ...
QStringList out_names(const std::vector<Item>& items) {
  QStringList names;
  QSet<QString> used;
  for (const Item& it : items) {
    QString name = it.stem;
    if (used.contains(name)) name += QStringLiteral("__") + QFileInfo(it.video_dir).dir().dirName();  // its project
    for (int n = 2; used.contains(name); ++n) name = it.stem + QStringLiteral("__%1").arg(n);
    used.insert(name);
    names << name;
  }
  return names;
}

QByteArray read_bytes(const QString& path) {
  QFile f(path);
  return f.open(QIODevice::ReadOnly) ? f.readAll() : QByteArray();
}

}  // namespace

QStringList find_reviewed_video_dirs(const QString& root) {
  QStringList out;
  if (!root.isEmpty() && QFileInfo(root).isDir()) find_dirs(root, out);
  out.sort();
  return out;
}

TrainingSource scan_training_source(const QString& root) {
  const Items it = collect(root);
  return {static_cast<int>(it.items.size()), it.videos, it.missing_images};
}

QString training_data_yaml() {
  const auto& classes = pcc_classes();
  QString out = QStringLiteral("path: .\ntrain: images\nval: images\nnc: %1\nnames:\n").arg(classes.size());
  for (const auto& c : classes) out += QStringLiteral("  %1: %2\n").arg(c.id).arg(c.name);
  return out;
}

TrainingExport export_training_labels(const QString& root, const QString& out_dir,
                                      const std::function<bool(int, int)>& progress) {
  TrainingExport r;
  const Items src = collect(root);
  r.missing_images = src.missing_images;

  const QString img_out = QDir(out_dir).filePath(QStringLiteral("images"));
  const QString lbl_out = QDir(out_dir).filePath(QStringLiteral("labels"));
  if (!QDir().mkpath(img_out) || !QDir().mkpath(lbl_out)) {
    throw std::runtime_error(QStringLiteral("Could not create %1").arg(out_dir).toStdString());
  }
  const int total = static_cast<int>(src.items.size());
  const QStringList names = out_names(src.items);
  QStringList replaced;  // labels already there that differ: their review marks go
  for (int i = 0; i < total; ++i) {
    const QString target = QDir(lbl_out).filePath(names[i] + QStringLiteral(".txt"));
    if (QFileInfo::exists(target) && read_bytes(target) != read_bytes(src.items[i].label)) replaced << names[i];
  }
  if (!replaced.isEmpty() && QFileInfo::exists(QDir(out_dir).filePath(QStringLiteral("training_review.json")))) {
    TrainingReview(out_dir).forget(replaced);
  }
  QSet<QString> with_frames;
  for (int i = 0; i < total; ++i) {
    const Item& it = src.items[i];
    const QString& name = names[i];
    if (progress && progress(r.frames, total)) {
      r.canceled = true;
      break;
    }
    copy_file(it.image, QDir(img_out).filePath(name + QStringLiteral(".jpg")));
    copy_file(it.label, QDir(lbl_out).filePath(name + QStringLiteral(".txt")));
    with_frames.insert(it.video_dir);
    ++r.frames;
  }
  r.videos = static_cast<int>(with_frames.size());
  atomic_write_text(QDir(out_dir).filePath(QStringLiteral("data.yaml")), training_data_yaml());
  if (progress && !r.canceled) progress(total, total);
  return r;
}

// ---- TrainingReview ----

TrainingReview::TrainingReview(const QString& dir) : dir_(QDir(dir).absolutePath()) { load(); }

QString TrainingReview::path() const { return QDir(dir_).filePath(QStringLiteral("training_review.json")); }

void TrainingReview::load() {
  marks_.clear();
  QFile f(path());
  if (!f.open(QIODevice::ReadOnly)) return;
  const QJsonObject frames = QJsonDocument::fromJson(f.readAll()).object().value(QStringLiteral("frames")).toObject();
  for (auto it = frames.begin(); it != frames.end(); ++it) {
    const QJsonObject o = it.value().toObject();
    marks_.insert(it.key(), {o.value(QStringLiteral("edited_by")).toString(), o.value(QStringLiteral("edited_at")).toString(),
                             o.value(QStringLiteral("reviewed_by")).toString(),
                             o.value(QStringLiteral("reviewed_at")).toString()});
  }
}

bool TrainingReview::edited(const QString& stem) const { return !marks_.value(stem).edited_at.isEmpty(); }
bool TrainingReview::reviewed(const QString& stem) const { return !marks_.value(stem).reviewed_at.isEmpty(); }

QString TrainingReview::describe(const QString& stem) const {
  const Mark m = marks_.value(stem);
  auto when = [](const QString& iso) { return QString(iso).replace(u'T', u' ').left(16); };
  if (!m.edited_at.isEmpty()) return QStringLiteral("edited by %1 %2").arg(m.edited_by, when(m.edited_at));
  if (!m.reviewed_at.isEmpty()) return QStringLiteral("reviewed by %1 %2").arg(m.reviewed_by, when(m.reviewed_at));
  return QString();
}

QStringList TrainingReview::users(const QString& stem) const {
  const Mark m = marks_.value(stem);
  QStringList out;
  for (const QString& u : {m.edited_by, m.reviewed_by}) {
    if (!u.isEmpty() && !out.contains(u)) out << u;
  }
  return out;
}

int TrainingReview::edited_count() const {
  int n = 0;
  for (const Mark& m : marks_) n += !m.edited_at.isEmpty();
  return n;
}

int TrainingReview::reviewed_count() const {
  int n = 0;
  for (const Mark& m : marks_) n += !m.reviewed_at.isEmpty();
  return n;
}

void TrainingReview::change(const std::function<void(QHash<QString, Mark>&)>& apply) {
  load();  // others' marks, as on disk now; only the frames `apply` changes are this object's
  apply(marks_);
  QJsonObject frames;
  for (auto it = marks_.cbegin(); it != marks_.cend(); ++it) {
    const Mark& m = it.value();
    QJsonObject o;
    if (!m.edited_at.isEmpty()) {
      o.insert(QStringLiteral("edited_by"), m.edited_by);
      o.insert(QStringLiteral("edited_at"), m.edited_at);
    }
    if (!m.reviewed_at.isEmpty()) {
      o.insert(QStringLiteral("reviewed_by"), m.reviewed_by);
      o.insert(QStringLiteral("reviewed_at"), m.reviewed_at);
    }
    if (!o.isEmpty()) frames.insert(it.key(), o);
  }
  atomic_write_text(path(), QString::fromUtf8(QJsonDocument(QJsonObject{{QStringLiteral("frames"), frames}})
                                                  .toJson(QJsonDocument::Indented)));
}

void TrainingReview::mark_edited(const QString& stem, const QString& who) {
  const QString now = QDateTime::currentDateTime().toString(Qt::ISODate);
  change([&](QHash<QString, Mark>& marks) {
    Mark& m = marks[stem];
    m.edited_by = m.reviewed_by = who;
    m.edited_at = m.reviewed_at = now;
  });
}

void TrainingReview::mark_reviewed(const QString& stem, const QString& who) {
  const QString now = QDateTime::currentDateTime().toString(Qt::ISODate);
  change([&](QHash<QString, Mark>& marks) {
    Mark& m = marks[stem];
    m.reviewed_by = who;
    m.reviewed_at = now;
  });
}

void TrainingReview::forget(const QStringList& stems) {
  change([&](QHash<QString, Mark>& marks) {
    for (const QString& s : stems) marks.remove(s);
  });
}

QStringList changed_export_targets(const QString& root, const QString& out_dir) {
  const Items src = collect(root);
  const QStringList names = out_names(src.items);
  const QDir lbl_out(QDir(out_dir).filePath(QStringLiteral("labels")));
  QStringList out;
  for (size_t i = 0; i < src.items.size(); ++i) {
    const QString target = lbl_out.filePath(names[static_cast<qsizetype>(i)] + QStringLiteral(".txt"));
    if (QFileInfo::exists(target) && read_bytes(target) != read_bytes(src.items[i].label)) out << target;
  }
  return out;
}

QString TrainingSet::image_path(const QString& stem) const {
  return QDir(dir).filePath(QStringLiteral("images/%1.jpg").arg(stem));
}

QString TrainingSet::label_path(const QString& stem) const {
  return QDir(dir).filePath(QStringLiteral("labels/%1.txt").arg(stem));
}

TrainingSet load_training_set(const QString& dir) {
  QString base = QDir(dir).absolutePath();
  const QString leaf = QFileInfo(base).fileName();
  if ((leaf == QStringLiteral("images") || leaf == QStringLiteral("labels")) &&
      QFileInfo(QDir(base).filePath(QStringLiteral("../images"))).isDir()) {
    base = QFileInfo(base).dir().absolutePath();
  }
  const QDir images(QDir(base).filePath(QStringLiteral("images")));
  if (!images.exists()) {
    throw std::runtime_error(
        QStringLiteral("No images/ folder in %1.\nChoose a folder made by File › Export Training Labels… "
                       "(images/, labels/, data.yaml).")
            .arg(QDir::toNativeSeparators(base))
            .toStdString());
  }
  TrainingSet s;
  s.dir = base;
  for (const QString& name : images.entryList({QStringLiteral("*.jpg")}, QDir::Files, QDir::Name)) {
    s.stems << QFileInfo(name).completeBaseName();
  }
  const QDir labels(QDir(base).filePath(QStringLiteral("labels")));
  const QSet<QString> have(s.stems.begin(), s.stems.end());
  for (const QString& name : labels.entryList({QStringLiteral("*.txt")}, QDir::Files, QDir::Name)) {
    if (!have.contains(QFileInfo(name).completeBaseName())) s.missing_images << labels.filePath(name);
  }
  return s;
}

}  // namespace dr
