#include "core/training_export.h"

#include "core/classes.h"
#include "core/label_io.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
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
  QSet<QString> used, with_frames;
  for (const Item& it : src.items) {
    if (progress && progress(r.frames, total)) {
      r.canceled = true;
      break;
    }
    QString name = it.stem;
    if (used.contains(name)) name += QStringLiteral("__") + QFileInfo(it.video_dir).dir().dirName();  // its project
    for (int n = 2; used.contains(name); ++n) name = it.stem + QStringLiteral("__%1").arg(n);
    used.insert(name);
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

}  // namespace dr
