#include "core/training_export.h"

#include "core/classes.h"
#include "core/label_io.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSet>

#include <stdexcept>

namespace dr {

namespace {

void copy_file(const QString& src, const QString& dst) {
  QFile::remove(dst);
  if (!QFile::copy(src, dst)) {
    throw std::runtime_error(QStringLiteral("Could not copy %1 to %2").arg(src, dst).toStdString());
  }
}

struct Item {
  const Video* video;
  QString label, image, stem;
};

}  // namespace

QString training_data_yaml() {
  const auto& classes = pcc_classes();
  QString out = QStringLiteral("path: .\ntrain: images\nval: images\nnc: %1\nnames:\n").arg(classes.size());
  for (const auto& c : classes) out += QStringLiteral("  %1: %2\n").arg(c.id).arg(c.name);
  return out;
}

TrainingExport export_training_labels(const std::vector<const Video*>& videos, const QString& out_dir,
                                      const std::function<bool(int, int)>& progress) {
  TrainingExport r;
  std::vector<Item> items;
  for (const Video* v : videos) {
    if (!v) continue;
    const QDir dir(QDir(v->review_dir()).filePath(QStringLiteral("labels_reviewed")));
    for (const QString& name : dir.entryList({QStringLiteral("*.txt")}, QDir::Files, QDir::Name)) {
      const QString stem = QFileInfo(name).completeBaseName();
      const QString image = QDir(v->dir).filePath(QStringLiteral("labels/images/%1.jpg").arg(stem));
      if (!QFileInfo::exists(image)) {
        r.missing_images << QDir::toNativeSeparators(dir.filePath(name));
        continue;
      }
      items.push_back({v, dir.filePath(name), image, stem});
    }
  }

  const QString img_out = QDir(out_dir).filePath(QStringLiteral("images"));
  const QString lbl_out = QDir(out_dir).filePath(QStringLiteral("labels"));
  if (!QDir().mkpath(img_out) || !QDir().mkpath(lbl_out)) {
    throw std::runtime_error(QStringLiteral("Could not create %1").arg(out_dir).toStdString());
  }
  const int total = static_cast<int>(items.size());
  QSet<QString> used;
  QSet<const Video*> with_frames;
  for (const Item& it : items) {
    if (progress && progress(r.frames, total)) {
      r.canceled = true;
      break;
    }
    QString name = it.stem;
    if (used.contains(name)) name += QStringLiteral("__") + QFileInfo(it.video->dir).fileName();
    used.insert(name);
    copy_file(it.image, QDir(img_out).filePath(name + QStringLiteral(".jpg")));
    copy_file(it.label, QDir(lbl_out).filePath(name + QStringLiteral(".txt")));
    with_frames.insert(it.video);
    ++r.frames;
  }
  r.videos = static_cast<int>(with_frames.size());
  atomic_write_text(QDir(out_dir).filePath(QStringLiteral("data.yaml")), training_data_yaml());
  if (progress && !r.canceled) progress(total, total);
  return r;
}

}  // namespace dr
