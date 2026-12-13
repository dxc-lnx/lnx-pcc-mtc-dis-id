#include "core/classes.h"

namespace dr {

const std::vector<PccClass>& pcc_classes() {
  // Severity shades: H dark, M mid, L light (my call; display only)
  static const std::vector<PccClass> classes = {
      {0, QStringLiteral("Corner_break-H"), QColor(200, 120, 0), true},
      {1, QStringLiteral("Corner_break-L"), QColor(255, 210, 120), true},
      {2, QStringLiteral("Corner_break-M"), QColor(240, 165, 40), true},
      {3, QStringLiteral("Linear_cracking-H"), QColor(0, 120, 120), true},
      {4, QStringLiteral("Linear_cracking-L"), QColor(130, 230, 220), true},
      {5, QStringLiteral("Linear_cracking-M"), QColor(30, 190, 180), true},
      {6, QStringLiteral("Longitudinal_joint-Left"), QColor(0xe8, 0x77, 0x5a), false},
      {7, QStringLiteral("Longitudinal_joint-Right"), QColor(0xe0, 0xe0, 0xe0), false},
      {8, QStringLiteral("Patch-H"), QColor(110, 40, 200), true},
      {9, QStringLiteral("Patch-L"), QColor(205, 175, 255), true},
      {10, QStringLiteral("Patch-M"), QColor(160, 110, 245), true},
      {11, QStringLiteral("Piece"), QColor(190, 190, 205), true},
      {12, QStringLiteral("Scaling-H"), QColor(210, 80, 0), true},
      {13, QStringLiteral("Scaling-L"), QColor(255, 190, 140), true},
      {14, QStringLiteral("Scaling-M"), QColor(250, 135, 50), true},
      {15, QStringLiteral("Spalling-H"), QColor(190, 0, 20), true},
      {16, QStringLiteral("Spalling-L"), QColor(255, 140, 150), true},
      {17, QStringLiteral("Spalling-M"), QColor(240, 50, 70), true},
      {18, QStringLiteral("Transverse_joint"), QColor(225, 80, 225), false},  // magenta: joint lines are yellow
  };
  return classes;
}

PccClass class_get(int id) {
  const auto& all = pcc_classes();
  if (id >= 0 && id < static_cast<int>(all.size())) return all[id];
  return {id, QStringLiteral("class %1").arg(id), QColor(150, 150, 150), false};
}

int class_id_by_name(const QString& name) {
  for (const auto& c : pcc_classes()) {
    if (c.name == name) return c.id;
  }
  return -1;
}

const QStringList& counted_columns() {
  static const QStringList cols = [] {
    QStringList out;
    for (const auto& c : pcc_classes()) {
      if (c.counted) out << c.name;
    }
    return out;
  }();
  return cols;
}

const QStringList& divided_columns() {
  static const QStringList cols{QStringLiteral("Divided_slab-H"), QStringLiteral("Divided_slab-L"),
                                QStringLiteral("Divided_slab-M")};
  return cols;
}

QString divided_level(const QHash<QString, int>& counts) {
  const int pieces = counts.value(QStringLiteral("Piece"));
  const QString sev[] = {QStringLiteral("H"), QStringLiteral("M"), QStringLiteral("L")};  // higher first: wins ties
  int cracks[3], total = 0;
  for (int i = 0; i < 3; ++i) {
    cracks[i] = counts.value(QStringLiteral("Linear_cracking-") + sev[i]) + counts.value(QStringLiteral("Corner_break-") + sev[i]);
    total += cracks[i];
  }
  if (pieces < 4 || total <= 0) return {};
  int major = 0;
  for (int i = 1; i < 3; ++i) {
    if (cracks[i] > cracks[major]) major = i;
  }
  static const char* table[3][3] = {{"M", "H", "H"}, {"L", "M", "H"}, {"L", "L", "M"}};  // rows H, M, L
  return QString::fromLatin1(table[major][pieces <= 5 ? 0 : pieces <= 8 ? 1 : 2]);
}

QHash<QString, int> shattered_counts(QHash<QString, int> counts) {
  if (counts.value(QStringLiteral("Divided_slab-M")) != 1 && counts.value(QStringLiteral("Divided_slab-H")) != 1)
    return counts;
  for (const QString& c : counted_columns()) {
    if (c != QStringLiteral("Piece") && counts.contains(c)) counts[c] = 0;
  }
  return counts;
}

}  // namespace dr
