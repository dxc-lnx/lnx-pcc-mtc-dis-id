// PCC distress classes: the 19 classes of the PCC model (labels/data.yaml, in training order), display colours,
// and which ones are counted per slab (the distress columns of slabs.csv, pcc_core/config.py DISTRESS_COLUMNS).
#pragma once

#include <QColor>
#include <QHash>
#include <QString>
#include <QStringList>

#include <vector>

namespace dr {

struct PccClass {
  int id;
  QString name;
  QColor color;
  bool counted;  // a column of slabs.csv (joints are not counted)
};

const std::vector<PccClass>& pcc_classes();

// Class for an id; unknown ids get a grey placeholder ("class <id>") so odd label files still display.
PccClass class_get(int id);

// Id for a class name, or -1.
int class_id_by_name(const QString& name);

// The per-slab count columns of slabs.csv, in order.
const QStringList& counted_columns();

// Divided slab severity, computed per slab from the counts (not a model class): Divided_slab-H, -L, -M, in
// slabs.csv order (right after Corner_break-M).
const QStringList& divided_columns();

// "L", "M" or "H" when the slab is divided, else "". Mirrors pcc_core.counting.divided_slab_level: 4 or more
// Piece and at least one crack; the majority severity is the one with the most Linear_cracking + Corner_break
// (a tie goes to the higher one); the MTC table by pieces 4-5 / 6-8 / more than 8: L -> L L M, M -> L M H,
// H -> M H H.
QString divided_level(const QHash<QString, int>& counts);

// MTC: a Divided_slab-M or -H slab is a shattered slab (a major structural distress) and no other distress is
// counted for it. Returns `counts` with every counted class but Piece set to 0 when Divided_slab-M or -H is 1,
// else unchanged. For the results CSV (pcc_core.counting.shattered_counts); the panel shows the real counts.
QHash<QString, int> shattered_counts(QHash<QString, int> counts);

}  // namespace dr
