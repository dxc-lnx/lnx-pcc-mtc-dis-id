// PCC distress classes: the 19 classes of the PCC model (labels/data.yaml, in training order), display colours,
// and which ones are counted per slab (the distress columns of slabs.csv, pcc_core/config.py DISTRESS_COLUMNS).
#pragma once

#include <QColor>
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

}  // namespace dr
