// Settings, sign-in, flag comment, and keyboard shortcut dialogs (trimmed from DistressReview).
#pragma once


#include <QDialog>
#include <QMap>
#include <QSet>
#include <QString>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QTableWidget;
class QSettings;

namespace dr {


struct SamSettings {
  QString model;       // kSamModelAuto / kSamModelBase / kSamModelTiny
  QString models_dir;  // '' = default locations
  QString device;      // kSamDeviceAuto / kSamDeviceGpu / kSamDeviceCpu
};

class SettingsDialog : public QDialog {
  Q_OBJECT

 public:
  SettingsDialog(const QString& reviewer, double long_slab_ft, const SamSettings& sam, const QString& sam_device_info,
                 QWidget* parent = nullptr);

  QString reviewer() const;
  double long_slab_ft() const;
  SamSettings sam_settings() const;

 private:
  QLineEdit* reviewer_;
  QDoubleSpinBox* long_ft_;
  QComboBox* sam_model_;
  QLineEdit* sam_dir_;
  QComboBox* sam_device_;
};

// Recent reviewer names (QSettings "recent_reviewers", newline-separated, shared with the Python app).
QStringList recent_reviewers(const QSettings& settings);
void remember_reviewer(QSettings& settings, const QString& name);  // also sets "reviewer"

// "Who is reviewing?" at every start: several people may share one PC or Windows account.
class SignInDialog : public QDialog {
  Q_OBJECT

 public:
  SignInDialog(const QStringList& recent, const QString& current, bool startup, QWidget* parent = nullptr);
  QString value() const;

 private:
  QComboBox* name_;
};

class FlagDialog : public QDialog {
  Q_OBJECT

 public:
  FlagDialog(const QString& comment, QWidget* parent = nullptr);
  bool flagged() const;
  QString comment() const;

 private:
  QCheckBox* flagged_;
  QLineEdit* comment_;
};

// File › Export Training Labels…: the folder to export from (a video, a project, or a folder of projects) and the
// folder to export to. Shows how many corrected frames the source has (scanned when it changes).
class ExportTrainingDialog : public QDialog {
  Q_OBJECT

 public:
  ExportTrainingDialog(const QString& from, const QString& to, QWidget* parent = nullptr);
  QString from() const;
  QString to() const;
  QString summary() const;  // the count line under "Export from"
  bool can_export() const;  // the Export button is enabled

 private:
  void rescan();
  void update_ok();
  QLineEdit *from_, *to_;
  QLabel* summary_;
  QPushButton* ok_;
  int frames_ = 0;
};

class ShortcutsDialog : public QDialog {
  Q_OBJECT

 public:
  explicit ShortcutsDialog(QWidget* parent = nullptr);
};

}  // namespace dr
