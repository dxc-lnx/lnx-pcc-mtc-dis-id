// PCC Review entry point. (Task 3 placeholder: shows one image in the canvas; the review window comes next.)
#include "ui/canvas.h"

#include <QApplication>
#include <QIcon>

int main(int argc, char** argv) {
  QApplication app(argc, argv);
  QCoreApplication::setOrganizationName(QStringLiteral("MTC"));
  QCoreApplication::setApplicationName(QStringLiteral("PCC Review"));
  QApplication::setWindowIcon(QIcon(QStringLiteral(":/app_icon_256.png")));
  dr::Canvas canvas;
  if (argc > 1) {
    canvas.load(QString::fromLocal8Bit(argv[1]), [](double w, double h) { return std::make_pair(w, h); }, {}, {});
  }
  canvas.resize(900, 900);
  canvas.show();
  return QApplication::exec();
}
