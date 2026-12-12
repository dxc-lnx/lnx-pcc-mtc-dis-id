// PCC Review: slab-by-slab review of joint-based PCC results. Usage: PccReview [output/<project>]
#include "ui/main_window.h"

#include <QApplication>
#include <QIcon>

int main(int argc, char** argv) {
  QApplication app(argc, argv);
  QCoreApplication::setOrganizationName(QStringLiteral("MTC"));
  QCoreApplication::setApplicationName(QStringLiteral("PCC Review"));
  QApplication::setWindowIcon(QIcon(QStringLiteral(":/app_icon_256.png")));
  dr::MainWindow w(argc > 1 ? QString::fromLocal8Bit(argv[1]) : QString());
  w.show();
  return QApplication::exec();
}
