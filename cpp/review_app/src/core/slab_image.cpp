#include "core/slab_image.h"

#include "core/classes.h"

#include <QDir>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <stdexcept>

namespace dr {

int best_slab_frame(const Video& v, const JointSet& js, const SlabDef& slab, const std::vector<int>& frames) {
  const int a = js.index_of(slab.near), b = js.index_of(slab.far);
  if (frames.empty() || a < 0 || b < 0) return -1;
  const double c = v.run.imgsz / 2.0;
  int best = frames.front();
  double best_d = 1e300;
  for (int f : frames) {
    const int p = v.processed(f);
    const double d = std::fabs((js.y_at(a, p, c) + js.y_at(b, p, c)) / 2 - c);
    if (d < best_d) best = f, best_d = d;
  }
  return best;
}

QString render_slab_image(const Video& v, const JointSet& js, const SlabDef& slab, const Polygons& polys,
                          int video_frame, const QString& video_dir) {
  cv::Mat img = cv::imread(v.image_path(video_frame).toStdString(), cv::IMREAD_COLOR);
  if (img.empty()) throw std::runtime_error(("cannot read " + v.image_path(video_frame)).toStdString());
  const double w = img.cols, h = img.rows;
  for (const Polygon& p : polys) {
    if (p.pts.size() < 3) continue;
    std::vector<cv::Point> pts;
    for (const auto& q : p.pts) pts.emplace_back(cvRound(q.x * w), cvRound(q.y * h));
    const QColor col = class_get(p.cls).color;
    const cv::Scalar bgr(col.blue(), col.green(), col.red());
    cv::polylines(img, pts, true, bgr, 2, cv::LINE_AA);
    cv::Moments m = cv::moments(pts);
    if (m.m00 != 0) {
      cv::putText(img, class_get(p.cls).name.toStdString(), {cvRound(m.m10 / m.m00), cvRound(m.m01 / m.m00)},
                  cv::FONT_HERSHEY_SIMPLEX, 0.4, bgr, 1, cv::LINE_AA);
    }
  }
  for (const JointDraw& j : joint_lines(v, js, &slab, v.processed(video_frame))) {
    const cv::Scalar color = j.on_slab ? cv::Scalar(0, 255, 255) : cv::Scalar(200, 200, 200);
    cv::line(img, {cvRound(j.line.xl), cvRound(j.line.yl)}, {cvRound(j.line.xr), cvRound(j.line.yr)}, color,
             j.on_slab && j.how != QStringLiteral("estimated") ? 3 : 1, cv::LINE_AA);
    const std::string label = (j.how == QStringLiteral("estimated") ? j.key + QStringLiteral(" (est.)") : j.key).toStdString();
    const int tx = std::clamp(cvRound(j.line.xr) + 4, 0, img.cols - 9 * static_cast<int>(label.size()));
    const int ty = std::clamp(cvRound(j.line.yr) + 5, 14, img.rows - 8);
    cv::putText(img, label, {tx, ty}, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
  }
  cv::putText(img, ("Slab " + slab.near + QStringLiteral("-") + slab.far).toStdString(),
              {img.cols / 2 - 60, img.rows / 2}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 0}, 2, cv::LINE_AA);
  const QString rel = QStringLiteral("review/slabs/slab_%1_%2.jpg").arg(slab.near, slab.far);
  const QString dir = video_dir.isEmpty() ? v.dir : video_dir;
  QDir(dir).mkpath(QStringLiteral("review/slabs"));
  if (!cv::imwrite(QDir(dir).filePath(rel).toStdString(), img, {cv::IMWRITE_JPEG_QUALITY, 92})) {
    throw std::runtime_error(("cannot write " + QDir(dir).filePath(rel)).toStdString());
  }
  return rel;
}

}  // namespace dr
