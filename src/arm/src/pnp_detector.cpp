// 实现检测框约束下的矩形筛选与 solvePnP 位姿估计流程。
#include <arm/pnp_detector.hpp>

#include <algorithm>
#include <cmath>
#include <opencv2/highgui.hpp>
#include <stdexcept>
#include <string>

namespace arm
{
namespace
{
constexpr bool kEnableGammaCorrection = true;
constexpr double kGamma = 0.7;
constexpr int kMaskExpandPixels = 3;
constexpr double kUndistortAlpha = 1.0;
constexpr char kPnpPreviewWindowName[] = "pnp_box";

const Detection * findLargestDetection(const std::vector<Detection> & detections)
{
  if (detections.empty()) {
    return nullptr;
  }

  return &*std::max_element(
    detections.begin(), detections.end(), [](const Detection & lhs, const Detection & rhs) {
      const int lhs_area = lhs.box.area();
      const int rhs_area = rhs.box.area();
      if (lhs_area != rhs_area) {
        return lhs_area < rhs_area;
      }
      return lhs.confidence < rhs.confidence;
    });
}

// 伽马校正查找表只依赖编译期常量 kGamma，首次调用时构建一次后复用，避免每帧重建。
const cv::Mat & gammaLut()
{
  static const cv::Mat lut = [] {
    cv::Mat table(1, 256, CV_8UC1);
    unsigned char * table_data = table.ptr<unsigned char>();
    for (int i = 0; i < 256; ++i) {
      const double normalized = static_cast<double>(i) / 255.0;
      table_data[i] = cv::saturate_cast<unsigned char>(std::pow(normalized, kGamma) * 255.0);
    }
    return table;
  }();
  return lut;
}

cv::Mat applyGammaCorrection(const cv::Mat & frame)
{
  if (!kEnableGammaCorrection) {
    return frame;
  }

  cv::Mat corrected;
  cv::LUT(frame, gammaLut(), corrected);
  return corrected;
}

void showPreviewFrame(const cv::Mat & frame)
{
  // PnP 任务从开始等箱子索引到最终解算都复用同一个预览窗口。
  cv::imshow(kPnpPreviewWindowName, frame);
  cv::waitKey(1);
}

void drawDetections(cv::Mat & preview, const std::vector<Detection> & detections)
{
  // 预览图上保留 YOLO 检测结果，便于区分“没检测到箱子”和“检测到了但 PnP 失败”。
  for (const Detection & detection : detections) {
    const cv::Rect image_bounds(0, 0, preview.cols, preview.rows);
    const cv::Rect box = detection.box & image_bounds;
    if (box.empty()) {
      continue;
    }

    cv::rectangle(preview, box, detection.color, 2);
    cv::putText(
      preview, std::to_string(detection.class_id), box.tl() + cv::Point(0, -4),
      cv::FONT_HERSHEY_SIMPLEX, 0.6, detection.color, 2);
  }
}
}  // namespace

PnpDetector::PnpDetector(std::shared_ptr<Inference> inference)
: inference_(std::move(inference)),
  clahe_(cv::createCLAHE(2.0)),
  dilate_kernel_(cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)))
{
  if (!inference_) {
    throw std::invalid_argument("PnpDetector 需要有效的 Inference 实例");
  }
  initPnpParameters();
}

std::optional<PnpResult> PnpDetector::detectOnce(const cv::Mat & frame)
{
  if (frame.empty()) {
    return std::nullopt;
  }

  const cv::Mat gamma_frame = applyGammaCorrection(frame);
  // 先整帧去畸变到新的针孔模型，再在该图像坐标系中完成检测、轮廓提取与 PnP。
  cv::Mat undistorted_frame = makeUndistortedFrame(gamma_frame);
  cv::Mat preview = undistorted_frame.clone();

  cv::Mat gray;
  cv::cvtColor(undistorted_frame, gray, cv::COLOR_BGR2GRAY);
  cv::GaussianBlur(gray, gray, cv::Size(5, 5), 10, 20);
  // 使用 CLAHE 提升局部对比度，增强边缘可见性，便于后续矩形轮廓提取。
  clahe_->apply(gray, gray);

  cv::Mat edges;
  cv::Canny(gray, edges, 50, 150);

  const auto detections = inference_->run(undistorted_frame);
  drawDetections(preview, detections);
  if (detections.empty()) {
    showPreviewFrame(preview);
    return std::nullopt;
  }

  cv::Mat mask = cv::Mat::zeros(cv::Size(undistorted_frame.cols, undistorted_frame.rows), CV_8UC1);
  const Detection * largest_detection = findLargestDetection(detections);
  if (!largest_detection) {
    showPreviewFrame(preview);
    return std::nullopt;
  }

  cv::Rect box = largest_detection->box;
  // 参考项目会对检测框做固定像素外扩，避免目标边缘恰好落在框外导致轮廓被截断。
  box.x -= kMaskExpandPixels;
  box.y -= kMaskExpandPixels;
  box.width += 2 * kMaskExpandPixels;
  box.height += 2 * kMaskExpandPixels;
  box &= cv::Rect(0, 0, undistorted_frame.cols, undistorted_frame.rows);
  if (box.width > 0 && box.height > 0) {
    cv::rectangle(mask, box, cv::Scalar(255), -1);
  }

  std::vector<cv::Point2f> best_rect_points;
  // 只在目标检测框覆盖的区域内寻找矩形，减少背景干扰。
  checkRect(edges, mask, best_rect_points);
  if (best_rect_points.size() != 4) {
    showPreviewFrame(preview);
    return std::nullopt;
  }

  best_rect_points = sortRectanglePoints(best_rect_points);

  cv::Mat rvec;
  cv::Mat tvec;
  // 图像点来自去畸变后的图像，因此这里直接使用对应的新内参，不再二次去畸变点。
  const bool success = cv::solvePnP(
    object_points_, best_rect_points, undistorted_camera_matrix_, cv::noArray(), rvec, tvec, false,
    cv::SOLVEPNP_IPPE);

  if (!success || tvec.empty()) {
    showPreviewFrame(preview);
    return std::nullopt;
  }

  for (int i = 0; i < 4; ++i) {
    const cv::Point start = best_rect_points[i];
    const cv::Point end = best_rect_points[(i + 1) % 4];
    cv::line(preview, start, end, cv::Scalar(0, 255, 0), 2);
    cv::circle(preview, start, 4, cv::Scalar(0, 0, 255), -1);
  }
  showPreviewFrame(preview);

  return PnpResult{tvec.at<double>(0, 0), tvec.at<double>(1, 0), tvec.at<double>(2, 0)};
}

std::optional<int> PnpDetector::detectBoxIndex(const cv::Mat & frame)
{
  const auto target = detectPrimaryTarget(frame);
  if (!target) {
    return std::nullopt;
  }

  return target->class_id;
}

std::optional<PnpDetectionTarget> PnpDetector::detectPrimaryTarget(const cv::Mat & frame)
{
  if (frame.empty()) {
    return std::nullopt;
  }

  const cv::Mat gamma_frame = applyGammaCorrection(frame);
  // YOLO 目标框走同一套去畸变与预览逻辑，保证曝光测光、索引发布和 PnP 坐标系一致。
  cv::Mat undistorted_frame = makeUndistortedFrame(gamma_frame);
  cv::Mat preview = undistorted_frame.clone();
  const auto detections = inference_->run(undistorted_frame);
  drawDetections(preview, detections);
  showPreviewFrame(preview);
  const Detection * largest_detection = findLargestDetection(detections);
  if (!largest_detection) {
    return std::nullopt;
  }

  return PnpDetectionTarget{
    largest_detection->class_id,
    largest_detection->confidence,
    largest_detection->box};
}

void PnpDetector::initPnpParameters()
{
  camera_matrix_ = (cv::Mat_<double>(3, 3) <<
    331.108119, 0.000000, 329.710143,
    0.000000, 331.215455, 243.548501,
    0.000000, 0.000000, 1.000000);


  dist_coeffs_ = (cv::Mat_<double>(1, 5) <<
    -0.017538,-0.016338,-0.001018,-0.000804,0.000000);

  constexpr float width = 0.25F;
  constexpr float height = 0.25F;
  object_points_.clear();
  // 目标物被建模为位于 Z=0 平面上的矩形，四点顺序需与图像点顺序一致。
  object_points_.push_back(cv::Point3f(-width / 2.0F, -height / 2.0F, 0.0F));
  object_points_.push_back(cv::Point3f(width / 2.0F, -height / 2.0F, 0.0F));
  object_points_.push_back(cv::Point3f(width / 2.0F, height / 2.0F, 0.0F));
  object_points_.push_back(cv::Point3f(-width / 2.0F, height / 2.0F, 0.0F));
}

void PnpDetector::ensureUndistortMaps(const cv::Size & image_size)
{
  if (
    image_size == undistort_map_size_ &&
    !undistort_map_x_.empty() &&
    !undistort_map_y_.empty()) {
    return;
  }

  // alpha=1 尽量保留广角视场；代价是黑边更多，但不会过早裁掉边缘信息。
  undistorted_camera_matrix_ = cv::getOptimalNewCameraMatrix(
    camera_matrix_, dist_coeffs_, image_size, kUndistortAlpha, image_size);
  cv::initUndistortRectifyMap(
    camera_matrix_, dist_coeffs_, cv::Mat(), undistorted_camera_matrix_, image_size, CV_16SC2,
    undistort_map_x_, undistort_map_y_);
  undistort_map_size_ = image_size;
}

cv::Mat PnpDetector::makeUndistortedFrame(const cv::Mat & frame)
{
  // remap 使用缓存映射表，避免每帧重复计算去畸变映射。
  ensureUndistortMaps(frame.size());

  cv::Mat undistorted_frame;
  cv::remap(frame, undistorted_frame, undistort_map_x_, undistort_map_y_, cv::INTER_LINEAR);
  return undistorted_frame;
}

std::vector<cv::Point2f> PnpDetector::checkRect(
  cv::Mat & edge,
  const cv::Mat & mask,
  std::vector<cv::Point2f> & best_rect_points) const
{
  cv::bitwise_and(edge, mask, edge);

  cv::dilate(edge, edge, dilate_kernel_);

  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;
  cv::findContours(edge, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

  double best_area = 0.0;
  for (const auto & contour : contours) {
    const double area = cv::contourArea(contour);
    // 先过滤掉过小轮廓，避免噪声边缘参与后续拟合。
    if (area < 1000.0) {
      continue;
    }

    std::vector<cv::Point2f> approx;
    const double epsilon = 0.02 * cv::arcLength(contour, true);
    cv::approxPolyDP(contour, approx, epsilon, true);

    // 候选目标必须是凸四边形。
    if (approx.size() != 4 || !cv::isContourConvex(approx)) {
      continue;
    }

    const double approx_area = cv::contourArea(approx);
    if (approx_area < 1000.0) {
      continue;
    }

  // 轮廓面积与拟合四边形面积之比优先对齐参考项目，再叠加当前项目的额外约束。
  const double area_ratio = area / approx_area;
  if (area_ratio < 0.8 || area_ratio > 1.2) {
    continue;
  }

    const cv::RotatedRect min_rect = cv::minAreaRect(approx);
    const float rect_w = min_rect.size.width;
    const float rect_h = min_rect.size.height;
    if (rect_w < 1e-3F || rect_h < 1e-3F) {
      continue;
    }

    // 保留当前项目的宽高比约束，抑制明显偏离箱面形状的候选。
    const float wh_ratio = std::max(rect_w, rect_h) / std::min(rect_w, rect_h);
    if (wh_ratio > 1.8F) {
      continue;
    }

    // 保留当前项目的填充率过滤，继续作为误检保护条件。
    const double fill_ratio = approx_area / (rect_w * rect_h);
    if (fill_ratio < 0.5 || fill_ratio > 1.15) {
      continue;
    }

    std::vector<float> angles;
    for (int j = 0; j < 4; ++j) {
      const cv::Point2f a = approx[(j + 3) % 4];
      const cv::Point2f b = approx[j];
      const cv::Point2f c = approx[(j + 1) % 4];
      const cv::Point2f v1 = a - b;
      const cv::Point2f v2 = c - b;

      const float len1 = std::sqrt(v1.x * v1.x + v1.y * v1.y);
      const float len2 = std::sqrt(v2.x * v2.x + v2.y * v2.y);
      if (len1 < 1e-6F || len2 < 1e-6F) {
        continue;
      }

      float cos_value = (v1.x * v2.x + v1.y * v2.y) / (len1 * len2);
      cos_value = std::max(-1.0F, std::min(1.0F, cos_value));
      angles.push_back(std::acos(cos_value) * 180.0F / CV_PI);
    }

    if (angles.size() != 4) {
      continue;
    }

    // 角度范围对齐参考项目，允许一定透视但排除明显非矩形候选。
    const float min_angle = *std::min_element(angles.begin(), angles.end());
    const float max_angle = *std::max_element(angles.begin(), angles.end());
    if (min_angle < 30.0F || max_angle > 150.0F) {
      continue;
    }

    // 在多个合法候选中优先保留面积最大的一个。
    if (area > best_area) {
      best_area = area;
      best_rect_points = approx;
    }
  }

  return best_rect_points;
}

std::vector<cv::Point2f> PnpDetector::sortRectanglePoints(std::vector<cv::Point2f> points)
{
  if (points.size() != 4) {
    return points;
  }

  cv::Point2f center(0, 0);
  for (const auto & point : points) {
    center += point;
  }
  center *= 0.25F;

  // 先按相对中心点的极角排序，确保四个角按顺时针或逆时针排列。
  std::sort(points.begin(), points.end(), [center](const cv::Point2f & lhs, const cv::Point2f & rhs) {
    return std::atan2(lhs.y - center.y, lhs.x - center.x) <
           std::atan2(rhs.y - center.y, rhs.x - center.x);
  });

  int top_left_index = 0;
  float min_sum = points[0].x + points[0].y;
  for (int i = 1; i < 4; ++i) {
    const float sum = points[i].x + points[i].y;
    if (sum < min_sum) {
      min_sum = sum;
      top_left_index = i;
    }
  }

  // 再把左上角旋转到首位，得到与 object_points_ 对应的稳定点序。
  std::vector<cv::Point2f> sorted(4);
  for (int i = 0; i < 4; ++i) {
    sorted[i] = points[(top_left_index + i) % 4];
  }
  return sorted;
}

}  // namespace arm
