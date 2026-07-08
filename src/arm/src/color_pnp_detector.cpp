// 实现参考 BoxIdentify 的色块正方形角点提取与 solvePnP 中心点位姿估计流程。
#include <arm/color_pnp_detector.hpp>

#include <algorithm>
#include <cmath>
#include <string>

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace arm
{
namespace
{
constexpr float kSquareSide = 0.25F;
constexpr double kMinContourArea = 1000.0;
constexpr double kApproxEpsilonRatio = 0.02;
constexpr double kMinAreaRatio = 0.8;
constexpr double kMaxAreaRatio = 1.2;
constexpr float kMinCornerAngle = 30.0F;
constexpr float kMaxCornerAngle = 150.0F;
constexpr char kPreviewWindowName[] = "color_pnp";
constexpr char kEdgeWindowName[] = "color_pnp_edge";

void showPreviewFrames(const cv::Mat & preview, const cv::Mat & edges)
{
  cv::imshow(kPreviewWindowName, preview);
  cv::imshow(kEdgeWindowName, edges);
  cv::waitKey(1);
}

}  // namespace

ColorPnpDetector::ColorPnpDetector()
: clahe_(cv::createCLAHE(2.0)),
  dilate_kernel_(cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)))
{
  initPnpParameters();
}

void ColorPnpDetector::initPnpParameters()
{
  camera_matrix_ = (cv::Mat_<double>(3, 3) <<
    331.108119, 0.000000, 329.710143,
    0.000000, 331.215455, 243.548501,
    0.000000, 0.000000, 1.000000);

  dist_coeffs_ = (cv::Mat_<double>(1, 5) <<
    -0.017538, -0.016338, -0.001018, -0.000804, 0.000000);

  const float half = kSquareSide / 2.0F;
  object_points_.clear();
  // 正方形以中心为原点平放于 Z=0 平面，四角顺序为左上、右上、右下、左下。
  object_points_.push_back(cv::Point3f(-half, -half, 0.0F));
  object_points_.push_back(cv::Point3f(half, -half, 0.0F));
  object_points_.push_back(cv::Point3f(half, half, 0.0F));
  object_points_.push_back(cv::Point3f(-half, half, 0.0F));
}

std::optional<PnpResult> ColorPnpDetector::detectOnce(const cv::Mat & frame)
{
  if (frame.empty()) {
    return std::nullopt;
  }

  cv::Mat undistorted;
  cv::undistort(frame, undistorted, camera_matrix_, dist_coeffs_);

  cv::Mat preview = undistorted.clone();

  cv::Mat gray;
  cv::cvtColor(undistorted, gray, cv::COLOR_BGR2GRAY);
  cv::GaussianBlur(gray, gray, cv::Size(5, 5), 10, 20);
  clahe_->apply(gray, gray);

  cv::Mat edges;
  cv::Canny(gray, edges, 50, 150);

  std::vector<cv::Point2f> corners = checkRect(edges);
  if (corners.size() != 4) {
    showPreviewFrames(preview, edges);
    return std::nullopt;
  }

  corners = sortSquarePoints(corners);

  for (int i = 0; i < 4; ++i) {
    cv::line(preview, corners[i], corners[(i + 1) % 4], cv::Scalar(0, 255, 0), 3);
    cv::circle(preview, corners[i], 8, cv::Scalar(0, 0, 255), -1);
    cv::putText(
      preview, std::to_string(i), corners[i] + cv::Point2f(5.0F, 5.0F),
      cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
  }

  std::vector<cv::Point2f> normalized_points;
  const cv::Mat zero_dist_coeffs = cv::Mat::zeros(dist_coeffs_.size(), dist_coeffs_.type());
  cv::undistortPoints(corners, normalized_points, camera_matrix_, zero_dist_coeffs);

  cv::Mat rvec;
  cv::Mat tvec;
  const bool success = cv::solvePnP(
    object_points_, normalized_points, cv::Mat::eye(3, 3, CV_64F),
    cv::Mat::zeros(4, 1, CV_64F), rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);

  if (!success || tvec.empty()) {
    showPreviewFrames(preview, edges);
    return std::nullopt;
  }

  cv::drawFrameAxes(
    preview, camera_matrix_, zero_dist_coeffs, rvec, tvec, 0.05);
  showPreviewFrames(preview, edges);

  return PnpResult{tvec.at<double>(0, 0), tvec.at<double>(1, 0), tvec.at<double>(2, 0)};
}

std::vector<cv::Point2f> ColorPnpDetector::checkRect(cv::Mat & edge) const
{
  cv::dilate(edge, edge, dilate_kernel_);

  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;
  cv::findContours(edge, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

  double best_area = 0.0;
  std::vector<cv::Point2f> best_rect_points;

  for (const auto & contour : contours) {
    const double area = cv::contourArea(contour);
    if (area < kMinContourArea) {
      continue;
    }

    std::vector<cv::Point2f> approx;
    const double epsilon = kApproxEpsilonRatio * cv::arcLength(contour, true);
    cv::approxPolyDP(contour, approx, epsilon, true);

    if (approx.size() != 4 || !cv::isContourConvex(approx)) {
      continue;
    }

    const double approx_area = cv::contourArea(approx);
    if (approx_area < 1.0) {
      continue;
    }

    const double area_ratio = area / approx_area;
    if (area_ratio < kMinAreaRatio || area_ratio > kMaxAreaRatio) {
      continue;
    }

    std::vector<float> angles;
    angles.reserve(4);
    for (int j = 0; j < 4; ++j) {
      const cv::Point2f a = approx[j];
      const cv::Point2f b = approx[(j + 1) % 4];
      const cv::Point2f c = approx[(j + 2) % 4];
      const cv::Point2f v1 = a - b;
      const cv::Point2f v2 = c - b;

      const float len1 = std::sqrt(v1.x * v1.x + v1.y * v1.y);
      const float len2 = std::sqrt(v2.x * v2.x + v2.y * v2.y);
      if (len1 < 1e-6F || len2 < 1e-6F) {
        continue;
      }

      float cos_value = (v1.x * v2.x + v1.y * v2.y) / (len1 * len2);
      cos_value = std::clamp(cos_value, -1.0F, 1.0F);
      angles.push_back(std::acos(cos_value) * 180.0F / CV_PI);
    }

    if (angles.empty()) {
      continue;
    }

    const float min_angle = *std::min_element(angles.begin(), angles.end());
    const float max_angle = *std::max_element(angles.begin(), angles.end());
    if (min_angle < kMinCornerAngle || max_angle > kMaxCornerAngle) {
      continue;
    }

    if (area > best_area) {
      best_area = area;
      best_rect_points = approx;
    }
  }

  return best_rect_points;
}

std::vector<cv::Point2f> ColorPnpDetector::sortSquarePoints(std::vector<cv::Point2f> points)
{
  if (points.size() != 4) {
    return points;
  }

  cv::Point2f center(0, 0);
  for (const auto & point : points) {
    center += point;
  }
  center *= 0.25F;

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

  std::vector<cv::Point2f> sorted(4);
  for (int i = 0; i < 4; ++i) {
    sorted[i] = points[(top_left_index + i) % 4];
  }
  return sorted;
}

}  // namespace arm
