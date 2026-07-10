// 实现基于 HSV 掩码、直线补全和 solvePnP 的色块正方形中心点位姿估计流程。
#include <arm/color_pnp_detector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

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
constexpr double kCannyLowThreshold = 50.0;
constexpr double kCannyHighThreshold = 150.0;
constexpr double kMinHoughLineLength = 100.0;
constexpr double kHoughMaxLineGap = 30.0;
constexpr int kHoughThreshold = 50;
constexpr float kLineMergeAngleTolerance = 8.0F * CV_PI / 180.0F;
constexpr float kLineMergeDistanceTolerance = 20.0F;
constexpr float kLineMergeProjectionGap = 120.0F;
constexpr float kLineIntersectionAngleTolerance = 12.0F * CV_PI / 180.0F;
constexpr float kDefaultExpansionRatio = 0.25F;
constexpr float kMaxExpansionScale = 3.0F;
constexpr int kExtendedLineThickness = 3;
constexpr char kPreviewWindowName[] = "color_pnp";
constexpr char kEdgeWindowName[] = "color_pnp_edge";

struct HsvThreshold
{
  cv::Scalar lower;
  cv::Scalar upper;
};

struct LineModel
{
  cv::Point2f direction;
  float rho{};
  float min_t{};
  float max_t{};
  float support_length{};
};

struct EdgeProcessingResult
{
  cv::Mat edge;
  cv::Mat fallback_edge;
  cv::Point2f offset;
};

struct LineIntersection
{
  float t{};
};

const std::array<HsvThreshold, 4> & hsvThresholds()
{
  static const std::array<HsvThreshold, 4> thresholds{{
    {cv::Scalar(41, 72, 0), cv::Scalar(179, 255, 255)},
    {cv::Scalar(51, 47, 59), cv::Scalar(179, 255, 255)},
    {cv::Scalar(86, 59, 0), cv::Scalar(179, 255, 255)},
    {cv::Scalar(0, 70, 106), cv::Scalar(179, 255, 255)},
  }};
  return thresholds;
}

void showPreviewFrames(const cv::Mat & preview, const cv::Mat & edges)
{
  cv::imshow(kPreviewWindowName, preview);
  cv::imshow(kEdgeWindowName, edges);
  cv::waitKey(1);
}

float dotPoint(const cv::Point2f & lhs, const cv::Point2f & rhs)
{
  return lhs.x * rhs.x + lhs.y * rhs.y;
}

float crossPoint(const cv::Point2f & lhs, const cv::Point2f & rhs)
{
  return lhs.x * rhs.y - lhs.y * rhs.x;
}

float pointNorm(const cv::Point2f & point)
{
  return std::sqrt(dotPoint(point, point));
}

cv::Point2f lineNormal(const LineModel & line)
{
  return cv::Point2f(-line.direction.y, line.direction.x);
}

cv::Point2f pointOnLine(const LineModel & line, float t)
{
  return line.direction * t + lineNormal(line) * line.rho;
}

float parallelAngle(const cv::Point2f & lhs, const cv::Point2f & rhs)
{
  const float cos_value = std::clamp(std::abs(dotPoint(lhs, rhs)), 0.0F, 1.0F);
  return std::acos(cos_value);
}

cv::Mat buildCombinedInverseMask(const cv::Mat & bgr_image)
{
  cv::Mat hsv;
  cv::cvtColor(bgr_image, hsv, cv::COLOR_BGR2HSV);

  cv::Mat combined(hsv.size(), CV_8UC1, cv::Scalar(255));
  for (const auto & threshold : hsvThresholds()) {
    cv::Mat mask;
    cv::inRange(hsv, threshold.lower, threshold.upper, mask);

    cv::Mat inverse_mask;
    cv::bitwise_not(mask, inverse_mask);
    // 四个反码取交集，保留同时避开所有 HSV 阈值的区域作为待处理图。
    cv::bitwise_and(combined, inverse_mask, combined);
  }
  return combined;
}

cv::Mat buildSmoothedEdges(const cv::Mat & mask)
{
  cv::Mat smoothed;
  cv::medianBlur(mask, smoothed, 5);

  const cv::Mat close_kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
  cv::morphologyEx(smoothed, smoothed, cv::MORPH_CLOSE, close_kernel);
  cv::GaussianBlur(smoothed, smoothed, cv::Size(5, 5), 0.0);

  cv::Mat edges;
  cv::Canny(smoothed, edges, kCannyLowThreshold, kCannyHighThreshold);

  const cv::Mat edge_kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(edges, edges, cv::MORPH_CLOSE, edge_kernel);
  return edges;
}

LineModel makeLineModel(const cv::Vec4i & segment)
{
  const cv::Point2f p1(static_cast<float>(segment[0]), static_cast<float>(segment[1]));
  const cv::Point2f p2(static_cast<float>(segment[2]), static_cast<float>(segment[3]));
  cv::Point2f direction = p2 - p1;
  const float length = pointNorm(direction);
  direction *= 1.0F / length;

  if (direction.x < 0.0F || (std::abs(direction.x) < 1e-6F && direction.y < 0.0F)) {
    direction *= -1.0F;
  }

  const cv::Point2f normal(-direction.y, direction.x);
  const float t1 = dotPoint(direction, p1);
  const float t2 = dotPoint(direction, p2);

  LineModel line;
  line.direction = direction;
  line.rho = dotPoint(normal, p1);
  line.min_t = std::min(t1, t2);
  line.max_t = std::max(t1, t2);
  line.support_length = length;
  return line;
}

bool canMergeLine(const LineModel & merged, const LineModel & candidate)
{
  if (parallelAngle(merged.direction, candidate.direction) > kLineMergeAngleTolerance) {
    return false;
  }

  const cv::Point2f candidate_center =
    pointOnLine(candidate, (candidate.min_t + candidate.max_t) * 0.5F);
  const float normal_distance =
    std::abs(dotPoint(lineNormal(merged), candidate_center) - merged.rho);
  if (normal_distance > kLineMergeDistanceTolerance) {
    return false;
  }

  const float candidate_min = dotPoint(merged.direction, pointOnLine(candidate, candidate.min_t));
  const float candidate_max = dotPoint(merged.direction, pointOnLine(candidate, candidate.max_t));
  const float min_projection = std::min(candidate_min, candidate_max);
  const float max_projection = std::max(candidate_min, candidate_max);
  const float projection_gap =
    std::max(std::max(merged.min_t, min_projection) - std::min(merged.max_t, max_projection), 0.0F);
  return projection_gap <= kLineMergeProjectionGap;
}

void mergeLine(LineModel & merged, const LineModel & candidate)
{
  const cv::Point2f candidate_p1 = pointOnLine(candidate, candidate.min_t);
  const cv::Point2f candidate_p2 = pointOnLine(candidate, candidate.max_t);
  const float candidate_min = dotPoint(merged.direction, candidate_p1);
  const float candidate_max = dotPoint(merged.direction, candidate_p2);
  const float total_length = merged.support_length + candidate.support_length;

  if (total_length > 1e-6F) {
    const float candidate_rho =
      dotPoint(lineNormal(merged), (candidate_p1 + candidate_p2) * 0.5F);
    merged.rho =
      (merged.rho * merged.support_length + candidate_rho * candidate.support_length) /
      total_length;
    merged.support_length = total_length;
  }

  merged.min_t = std::min(merged.min_t, std::min(candidate_min, candidate_max));
  merged.max_t = std::max(merged.max_t, std::max(candidate_min, candidate_max));
}

std::vector<LineModel> detectMergedLines(const cv::Mat & edges)
{
  std::vector<cv::Vec4i> raw_segments;
  cv::HoughLinesP(
    edges, raw_segments, 1.0, CV_PI / 180.0, kHoughThreshold,
    kMinHoughLineLength, kHoughMaxLineGap);

  std::vector<LineModel> merged_lines;
  for (const auto & segment : raw_segments) {
    const cv::Point2f p1(static_cast<float>(segment[0]), static_cast<float>(segment[1]));
    const cv::Point2f p2(static_cast<float>(segment[2]), static_cast<float>(segment[3]));
    if (pointNorm(p2 - p1) < static_cast<float>(kMinHoughLineLength)) {
      continue;
    }

    const LineModel candidate = makeLineModel(segment);
    bool merged = false;
    for (auto & line : merged_lines) {
      if (canMergeLine(line, candidate)) {
        mergeLine(line, candidate);
        merged = true;
        break;
      }
    }

    if (!merged) {
      merged_lines.push_back(candidate);
    }
  }
  return merged_lines;
}

std::optional<cv::Point2f> lineIntersection(const LineModel & lhs, const LineModel & rhs)
{
  if (parallelAngle(lhs.direction, rhs.direction) < kLineIntersectionAngleTolerance) {
    return std::nullopt;
  }

  const cv::Point2f lhs_point = pointOnLine(lhs, 0.0F);
  const cv::Point2f rhs_point = pointOnLine(rhs, 0.0F);
  const float denominator = crossPoint(lhs.direction, rhs.direction);
  if (std::abs(denominator) < 1e-6F) {
    return std::nullopt;
  }

  const float t = crossPoint(rhs_point - lhs_point, rhs.direction) / denominator;
  return lhs_point + lhs.direction * t;
}

bool pointInsideImage(const cv::Point2f & point, const cv::Size & image_size)
{
  return point.x >= 0.0F && point.y >= 0.0F &&
         point.x <= static_cast<float>(image_size.width - 1) &&
         point.y <= static_cast<float>(image_size.height - 1);
}

std::optional<std::pair<float, float>> lineRangeInBounds(
  const LineModel & line,
  float min_x,
  float min_y,
  float max_x,
  float max_y)
{
  std::vector<float> candidates;
  candidates.reserve(4);
  const cv::Point2f normal = lineNormal(line);

  if (std::abs(line.direction.x) > 1e-6F) {
    for (const float x : {min_x, max_x}) {
      const float t = (x - normal.x * line.rho) / line.direction.x;
      const cv::Point2f point = pointOnLine(line, t);
      if (point.y >= min_y - 1.0F && point.y <= max_y + 1.0F) {
        candidates.push_back(t);
      }
    }
  }

  if (std::abs(line.direction.y) > 1e-6F) {
    for (const float y : {min_y, max_y}) {
      const float t = (y - normal.y * line.rho) / line.direction.y;
      const cv::Point2f point = pointOnLine(line, t);
      if (point.x >= min_x - 1.0F && point.x <= max_x + 1.0F) {
        candidates.push_back(t);
      }
    }
  }

  if (candidates.size() < 2) {
    return std::nullopt;
  }

  const auto minmax = std::minmax_element(candidates.begin(), candidates.end());
  return std::make_pair(*minmax.first, *minmax.second);
}

EdgeProcessingResult renderExtendedLines(
  const cv::Size & image_size,
  const cv::Mat & fallback_edge,
  const std::vector<LineModel> & lines)
{
  if (lines.size() < 2) {
    return EdgeProcessingResult{fallback_edge.clone(), fallback_edge.clone(), cv::Point2f(0.0F, 0.0F)};
  }

  std::vector<std::vector<LineIntersection>> intersections(lines.size());
  float min_x = 0.0F;
  float min_y = 0.0F;
  float max_x = static_cast<float>(image_size.width - 1);
  float max_y = static_cast<float>(image_size.height - 1);
  bool needs_expansion = false;

  for (std::size_t i = 0; i < lines.size(); ++i) {
    for (std::size_t j = i + 1; j < lines.size(); ++j) {
      const auto intersection = lineIntersection(lines[i], lines[j]);
      if (!intersection) {
        continue;
      }

      intersections[i].push_back(LineIntersection{dotPoint(lines[i].direction, *intersection)});
      intersections[j].push_back(LineIntersection{dotPoint(lines[j].direction, *intersection)});

      min_x = std::min(min_x, intersection->x);
      min_y = std::min(min_y, intersection->y);
      max_x = std::max(max_x, intersection->x);
      max_y = std::max(max_y, intersection->y);
      needs_expansion = needs_expansion || !pointInsideImage(*intersection, image_size);
    }
  }

  bool has_open_line_end = false;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    const float center_t = (lines[i].min_t + lines[i].max_t) * 0.5F;
    bool has_before_center = false;
    bool has_after_center = false;

    for (const auto & intersection : intersections[i]) {
      has_before_center = has_before_center || intersection.t <= center_t;
      has_after_center = has_after_center || intersection.t >= center_t;
    }

    if (!has_before_center || !has_after_center) {
      has_open_line_end = true;
      break;
    }
  }

  float scale = 1.0F;
  if (needs_expansion || has_open_line_end) {
    const float required_width = std::max(
      static_cast<float>(image_size.width),
      std::max(max_x, static_cast<float>(image_size.width - 1)) - std::min(min_x, 0.0F) + 1.0F);
    const float required_height = std::max(
      static_cast<float>(image_size.height),
      std::max(max_y, static_cast<float>(image_size.height - 1)) - std::min(min_y, 0.0F) + 1.0F);
    scale = std::max(required_width / static_cast<float>(image_size.width),
      required_height / static_cast<float>(image_size.height));
    if (has_open_line_end) {
      scale = std::max(scale, 1.0F + kDefaultExpansionRatio);
    }
    scale = std::min(scale, kMaxExpansionScale);
  }

  const int pad_x = static_cast<int>(
    std::ceil((static_cast<float>(image_size.width) * scale - image_size.width) * 0.5F));
  const int pad_y = static_cast<int>(
    std::ceil((static_cast<float>(image_size.height) * scale - image_size.height) * 0.5F));
  const cv::Point2f offset(static_cast<float>(pad_x), static_cast<float>(pad_y));
  const cv::Size canvas_size(image_size.width + pad_x * 2, image_size.height + pad_y * 2);

  cv::Mat line_edge(canvas_size, CV_8UC1, cv::Scalar(0));
  const float bounds_min_x = -static_cast<float>(pad_x);
  const float bounds_min_y = -static_cast<float>(pad_y);
  const float bounds_max_x = static_cast<float>(image_size.width - 1 + pad_x);
  const float bounds_max_y = static_cast<float>(image_size.height - 1 + pad_y);

  for (std::size_t i = 0; i < lines.size(); ++i) {
    const LineModel & line = lines[i];
    float start_t = line.min_t;
    float end_t = line.max_t;
    bool has_before_center = false;
    bool has_after_center = false;
    const float center_t = (line.min_t + line.max_t) * 0.5F;

    if (!intersections[i].empty()) {
      start_t = std::numeric_limits<float>::max();
      end_t = std::numeric_limits<float>::lowest();
      for (const auto & intersection : intersections[i]) {
        start_t = std::min(start_t, intersection.t);
        end_t = std::max(end_t, intersection.t);
        has_before_center = has_before_center || intersection.t <= center_t;
        has_after_center = has_after_center || intersection.t >= center_t;
      }
    }

    const auto canvas_range =
      lineRangeInBounds(line, bounds_min_x, bounds_min_y, bounds_max_x, bounds_max_y);
    if (canvas_range) {
      if (intersections[i].empty() || !has_before_center) {
        start_t = canvas_range->first;
      }
      if (intersections[i].empty() || !has_after_center) {
        end_t = canvas_range->second;
      }
    }

    if (end_t - start_t < static_cast<float>(kMinHoughLineLength)) {
      continue;
    }

    const cv::Point2f p1 = pointOnLine(line, start_t) + offset;
    const cv::Point2f p2 = pointOnLine(line, end_t) + offset;
    cv::line(line_edge, p1, p2, cv::Scalar(255), kExtendedLineThickness, cv::LINE_AA);
  }

  const cv::Mat close_kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(line_edge, line_edge, cv::MORPH_CLOSE, close_kernel);
  return EdgeProcessingResult{line_edge, fallback_edge.clone(), offset};
}

EdgeProcessingResult buildProcessedEdges(const cv::Mat & undistorted)
{
  const cv::Mat combined_inverse_mask = buildCombinedInverseMask(undistorted);
  const cv::Mat smoothed_edges = buildSmoothedEdges(combined_inverse_mask);
  const std::vector<LineModel> lines = detectMergedLines(smoothed_edges);
  return renderExtendedLines(undistorted.size(), smoothed_edges, lines);
}

}  // namespace

ColorPnpDetector::ColorPnpDetector()
: dilate_kernel_(cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)))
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

  EdgeProcessingResult processed_edges = buildProcessedEdges(undistorted);

  cv::Mat edges = processed_edges.edge.clone();
  std::vector<cv::Point2f> corners = checkRect(edges);
  cv::Point2f point_offset = processed_edges.offset;
  if (corners.size() != 4 && !processed_edges.fallback_edge.empty()) {
    edges = processed_edges.fallback_edge.clone();
    corners = checkRect(edges);
    point_offset = cv::Point2f(0.0F, 0.0F);
  }

  if (corners.size() != 4) {
    showPreviewFrames(preview, edges);
    return std::nullopt;
  }

  for (auto & corner : corners) {
    corner -= point_offset;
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
