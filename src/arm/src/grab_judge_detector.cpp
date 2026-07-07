// 实现基于边缘数量的抓取结果判断与调试可视化。
#include <arm/grab_judge_detector.hpp>

#include <cstddef>
#include <mutex>
#include <sstream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace arm
{
namespace
{
constexpr char kPreviewWindowName[] = "edge";
constexpr int kPreviewHeight = 480;
constexpr int kPreviewWidth = 640;
constexpr int kGaussianKernelSize = 5;
constexpr double kCannyLowThreshold = 60.0;
constexpr double kCannyHighThreshold = 160.0;
// 示例中抓取到物块时边缘明显更多；低于该占比视为未抓到。
constexpr double kGrabbedEdgePixelRatioThreshold = 0.018;

cv::Mat toBgrFrame(const cv::Mat & frame)
{
  if (frame.empty()) {
    return {};
  }

  if (frame.channels() == 3) {
    return frame;
  }

  cv::Mat bgr;
  if (frame.channels() == 1) {
    cv::cvtColor(frame, bgr, cv::COLOR_GRAY2BGR);
  } else if (frame.channels() == 4) {
    cv::cvtColor(frame, bgr, cv::COLOR_BGRA2BGR);
  }
  return bgr;
}

cv::Mat detectEdges(const cv::Mat & frame)
{
  const cv::Mat bgr = toBgrFrame(frame);
  if (bgr.empty()) {
    return {};
  }

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  cv::Mat blurred;
  cv::GaussianBlur(
    gray, blurred, cv::Size(kGaussianKernelSize, kGaussianKernelSize), 0.0, 0.0);

  cv::Mat edge;
  cv::Canny(blurred, edge, kCannyLowThreshold, kCannyHighThreshold);
  return edge;
}

std::mutex & previewWindowMutex()
{
  static std::mutex mutex;
  return mutex;
}

void flushWindowEvents()
{
  cv::waitKey(1);
}

cv::Mat makeWaitingPreviewFrame()
{
  cv::Mat preview(kPreviewHeight, kPreviewWidth, CV_8UC3, cv::Scalar(24, 24, 24));
  cv::putText(
    preview, "grab judge running", cv::Point(60, kPreviewHeight / 2),
    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
  return preview;
}

void showPreviewFrame(const cv::Mat & frame)
{
  if (frame.empty()) {
    return;
  }

  std::lock_guard<std::mutex> lock(previewWindowMutex());
  cv::namedWindow(kPreviewWindowName, cv::WINDOW_NORMAL);
  cv::imshow(kPreviewWindowName, frame);
  flushWindowEvents();
}

}  // namespace

GrabJudgeDetector::GrabJudgeDetector() = default;

void GrabJudgeDetector::showWaitingPreview()
{
  showPreviewFrame(makeWaitingPreviewFrame());
}

GrabJudgeDetector::Result GrabJudgeDetector::detectOnce(
  const cv::Mat & frame, const bool show_preview) const
{
  Result result;
  const cv::Mat edge = detectEdges(frame);
  if (edge.empty()) {
    result.stats_text = "edge image empty";
    return result;
  }

  const int edge_pixel_count = cv::countNonZero(edge);
  const double image_area = static_cast<double>(edge.rows) * static_cast<double>(edge.cols);
  const double edge_pixel_ratio =
    image_area > 0.0 ? static_cast<double>(edge_pixel_count) / image_area : 0.0;

  result.edge_pixel_count = static_cast<std::size_t>(edge_pixel_count);
  result.edge_pixel_ratio = edge_pixel_ratio;
  result.edge_ratio_threshold = kGrabbedEdgePixelRatioThreshold;
  result.grabbed = edge_pixel_ratio >= kGrabbedEdgePixelRatioThreshold;

  std::ostringstream stats_stream;
  stats_stream << "edge_pixels=" << result.edge_pixel_count
               << ",edge_ratio=" << result.edge_pixel_ratio
               << ",threshold=" << result.edge_ratio_threshold;
  result.stats_text = stats_stream.str();

  if (show_preview) {
    showPreviewFrame(edge);
  }

  return result;
}

void GrabJudgeDetector::destroyPreviewWindows()
{
  std::lock_guard<std::mutex> lock(previewWindowMutex());
  cv::destroyWindow(kPreviewWindowName);
  flushWindowEvents();
}

}  // namespace arm
