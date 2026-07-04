// 实现基于目标检测结果的箱子编号排序与多帧稳定判定逻辑。
#include <arm/box_grid_detector.hpp>

#include <algorithm>
#include <cstddef>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace arm
{
namespace
{
constexpr std::size_t kGridSize = 8;
constexpr std::size_t kVoteBufferSize = 7;
constexpr std::chrono::milliseconds kFrameReadRetryDelay{50};
constexpr char kPreviewWindowName[] = "...";
constexpr bool kEnableGammaCorrection = true;
constexpr double kGamma = 0.7;
constexpr double kRoiExposureRangeRatio = 0.20;
constexpr double kRoiExposureTargetBrightness = 105.0;
constexpr double kRoiExposureControllerGain = 0.7;
constexpr double kRoiExposureFilterAlpha = 0.65;
constexpr double kRoiExposureRatioMin = 0.75;
constexpr double kRoiExposureRatioMax = 1.35;
constexpr double kRoiExposureMinChange = 0.5;

using GridResult = std::array<int32_t, kGridSize>;
using GridBuffer = std::array<std::optional<GridResult>, kVoteBufferSize>;

// 伽马校正查找表只依赖编译期常量，首次调用时构建一次后复用。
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

cv::Mat preprocessBoxGridFrame(const cv::Mat & frame)
{
  return applyGammaCorrection(frame);
}

// 计算检测框中心点的 X 坐标，用于左右排序。
float centerX(const Detection & detection)
{
  return static_cast<float>(detection.box.x) + static_cast<float>(detection.box.width) * 0.5F;
}

// 计算检测框中心点的 Y 坐标，用于上下分排。
float centerY(const Detection & detection)
{
  return static_cast<float>(detection.box.y) + static_cast<float>(detection.box.height) * 0.5F;
}

std::string joinIds(const std::vector<int32_t> & ids)
{
  std::ostringstream stream;
  for (const int32_t id : ids) {
    stream << id;
  }
  return stream.str();
}

std::string joinIds(const std::array<int32_t, 8> & ids)
{
  std::ostringstream stream;
  for (const int32_t id : ids) {
    stream << id;
  }
  return stream.str();
}

bool allSlotsValid(const GridBuffer & buffer)
{
  return std::all_of(buffer.begin(), buffer.end(), [](const auto & result) {
    return result.has_value();
  });
}

std::mutex & previewWindowMutex()
{
  static std::mutex mutex;
  return mutex;
}

void showPreviewFrame(const cv::Mat & frame)
{
  std::lock_guard<std::mutex> lock(previewWindowMutex());
  cv::imshow(kPreviewWindowName, frame);
  cv::waitKey(1);
}

GridResult selectMajorityGrid(const GridBuffer & buffer, const std::size_t latest_slot)
{
  GridResult result{};

  for (std::size_t grid_index = 0; grid_index < result.size(); ++grid_index) {
    int32_t best_value = (*buffer[latest_slot])[grid_index];
    int best_count = 0;

    for (std::size_t age = 0; age < buffer.size(); ++age) {
      const std::size_t candidate_slot =
        (latest_slot + buffer.size() - age) % buffer.size();
      const int32_t candidate_value = (*buffer[candidate_slot])[grid_index];
      int candidate_count = 0;

      for (const auto & frame_result : buffer) {
        if ((*frame_result)[grid_index] == candidate_value) {
          ++candidate_count;
        }
      }

      if (candidate_count > best_count) {
        best_value = candidate_value;
        best_count = candidate_count;
      }
    }

    result[grid_index] = best_value;
  }

  return result;
}

}  // namespace

BoxGridDetector::BoxGridDetector(std::shared_ptr<Inference> inference)
: inference_(std::move(inference))
{
  if (!inference_) {
    throw std::invalid_argument("BoxGridDetector 需要有效的 Inference 实例");
  }
}

void BoxGridDetector::destroyPreviewWindows()
{
  std::lock_guard<std::mutex> lock(previewWindowMutex());
  cv::destroyAllWindows();
  cv::waitKey(1);
}

std::optional<std::array<int32_t, 8>> BoxGridDetector::detectStableGrid(
  cv::VideoCapture & camera, const std::atomic_bool & keep_running,
  const bool adjust_exposure_from_grid_rois)
{
  GridBuffer recent_grids{};
  std::size_t next_slot = 0;
  bool first_detection_used_for_exposure = !adjust_exposure_from_grid_rois;

  // 持续采样最新图像，最近 7 帧都得到 8 个编号后，对每个位置做多数投票。
  while (keep_running.load()) {
    cv::Mat frame;
    if (!camera.read(frame) || frame.empty()) {
      std::this_thread::sleep_for(kFrameReadRetryDelay);
      continue;
    }

    if (!keep_running.load()) {
      break;
    }

    const cv::Mat processed_frame = preprocessBoxGridFrame(frame);
    showPreviewFrame(processed_frame);

    if (!keep_running.load()) {
      break;
    }

    const auto detections = inference_->run(processed_frame);
    if (!keep_running.load()) {
      break;
    }

    if (!first_detection_used_for_exposure) {
      first_detection_used_for_exposure = true;
      adjustExposureFromGridRois(camera, frame, detections);
      continue;
    }

    const auto current_ids = collectOrderedIdsFromDetections(detections);

    const std::size_t current_slot = next_slot;
    recent_grids[current_slot].reset();
    next_slot = (next_slot + 1) % recent_grids.size();

    if (current_ids.empty()) {
      continue;
    }

    std::cout << "本次识别结果: " << joinIds(current_ids) << std::endl;

    if (current_ids.size() == kGridSize) {
      GridResult grid{};
      std::copy(current_ids.begin(), current_ids.end(), grid.begin());
      recent_grids[current_slot] = grid;
    }

    if (allSlotsValid(recent_grids)) {
      const auto majority_grid = selectMajorityGrid(recent_grids, current_slot);
      std::cout << "多数投票识别结果: " << joinIds(majority_grid) << std::endl;
      return majority_grid;
    }
  }

  return std::nullopt;
}

void BoxGridDetector::adjustExposureFromGridRois(
  cv::VideoCapture & camera, const cv::Mat & frame,
  const std::vector<Detection> & detections) const
{
  if (!camera.isOpened() || frame.empty() || detections.empty()) {
    return;
  }

  double exposure = camera.get(cv::CAP_PROP_EXPOSURE);
  if (!std::isfinite(exposure) || exposure <= 0.0) {
    return;
  }

  const double min_exposure = std::max(1.0, exposure * (1.0 - kRoiExposureRangeRatio));
  const double max_exposure = std::max(min_exposure, exposure * (1.0 + kRoiExposureRangeRatio));

  double roi_mean = 0.0;
  if (!computeGridRoiBrightness(frame, detections, roi_mean)) {
    return;
  }

  const double exposure_error =
    std::log(kRoiExposureTargetBrightness / std::max(roi_mean, 1.0));
  double exposure_ratio = std::exp(kRoiExposureControllerGain * exposure_error);
  exposure_ratio = std::clamp(exposure_ratio, kRoiExposureRatioMin, kRoiExposureRatioMax);

  const double target_exposure =
    std::clamp(exposure * exposure_ratio, min_exposure, max_exposure);
  const double next_exposure =
    std::clamp(
    exposure + kRoiExposureFilterAlpha * (target_exposure - exposure),
    min_exposure, max_exposure);

  if (std::abs(next_exposure - exposure) >= kRoiExposureMinChange) {
    camera.set(cv::CAP_PROP_EXPOSURE, next_exposure);
  }

  std::cout
    << "首帧 YOLO 仅用于箱子矩阵 ROI 曝光微调: exposure=" << exposure
    << " target=" << target_exposure
    << " next=" << next_exposure
    << " roi_mean=" << roi_mean
    << " detections=" << detections.size()
    << std::endl;
}

bool BoxGridDetector::computeGridRoiBrightness(
  const cv::Mat & frame, const std::vector<Detection> & detections,
  double & mean_brightness) const
{
  if (frame.empty() || detections.empty()) {
    return false;
  }

  cv::Mat gray;
  if (frame.channels() == 1) {
    gray = frame;
  } else {
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
  }

  double weighted_sum = 0.0;
  double weight_sum = 0.0;
  const cv::Rect image_bounds(0, 0, gray.cols, gray.rows);

  for (const Detection & detection : detections) {
    cv::Rect roi = detection.box & image_bounds;
    if (roi.empty()) {
      continue;
    }

    const cv::Mat roi_gray = gray(roi);
    const double confidence_weight = std::max(0.1, static_cast<double>(detection.confidence));
    const double area_weight = static_cast<double>(roi.area()) * confidence_weight;
    weighted_sum += cv::mean(roi_gray)[0] * area_weight;
    weight_sum += area_weight;
  }

  if (weight_sum <= 0.0) {
    return false;
  }

  mean_brightness = weighted_sum / weight_sum;
  return true;
}

std::vector<int32_t> BoxGridDetector::collectOrderedIds(const cv::Mat & frame) const
{
  if (frame.empty()) {
    return {};
  }

  return collectOrderedIdsFromDetections(inference_->run(frame));
}

std::vector<int32_t> BoxGridDetector::collectOrderedIdsFromDetections(
  const std::vector<Detection> & detections) const
{
  const auto rows = groupDetectionsByRows(detections);
  std::vector<int32_t> ids;
  ids.reserve(8);

  for (const auto & row : rows) {
    for (const auto & detection : row) {
      // 直接使用模型类别索引作为箱子编号，顺序保持左上到右下。
      ids.push_back(detection.class_id);
    }
  }

  return ids;
}

std::optional<std::array<int32_t, 8>> BoxGridDetector::detectGridOnce(const cv::Mat & frame) const
{
  const cv::Mat processed_frame = preprocessBoxGridFrame(frame);
  const auto ids = collectOrderedIds(processed_frame);
  if (ids.size() != 8) {
    return std::nullopt;
  }

  std::array<int32_t, 8> grid{};
  std::copy(ids.begin(), ids.end(), grid.begin());
  return grid;
}

std::vector<std::vector<Detection>> BoxGridDetector::groupDetectionsByRows(
  const std::vector<Detection> & detections) const
{
  if (detections.empty()) {
    return {};
  }

  std::vector<Detection> sorted = detections;
  // 先按中心点 Y 排序，Y 非常接近时再按 X 排序，便于后续逐个归入行。
  std::sort(sorted.begin(), sorted.end(), [](const Detection & lhs, const Detection & rhs) {
    if (std::abs(centerY(lhs) - centerY(rhs)) < 1.0F) {
      return centerX(lhs) < centerX(rhs);
    }
    return centerY(lhs) < centerY(rhs);
  });

  std::vector<std::vector<Detection>> rows;
  for (const Detection & detection : sorted) {
    const float current_y = centerY(detection);
    bool assigned = false;

    for (auto & row : rows) {
      float average_y = 0.0F;
      float average_height = 0.0F;
      for (const auto & item : row) {
        average_y += centerY(item);
        average_height += static_cast<float>(item.box.height);
      }

      average_y /= static_cast<float>(row.size());
      average_height /= static_cast<float>(row.size());
      // 用该行平均框高的一半作为动态阈值，兼顾不同距离下的尺度变化。
      const float threshold = std::max(average_height * 0.5F, 25.0F);

      if (std::abs(current_y - average_y) <= threshold) {
        row.push_back(detection);
        assigned = true;
        break;
      }
    }

    if (!assigned) {
      // 当前检测框与已有行都不匹配时，认为它是新的一排。
      rows.push_back({detection});
    }
  }

  // 行与行之间从上到下排序。
  std::sort(rows.begin(), rows.end(), [](const auto & lhs, const auto & rhs) {
    return centerY(lhs.front()) < centerY(rhs.front());
  });

  // 每一行内部从左到右排序，最终得到左上到右下的稳定遍历顺序。
  for (auto & row : rows) {
    std::sort(row.begin(), row.end(), [](const Detection & lhs, const Detection & rhs) {
      return centerX(lhs) < centerX(rhs);
    });
  }

  return rows;
}

}  // namespace arm
