#ifndef ARM_PNP_DETECTOR_HPP_
#define ARM_PNP_DETECTOR_HPP_

// 声明基于检测框与几何约束的 PnP 位姿识别接口及其结果结构。

#include <memory>
#include <optional>
#include <vector>

#include <arm/inference.hpp>
#include <opencv2/opencv.hpp>

namespace arm
{

// 表示一次 PnP 位姿识别得到的平移向量结果。
struct PnpResult
{
  double x{};
  double y{};
  double z{};
};

// 表示一次 YOLO 推理中选出的主目标框，供 PnP 前曝光测光复用。
struct PnpDetectionTarget
{
  int class_id{};
  float confidence{};
  cv::Rect box;
};

// 在目标检测框约束下搜索近似矩形目标，并通过 solvePnP 估计空间位置。
class PnpDetector
{
public:
  explicit PnpDetector(std::shared_ptr<Inference> inference);

  // 对单帧图像执行一次 PnP 识别，成功时返回三维平移结果。
  std::optional<PnpResult> detectOnce(const cv::Mat & frame);

  // 对单帧图像执行一次 YOLO 推理，返回面积优先、置信度次优的箱子类别索引。
  std::optional<int> detectBoxIndex(const cv::Mat & frame);

  // 对单帧图像执行一次 YOLO 推理，返回面积优先、置信度次优的主目标框。
  std::optional<PnpDetectionTarget> detectPrimaryTarget(const cv::Mat & frame);

private:
  // 初始化相机内参、畸变参数和目标物的三维角点。
  void initPnpParameters();
  // 按当前帧尺寸缓存 alpha=1 的去畸变映射，尽量保留广角视场。
  void ensureUndistortMaps(const cv::Size & image_size);
  // 生成用于 YOLO、轮廓提取和显示的去畸变图像。
  cv::Mat makeUndistortedFrame(const cv::Mat & frame);
  // 在边缘图中筛选最符合要求的矩形轮廓。
  std::vector<cv::Point2f> checkRect(
    cv::Mat & edge,
    const cv::Mat & mask,
    std::vector<cv::Point2f> & best_rect_points) const;
  // 将矩形四点排序为 solvePnP 可稳定使用的顺序。
  static std::vector<cv::Point2f> sortRectanglePoints(std::vector<cv::Point2f> points);

  // 共享的目标检测推理器。
  std::shared_ptr<Inference> inference_;
  // 相机内参矩阵。
  cv::Mat camera_matrix_;
  // 畸变参数。
  cv::Mat dist_coeffs_;
  // alpha=1 生成的新相机内参，solvePnP 需与去畸变后的图像点保持一致。
  cv::Mat undistorted_camera_matrix_;
  // 当前帧尺寸对应的去畸变 remap 表。
  cv::Mat undistort_map_x_;
  cv::Mat undistort_map_y_;
  cv::Size undistort_map_size_;
  // 目标物四个角点在物体坐标系下的三维坐标。
  std::vector<cv::Point3f> object_points_;
  // 用于局部对比度增强的 CLAHE 算子。
  cv::Ptr<cv::CLAHE> clahe_;
  // checkRect 中边缘膨胀所用的固定结构元素，构造时建好后每帧复用。
  cv::Mat dilate_kernel_;
};

}  // namespace arm

#endif  // ARM_PNP_DETECTOR_HPP_
