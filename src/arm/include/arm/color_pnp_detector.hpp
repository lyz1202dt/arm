#ifndef ARM_COLOR_PNP_DETECTOR_HPP_
#define ARM_COLOR_PNP_DETECTOR_HPP_

// 声明基于图像边缘的色块正方形角点提取与 solvePnP 中心点估计接口。

#include <optional>
#include <vector>

#include <arm/pnp_detector.hpp>
#include <opencv2/opencv.hpp>

namespace arm
{

// 通过参考项目的灰度增强、边缘检测和四边形筛选流程定位正方形四角，再用 solvePnP
// 估计正方形中心的空间位置。
class ColorPnpDetector
{
public:
  ColorPnpDetector();

  // 对单帧图像执行一次识别，成功提取到四个正方形角点并解算后返回中心三维坐标。
  std::optional<PnpResult> detectOnce(const cv::Mat & frame);

private:
  // 初始化相机内参、畸变参数与正方形四角的三维坐标。
  void initPnpParameters();
  // 在边缘图中筛选最符合要求的正方形/矩形轮廓。
  std::vector<cv::Point2f> checkRect(cv::Mat & edge) const;
  // 将四个角点排序为与 object_points_ 对应的稳定顺序（左上、右上、右下、左下）。
  static std::vector<cv::Point2f> sortSquarePoints(std::vector<cv::Point2f> points);

  // 相机内参矩阵。
  cv::Mat camera_matrix_;
  // 畸变参数。
  cv::Mat dist_coeffs_;
  // 正方形四角在物体坐标系下的三维坐标（Z=0 平面）。
  std::vector<cv::Point3f> object_points_;
  // 用于局部对比度增强的 CLAHE 算子。
  cv::Ptr<cv::CLAHE> clahe_;
  // checkRect 中边缘膨胀所用的固定结构元素，构造时建好后每帧复用。
  cv::Mat dilate_kernel_;
};

}  // namespace arm

#endif  // ARM_COLOR_PNP_DETECTOR_HPP_
