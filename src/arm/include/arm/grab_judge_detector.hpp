#ifndef ARM_GRAB_JUDGE_DETECTOR_HPP_
#define ARM_GRAB_JUDGE_DETECTOR_HPP_

// 声明基于边缘数量的抓取结果判断器。

#include <cstddef>
#include <string>

#include <opencv2/core/mat.hpp>

namespace arm
{

class GrabJudgeDetector
{
public:
  struct Result
  {
    bool grabbed{};
    std::size_t edge_pixel_count{};
    double edge_pixel_ratio{};
    double edge_ratio_threshold{};
    std::string stats_text{"无"};
  };

  GrabJudgeDetector();

  // 任务刚触发时先创建预览窗口，避免首帧到达前看不到可视化界面。
  static void showWaitingPreview();
  // 对单帧图像执行一次抓取判断；show_preview 为 true 时弹出可视化窗口。
  Result detectOnce(const cv::Mat & frame, bool show_preview = true) const;
  static void destroyPreviewWindows();
};

}  // namespace arm

#endif  // ARM_GRAB_JUDGE_DETECTOR_HPP_
