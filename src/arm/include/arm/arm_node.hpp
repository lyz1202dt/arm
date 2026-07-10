#ifndef ARM_ARM_NODE_HPP_
#define ARM_ARM_NODE_HPP_

// 声明机械臂视觉 ROS2 主节点及其后台识别任务同步工具。

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <arm/box_grid_detector.hpp>
#include <arm/color_pnp_detector.hpp>
#include <arm/grab_judge_detector.hpp>
#include <arm/pnp_detector.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/videoio.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <semaphore.h>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_msgs/msg/int32_multi_array.hpp>

namespace arm
{

class CommandSemaphore
{
public:
  CommandSemaphore();
  ~CommandSemaphore();

  CommandSemaphore(const CommandSemaphore &) = delete;
  CommandSemaphore & operator=(const CommandSemaphore &) = delete;

  bool post() noexcept;
  bool wait() noexcept;
  bool tryWait() noexcept;

private:
  sem_t semaphore_{};
};

// ROS2 主节点：订阅控制命令并按需触发箱子矩阵识别或箱子位置识别。
class ArmNode : public rclcpp::Node
{
public:
  ArmNode();
  ~ArmNode() override;

private:
  enum class RecognitionTask
  {
    BoxGrid,
    Pnp,
    JudgeGrab,
    ColorPnp,
    BoxIndex,
  };

  struct PnpWindowStats
  {
    double mean_x{};
    double mean_y{};
    double mean_z{};
    double var_x{};
    double var_y{};
    double var_z{};
    double variance_sum{};
  };

  struct ExposureStats
  {
    double mean_brightness{};
    double saturated_ratio{};
  };

  struct ExposureAdjustment
  {
    double target_brightness{};
    double exposure_ratio{};
    double target_exposure{};
    double smoothed_exposure{};
    double filter_alpha{};
  };

  void onCommand(const std_msgs::msg::Int32::SharedPtr msg);
  rcl_interfaces::msg::SetParametersResult onParametersChanged(
    const std::vector<rclcpp::Parameter> & parameters);
  bool requestRecognition(RecognitionTask task, const char * source);
  bool stopRecognitionTask(RecognitionTask task, const char * source);
  bool cancelRecognition(const char * source);
  void visionWorker();
  bool runIdleExposureAdjustment();
  void handleCommand();

  std::string cameraSourceLabel() const;
  bool openCamera();
  void configureCameraAfterOpen();
  bool calibrateCameraExposure(
    const std::optional<cv::Rect> & priority_roi = std::nullopt,
    const char * context = "箱子矩阵识别前");
  bool preparePnpExposureFromFirstDetection();
  bool readExposureCalibrationFrame(cv::Mat & frame);
  cv::Rect expandedExposureRoi(const cv::Rect & roi, const cv::Size & image_size) const;
  ExposureStats computeExposureStats(
    const cv::Mat & frame,
    const std::optional<cv::Rect> & priority_roi = std::nullopt,
    bool use_spatial_weights = true) const;
  bool isExposureTargetReached(const ExposureStats & stats) const;
  ExposureAdjustment calculateExposureAdjustment(
    double exposure,
    const ExposureStats & stats,
    int iteration) const;
  bool setCameraExposure(double exposure);
  double clampCameraExposure(double exposure) const;
  void releaseCamera();
  void destroyRecognitionUi();
  void cleanupRecognitionResources();
  bool readCameraFrame(cv::Mat & frame, const char * task_name);

  void runBoxGrid();
  bool publishGridIfRecognitionActive(const std::array<int32_t, 8> & grid);

  void runPnp();
  bool publishPnpBoxIndex();
  void runBoxIndex();
  void resetPnpWindow();
  void appendPnpSample(const PnpResult & result);
  bool hasFullPnpWindow() const;
  PnpWindowStats computePnpWindowStats() const;
  bool publishPnpPoint(double x, double y, double z);
  void updateVisionVarianceParameter(double variance_sum);
  void resetControlParameters();
  void resetBoolParameter(const char * parameter_name);

  void runJudgeGrab();
  bool publishJudgePlaneDistance(bool grabbed);

  void runColorPnp();
  bool publishColorPnpPoint(double x, double y, double z);

  std::string camera_index_{0};
  std::string camera_device_;
  cv::VideoCapture camera_;
  bool exposure_calibration_enabled_{true};
  bool has_calibrated_exposure_{false};
  bool has_box_grid_calibrated_exposure_{false};
  double calibrated_exposure_{0.0};
  double exposure_min_{5.0};
  double exposure_max_{300.0};
  double exposure_initial_{80.0};
  double exposure_gain_{0.0};
  double exposure_target_brightness_min_{70.0};
  double exposure_target_brightness_max_{145.0};
  double exposure_max_saturated_ratio_{0.04};
  double exposure_controller_gain_{0.8};
  double exposure_ratio_min_{0.4};
  double exposure_ratio_max_{3.0};
  double exposure_saturation_reduce_ratio_{0.7};
  double exposure_time_filter_alpha_{0.7};
  double exposure_time_filter_min_alpha_{0.15};
  double exposure_time_filter_decay_{0.95};
  double exposure_center_weight_{1.5};
  double exposure_lower_weight_{1.2};
  double exposure_lower_start_ratio_{0.45};
  double pnp_exposure_roi_weight_{12.0};
  double pnp_exposure_roi_expand_ratio_{0.20};
  int exposure_calibration_max_iterations_{25};
  std::unique_ptr<BoxGridDetector> box_grid_detector_;
  std::unique_ptr<PnpDetector> pnp_detector_;
  std::unique_ptr<ColorPnpDetector> color_pnp_detector_;
  std::unique_ptr<GrabJudgeDetector> grab_judge_detector_;

  rclcpp::Publisher<std_msgs::msg::Int32MultiArray>::SharedPtr box_grid_pub_;
  rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr pnp_box_id_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr pnp_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr color_pnp_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr plane_dst_pub_;
  rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr command_sub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr parameter_callback_handle_;

  CommandSemaphore command_signal_;
  std::atomic_bool worker_running_{true};
  std::atomic_bool recognition_keep_running_{false};
  std::atomic_bool vision_task_busy_{false};
  std::mutex recognition_state_mutex_;
  std::thread vision_worker_;
  RecognitionTask pending_task_{RecognitionTask::BoxGrid};
  std::optional<RecognitionTask> active_task_;
  std::deque<PnpResult> pnp_window_;
  std::chrono::steady_clock::time_point last_variance_update_{};
};

}  // namespace arm

#endif  // ARM_ARM_NODE_HPP_
