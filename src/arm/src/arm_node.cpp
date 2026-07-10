// 机械臂视觉 ROS2 主节点，负责相机初始化、命令分发和识别结果发布。
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <arm/arm_node.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <arm/inference.hpp>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>

namespace
{
namespace fs = std::filesystem;

// ROS2 发布/订阅队列深度，取较大值以容忍下游短暂处理不及时。
constexpr int kQueueSize = 50000;            
// 默认相机索引，供未显式指定设备路径时回退使用。
const char * kDefaultCameraIndex = "/dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0";
// 包内默认模型相对路径。
const char * kDefaultModelRelativePath = "best.onnx";
// 单次读帧失败后的最大重试次数，超过则放弃本次识别命令。
constexpr int kCameraReadMaxRetries = 10;
// 触发箱子矩阵识别的布尔参数名。
constexpr char kStartRecognitionParameter[] = "start_recognition";
// 触发/停止箱子位置 PnP 的布尔参数名。
constexpr char kStartPnpParameter[] = "start_pnp";
// 触发抓取结果判断的布尔参数名。
constexpr char kJudgeParameter[] = "judge";
// 触发箱子索引识别的布尔参数名。
constexpr char kBoxIndexParameter[] = "index";
// 触发/停止色块正方形 PnP 的布尔参数名。
constexpr char kColorPnpParameter[] = "Block";
// 取消当前识别任务的布尔参数名。
constexpr char kCancelRecognitionParameter[] = "cancel_recognition";
// 对外暴露当前识别稳定度（方差和）的浮点参数名。
constexpr char kVisionVarianceParameter[] = "vision_variance";
// 箱子矩阵识别前是否进行自定义自动曝光校准。
constexpr char kExposureCalibrationEnabledParameter[] = "exposure_calibration_enabled";
// 手动曝光搜索下限，具体单位由摄像头 V4L2 驱动决定，常见 UVC 为 exposure_absolute。
constexpr char kExposureMinParameter[] = "exposure_min";
// 手动曝光搜索上限。
constexpr char kExposureMaxParameter[] = "exposure_max";
// 手动曝光搜索初始值。
constexpr char kExposureInitialParameter[] = "exposure_initial";
// 校准时固定的增益值，优先保持低增益以减少噪声。
constexpr char kExposureGainParameter[] = "exposure_gain";
// 合格曝光的亮度均值下限。
constexpr char kExposureTargetBrightnessMinParameter[] = "exposure_target_brightness_min";
// 合格曝光的亮度均值上限。
constexpr char kExposureTargetBrightnessMaxParameter[] = "exposure_target_brightness_max";
// 合格曝光允许的最高过曝像素比例。
constexpr char kExposureMaxSaturatedRatioParameter[] = "exposure_max_saturated_ratio";
// 曝光比例控制增益，越大收敛越快但越容易振荡。
constexpr char kExposureControllerGainParameter[] = "exposure_controller_gain";
// 曝光单次调整倍率下限。
constexpr char kExposureRatioMinParameter[] = "exposure_ratio_min";
// 曝光单次调整倍率上限。
constexpr char kExposureRatioMaxParameter[] = "exposure_ratio_max";
// 过曝时强制压低曝光的倍率。
constexpr char kExposureSaturationReduceRatioParameter[] = "exposure_saturation_reduce_ratio";
// 曝光时间低通滤波初始系数，越小曝光时间变化越平滑。
constexpr char kExposureTimeFilterAlphaParameter[] = "exposure_time_filter_alpha";
// 曝光时间低通滤波最小系数，避免后期完全不再收敛。
constexpr char kExposureTimeFilterMinAlphaParameter[] = "exposure_time_filter_min_alpha";
// 曝光时间低通滤波系数衰减率，越小后期越快变平滑。
constexpr char kExposureTimeFilterDecayParameter[] = "exposure_time_filter_decay";
// 曝光测光时中心区域的额外权重。
constexpr char kExposureCenterWeightParameter[] = "exposure_center_weight";
// 曝光测光时中心朝上区域的额外权重。
constexpr char kExposureLowerWeightParameter[] = "exposure_lower_weight";
// 中心朝上区域加权开始位置，0 为顶部、1 为底部；保留参数名以兼容已有配置。
constexpr char kExposureLowerStartRatioParameter[] = "exposure_lower_start_ratio";
// PnP 首帧 YOLO 目标框测光权重，数值越大越优先保证目标区域曝光。
constexpr char kPnpExposureRoiWeightParameter[] = "pnp_exposure_roi_weight";
// PnP 首帧 YOLO 目标框测光外扩比例，给曝光留出目标边缘余量。
constexpr char kPnpExposureRoiExpandRatioParameter[] = "pnp_exposure_roi_expand_ratio";
// 启动曝光校准最大迭代次数。
constexpr char kExposureCalibrationMaxIterationsParameter[] =
  "exposure_calibration_max_iterations";
// 两次读帧重试之间的间隔。
constexpr std::chrono::milliseconds kCameraReadRetryDelay{100};
// 曝光改变后丢弃若干帧，让摄像头输出稳定下来。
constexpr int kExposureCalibrationWarmupFrames = 2;
// 连续若干帧满足亮度与过曝约束后才接受当前曝光，避免偶然帧误判。
constexpr int kExposureCalibrationStableFrames = 3;
// 用中心区域测光，减少画面边缘强光或无关背景对曝光的支配。
constexpr double kExposureMeteringRoiScale = 0.8;
// 灰度值达到该阈值视为已经接近剪切。
constexpr int kExposureSaturatedPixelThreshold = 250;
// vision_variance 参数的最小更新间隔，避免过于频繁地写参数。
constexpr std::chrono::milliseconds kVisionVarianceUpdateInterval{500};
// PnP 稳定判定所用的滑动窗口帧数。
constexpr std::size_t kPnpWindowSize = 5;
// 归一化方差时分母附加的极小值，防止均值接近 0 时除零。
constexpr double kVarianceNormalizationEpsilon = 1e-6;
// 箱子位置 PnP 连续若干帧归一化方差和低于该阈值即视为稳定，自动发布并结束。
constexpr double kPnpStableVarianceThreshold = 0.01;
// 色块正方形 PnP 连续若干帧归一化方差和低于该阈值即视为稳定，自动发布并结束。
constexpr double kColorPnpStableVarianceThreshold = 0.01;
// 抓取判断完成后向 plane_dst 发布的距离：抓取成功靠近，抓取失败退远。
constexpr float kJudgeSuccessPlaneDistance = 0.05F;
constexpr float kJudgeFailurePlaneDistance = 2.0F;

cv::String resolveModelPath(const std::string & configured_path)
{
  if (configured_path.empty()) {
    throw std::runtime_error("模型路径不能为空");
  }

  const fs::path path(configured_path);
  if (path.is_absolute()) {
    return configured_path;
  }

  const fs::path share_dir = ament_index_cpp::get_package_share_directory("arm");
  const fs::path direct_candidate = share_dir / path;
  if (fs::exists(direct_candidate)) {
    return direct_candidate.string();
  }

  const fs::path model_candidate = share_dir / "models" / path;
  if (fs::exists(model_candidate)) {
    return model_candidate.string();
  }

#ifdef ARM_SOURCE_DIR
  const fs::path source_candidate = fs::path(ARM_SOURCE_DIR) / path;
  if (fs::exists(source_candidate)) {
    return source_candidate.string();
  }
#endif

  throw std::runtime_error(
          "无法解析模型路径: " + configured_path +
          "，已尝试包资源目录中的相对路径");
}
}  // namespace

namespace arm
{

CommandSemaphore::CommandSemaphore()
{
  if (sem_init(&semaphore_, 0, 0) != 0) {
    throw std::system_error(errno, std::generic_category(), "sem_init");
  }
}

CommandSemaphore::~CommandSemaphore()
{
  sem_destroy(&semaphore_);
}

bool CommandSemaphore::post() noexcept
{
  return sem_post(&semaphore_) == 0;
}

bool CommandSemaphore::wait() noexcept
{
  // sem_wait 可能被信号中断（EINTR），此时需重新等待而非视为失败。
  while (sem_wait(&semaphore_) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

bool CommandSemaphore::tryWait() noexcept
{
  while (sem_trywait(&semaphore_) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

ArmNode::ArmNode()
: Node("arm_node")
{
  camera_index_ = declare_parameter<std::string>("camera_index", kDefaultCameraIndex);
  camera_device_ = declare_parameter<std::string>("camera_device", "");
  const std::string name_model_path = declare_parameter<std::string>(
    "name_model_path", kDefaultModelRelativePath);
  const std::string pnp_model_path = declare_parameter<std::string>(
    "pnp_model_path", kDefaultModelRelativePath);
  const bool name_cuda = declare_parameter<bool>("name_run_with_cuda", false);
  const bool pnp_cuda = declare_parameter<bool>("pnp_run_with_cuda", false);
  exposure_calibration_enabled_ = declare_parameter<bool>(
    kExposureCalibrationEnabledParameter, exposure_calibration_enabled_);
  exposure_min_ = declare_parameter<double>(kExposureMinParameter, exposure_min_);
  exposure_max_ = declare_parameter<double>(kExposureMaxParameter, exposure_max_);
  exposure_initial_ = declare_parameter<double>(kExposureInitialParameter, exposure_initial_);
  exposure_gain_ = declare_parameter<double>(kExposureGainParameter, exposure_gain_);
  exposure_target_brightness_min_ = declare_parameter<double>(
    kExposureTargetBrightnessMinParameter, exposure_target_brightness_min_);
  exposure_target_brightness_max_ = declare_parameter<double>(
    kExposureTargetBrightnessMaxParameter, exposure_target_brightness_max_);
  exposure_max_saturated_ratio_ = declare_parameter<double>(
    kExposureMaxSaturatedRatioParameter, exposure_max_saturated_ratio_);
  exposure_controller_gain_ = declare_parameter<double>(
    kExposureControllerGainParameter, exposure_controller_gain_);
  exposure_ratio_min_ = declare_parameter<double>(kExposureRatioMinParameter, exposure_ratio_min_);
  exposure_ratio_max_ = declare_parameter<double>(kExposureRatioMaxParameter, exposure_ratio_max_);
  exposure_saturation_reduce_ratio_ = declare_parameter<double>(
    kExposureSaturationReduceRatioParameter, exposure_saturation_reduce_ratio_);
  exposure_time_filter_alpha_ = declare_parameter<double>(
    kExposureTimeFilterAlphaParameter, exposure_time_filter_alpha_);
  exposure_time_filter_min_alpha_ = declare_parameter<double>(
    kExposureTimeFilterMinAlphaParameter, exposure_time_filter_min_alpha_);
  exposure_time_filter_decay_ = declare_parameter<double>(
    kExposureTimeFilterDecayParameter, exposure_time_filter_decay_);
  exposure_center_weight_ = declare_parameter<double>(
    kExposureCenterWeightParameter, exposure_center_weight_);
  exposure_lower_weight_ = declare_parameter<double>(
    kExposureLowerWeightParameter, exposure_lower_weight_);
  exposure_lower_start_ratio_ = declare_parameter<double>(
    kExposureLowerStartRatioParameter, exposure_lower_start_ratio_);
  pnp_exposure_roi_weight_ = declare_parameter<double>(
    kPnpExposureRoiWeightParameter, pnp_exposure_roi_weight_);
  pnp_exposure_roi_expand_ratio_ = declare_parameter<double>(
    kPnpExposureRoiExpandRatioParameter, pnp_exposure_roi_expand_ratio_);
  exposure_calibration_max_iterations_ = declare_parameter<int>(
    kExposureCalibrationMaxIterationsParameter, exposure_calibration_max_iterations_);
  declare_parameter<bool>(kStartRecognitionParameter, false);
  declare_parameter<bool>(kStartPnpParameter, false);
  declare_parameter<bool>(kJudgeParameter, false);
  declare_parameter<bool>(kBoxIndexParameter, false);
  declare_parameter<bool>(kColorPnpParameter, false);
  declare_parameter<bool>(kCancelRecognitionParameter, false);
  declare_parameter<double>(kVisionVarianceParameter, 0.0);

  if (exposure_min_ > exposure_max_) {
    std::swap(exposure_min_, exposure_max_);
  }
  exposure_initial_ = clampCameraExposure(exposure_initial_);
  exposure_target_brightness_min_ = std::clamp(exposure_target_brightness_min_, 0.0, 255.0);
  exposure_target_brightness_max_ = std::clamp(exposure_target_brightness_max_, 0.0, 255.0);
  if (exposure_target_brightness_min_ > exposure_target_brightness_max_) {
    std::swap(exposure_target_brightness_min_, exposure_target_brightness_max_);
  }
  exposure_max_saturated_ratio_ = std::clamp(exposure_max_saturated_ratio_, 0.0, 1.0);
  exposure_controller_gain_ = std::max(0.0, exposure_controller_gain_);
  exposure_ratio_min_ = std::max(1e-6, exposure_ratio_min_);
  exposure_ratio_max_ = std::max(exposure_ratio_min_, exposure_ratio_max_);
  exposure_saturation_reduce_ratio_ = std::clamp(exposure_saturation_reduce_ratio_, 1e-6, 1.0);
  exposure_time_filter_alpha_ = std::clamp(exposure_time_filter_alpha_, 0.0, 1.0);
  exposure_time_filter_min_alpha_ = std::clamp(
    exposure_time_filter_min_alpha_, 0.0, exposure_time_filter_alpha_);
  exposure_time_filter_decay_ = std::clamp(exposure_time_filter_decay_, 0.0, 1.0);
  exposure_center_weight_ = std::max(0.0, exposure_center_weight_);
  exposure_lower_weight_ = std::max(0.0, exposure_lower_weight_);
  exposure_lower_start_ratio_ = std::clamp(exposure_lower_start_ratio_, 0.0, 1.0);
  pnp_exposure_roi_weight_ = std::max(0.0, pnp_exposure_roi_weight_);
  pnp_exposure_roi_expand_ratio_ = std::max(0.0, pnp_exposure_roi_expand_ratio_);
  exposure_calibration_max_iterations_ = std::max(1, exposure_calibration_max_iterations_);

  const cv::String resolved_name_model_path = resolveModelPath(name_model_path);
  const cv::String resolved_pnp_model_path = resolveModelPath(pnp_model_path);

  openCamera();
  if (!camera_.isOpened()) {
    throw std::runtime_error("无法打开 USB 摄像头，索引: " + cameraSourceLabel());
  }

  auto name_inference = std::make_shared<Inference>(resolved_name_model_path, cv::Size(640, 640), "", name_cuda);
  // pnp 与 name 默认指向同一个 ONNX 模型，且两个检测器都在同一后台线程串行调用推理，
  // 因此模型路径与后端标志完全一致时复用同一实例，省去重复的磁盘加载、解析与内存占用。
  std::shared_ptr<Inference> pnp_inference =
    (resolved_pnp_model_path == resolved_name_model_path && pnp_cuda == name_cuda)
    ? name_inference
    : std::make_shared<Inference>(resolved_pnp_model_path, cv::Size(640, 640), "", pnp_cuda);

  box_grid_detector_ = std::make_unique<BoxGridDetector>(name_inference);
  pnp_detector_ = std::make_unique<PnpDetector>(pnp_inference);
  color_pnp_detector_ = std::make_unique<ColorPnpDetector>();
  grab_judge_detector_ = std::make_unique<GrabJudgeDetector>();

  box_grid_pub_ = create_publisher<std_msgs::msg::Int32MultiArray>("box_id_grid", kQueueSize);
  pnp_box_id_pub_ = create_publisher<std_msgs::msg::Int32>("pnp_box_index", kQueueSize);
  pnp_pub_ = create_publisher<geometry_msgs::msg::Point>("pnp_move", kQueueSize);
  color_pnp_pub_ = create_publisher<geometry_msgs::msg::Point>("color_pnp_move", kQueueSize);
  plane_dst_pub_ = create_publisher<std_msgs::msg::Float32>("plane_dst", kQueueSize);
  command_sub_ = create_subscription<std_msgs::msg::Int32>(
    "arm_command", kQueueSize, [this](const std_msgs::msg::Int32::SharedPtr msg) {
      onCommand(msg);
    });
  parameter_callback_handle_ = add_on_set_parameters_callback(
    [this](const std::vector<rclcpp::Parameter> & parameters) {
      return onParametersChanged(parameters);
    });
  vision_worker_ = std::thread(&ArmNode::visionWorker, this);

  RCLCPP_INFO(
    get_logger(),
    "arm_node 已启动，等待 arm_command 控制命令、start_recognition/start_pnp/judge/index/Block 参数触发或 cancel_recognition 参数取消");
}

ArmNode::~ArmNode()
{
  worker_running_.store(false);
  recognition_keep_running_.store(false);
  command_signal_.post();
  if (vision_worker_.joinable()) {
    vision_worker_.join();
  }
  cleanupRecognitionResources();
}

void ArmNode::onCommand(const std_msgs::msg::Int32::SharedPtr msg)
{
  // arm_command 整数命令映射：0 退出，1 箱子矩阵，2 箱子位置 PnP，3 抓取判断，4 箱子索引，5 色块正方形 PnP。
  switch (msg->data) {
    case 0:
      RCLCPP_INFO(get_logger(), "收到退出命令");
      rclcpp::shutdown();
      return;
    case 1:
      requestRecognition(RecognitionTask::BoxGrid, "arm_command");
      return;
    case 2:
      requestRecognition(RecognitionTask::Pnp, "arm_command");
      return;
    case 3:
      requestRecognition(RecognitionTask::JudgeGrab, "arm_command");
      return;
    case 4:
      requestRecognition(RecognitionTask::BoxIndex, "arm_command");
      return;
    case 5:
      requestRecognition(RecognitionTask::ColorPnp, "arm_command");
      return;
    default:
      RCLCPP_WARN(get_logger(), "未知命令: %d", msg->data);
      return;
  }
}

rcl_interfaces::msg::SetParametersResult ArmNode::onParametersChanged(
  const std::vector<rclcpp::Parameter> & parameters)
{
  rcl_interfaces::msg::SetParametersResult result;
  result.successful = true;

  bool start_recognition_requested = false;
  bool stop_recognition_requested = false;
  bool start_pnp_requested = false;
  bool stop_pnp_requested = false;
  bool judge_requested = false;
  bool stop_judge_requested = false;
  bool box_index_requested = false;
  bool stop_box_index_requested = false;
  bool color_pnp_requested = false;
  bool stop_color_pnp_requested = false;
  bool cancel_requested = false;

  // 先汇总本批次参数变更的意图，再统一处理，避免同一回调内多次相互覆盖。
  for (const auto & parameter : parameters) {
    const std::string & parameter_name = parameter.get_name();
    if (parameter_name != kStartRecognitionParameter &&
      parameter_name != kStartPnpParameter &&
      parameter_name != kJudgeParameter &&
      parameter_name != kBoxIndexParameter &&
      parameter_name != kColorPnpParameter &&
      parameter_name != kCancelRecognitionParameter)
    {
      continue;
    }

    if (parameter.get_type() != rclcpp::ParameterType::PARAMETER_BOOL) {
      result.successful = false;
      result.reason = parameter_name + " 必须是 bool 类型";
      return result;
    }

    const bool value = parameter.as_bool();
    if (parameter_name == kStartRecognitionParameter) {
      if (value) {
        start_recognition_requested = true;
      } else {
        stop_recognition_requested = true;
      }
    } else if (parameter_name == kStartPnpParameter) {
      // start_pnp 置真为触发，置假为停止当前 PnP 识别。
      if (value) {
        start_pnp_requested = true;
      } else {
        stop_pnp_requested = true;
      }
    } else if (parameter_name == kJudgeParameter) {
      if (value) {
        judge_requested = true;
      } else {
        stop_judge_requested = true;
      }
    } else if (parameter_name == kBoxIndexParameter) {
      if (value) {
        box_index_requested = true;
      } else {
        stop_box_index_requested = true;
      }
    } else if (parameter_name == kColorPnpParameter) {
      // Block 置真为触发色块正方形 PnP，置假为停止当前色块正方形 PnP。
      if (value) {
        color_pnp_requested = true;
      } else {
        stop_color_pnp_requested = true;
      }
    } else if (parameter_name == kCancelRecognitionParameter) {
      cancel_requested = value;
    }
  }

  if (cancel_requested) {
    cancelRecognition("cancel_recognition 参数");
  }

  if (start_recognition_requested) {
    requestRecognition(RecognitionTask::BoxGrid, "start_recognition 参数");
  }

  if (start_pnp_requested) {
    requestRecognition(RecognitionTask::Pnp, "start_pnp 参数");
  }

  if (judge_requested) {
    requestRecognition(RecognitionTask::JudgeGrab, "judge 参数");
  }

  if (box_index_requested) {
    requestRecognition(RecognitionTask::BoxIndex, "index 参数");
  }

  if (color_pnp_requested) {
    requestRecognition(RecognitionTask::ColorPnp, "Block 参数");
  }

  if (stop_recognition_requested) {
    stopRecognitionTask(RecognitionTask::BoxGrid, "start_recognition=false");
  }

  if (stop_pnp_requested) {
    stopRecognitionTask(RecognitionTask::Pnp, "start_pnp=false");
  }

  if (stop_judge_requested) {
    stopRecognitionTask(RecognitionTask::JudgeGrab, "judge=false");
  }

  if (stop_box_index_requested) {
    stopRecognitionTask(RecognitionTask::BoxIndex, "index=false");
  }

  if (stop_color_pnp_requested) {
    stopRecognitionTask(RecognitionTask::ColorPnp, "Block=false");
  }

  return result;
}

bool ArmNode::requestRecognition(RecognitionTask task, const char * source)
{
  std::lock_guard<std::mutex> lock(recognition_state_mutex_);
  if (vision_task_busy_.load()) {
    // PnP 任务正在运行时再次触发 PnP，视为“保持运行”而非重复启动。
    if (task == RecognitionTask::Pnp && active_task_ && *active_task_ == RecognitionTask::Pnp) {
      recognition_keep_running_.store(true);
      RCLCPP_INFO(get_logger(), "箱子位置识别继续运行，来源: %s", source);
      return true;
    }

    RCLCPP_WARN(get_logger(), "当前识别任务仍在执行，丢弃触发来源: %s", source);
    return false;
  }

  // 记录待执行任务并通过信号量唤醒后台 visionWorker 线程。
  pending_task_ = task;
  recognition_keep_running_.store(true);
  vision_task_busy_.store(true);
  if (!command_signal_.post()) {
    recognition_keep_running_.store(false);
    vision_task_busy_.store(false);
    RCLCPP_ERROR(get_logger(), "识别任务信号量通知失败，丢弃触发来源: %s", source);
    return false;
  }

  RCLCPP_INFO(get_logger(), "已触发识别任务，来源: %s", source);
  return true;
}

bool ArmNode::stopRecognitionTask(RecognitionTask task, const char * source)
{
  std::lock_guard<std::mutex> lock(recognition_state_mutex_);
  const bool is_active_task = active_task_ && *active_task_ == task;
  const bool is_pending_task = !active_task_ && vision_task_busy_.load() && pending_task_ == task;
  if (!is_active_task && !is_pending_task) {
    return false;
  }

  recognition_keep_running_.store(false);
  destroyRecognitionUi();
  RCLCPP_INFO(get_logger(), "已通过参数服务请求停止当前识别任务，来源: %s", source);
  return true;
}

bool ArmNode::cancelRecognition(const char * source)
{
  std::lock_guard<std::mutex> lock(recognition_state_mutex_);
  recognition_keep_running_.store(false);
  destroyRecognitionUi();

  if (!vision_task_busy_.load()) {
    RCLCPP_INFO(get_logger(), "当前没有正在执行的识别任务，取消来源: %s", source);
    return false;
  }

  RCLCPP_INFO(get_logger(), "已请求停止当前识别任务，来源: %s", source);
  return true;
}

void ArmNode::visionWorker()
{
  // 后台识别线程：空闲时持续执行自定义曝光，收到触发信号后串行执行识别任务。
  while (worker_running_.load()) {
    bool has_command = false;
    if (exposure_calibration_enabled_) {
      has_command = runIdleExposureAdjustment();
    } else {
      has_command = command_signal_.wait();
      if (!has_command) {
        RCLCPP_ERROR(get_logger(), "等待识别任务信号量失败");
        continue;
      }
    }

    // 析构阶段会 post 信号量并置位退出标志，这里需再次检查以便及时收尾。
    if (!has_command || !worker_running_.load()) {
      break;
    }

    {
      std::lock_guard<std::mutex> lock(recognition_state_mutex_);
      active_task_ = pending_task_;
    }

    handleCommand();
    const bool shutdown_after_task =
      active_task_ && *active_task_ == RecognitionTask::BoxIndex;

    // 任务结束后清空活动任务标记并复位忙状态，等待下一次触发。
    {
      std::lock_guard<std::mutex> lock(recognition_state_mutex_);
      active_task_.reset();
    }
    vision_task_busy_.store(false);
    if (shutdown_after_task) {
      worker_running_.store(false);
      recognition_keep_running_.store(false);
      RCLCPP_INFO(get_logger(), "箱子索引任务完成，关闭 arm_node");
      rclcpp::shutdown();
      break;
    }
    resetControlParameters();
  }
}

bool ArmNode::runIdleExposureAdjustment()
{
  int iteration = 0;
  bool exposure_initialized = false;
  double exposure = has_calibrated_exposure_ ? calibrated_exposure_ : exposure_initial_;

  while (worker_running_.load() && rclcpp::ok()) {
    if (command_signal_.tryWait()) {
      return true;
    }

    if (!openCamera()) {
      releaseCamera();
      std::this_thread::sleep_for(kCameraReadRetryDelay);
      continue;
    }

    if (!exposure_initialized) {
      const double current_exposure = camera_.get(cv::CAP_PROP_EXPOSURE);
      if (std::isfinite(current_exposure) &&
        current_exposure >= exposure_min_ && current_exposure <= exposure_max_)
      {
        exposure = current_exposure;
      }
      exposure = clampCameraExposure(exposure);
      if (!setCameraExposure(exposure)) {
        RCLCPP_WARN_ONCE(get_logger(), "摄像头不支持通过 OpenCV 设置空闲自动曝光值");
      }
      exposure_initialized = true;
    }

    cv::Mat frame;
    if (!camera_.read(frame) || frame.empty()) {
      releaseCamera();
      exposure_initialized = false;
      std::this_thread::sleep_for(kCameraReadRetryDelay);
      continue;
    }

    ++iteration;
    const ExposureStats stats = computeExposureStats(frame, std::nullopt, false);
    if (!isExposureTargetReached(stats)) {
      const ExposureAdjustment adjustment =
        calculateExposureAdjustment(exposure, stats, iteration);
      if (std::abs(adjustment.smoothed_exposure - exposure) > 1e-3 &&
        !setCameraExposure(adjustment.smoothed_exposure))
      {
        RCLCPP_WARN_ONCE(get_logger(), "摄像头不支持通过 OpenCV 更新空闲自动曝光值");
      }
      exposure = adjustment.smoothed_exposure;
    }

    calibrated_exposure_ = exposure;
    has_calibrated_exposure_ = true;
    has_box_grid_calibrated_exposure_ = true;
  }

  return false;
}

void ArmNode::handleCommand()
{
  // 根据当前活动任务类型分派到对应的识别流程，任意异常都就地清理资源。
  try {
    if (active_task_ && *active_task_ == RecognitionTask::Pnp) {
      runPnp();
    } else if (active_task_ && *active_task_ == RecognitionTask::JudgeGrab) {
      runJudgeGrab();
    } else if (active_task_ && *active_task_ == RecognitionTask::BoxIndex) {
      runBoxIndex();
    } else if (active_task_ && *active_task_ == RecognitionTask::ColorPnp) {
      runColorPnp();
    } else {
      runBoxGrid();
    }
  } catch (const std::exception & exception) {
    RCLCPP_ERROR(get_logger(), "执行视觉识别任务失败: %s", exception.what());
    cleanupRecognitionResources();
  }
}

std::string ArmNode::cameraSourceLabel() const
{
  // 优先使用显式设备路径，否则回退到 by-id 索引，仅用于日志展示。
  if (!camera_device_.empty()) {
    return camera_device_;
  }
  return camera_index_;
}

bool ArmNode::openCamera()
{
  if (camera_.isOpened()) {
    configureCameraAfterOpen();
    return true;
  }

  // 优先以 V4L2 后端打开，可正确设置缓冲区等参数。
  if (!camera_device_.empty()) {
    camera_.open(camera_device_, cv::CAP_V4L2);
  } else {
    camera_.open(camera_index_, cv::CAP_V4L2);
  }

  if (camera_.isOpened()) {
    configureCameraAfterOpen();
    return true;
  }

  // V4L2 打开失败时退回默认后端再试一次。
  if (!camera_device_.empty()) {
    camera_.open(camera_device_);
  } else {
    camera_.open(camera_index_);
  }

  if (camera_.isOpened()) {
    configureCameraAfterOpen();
  }
  return camera_.isOpened();
}

void ArmNode::configureCameraAfterOpen()
{
  // 缓冲区设为 1，确保每次读到的是最新帧而非积压的旧帧。
  camera_.set(cv::CAP_PROP_BUFFERSIZE, 1);

  // V4L2 下 CAP_PROP_AUTO_EXPOSURE=1 通常表示手动曝光。
  if (!camera_.set(cv::CAP_PROP_AUTO_EXPOSURE, 1.0)) {
    RCLCPP_WARN_ONCE(get_logger(), "摄像头不支持通过 OpenCV 关闭自动曝光");
  }

  if (!camera_.set(cv::CAP_PROP_GAIN, exposure_gain_)) {
    RCLCPP_WARN_ONCE(get_logger(), "摄像头不支持通过 OpenCV 设置增益");
  }

  if (has_calibrated_exposure_) {
    setCameraExposure(calibrated_exposure_);
  }
}

bool ArmNode::calibrateCameraExposure(
  const std::optional<cv::Rect> & priority_roi, const char * context)
{
  if (!camera_.isOpened()) {
    return false;
  }

  configureCameraAfterOpen();

  double exposure = exposure_initial_;
  const double current_exposure = camera_.get(cv::CAP_PROP_EXPOSURE);
  if (std::isfinite(current_exposure) &&
    current_exposure >= exposure_min_ && current_exposure <= exposure_max_)
  {
    exposure = current_exposure;
  }
  exposure = clampCameraExposure(exposure);

  int iteration = 0;
  int stable_frames = 0;
  ExposureStats last_stats;
  if (priority_roi) {
    RCLCPP_INFO(
      get_logger(),
      "开始%s曝光校准: min=%.2f max=%.2f initial=%.2f target_brightness=[%.1f, %.1f] max_saturated=%.4f priority_roi=[%d,%d,%d,%d] roi_weight=%.1f",
      context, exposure_min_, exposure_max_, exposure, exposure_target_brightness_min_,
      exposure_target_brightness_max_, exposure_max_saturated_ratio_,
      priority_roi->x, priority_roi->y, priority_roi->width, priority_roi->height,
      pnp_exposure_roi_weight_);
  } else {
    RCLCPP_INFO(
      get_logger(),
      "开始%s曝光校准: min=%.2f max=%.2f initial=%.2f target_brightness=[%.1f, %.1f] max_saturated=%.4f",
      context, exposure_min_, exposure_max_, exposure, exposure_target_brightness_min_,
      exposure_target_brightness_max_, exposure_max_saturated_ratio_);
  }

  while (
    rclcpp::ok() && worker_running_.load() && recognition_keep_running_.load() &&
    iteration < exposure_calibration_max_iterations_)
  {
    ++iteration;
    if (!setCameraExposure(exposure)) {
      return false;
    }

    cv::Mat frame;
    if (!readExposureCalibrationFrame(frame)) {
      return false;
    }

    last_stats = computeExposureStats(frame, priority_roi);
    if (isExposureTargetReached(last_stats)) {
      RCLCPP_INFO(
        get_logger(),
        "曝光校准 %d: exposure=%.2f mean=%.1f saturated=%.4f target=ok",
        iteration, exposure, last_stats.mean_brightness, last_stats.saturated_ratio);
      ++stable_frames;
      if (stable_frames >= kExposureCalibrationStableFrames) {
        break;
      }
      continue;
    }

    stable_frames = 0;
    const ExposureAdjustment adjustment = calculateExposureAdjustment(
      exposure, last_stats, iteration);

    RCLCPP_INFO(
      get_logger(),
      "曝光校准 %d: exposure=%.2f ratio=%.3f target_exposure=%.2f smoothed_exposure=%.2f alpha=%.3f target_mean=%.1f mean=%.1f saturated=%.4f",
      iteration, exposure, adjustment.exposure_ratio, adjustment.target_exposure,
      adjustment.smoothed_exposure, adjustment.filter_alpha, adjustment.target_brightness,
      last_stats.mean_brightness, last_stats.saturated_ratio);

    exposure = adjustment.smoothed_exposure;
  }

  if (stable_frames < kExposureCalibrationStableFrames) {
    RCLCPP_WARN(
      get_logger(),
      "%s曝光校准未在 %d 次迭代内稳定: last_exposure=%.2f mean=%.1f saturated=%.4f",
      context, exposure_calibration_max_iterations_, exposure, last_stats.mean_brightness,
      last_stats.saturated_ratio);
    return false;
  }

  calibrated_exposure_ = exposure;
  has_calibrated_exposure_ = true;
  if (!priority_roi) {
    has_box_grid_calibrated_exposure_ = true;
  }
  setCameraExposure(calibrated_exposure_);
  RCLCPP_INFO(
    get_logger(),
    "%s曝光校准完成: exposure=%.2f mean=%.1f saturated=%.4f",
    context, calibrated_exposure_, last_stats.mean_brightness, last_stats.saturated_ratio);
  return true;
}

bool ArmNode::preparePnpExposureFromFirstDetection()
{
  while (worker_running_.load() && recognition_keep_running_.load()) {
    cv::Mat frame;
    if (!readCameraFrame(frame, "箱子位置首帧 YOLO 曝光测光")) {
      return false;
    }

    const auto target = pnp_detector_->detectPrimaryTarget(frame);
    if (!target) {
      // 当前曝光下首帧未识别到箱子，继续取下一帧，直到得到可用于测光的 YOLO 框。
      continue;
    }

    const cv::Rect image_bounds(0, 0, frame.cols, frame.rows);
    const cv::Rect priority_roi = target->box & image_bounds;
    if (priority_roi.empty()) {
      continue;
    }

    RCLCPP_INFO(
      get_logger(),
      "PnP 首帧 YOLO 框用于高权重曝光测光: class=%d confidence=%.3f roi=[%d,%d,%d,%d]",
      target->class_id, target->confidence, priority_roi.x, priority_roi.y, priority_roi.width,
      priority_roi.height);

    return calibrateCameraExposure(priority_roi, "箱子位置 PnP 首帧 YOLO ROI");
  }

  RCLCPP_INFO(get_logger(), "箱子位置识别已停止，放弃 PnP 首帧 YOLO ROI 曝光校准");
  return false;
}

bool ArmNode::readExposureCalibrationFrame(cv::Mat & frame)
{
  for (int i = 0; i < kExposureCalibrationWarmupFrames; ++i) {
    cv::Mat discard;
    camera_.read(discard);
  }
  return camera_.read(frame) && !frame.empty();
}

cv::Rect ArmNode::expandedExposureRoi(const cv::Rect & roi, const cv::Size & image_size) const
{
  const cv::Rect image_bounds(0, 0, image_size.width, image_size.height);
  cv::Rect clipped_roi = roi & image_bounds;
  if (clipped_roi.empty()) {
    return image_bounds;
  }

  const int expand_x = static_cast<int>(
    std::round(static_cast<double>(clipped_roi.width) * pnp_exposure_roi_expand_ratio_));
  const int expand_y = static_cast<int>(
    std::round(static_cast<double>(clipped_roi.height) * pnp_exposure_roi_expand_ratio_));

  clipped_roi.x -= expand_x;
  clipped_roi.y -= expand_y;
  clipped_roi.width += 2 * expand_x;
  clipped_roi.height += 2 * expand_y;
  return clipped_roi & image_bounds;
}

ArmNode::ExposureStats ArmNode::computeExposureStats(
  const cv::Mat & frame,
  const std::optional<cv::Rect> & priority_roi,
  const bool use_spatial_weights) const
{
  ExposureStats stats;
  if (frame.empty()) {
    return stats;
  }

  cv::Mat gray;
  if (frame.channels() == 1) {
    gray = frame;
  } else {
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
  }

  const cv::Rect image_bounds(0, 0, gray.cols, gray.rows);
  std::optional<cv::Rect> clipped_priority_roi;
  if (priority_roi) {
    const cv::Rect clipped = *priority_roi & image_bounds;
    if (!clipped.empty()) {
      clipped_priority_roi = clipped;
    }
  }

  cv::Rect metering_roi;
  if (clipped_priority_roi) {
    metering_roi = expandedExposureRoi(*clipped_priority_roi, gray.size());
  } else if (!use_spatial_weights) {
    metering_roi = image_bounds;
  } else {
    const int roi_width = std::max(1, static_cast<int>(gray.cols * kExposureMeteringRoiScale));
    const int roi_height = std::max(1, static_cast<int>(gray.rows * kExposureMeteringRoiScale));
    const int roi_x = std::max(0, (gray.cols - roi_width) / 2);
    const int roi_y = std::max(0, (gray.rows - roi_height) / 2);
    metering_roi = cv::Rect(roi_x, roi_y, roi_width, roi_height);
  }
  metering_roi &= image_bounds;
  if (metering_roi.empty()) {
    return stats;
  }

  const cv::Mat metering = gray(metering_roi);

  double weighted_brightness_sum = 0.0;
  double saturated_weight_sum = 0.0;
  double weight_sum = 0.0;
  const double center_x = (static_cast<double>(metering.cols) - 1.0) * 0.5;
  const double center_y = (static_cast<double>(metering.rows) - 1.0) * 0.5;
  const double inv_center_x = center_x > 0.0 ? 1.0 / center_x : 0.0;
  const double inv_center_y = center_y > 0.0 ? 1.0 / center_y : 0.0;
  const double upper_weight_span = std::max(1e-6, exposure_lower_start_ratio_);

  for (int y = 0; y < metering.rows; ++y) {
    const double normalized_y =
      metering.rows > 1 ? static_cast<double>(y) / static_cast<double>(metering.rows - 1) : 0.5;
    const double upper_factor = std::clamp(
      (exposure_lower_start_ratio_ - normalized_y) / upper_weight_span, 0.0, 1.0);

    const auto * row = metering.ptr<unsigned char>(y);
    for (int x = 0; x < metering.cols; ++x) {
      double weight = 1.0;
      if (clipped_priority_roi) {
        const cv::Point image_point(metering_roi.x + x, metering_roi.y + y);
        if (clipped_priority_roi->contains(image_point)) {
          weight += pnp_exposure_roi_weight_;
        }
      } else if (use_spatial_weights) {
        const double normalized_dx = std::abs(static_cast<double>(x) - center_x) * inv_center_x;
        const double normalized_dy = std::abs(static_cast<double>(y) - center_y) * inv_center_y;
        const double center_factor = std::max(0.0, 1.0 - std::hypot(normalized_dx, normalized_dy));
        weight += exposure_center_weight_ * center_factor + exposure_lower_weight_ * upper_factor;
      }
      const int brightness = row[x];

      weighted_brightness_sum += static_cast<double>(brightness) * weight;
      if (brightness >= kExposureSaturatedPixelThreshold) {
        saturated_weight_sum += weight;
      }
      weight_sum += weight;
    }
  }

  if (weight_sum <= 0.0) {
    return stats;
  }

  stats.mean_brightness = weighted_brightness_sum / weight_sum;
  stats.saturated_ratio = saturated_weight_sum / weight_sum;
  return stats;
}

bool ArmNode::isExposureTargetReached(const ExposureStats & stats) const
{
  return stats.saturated_ratio <= exposure_max_saturated_ratio_ &&
         stats.mean_brightness >= exposure_target_brightness_min_ &&
         stats.mean_brightness <= exposure_target_brightness_max_;
}

ArmNode::ExposureAdjustment ArmNode::calculateExposureAdjustment(
  const double exposure,
  const ExposureStats & stats,
  const int iteration) const
{
  ExposureAdjustment adjustment;
  adjustment.target_brightness =
    0.5 * (exposure_target_brightness_min_ + exposure_target_brightness_max_);

  const double measured_brightness = std::max(stats.mean_brightness, 1.0);
  const double exposure_error = std::log(adjustment.target_brightness / measured_brightness);
  adjustment.exposure_ratio = std::exp(exposure_controller_gain_ * exposure_error);
  adjustment.exposure_ratio = std::clamp(
    adjustment.exposure_ratio, exposure_ratio_min_, exposure_ratio_max_);

  adjustment.target_exposure = exposure * adjustment.exposure_ratio;
  const double hard_saturated_ratio = exposure_max_saturated_ratio_ * 1.5;
  const bool has_hard_saturation = stats.saturated_ratio > hard_saturated_ratio;
  const bool has_saturation_after_brightness_ok =
    stats.saturated_ratio > exposure_max_saturated_ratio_ &&
    stats.mean_brightness >= exposure_target_brightness_min_;
  if (has_hard_saturation || has_saturation_after_brightness_ok) {
    adjustment.target_exposure = std::min(
      adjustment.target_exposure, exposure * exposure_saturation_reduce_ratio_);
  }

  adjustment.target_exposure = clampCameraExposure(adjustment.target_exposure);
  const int safe_iteration = std::max(1, iteration);
  adjustment.filter_alpha = std::max(
    exposure_time_filter_min_alpha_,
    exposure_time_filter_alpha_ *
    std::pow(exposure_time_filter_decay_, static_cast<double>(safe_iteration - 1)));
  adjustment.smoothed_exposure = clampCameraExposure(
    exposure + adjustment.filter_alpha * (adjustment.target_exposure - exposure));
  return adjustment;
}

bool ArmNode::setCameraExposure(double exposure)
{
  return camera_.set(cv::CAP_PROP_EXPOSURE, clampCameraExposure(exposure));
}

double ArmNode::clampCameraExposure(double exposure) const
{
  return std::clamp(exposure, exposure_min_, exposure_max_);
}

void ArmNode::releaseCamera()
{
  if (camera_.isOpened()) {
    camera_.release();
  }
}

void ArmNode::destroyRecognitionUi()
{
  BoxGridDetector::destroyPreviewWindows();
  GrabJudgeDetector::destroyPreviewWindows();
  cv::destroyAllWindows();
  cv::waitKey(1);
}

void ArmNode::cleanupRecognitionResources()
{
  destroyRecognitionUi();
  releaseCamera();
}

bool ArmNode::readCameraFrame(cv::Mat & frame, const char * task_name)
{
  // 在最大重试次数内尝试读取一帧有效画面，期间若任务被取消则立即返回。
  for (int attempt = 1; attempt <= kCameraReadMaxRetries; ++attempt) {
    if (!worker_running_.load() || !recognition_keep_running_.load()) {
      RCLCPP_INFO(get_logger(), "%s 任务已取消，停止读取摄像头画面", task_name);
      return false;
    }

    frame.release();
    if (openCamera() && camera_.read(frame) && !frame.empty()) {
      return true;
    }

    // 读取失败可能是设备短暂掉线，释放后重开再试。
    RCLCPP_WARN(
      get_logger(), "%s 读取摄像头画面失败，正在重新打开摄像头后重试 %d/%d，索引: %s",
      task_name, attempt, kCameraReadMaxRetries, cameraSourceLabel().c_str());
    releaseCamera();
    std::this_thread::sleep_for(kCameraReadRetryDelay);
  }

  RCLCPP_ERROR(
    get_logger(), "%s 连续 %d 次无法读取有效摄像头画面，结束本次命令",
    task_name, kCameraReadMaxRetries);
  return false;
}

void ArmNode::runBoxGrid()
{
  if (exposure_calibration_enabled_ && !has_box_grid_calibrated_exposure_) {
    if (!openCamera() || !calibrateCameraExposure()) {
      RCLCPP_WARN(get_logger(), "箱子矩阵识别前曝光校准失败，后续识别将使用摄像头当前曝光设置");
    }
  }

  RCLCPP_INFO(get_logger(), "开始识别箱子矩阵");
  // 先确认能取到画面，避免在设备异常时空跑稳定判定。
  cv::Mat frame;
  if (!readCameraFrame(frame, "箱子矩阵")) {
    cleanupRecognitionResources();
    return;
  }

  // 由检测器内部多帧投票得到稳定的 8 位编号序列。
  const auto grid =
    box_grid_detector_->detectStableGrid(camera_, recognition_keep_running_, false);
  if (!grid) {
    RCLCPP_INFO(get_logger(), "识别任务已停止");
    cleanupRecognitionResources();
    return;
  }

  if (!publishGridIfRecognitionActive(*grid)) {
    RCLCPP_INFO(get_logger(), "识别任务已停止，放弃发布 box_id_grid");
    cleanupRecognitionResources();
    return;
  }

  RCLCPP_INFO(get_logger(), "已发布 box_id_grid");
  cleanupRecognitionResources();
}

bool ArmNode::publishGridIfRecognitionActive(const std::array<int32_t, 8> & grid)
{
  std::lock_guard<std::mutex> lock(recognition_state_mutex_);
  // 投票过程中任务可能已被取消，发布前再次确认仍处于激活状态。
  if (!worker_running_.load() || !recognition_keep_running_.load()) {
    return false;
  }

  std_msgs::msg::Int32MultiArray message;
  message.data.resize(grid.size());
  for (std::size_t i = 0; i < grid.size(); ++i) {
    message.data[i] = grid[i];
  }
  box_grid_pub_->publish(message);
  return true;
}

void ArmNode::runPnp()
{
  RCLCPP_INFO(get_logger(), "开始识别箱子位置");
  resetPnpWindow();

  if (exposure_calibration_enabled_ && !preparePnpExposureFromFirstDetection()) {
    RCLCPP_WARN(get_logger(), "PnP 首帧 YOLO ROI 曝光校准失败，结束本次箱子位置识别");
    cleanupRecognitionResources();
    return;
  }

  // 曝光稳定后重新执行 YOLO，发布当前曝光下识别到的箱子索引。
  if (!publishPnpBoxIndex()) {
    cleanupRecognitionResources();
    return;
  }

  last_variance_update_ = std::chrono::steady_clock::now();

  // 持续采样，待最近若干帧中心点坐标足够稳定后发布均值并结束。
  while (worker_running_.load() && recognition_keep_running_.load()) {
    cv::Mat frame;
    if (!readCameraFrame(frame, "箱子位置")) {
      break;
    }

    const auto result = pnp_detector_->detectOnce(frame);
    if (!result) {
      // 本帧未解算出位姿，清空窗口重新累积，并把方差置高表示当前不稳定。
      pnp_window_.clear();
      updateVisionVarianceParameter(10.0);
      continue;
    }

    appendPnpSample(*result);
    if (!hasFullPnpWindow()) {
      continue;
    }

    const PnpWindowStats stats = computePnpWindowStats();
    updateVisionVarianceParameter(stats.variance_sum);

    // 窗口内坐标足够稳定，发布一次中心点均值后结束本次任务。
    if (stats.variance_sum <= kPnpStableVarianceThreshold) {
      publishPnpPoint(stats.mean_x, stats.mean_y, stats.mean_z);
      RCLCPP_INFO(
        get_logger(), "箱子位置识别已稳定，发布中心点: x=%.4f y=%.4f z=%.4f",
        stats.mean_x, stats.mean_y, stats.mean_z);
      break;
    }
  }

  cleanupRecognitionResources();
  RCLCPP_INFO(get_logger(), "箱子位置识别已结束，继续等待下一次外部参数触发");
}

void ArmNode::runColorPnp()
{
  RCLCPP_INFO(get_logger(), "开始识别色块正方形位置");
  resetPnpWindow();
  last_variance_update_ = std::chrono::steady_clock::now();

  // 持续采样，待最近若干帧中心点坐标足够稳定后发布均值并结束。
  while (worker_running_.load() && recognition_keep_running_.load()) {
    cv::Mat frame;
    if (!readCameraFrame(frame, "色块正方形位置")) {
      break;
    }

    const auto result = color_pnp_detector_->detectOnce(frame);
    if (!result) {
      // 本帧未提取到完整正方形轮廓，清空窗口重新累积并标记为不稳定。
      pnp_window_.clear();
      updateVisionVarianceParameter(10.0);
      continue;
    }

    appendPnpSample(*result);
    if (!hasFullPnpWindow()) {
      continue;
    }

    const PnpWindowStats stats = computePnpWindowStats();
    updateVisionVarianceParameter(stats.variance_sum);

    // 窗口内坐标足够稳定，发布一次中心点均值后结束本次任务。
    if (stats.variance_sum <= kColorPnpStableVarianceThreshold) {
      publishColorPnpPoint(stats.mean_x, stats.mean_y, stats.mean_z);
      RCLCPP_INFO(
        get_logger(), "色块正方形识别已稳定，发布中心点: x=%.4f y=%.4f z=%.4f",
        stats.mean_x, stats.mean_y, stats.mean_z);
      break;
    }
  }

  cleanupRecognitionResources();
  RCLCPP_INFO(get_logger(), "色块正方形识别已结束，继续等待下一次外部触发");
}

bool ArmNode::publishColorPnpPoint(double x, double y, double z)
{
  geometry_msgs::msg::Point message;
  message.x = x;
  message.y = y;
  message.z = z;
  color_pnp_pub_->publish(message);
  return true;
}

bool ArmNode::publishPnpBoxIndex()
{
  while (worker_running_.load() && recognition_keep_running_.load()) {
    cv::Mat frame;
    if (!readCameraFrame(frame, "箱子索引")) {
      return false;
    }

    const auto box_index = pnp_detector_->detectBoxIndex(frame);
    if (!box_index) {
      // 当前帧未识别到箱子，继续读取下一帧重试。
      continue;
    }

    std_msgs::msg::Int32 message;
    message.data = *box_index;
    pnp_box_id_pub_->publish(message);
    RCLCPP_INFO(get_logger(), "已发布 pnp_box_index: %d", *box_index);
    return true;
  }

  RCLCPP_INFO(get_logger(), "识别任务已停止，放弃发布 pnp_box_index");
  return false;
}

void ArmNode::runBoxIndex()
{
  RCLCPP_INFO(get_logger(), "开始识别箱子索引");
  if (publishPnpBoxIndex()) {
    RCLCPP_INFO(get_logger(), "箱子索引识别已结束");
  }
  recognition_keep_running_.store(false);
  cleanupRecognitionResources();
}

void ArmNode::resetPnpWindow()
{
  pnp_window_.clear();
  try {
    set_parameter(rclcpp::Parameter(kVisionVarianceParameter, 0.0));
  } catch (const std::exception & exception) {
    RCLCPP_WARN(get_logger(), "重置 vision_variance 参数失败: %s", exception.what());
  }
}

void ArmNode::appendPnpSample(const PnpResult & result)
{
  // 维护固定长度的滑动窗口：新样本入队，超出窗口大小时弹出最旧样本。
  pnp_window_.push_back(result);
  if (pnp_window_.size() > kPnpWindowSize) {
    pnp_window_.pop_front();
  }
}

bool ArmNode::hasFullPnpWindow() const
{
  return pnp_window_.size() == kPnpWindowSize;
}

ArmNode::PnpWindowStats ArmNode::computePnpWindowStats() const
{
  PnpWindowStats stats;
  if (pnp_window_.empty()) {
    return stats;
  }

  // 第一遍累加求三轴均值。
  for (const auto & sample : pnp_window_) {
    stats.mean_x += sample.x;
    stats.mean_y += sample.y;
    stats.mean_z += sample.z;
  }

  const double sample_count = static_cast<double>(pnp_window_.size());
  stats.mean_x /= sample_count;
  stats.mean_y /= sample_count;
  stats.mean_z /= sample_count;

  // 第二遍累加各轴离差平方，得到方差。
  for (const auto & sample : pnp_window_) {
    const double dx = sample.x - stats.mean_x;
    const double dy = sample.y - stats.mean_y;
    const double dz = sample.z - stats.mean_z;
    stats.var_x += dx * dx;
    stats.var_y += dy * dy;
    stats.var_z += dz * dz;
  }

  stats.var_x /= sample_count;
  stats.var_y /= sample_count;
  stats.var_z /= sample_count;
  const double normalized_var_x = stats.var_x / (std::abs(stats.mean_x) + kVarianceNormalizationEpsilon);
  const double normalized_var_y = stats.var_y / (std::abs(stats.mean_y) + kVarianceNormalizationEpsilon);
  const double normalized_var_z = stats.var_z / (std::abs(stats.mean_z) + kVarianceNormalizationEpsilon);
  // XYZ 三轴同等重要，归一化方差直接求和作为整体稳定度衡量。
  stats.variance_sum = normalized_var_x + normalized_var_y + normalized_var_z;
  return stats;
}

bool ArmNode::publishPnpPoint(double x, double y, double z)
{
  geometry_msgs::msg::Point message;
  message.x = x;
  message.y = y;
  message.z = z;
  pnp_pub_->publish(message);
  return true;
}

void ArmNode::updateVisionVarianceParameter(double variance_sum)
{
  // 限流：距上次更新不足设定间隔则跳过，避免频繁写参数。
  const auto now = std::chrono::steady_clock::now();
  if (now - last_variance_update_ < kVisionVarianceUpdateInterval) {
    return;
  }

  // 窗口未满时尚无可信方差，统一上报一个较大值表示当前不稳定。
  const bool has_valid_window = hasFullPnpWindow();
  const double value_to_publish = has_valid_window ? variance_sum : 10.0;

  try {
    set_parameter(rclcpp::Parameter(kVisionVarianceParameter, value_to_publish));
    last_variance_update_ = now;
  } catch (const std::exception & exception) {
    RCLCPP_WARN(get_logger(), "更新 vision_variance 参数失败: %s", exception.what());
  }
}

void ArmNode::resetControlParameters()
{
  // 控制参数均按边沿触发/停止使用，任务结束后统一复位，便于下一轮参数服务触发。
  resetBoolParameter(kStartRecognitionParameter);
  resetBoolParameter(kStartPnpParameter);
  resetBoolParameter(kJudgeParameter);
  resetBoolParameter(kBoxIndexParameter);
  resetBoolParameter(kColorPnpParameter);
  resetBoolParameter(kCancelRecognitionParameter);
}

void ArmNode::resetBoolParameter(const char * parameter_name)
{
  try {
    set_parameter(rclcpp::Parameter(parameter_name, false));
  } catch (const std::exception & exception) {
    RCLCPP_WARN(get_logger(), "重置 %s 参数失败: %s", parameter_name, exception.what());
  }
}

void ArmNode::runJudgeGrab()
{
  RCLCPP_INFO(get_logger(), "开始判断机械臂是否抓取到物块");
  GrabJudgeDetector::showWaitingPreview();

  cv::Mat frame;
  if (!readCameraFrame(frame, "抓取判断")) {
    if (worker_running_.load() && recognition_keep_running_.load()) {
      RCLCPP_WARN(get_logger(), "抓取判断未取得有效图像，按抓取失败发布 plane_dst");
      publishJudgePlaneDistance(false);
    }
    cleanupRecognitionResources();
    return;
  }

  if (!worker_running_.load() || !recognition_keep_running_.load()) {
    RCLCPP_INFO(get_logger(), "抓取判断在处理前已停止，立即关闭可视化窗口");
    cleanupRecognitionResources();
    return;
  }

  const auto result = grab_judge_detector_->detectOnce(frame, true);
  publishJudgePlaneDistance(result.grabbed);
  recognition_keep_running_.store(false);
  cleanupRecognitionResources();

  RCLCPP_INFO(
    get_logger(), "抓取判断边缘统计: 判定=%s，edge_pixels=%zu，edge_ratio=%.6f，threshold=%.6f，统计=%s",
    result.grabbed ? "true" : "false",
    result.edge_pixel_count,
    result.edge_pixel_ratio,
    result.edge_ratio_threshold,
    result.stats_text.c_str());
  RCLCPP_INFO(
    get_logger(), "抓取判断已结束，结果: %s",
    result.grabbed ? "成功抓取，已发布 plane_dst=0.05" : "未成功抓取，已发布 plane_dst=2.0");
}

bool ArmNode::publishJudgePlaneDistance(const bool grabbed)
{
  std_msgs::msg::Float32 message;
  message.data = grabbed ? kJudgeSuccessPlaneDistance : kJudgeFailurePlaneDistance;
  plane_dst_pub_->publish(message);
  return true;
}

}  // namespace arm

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    rclcpp::spin(std::make_shared<arm::ArmNode>());
  } catch (const std::exception & exception) {
    RCLCPP_ERROR(rclcpp::get_logger("arm_node_main"), "%s", exception.what());
    rclcpp::shutdown();
    return 1;
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return 0;
}
