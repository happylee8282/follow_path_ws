#include "fairino_hardware/fairino_hardware_interface.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include "pluginlib/class_list_macros.hpp"

namespace fairino_hardware
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kServoPeriod = 0.008;  // ros2_controllers.yaml: 125 Hz
// After a stalled cycle ros2_control_node runs the missed cycles back to back. Their measured
// period is far below kServoPeriod; sending ServoJ in each would queue seconds of commands.
constexpr double kCatchUpPeriod = kServoPeriod * 0.5;
// Largest joint step one ServoJ may carry: 3x the FR5 joint speed limit (3.2 rad/s,
// joint_limits.yaml) over one period, room for one skipped write. Larger steps mean JTC
// sampled ahead during a stalled loop; sending them would ask for >10x the joint speed.
constexpr double kMaxServoStep = 3.2 * kServoPeriod * 3.0;
// ros2_control_node keeps update_rate on average (stalled cycles are caught up back to back),
// so the mean period over the first 10 s shows whether update_rate matches kServoPeriod.
constexpr int kRateCheckCycles = 1250;
// SDK calls slower than this stall the 8 ms loop; log them to find communication hiccups.
constexpr auto kSlowCall = std::chrono::milliseconds(50);
// The SDK keeps returning its last state frame with result 0 when the controller stops
// streaming. The controller clock in that frame advances every 8 ms frame (checked on
// V3.9.8), so an unchanged clock for this long means joint and E-stop feedback are stale.
// Wall time, not a cycle count: catch-up cycles after a loop stall run back to back.
constexpr auto kStaleState = std::chrono::milliseconds(500);
constexpr uint16_t kRpcPort = 20003;
const auto logger = rclcpp::get_logger("FairinoHardwareInterface");

bool controller_reachable(const std::string & ip, int timeout_ms)
{
  if (timeout_ms == 0) return true;
  const int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
  if (fd < 0) return false;
  sockaddr_in endpoint{};
  endpoint.sin_family = AF_INET;
  endpoint.sin_port = htons(kRpcPort);
  inet_pton(AF_INET, ip.c_str(), &endpoint.sin_addr);
  const int result = connect(fd, reinterpret_cast<sockaddr *>(&endpoint), sizeof(endpoint));
  if (result == 0) {
    close(fd);
    return true;
  }
  if (errno != EINPROGRESS) {
    close(fd);
    return false;
  }
  pollfd event{fd, POLLOUT, 0};
  const int poll_result = poll(&event, 1, timeout_ms);
  int socket_error = 0;
  socklen_t length = sizeof(socket_error);
  const bool reachable = poll_result > 0 &&
    getsockopt(fd, SOL_SOCKET, SO_ERROR, &socket_error, &length) == 0 && socket_error == 0;
  close(fd);
  return reachable;
}

// After on_deactivate the SDK session is closed for good, but ros2_control keeps calling
// read()/write() on the inactive component: end the process so launch can start a new one.
// Not done in on_deactivate itself: controller_manager also calls it from its pre-shutdown
// callback, where rclcpp::ok() is still true and a nested rclcpp::shutdown() deadlocks.
hardware_interface::return_type stop_after_deactivation()
{
  if (rclcpp::ok()) {
    RCLCPP_WARN(logger, "FR5 hardware deactivated; stopping ros2_control; restart it to reconnect");
    rclcpp::shutdown();
  }
  return hardware_interface::return_type::ERROR;
}
}

FairinoHardwareInterface::~FairinoHardwareInterface() { close_sdk(); }

hardware_interface::CallbackReturn FairinoHardwareInterface::on_init(
  const hardware_interface::HardwareInfo & info)
{
  using hardware_interface::CallbackReturn;
  if (SystemInterface::on_init(info) != CallbackReturn::SUCCESS) {
    return CallbackReturn::ERROR;
  }
  if (info_.joints.size() != 6) {
    RCLCPP_ERROR(logger, "FR5 requires exactly six joints");
    return CallbackReturn::ERROR;
  }
  for (size_t i = 0; i < 6; ++i) {
    const auto & joint = info_.joints[i];
    if (joint.name != "j" + std::to_string(i + 1) ||
        joint.command_interfaces.size() != 1 || joint.state_interfaces.size() != 1 ||
        joint.command_interfaces[0].name != hardware_interface::HW_IF_POSITION ||
        joint.state_interfaces[0].name != hardware_interface::HW_IF_POSITION) {
      RCLCPP_ERROR(logger, "Expected j1..j6 with position command/state interfaces");
      return CallbackReturn::ERROR;
    }
  }
  const auto ip = info_.hardware_parameters.find("controller_ip");
  if (ip != info_.hardware_parameters.end()) controller_ip_ = ip->second;
  in_addr address{};
  if (inet_pton(AF_INET, controller_ip_.c_str(), &address) != 1) {
    RCLCPP_ERROR(logger, "Invalid controller IPv4 address");
    return CallbackReturn::ERROR;
  }
  const auto ro = info_.hardware_parameters.find("read_only");
  if (ro != info_.hardware_parameters.end()) {
    std::string value = ro->second;
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (value != "true" && value != "false") {
      RCLCPP_ERROR(logger, "read_only must be true or false");
      return CallbackReturn::ERROR;
    }
    read_only_ = value == "true";
  }
  const auto fallback = info_.hardware_parameters.find("fallback_to_initial_positions");
  if (fallback != info_.hardware_parameters.end()) {
    std::string value = fallback->second;
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (value != "true" && value != "false") {
      RCLCPP_ERROR(logger, "fallback_to_initial_positions must be true or false");
      return CallbackReturn::ERROR;
    }
    fallback_to_initial_positions_ = value == "true";
  }
  const auto queue_limit = info_.hardware_parameters.find("servo_queue_limit");
  if (queue_limit != info_.hardware_parameters.end()) {
    size_t parsed = 0;
    try {
      servo_queue_limit_ = std::stoi(queue_limit->second, &parsed);
    } catch (const std::exception &) {
      parsed = 0;
    }
    if (parsed != queue_limit->second.size() || servo_queue_limit_ < 0 || servo_queue_limit_ > 1000) {
      RCLCPP_ERROR(logger, "servo_queue_limit must be an integer from 0 (off) to 1000");
      return CallbackReturn::ERROR;
    }
  }
  const auto timeout = info_.hardware_parameters.find("connection_timeout_ms");
  if (timeout != info_.hardware_parameters.end()) {
    size_t parsed = 0;
    try {
      connection_timeout_ms_ = std::stoi(timeout->second, &parsed);
    } catch (const std::exception &) {
      RCLCPP_ERROR(logger, "connection_timeout_ms must be an integer from 0 to 10000");
      return CallbackReturn::ERROR;
    }
    if (parsed != timeout->second.size() || connection_timeout_ms_ < 0 ||
        connection_timeout_ms_ > 10000) {
      RCLCPP_ERROR(logger, "connection_timeout_ms must be an integer from 0 to 10000");
      return CallbackReturn::ERROR;
    }
  }
  for (size_t i = 0; i < 6; ++i) {
    const auto & value = info_.joints[i].state_interfaces[0].initial_value;
    size_t parsed = 0;
    try {
      positions_[i] = std::stod(value, &parsed);
    } catch (const std::exception &) {
      RCLCPP_ERROR(logger, "Missing or invalid initial position for %s",
                   info_.joints[i].name.c_str());
      return CallbackReturn::ERROR;
    }
    if (parsed != value.size() || !std::isfinite(positions_[i])) {
      RCLCPP_ERROR(logger, "Missing or invalid initial position for %s",
                   info_.joints[i].name.c_str());
      return CallbackReturn::ERROR;
    }
    commands_[i] = positions_[i];
  }
  return CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::StateInterface>
FairinoHardwareInterface::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> interfaces;
  for (size_t i = 0; i < 6; ++i) {
    interfaces.emplace_back(info_.joints[i].name, hardware_interface::HW_IF_POSITION, &positions_[i]);
  }
  return interfaces;
}

std::vector<hardware_interface::CommandInterface>
FairinoHardwareInterface::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> interfaces;
  for (size_t i = 0; i < 6; ++i) {
    interfaces.emplace_back(info_.joints[i].name, hardware_interface::HW_IF_POSITION, &commands_[i]);
  }
  return interfaces;
}

hardware_interface::CallbackReturn FairinoHardwareInterface::on_activate(
  const rclcpp_lifecycle::State &)
{
  using hardware_interface::CallbackReturn;
  if (activation_attempted_) {
    RCLCPP_ERROR(logger, "The Fairino SDK cannot reconnect inside one process; "
                 "restart ros2_control to reconnect");
    return CallbackReturn::ERROR;
  }
  activation_attempted_ = true;
  if (!status_node_ && rclcpp::ok()) {
    status_node_ = std::make_shared<rclcpp::Node>("fr5_hardware_status");
    estop_released_publisher_ =
      status_node_->create_publisher<std_msgs::msg::Bool>("/fr5/estop_released", 1);
    robot_enabled_publisher_ =
      status_node_->create_publisher<std_msgs::msg::Bool>("/fr5/robot_enabled", 1);
  }
  if (!controller_reachable(controller_ip_, connection_timeout_ms_)) {
    if (read_only_ && fallback_to_initial_positions_) {
      return activate_initial_positions("controller TCP port 20003 is unreachable");
    }
    RCLCPP_ERROR(logger, "Controller %s TCP port %u did not accept a connection within %d ms",
                 controller_ip_.c_str(), static_cast<unsigned>(kRpcPort), connection_timeout_ms_);
    return CallbackReturn::ERROR;
  }
  // SDK workers can outlive CloseRPC. Keep their code mapped until process exit.
  if (!dlopen("libfairino.so.2", RTLD_NOW | RTLD_NODELETE)) {
    RCLCPP_ERROR(logger, "Cannot retain SDK library: %s", dlerror());
    return CallbackReturn::ERROR;
  }
  robot_ = std::make_unique<FRRobot>();
  if (!read_only_) {
    // SDK 2.3.8's default CNDE subscription omits alarm_reboot_robot, so alarmRebootRobot would
    // always read 0. Add it before RPC(): the CNDE thread reads the list without a lock.
    const int subscribe_result = robot_->AddRobotRealtimeState(RobotState::AlarmRebootRobot);
    if (subscribe_result != 0) {
      RCLCPP_ERROR(logger, "Cannot subscribe alarm_reboot_robot: %d", subscribe_result);
      close_sdk();
      return CallbackReturn::ERROR;
    }
  }
  const int rpc_result = robot_->RPC(controller_ip_.c_str());
  if (rpc_result != 0) {
    close_sdk();
    if (read_only_ && fallback_to_initial_positions_) {
      return activate_initial_positions("SDK connection failed");
    }
    RCLCPP_ERROR(logger, "SDK connection failed: %d", rpc_result);
    return CallbackReturn::ERROR;
  }
  connected_ = true;
  char model[64]{}, version[64]{}, controller[64]{};
  if (robot_->GetSoftwareVersion(model, version, controller) != 0) {
    close_sdk();
    if (read_only_ && fallback_to_initial_positions_) {
      return activate_initial_positions("controller did not answer the version request");
    }
    RCLCPP_ERROR(logger, "Could not read controller software version");
    return CallbackReturn::ERROR;
  }
  if (std::string(model, strnlen(model, 64)).rfind("FR5", 0) != 0 ||
      (std::string(version, strnlen(version, 64)) != "v3.9.8" &&
       std::string(version, strnlen(version, 64)) != "V3.9.8")) {
    RCLCPP_ERROR(logger, "This driver requires an FR5 with controller software V3.9.8");
    close_sdk();
    return CallbackReturn::ERROR;
  }
  rclcpp::sleep_for(std::chrono::milliseconds(500));
  JointPos joints{};
  if (robot_->GetActualJointPosDegree(0, &joints) != 0 ||
      !std::all_of(std::begin(joints.jPos), std::end(joints.jPos),
                   [](double value) { return std::isfinite(value); })) {
    RCLCPP_ERROR(logger, "Could not read initial joint positions");
    close_sdk();
    return CallbackReturn::ERROR;
  }
  for (size_t i = 0; i < 6; ++i) {
    commands_[i] = positions_[i] = joints.jPos[i] * kPi / 180.0;
  }
  last_sent_ = commands_;
  if (!read_only_) {
    ROBOT_STATE_PKG state{};
    const int state_result = robot_->GetRobotRealTimeState(&state);
    if (state_result != 0) {
      publish_status(false, false);
      RCLCPP_ERROR(logger, "Servo start withheld: controller state could not be read (%d)",
                   state_result);
      close_sdk();
      return CallbackReturn::ERROR;
    }
    publish_status(state.EmergencyStop == 0, state.rbtEnableState == 1);
    if (state.EmergencyStop != 0 || state.alarmRebootRobot != 0 ||
        state.safety_stop0_state != 0 || state.safety_stop1_state != 0 ||
        state.rbtEnableState != 1 || state.main_code != 0 || state.sub_code != 0) {
      RCLCPP_ERROR(logger, "Servo start withheld: controller reports E-stop=%d, "
                   "reboot alarm=%d, safety inputs=[%d, %d], enabled=%d, mode=%d, "
                   "fault=%d/%d. Clear the controller safety state and enable the robot "
                   "before retrying",
                   static_cast<int>(state.EmergencyStop),
                   static_cast<int>(state.alarmRebootRobot),
                   static_cast<int>(state.safety_stop0_state),
                   static_cast<int>(state.safety_stop1_state), state.rbtEnableState,
                   static_cast<int>(state.robot_mode), state.main_code, state.sub_code);
      if (state.main_code == 6 && state.sub_code == 2) {
        RCLCPP_ERROR(logger, "Controller fault 6/2 is a non-resettable slave state mismatch "
                     "in the V3.9.7 manual; ResetAllError cannot clear it");
      }
      close_sdk();
      return CallbackReturn::ERROR;
    }
    RCLCPP_INFO(logger, "Controller ready: E-stop=0, enabled=1, fault=0/0; "
                "starting a fresh servo session (previous trajectory remains cancelled)");
    const int result = robot_->ServoMoveStart();
    if (result != 0) {
      RCLCPP_ERROR(logger, "ServoMoveStart failed: %d; check robot mode, enable and faults", result);
      ROBOT_STATE_PKG state{};
      if (robot_->GetRobotRealTimeState(&state) == 0) {
        RCLCPP_ERROR(logger, "Controller state after ServoMoveStart %d: E-stop=%d, "
                     "reboot alarm=%d, safety inputs=[%d, %d], enabled=%d, "
                     "mode=%d, fault=%d/%d. Resolve the controller fault and "
                     "confirm enable before retrying",
                     result, static_cast<int>(state.EmergencyStop),
                     static_cast<int>(state.alarmRebootRobot),
                     static_cast<int>(state.safety_stop0_state),
                     static_cast<int>(state.safety_stop1_state), state.rbtEnableState,
                     static_cast<int>(state.robot_mode), state.main_code, state.sub_code);
      }
      close_sdk();
      return CallbackReturn::ERROR;
    }
    servo_started_ = true;
  }
  last_state_change_ = std::chrono::steady_clock::now();
  active_ = true;
  RCLCPP_INFO(logger, "Connected to %s (%s)", controller_ip_.c_str(),
              read_only_ ? "state feedback only" : "position commands enabled");
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FairinoHardwareInterface::activate_initial_positions(
  const char * reason)
{
  using hardware_interface::CallbackReturn;
  using_initial_positions_ = true;
  active_ = true;
  RCLCPP_WARN(
    logger,
    "%s at %s; read_only is using the configured initial joint positions",
    reason, controller_ip_.c_str());
  return CallbackReturn::SUCCESS;
}

void FairinoHardwareInterface::close_sdk()
{
  publish_status(false, false);
  if (robot_) {
    if (connected_) {
      if (servo_started_) {
        const int result = robot_->ServoMoveEnd();
        if (result != 0) RCLCPP_ERROR(logger, "ServoMoveEnd failed: %d", result);
      }
      if (active_ && !read_only_) {
        const int stop_result = robot_->StopMotion();
        if (stop_result != 0) {
          RCLCPP_ERROR(logger, "StopMotion failed: %d", stop_result);
        } else {
          // StopMotion only queues the frame for the SDK's port-8080 sender thread, which polls
          // every 1 ms. CloseRPC stops that thread at once, so give it time to send the frame.
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
      }
      robot_->CloseRPC();
    }
    // SDK 2.3.8 CloseRPC never stops the CNDE receive thread (it does not call
    // FRCNDEClient::Close) and only flags its other detached threads.
    // Retain one client for the remainder of this process; do not delete it while
    // its threads still access its state. Reactivation is rejected above.
    (void)robot_.release();
  }
  connected_ = false;
  servo_started_ = false;
  using_initial_positions_ = false;
  active_ = false;
}

void FairinoHardwareInterface::publish_status(bool estop_released, bool enabled)
{
  if (!rclcpp::ok() || !estop_released_publisher_ || !robot_enabled_publisher_) return;
  std_msgs::msg::Bool estop_msg;
  std_msgs::msg::Bool enabled_msg;
  estop_msg.data = estop_released;
  enabled_msg.data = enabled;
  estop_released_publisher_->publish(estop_msg);
  robot_enabled_publisher_->publish(enabled_msg);
  last_status_publish_ = std::chrono::steady_clock::now();
}

hardware_interface::CallbackReturn FairinoHardwareInterface::on_deactivate(
  const rclcpp_lifecycle::State &)
{
  close_sdk();
  // The process is ended from read()/write(); see stop_after_deactivation().
  deactivated_ = true;
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::return_type FairinoHardwareInterface::read(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  using hardware_interface::return_type;
  if (!active_) return deactivated_ ? stop_after_deactivation() : return_type::ERROR;
  if (using_initial_positions_) return return_type::OK;
  if (!robot_) return return_type::ERROR;
  JointPos joints{};
  const auto started = std::chrono::steady_clock::now();
  const int read_result = robot_->GetActualJointPosDegree(1, &joints);
  const auto elapsed = std::chrono::steady_clock::now() - started;
  if (elapsed > kSlowCall) {
    RCLCPP_WARN(logger, "GetActualJointPosDegree took %.0f ms",
                std::chrono::duration<double, std::milli>(elapsed).count());
  }
  if (read_result != 0 ||
      !std::all_of(std::begin(joints.jPos), std::end(joints.jPos),
                   [](double value) { return std::isfinite(value); })) {
    RCLCPP_ERROR(logger, "Joint feedback failed (%d); stopping ros2_control",
                 read_result);
    if (rclcpp::ok()) rclcpp::shutdown();
    return return_type::ERROR;
  }
  if (!read_only_) {
    ROBOT_STATE_PKG state{};
    const auto now = std::chrono::steady_clock::now();
    if (robot_->GetRobotRealTimeState(&state) == 0) {
      if (std::memcmp(&state.robotTime, &last_robot_time_, sizeof(RobotTime)) != 0) {
        last_robot_time_ = state.robotTime;
        last_state_change_ = now;
      } else if (now - last_state_change_ > kStaleState) {
        RCLCPP_ERROR(logger, "Controller state has not updated for %.0f ms; stopping "
                     "ros2_control; the trajectory must not resume",
                     std::chrono::duration<double, std::milli>(now - last_state_change_).count());
        if (rclcpp::ok()) rclcpp::shutdown();
        return return_type::ERROR;
      }
    }
  }
  for (size_t i = 0; i < 6; ++i) positions_[i] = joints.jPos[i] * kPi / 180.0;
  return return_type::OK;
}

hardware_interface::return_type FairinoHardwareInterface::write(
  const rclcpp::Time &, const rclcpp::Duration & period)
{
  using hardware_interface::return_type;
  if (!active_) return deactivated_ ? stop_after_deactivation() : return_type::ERROR;
  if (read_only_) return return_type::OK;
  if (!robot_) return return_type::ERROR;
  if (!servo_started_) return return_type::ERROR;
  if (!std::all_of(commands_.begin(), commands_.end(),
                   [](double value) { return std::isfinite(value); })) {
    RCLCPP_ERROR(logger, "Non-finite joint command; stopping ros2_control; "
                 "the trajectory must not resume");
    if (rclcpp::ok()) rclcpp::shutdown();
    return return_type::ERROR;
  }
  JointPos command;
  ExaxisPos external_axes{0, 0, 0, 0};
  for (size_t i = 0; i < 6; ++i) command.jPos[i] = commands_[i] * 180.0 / kPi;
  const auto now = std::chrono::steady_clock::now();
  ROBOT_STATE_PKG state{};
  const int state_result = robot_->GetRobotRealTimeState(&state);
  if (now - last_status_publish_ >= std::chrono::milliseconds(100)) {
    publish_status(state_result == 0 && state.EmergencyStop == 0,
                   state_result == 0 && state.rbtEnableState == 1);
  }
  if (state_result == 0) {
    if (state.EmergencyStop != 0 || state.alarmRebootRobot != 0) {
      publish_status(false, false);
      RCLCPP_ERROR(logger, "Robot safety state changed (E-stop=%u, reboot alarm=%u); "
                   "stopping ros2_control; the trajectory must not resume",
                   state.EmergencyStop, state.alarmRebootRobot);
      if (rclcpp::ok()) rclcpp::shutdown();
      return return_type::ERROR;
    }
  }
  // ServoJ cmdT is kServoPeriod, so update_rate in ros2_controllers.yaml must stay 125. Single
  // periods jitter and stalls are caught up back to back, so check the mean of every cycle.
  if (rate_check_cycles_ < kRateCheckCycles) {
    rate_check_seconds_ += period.seconds();
    if (++rate_check_cycles_ == kRateCheckCycles &&
        std::abs(rate_check_seconds_ / kRateCheckCycles - kServoPeriod) > 0.2 * kServoPeriod) {
      RCLCPP_ERROR(logger, "Control loop period averaged %.2f ms over %d cycles, but ServoJ "
                   "assumes %.0f ms (update_rate: 125 in ros2_controllers.yaml); stopping "
                   "ros2_control", rate_check_seconds_ / kRateCheckCycles * 1000.0,
                   kRateCheckCycles, kServoPeriod * 1000.0);
      if (rclcpp::ok()) rclcpp::shutdown();
      return return_type::ERROR;
    }
  }
  if (period.seconds() < kCatchUpPeriod) {
    if (servo_catchup_skipped_++ % 125 == 0) {
      RCLCPP_WARN(logger, "Control loop catching up after a stall (period %.1f ms); "
                  "ServoJ skipped so the robot queue does not fill (%llu so far)",
                  period.seconds() * 1000.0, static_cast<unsigned long long>(servo_catchup_skipped_));
    }
    return return_type::OK;
  }
  if (state_result == 0) {
    if (servo_queue_limit_ > 0) {
      servo_queue_peak_ = std::max(servo_queue_peak_, state.mc_queue_len);
      if (state.mc_queue_len > servo_queue_limit_ &&
          now - last_servo_skip_ >= std::chrono::seconds(1)) {
        last_servo_skip_ = now;
        ++servo_skipped_;
        return return_type::OK;
      }
    }
  }
  for (size_t i = 0; i < 6; ++i) {
    if (std::abs(commands_[i] - last_sent_[i]) > kMaxServoStep) {
      RCLCPP_ERROR(logger, "j%zu command jumps %.3f rad in one ServoJ (loop period %.1f ms); "
                   "stopping ros2_control; the trajectory must not resume",
                   i + 1, commands_[i] - last_sent_[i], period.seconds() * 1000.0);
      if (rclcpp::ok()) rclcpp::shutdown();
      return return_type::ERROR;
    }
  }
  const auto servo_started = std::chrono::steady_clock::now();
  const int result = robot_->ServoJ(&command, &external_axes, 0, 0, kServoPeriod, 0, 0);
  const auto servo_elapsed = std::chrono::steady_clock::now() - servo_started;
  if (servo_elapsed > kSlowCall) {
    RCLCPP_WARN(logger, "ServoJ took %.0f ms (loop period %.1f ms)",
                std::chrono::duration<double, std::milli>(servo_elapsed).count(),
                period.seconds() * 1000.0);
  }
  if (result != 0) {
    RCLCPP_ERROR(logger, "ServoJ failed: %d", result);
    ROBOT_STATE_PKG failed_state{};
    if (robot_->GetRobotRealTimeState(&failed_state) == 0) {
      RCLCPP_ERROR(logger, "Controller state after ServoJ %d: E-stop=%d, "
                   "reboot alarm=%d, safety inputs=[%d, %d], enabled=%d, "
                   "mode=%d, fault=%d/%d",
                   result, static_cast<int>(failed_state.EmergencyStop),
                   static_cast<int>(failed_state.alarmRebootRobot),
                   static_cast<int>(failed_state.safety_stop0_state),
                   static_cast<int>(failed_state.safety_stop1_state), failed_state.rbtEnableState,
                   static_cast<int>(failed_state.robot_mode), failed_state.main_code,
                   failed_state.sub_code);
    }
    // The SDK cannot be reconnected safely inside this process. Shut down the
    // controller manager so launch can start a fresh SDK client after the
    // operator clears the robot fault. The interrupted trajectory is discarded.
    if (rclcpp::ok()) rclcpp::shutdown();
    return return_type::ERROR;
  }
  last_sent_ = commands_;
  ++servo_sent_;
  if (servo_queue_limit_ > 0 && now - last_servo_log_ >= std::chrono::seconds(5)) {
    RCLCPP_INFO(logger, "ServoJ queue peak %d (limit %d) over the last 5 s; skipped %llu of %llu writes",
                servo_queue_peak_, servo_queue_limit_,
                static_cast<unsigned long long>(servo_skipped_),
                static_cast<unsigned long long>(servo_sent_ + servo_skipped_));
    last_servo_log_ = now;
    servo_queue_peak_ = 0;
  }
  return return_type::OK;
}
}  // namespace fairino_hardware

PLUGINLIB_EXPORT_CLASS(
  fairino_hardware::FairinoHardwareInterface, hardware_interface::SystemInterface)
