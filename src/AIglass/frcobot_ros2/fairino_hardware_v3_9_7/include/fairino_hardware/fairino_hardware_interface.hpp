#ifndef FAIRINO_HARDWARE_INTERFACE_HPP_
#define FAIRINO_HARDWARE_INTERFACE_HPP_

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "std_msgs/msg/bool.hpp"
#include "visibility_control.h"
#include "libfairino/include/robot.h"

namespace fairino_hardware
{
class FairinoHardwareInterface : public hardware_interface::SystemInterface
{
public:
  FAIRINO_HARDWARE_PUBLIC
  ~FairinoHardwareInterface() override;
  FAIRINO_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_init(const hardware_interface::HardwareInfo & info) override;
  FAIRINO_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  FAIRINO_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  FAIRINO_HARDWARE_PUBLIC
  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  FAIRINO_HARDWARE_PUBLIC
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;
  FAIRINO_HARDWARE_PUBLIC
  hardware_interface::return_type read(const rclcpp::Time &, const rclcpp::Duration &) override;
  FAIRINO_HARDWARE_PUBLIC
  hardware_interface::return_type write(const rclcpp::Time &, const rclcpp::Duration &) override;

private:
  hardware_interface::CallbackReturn activate_initial_positions(const char * reason);
  void close_sdk();
  void publish_status(bool estop_released, bool enabled);
  std::array<double, 6> positions_{};
  std::array<double, 6> commands_{};
  std::array<double, 6> last_sent_{};  // joint command of the last ServoJ sent, rad
  std::string controller_ip_{"192.168.58.2"};
  int connection_timeout_ms_{1000};
  bool read_only_{true};
  bool fallback_to_initial_positions_{false};
  bool activation_attempted_{false};
  bool using_initial_positions_{false};
  bool connected_{false};
  bool servo_started_{false};
  bool active_{false};
  bool deactivated_{false};
  rclcpp::Node::SharedPtr status_node_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr estop_released_publisher_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr robot_enabled_publisher_;
  std::chrono::steady_clock::time_point last_status_publish_{};
  // The controller consumes ServoJ slightly slower than 125 Hz, so commands pile up in its
  // motion queue and the robot lags further behind every minute. Skip one write when the
  // queue is longer than this (0 disables); skips are rate-limited to one per second.
  int servo_queue_limit_{4};
  int servo_queue_peak_{0};
  std::uint64_t servo_sent_{0};
  std::uint64_t servo_skipped_{0};
  std::chrono::steady_clock::time_point last_servo_skip_{};
  std::chrono::steady_clock::time_point last_servo_log_{};
  std::uint64_t servo_catchup_skipped_{0};
  // Control loop periods summed over the first write() cycles (update_rate check).
  int rate_check_cycles_{0};
  double rate_check_seconds_{0.0};
  // Controller clock from the last state frame, and when it last changed (feedback freshness).
  RobotTime last_robot_time_{};
  std::chrono::steady_clock::time_point last_state_change_{};
  std::unique_ptr<FRRobot> robot_;
};
}  // namespace fairino_hardware
#endif
