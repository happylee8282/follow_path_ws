#include <algorithm>
#include <arpa/inet.h>
#include <limits>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <gtest/gtest.h>
#include "fairino_hardware/fairino_hardware_interface.hpp"

using hardware_interface::CallbackReturn;
using hardware_interface::return_type;
using fairino_hardware::FairinoHardwareInterface;

namespace {
const rclcpp::Time now{0};
const rclcpp::Duration period = rclcpp::Duration::from_seconds(0.008);

hardware_interface::HardwareInfo make_info(bool read_only, bool fallback = false) {
  hardware_interface::HardwareInfo info;
  info.name = "test_fr5";
  info.type = "system";
  info.hardware_parameters["read_only"] = read_only ? "True" : "False";
  info.hardware_parameters["fallback_to_initial_positions"] = fallback ? "True" : "False";
  // The fake SDK does not open sockets; skip the real TCP preflight in unit tests.
  info.hardware_parameters["connection_timeout_ms"] = "0";
  for (int i = 1; i <= 6; ++i) {
    hardware_interface::ComponentInfo joint;
    joint.name = "j" + std::to_string(i);
    hardware_interface::InterfaceInfo position;
    position.name = "position";
    position.initial_value = std::to_string(0.1 * i);
    joint.command_interfaces.push_back(position);
    joint.state_interfaces.push_back(position);
    info.joints.push_back(joint);
  }
  FRRobot::calls.clear();
  FRRobot::rpc_result = 0;
  FRRobot::start_result = 0;
  FRRobot::write_result = 0;
  FRRobot::queue_len = 0;
  FRRobot::emergency_stop = 0;
  FRRobot::safety_stop = 0;
  FRRobot::alarm_reboot_robot = 0;
  FRRobot::enable_state = 1;
  FRRobot::state_result = 0;
  FRRobot::main_fault = 0;
  FRRobot::sub_fault = 0;
  FRRobot::subscribe_result = 0;
  FRRobot::clock_frozen = false;
  return info;
}

// A ROS context for tests that check rclcpp::shutdown() requests; always shut down on exit.
struct RosContext {
  RosContext() { rclcpp::init(0, nullptr); }
  ~RosContext() { if (rclcpp::ok()) rclcpp::shutdown(); }
};

TEST(ServoLifecycle, ReadOnlyFallsBackToInitialPositionsWhenDisconnected) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(true, true)), CallbackReturn::SUCCESS);
  FRRobot::rpc_result = 1;
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_EQ(hw.read(now, period), return_type::OK);
  EXPECT_EQ(hw.write(now, period), return_type::OK);
  auto states = hw.export_state_interfaces();
  for (int i = 0; i < 6; ++i) EXPECT_NEAR(states[i].get_value(), 0.1 * (i + 1), 1e-12);
  EXPECT_EQ(hw.on_deactivate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"RPC"}));
}

TEST(ServoLifecycle, RealNeverFallsBackWhenDisconnected) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false, true)), CallbackReturn::SUCCESS);
  FRRobot::rpc_result = 1;
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(hw.read(now, period), return_type::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC"}));
}
}

TEST(ServoLifecycle, ReadOnlyNeverSendsMotionCommands) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(true)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_EQ(hw.read(now, period), return_type::OK);
  EXPECT_EQ(hw.write(now, period), return_type::OK);
  EXPECT_EQ(hw.on_deactivate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"RPC", "read", "read", "close"}));
}

TEST(ServoLifecycle, RealStartsBeforeWriteAndHoldsMeasuredPose) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.write(now, period), return_type::OK);
  for (int i = 0; i < 6; ++i) EXPECT_NEAR(FRRobot::last_command.jPos[i], 10.0 * (i + 1), 1e-10);
  EXPECT_EQ(hw.on_deactivate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  // "stop" means the queued StopMotion frame was still sent before CloseRPC.
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{
    "subscribe", "RPC", "read", "start", "write", "end", "stop_queued", "stop", "close"}));
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
}

TEST(ServoLifecycle, StartFailurePreventsWrites) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  FRRobot::start_result = 14;
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start", "close"}));
}

TEST(ServoLifecycle, PressedEmergencyStopPreventsServoStart) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  FRRobot::emergency_stop = 1;
  FRRobot::main_fault = 6;
  FRRobot::sub_fault = 2;
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "close"}));
}

TEST(ServoLifecycle, ReleasedEmergencyStopStillRequiresControllerReady) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  FRRobot::emergency_stop = 0;
  FRRobot::enable_state = 0;
  FRRobot::main_fault = 6;
  FRRobot::sub_fault = 2;
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "close"}));
}

TEST(ServoLifecycle, MissingControllerStatePreventsServoStart) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  FRRobot::state_result = 14;
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "close"}));
}

TEST(ServoLifecycle, ServoFailureStopsTheControlLoop) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  FRRobot::write_result = 14;
  // No ROS context is running in this unit test. In ros2_control the same
  // failure also requests process shutdown so launch can restart the SDK.
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start", "write"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, EmergencyStopRejectsServoCommands) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  FRRobot::emergency_stop = 1;
  const auto catch_up = rclcpp::Duration::from_seconds(0.0005);
  EXPECT_EQ(hw.write(now, catch_up), return_type::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, InvalidSixthJointDoesNotReachSDK) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  auto commands = hw.export_command_interfaces();
  commands[5].set_value(std::numeric_limits<double>::quiet_NaN());
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, LongControllerQueueSkipsAtMostOneWritePerSecond) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  FRRobot::queue_len = 9;  // backlog above the default limit of 4
  EXPECT_EQ(hw.write(now, period), return_type::OK);  // skipped: drains one queued command
  EXPECT_EQ(hw.write(now, period), return_type::OK);  // rate limit: sent despite the backlog
  FRRobot::queue_len = 2;
  EXPECT_EQ(hw.write(now, period), return_type::OK);
  EXPECT_EQ(FRRobot::calls,
            (std::vector<std::string>{"subscribe", "RPC", "read", "start", "write", "write"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, CatchUpCyclesAfterAStallSendNoServoJ) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  const auto stalled = rclcpp::Duration::from_seconds(3.6);
  const auto catch_up = rclcpp::Duration::from_seconds(0.0005);
  EXPECT_EQ(hw.write(now, stalled), return_type::OK);   // first cycle after the stall: sent
  EXPECT_EQ(hw.write(now, catch_up), return_type::OK);  // back-to-back missed cycles: skipped
  EXPECT_EQ(hw.write(now, catch_up), return_type::OK);
  EXPECT_EQ(hw.write(now, period), return_type::OK);    // normal 8 ms cadence again: sent
  EXPECT_EQ(FRRobot::calls,
            (std::vector<std::string>{"subscribe", "RPC", "read", "start", "write", "write"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, QueueLimitZeroAlwaysWrites) {
  FairinoHardwareInterface hw;
  auto info = make_info(false);
  info.hardware_parameters["servo_queue_limit"] = "0";
  ASSERT_EQ(hw.on_init(info), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  FRRobot::queue_len = 50;
  EXPECT_EQ(hw.write(now, period), return_type::OK);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start", "write"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
  auto bad = make_info(false);
  bad.hardware_parameters["servo_queue_limit"] = "-1";
  FairinoHardwareInterface rejected;
  EXPECT_EQ(rejected.on_init(bad), CallbackReturn::ERROR);
}

TEST(ServoLifecycle, RuntimeSafetyStopRequestsROSShutdown) {
  rclcpp::init(0, nullptr);
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  FRRobot::emergency_stop = 1;
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_FALSE(rclcpp::ok());
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, RebootAlarmPreventsServoStart) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  FRRobot::alarm_reboot_robot = 1;
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "close"}));
}

TEST(ServoLifecycle, RebootAlarmStopsServoCommands) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  FRRobot::alarm_reboot_robot = 2;
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, AlarmSubscriptionFailurePreventsConnection) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  FRRobot::subscribe_result = -18;  // SDK ERR_STATE_INVALID
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe"}));
}

TEST(ServoLifecycle, UnreachableControllerFailsBeforeSDKConnect) {
  // Hold 127.0.0.1:20003 without listening so the preflight connect is refused at once.
  const int port_holder = socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(port_holder, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(20003);
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(port_holder, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) {
    close(port_holder);
    GTEST_SKIP() << "127.0.0.1:20003 is in use on this machine";
  }
  FairinoHardwareInterface hw;
  auto info = make_info(false);
  info.hardware_parameters["controller_ip"] = "127.0.0.1";
  info.hardware_parameters["connection_timeout_ms"] = "200";
  ASSERT_EQ(hw.on_init(info), CallbackReturn::SUCCESS);
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_TRUE(FRRobot::calls.empty());  // no 50 s SDK connect attempt
  close(port_holder);
}

TEST(ServoLifecycle, LargeStepAfterAStallIsRefused) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  // After a 1 s stall JTC samples 0.3 rad ahead (0.315 rad/s at the default 0.1 scaling).
  auto commands = hw.export_command_interfaces();
  commands[0].set_value(commands[0].get_value() + 0.3);
  EXPECT_EQ(hw.write(now, rclcpp::Duration::from_seconds(1.0)), return_type::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, FullSpeedStepsStillReachSDK) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  auto commands = hw.export_command_interfaces();
  const double step = 3.2 * 0.008;  // FR5 joint speed limit over one 8 ms period
  for (int i = 0; i < 3; ++i) {
    for (auto & command : commands) command.set_value(command.get_value() + step);
    EXPECT_EQ(hw.write(now, period), return_type::OK);
  }
  // A write skipped for the controller queue doubles the next step; it is still sent.
  for (auto & command : commands) command.set_value(command.get_value() - 2.0 * step);
  EXPECT_EQ(hw.write(now, period), return_type::OK);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{
    "subscribe", "RPC", "read", "start", "write", "write", "write", "write"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, WrongLoopRateStopsServoCommands) {
  // The driver averages the first 1250 periods (10 s at 125 Hz). At 500 Hz every period is
  // below the catch-up threshold, so no ServoJ is sent; at 100 Hz each one is sent.
  for (const double seconds : {0.002, 0.010}) {
    FairinoHardwareInterface hw;
    ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
    ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
    const auto wrong = rclcpp::Duration::from_seconds(seconds);
    for (int i = 1; i < 1250; ++i) ASSERT_EQ(hw.write(now, wrong), return_type::OK) << i;
    EXPECT_EQ(hw.write(now, wrong), return_type::ERROR);
    EXPECT_EQ(std::count(FRRobot::calls.begin(), FRRobot::calls.end(), "write"),
              seconds < 0.004 ? 0 : 1249);
    hw.on_deactivate(rclcpp_lifecycle::State{});
  }
}

TEST(ServoLifecycle, JitterAndStallsDoNotTripTheLoopRateCheck) {
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  const auto early = rclcpp::Duration::from_seconds(0.006);
  const auto late = rclcpp::Duration::from_seconds(0.010);
  const auto stalled = rclcpp::Duration::from_seconds(0.5);
  const auto catch_up = rclcpp::Duration::from_seconds(0.0001);
  for (int i = 0; i < 1400; ++i) {
    // +-2 ms jitter, and a 0.5 s stall at cycle 600 caught up by 61 back-to-back cycles.
    const auto & cycle = i == 600 ? stalled : (i > 600 && i <= 661) ? catch_up :
      (i % 2 ? early : late);
    ASSERT_EQ(hw.write(now, cycle), return_type::OK) << i;
  }
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, NonFiniteCommandRequestsROSShutdown) {
  RosContext ros;
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  auto commands = hw.export_command_interfaces();
  commands[2].set_value(std::numeric_limits<double>::infinity());
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_FALSE(rclcpp::ok());
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "start"}));
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, DeactivatedHardwareRequestsROSShutdown) {
  RosContext ros;
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(true)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_EQ(hw.on_deactivate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_TRUE(rclcpp::ok());
  // The SDK cannot reconnect in this process; the next cycle ends ros2_control.
  EXPECT_EQ(hw.read(now, period), return_type::ERROR);
  EXPECT_FALSE(rclcpp::ok());
}

TEST(ServoLifecycle, DeactivationDuringROSShutdownReturns) {
  // controller_manager deactivates the hardware from a pre-shutdown callback, where
  // rclcpp::ok() is still true; a nested rclcpp::shutdown() there would never return.
  RosContext ros;
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  auto context = rclcpp::contexts::get_global_default_context();
  const auto deactivate = context->add_pre_shutdown_callback(
    [&hw]() { hw.on_deactivate(rclcpp_lifecycle::State{}); });
  FRRobot::emergency_stop = 1;
  EXPECT_EQ(hw.write(now, period), return_type::ERROR);
  EXPECT_FALSE(rclcpp::ok());
  context->remove_pre_shutdown_callback(deactivate);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{
    "subscribe", "RPC", "read", "start", "end", "stop_queued", "stop", "close"}));
}

TEST(ServoLifecycle, FrozenControllerClockStopsTheControlLoop) {
  RosContext ros;
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_EQ(hw.read(now, period), return_type::OK);
  FRRobot::clock_frozen = true;
  EXPECT_EQ(hw.read(now, period), return_type::OK);
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  EXPECT_EQ(hw.read(now, period), return_type::ERROR);
  EXPECT_FALSE(rclcpp::ok());
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, CatchUpReadBurstDoesNotTripTheFreshnessCheck) {
  // After a loop stall the missed cycles run back to back, faster than the controller clock
  // ticks; only wall time without a new frame may stop the loop.
  RosContext ros;
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::SUCCESS);
  EXPECT_EQ(hw.read(now, period), return_type::OK);
  FRRobot::clock_frozen = true;
  for (int i = 0; i < 500; ++i) ASSERT_EQ(hw.read(now, period), return_type::OK);
  EXPECT_TRUE(rclcpp::ok());
  FRRobot::clock_frozen = false;
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  EXPECT_EQ(hw.read(now, period), return_type::OK);
  EXPECT_TRUE(rclcpp::ok());
  hw.on_deactivate(rclcpp_lifecycle::State{});
}

TEST(ServoLifecycle, SafetyStopInputPreventsServoStart) {
  // ServoMoveStart is refused (99) while SI0/SI1 is active; withhold it with a clear log.
  FairinoHardwareInterface hw;
  ASSERT_EQ(hw.on_init(make_info(false)), CallbackReturn::SUCCESS);
  FRRobot::safety_stop = 1;
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State{}), CallbackReturn::ERROR);
  EXPECT_EQ(FRRobot::calls, (std::vector<std::string>{"subscribe", "RPC", "read", "close"}));
}
