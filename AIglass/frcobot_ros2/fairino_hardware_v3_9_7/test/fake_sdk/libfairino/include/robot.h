#pragma once
#include <array>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

enum class RobotState { AlarmRebootRobot = 96 };
struct JointPos { double jPos[6]{}; };
struct ExaxisPos { double ePos[4]{}; };
struct RobotTime { unsigned short year{0}; unsigned char mouth{0}; unsigned char day{0};
  unsigned char hour{0}; unsigned char minute{0}; unsigned char second{0};
  unsigned short millisecond{0}; };
struct ROBOT_STATE_PKG {
  RobotTime robotTime;
  int mc_queue_len{0};
  unsigned char EmergencyStop{0};
  unsigned char alarmRebootRobot{0};
  unsigned char safety_stop0_state{0};
  unsigned char safety_stop1_state{0};
  int rbtEnableState{1};
  unsigned char robot_mode{0};
  int main_code{0};
  int sub_code{0};
};

// Test-only SDK substitute: never opens sockets or controls hardware.
class FRRobot
{
public:
  inline static std::vector<std::string> calls;
  inline static int rpc_result = 0;
  inline static int start_result = 0;
  inline static int write_result = 0;
  inline static JointPos last_command;
  inline static int queue_len = 0;
  inline static unsigned char emergency_stop = 0;
  inline static unsigned char safety_stop = 0;
  inline static unsigned char alarm_reboot_robot = 0;
  inline static int enable_state = 1;
  inline static int state_result = 0;
  inline static int main_fault = 0;
  inline static int sub_fault = 0;
  inline static int subscribe_result = 0;
  // The controller clock advances with every CNDE frame; freeze it to model a stalled stream.
  inline static bool clock_frozen = false;
  inline static unsigned short clock_ticks = 0;
  int GetRobotRealTimeState(ROBOT_STATE_PKG *state) {
    if (state_result != 0) return state_result;
    if (!clock_frozen) ++clock_ticks;
    state->robotTime.millisecond = clock_ticks;
    state->mc_queue_len = queue_len;
    state->EmergencyStop = emergency_stop;
    state->safety_stop0_state = safety_stop;
    // Like SDK 2.3.8: alarm_reboot_robot is not in the default CNDE subscription.
    state->alarmRebootRobot = alarm_subscribed_ ? alarm_reboot_robot : 0;
    state->rbtEnableState = enable_state;
    state->main_code = main_fault;
    state->sub_code = sub_fault;
    return 0;
  }
  // The real SDK sends its CNDE subscription list in RPC(); later additions are not sent.
  int AddRobotRealtimeState(RobotState) {
    calls.push_back("subscribe");
    if (rpc_done_) return -1;
    if (subscribe_result != 0) return subscribe_result;
    alarm_subscribed_ = true;
    return 0;
  }
  int RPC(const char *) { calls.push_back("RPC"); rpc_done_ = true; return rpc_result; }
  int GetSoftwareVersion(char *model, char *version, char *controller) {
    std::strcpy(model, "FR5-V1-002(V6.0)");
    std::strcpy(version, "v3.9.8");
    std::strcpy(controller, "test");
    return 0;
  }
  int GetActualJointPosDegree(int, JointPos *joints) {
    for (int i = 0; i < 6; ++i) joints->jPos[i] = 10.0 * (i + 1);
    calls.push_back("read");
    return 0;
  }
  int ServoMoveStart() { calls.push_back("start"); return start_result; }
  int ServoJ(JointPos *joints, ExaxisPos *, float, float, float, float, float) {
    calls.push_back("write"); last_command = *joints; return write_result;
  }
  int ServoMoveEnd() { calls.push_back("end"); return 0; }
  // Like SDK 2.3.8: StopMotion only queues the frame for a sender thread polling every 1 ms,
  // and CloseRPC stops that thread at once. The stop counts as sent only if time passed.
  int StopMotion() {
    calls.push_back("stop_queued");
    stop_queued_at_ = std::chrono::steady_clock::now();
    stop_pending_ = true;
    return 0;
  }
  int CloseRPC() {
    if (stop_pending_ &&
        std::chrono::steady_clock::now() - stop_queued_at_ >= std::chrono::milliseconds(2)) {
      calls.push_back("stop");
    }
    calls.push_back("close");
    return 0;
  }

private:
  bool rpc_done_ = false;
  bool alarm_subscribed_ = false;
  bool stop_pending_ = false;
  std::chrono::steady_clock::time_point stop_queued_at_{};
};
