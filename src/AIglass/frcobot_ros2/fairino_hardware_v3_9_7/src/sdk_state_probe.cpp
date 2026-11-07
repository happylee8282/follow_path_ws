// Read controller identity and joint feedback without issuing motion commands.
#include "libfairino/include/robot.h"

#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

[[noreturn]] void finish_probe(FRRobot &robot, int status, bool connected)
{
  if (connected) {
    const int result = robot.CloseRPC();
    if (result != 0) {
      std::cerr << "CloseRPC failed: " << result << std::endl;
      status = 1;
    }
  }
  // SDK 2.3.7/2.3.8 CloseRPC leaves receiver threads (CNDE) alive. Destroying FRRobot
  // can free their state while they still use it (reproduced under gdb).
  // This one-shot diagnostic ends the process with the SDK object still alive;
  // the OS closes the remaining sockets and stops the receiver threads.
  // This is NOT a lifecycle fix for a persistent ROS hardware plugin.
  std::cout.flush();
  std::cerr.flush();
  std::_Exit(status);
}

int main(int argc, char **argv)
{
  if (argc != 2 || std::string(argv[1]) == "--help") {
    std::cout << "Usage: sdk_state_probe ROBOT_IPV4\n"
              << "Reads SDK/controller versions and joint positions only.\n";
    return argc == 2 ? 0 : 2;
  }
  in_addr address{};
  if (inet_pton(AF_INET, argv[1], &address) != 1) {
    std::cerr << "Invalid robot IPv4 address\n";
    return 2;
  }

  FRRobot robot;
  char sdk_version[64]{};
  int result = robot.GetSDKVersion(sdk_version);
  if (result != 0) {
    std::cerr << "GetSDKVersion failed: " << result << std::endl;
    finish_probe(robot, 1, false);
  }
  std::cout << "SDK: " << std::string(sdk_version, strnlen(sdk_version, 64)) << std::endl;

  result = robot.RPC(argv[1]);
  if (result != 0) {
    std::cerr << "RPC connection failed: " << result << std::endl;
    finish_probe(robot, 1, false);
  }
  char model[64]{}, web_version[64]{}, controller_version[64]{};
  result = robot.GetSoftwareVersion(model, web_version, controller_version);
  if (result != 0) {
    std::cerr << "GetSoftwareVersion failed: " << result << std::endl;
    finish_probe(robot, 1, true);
  }
  const std::string version(web_version, strnlen(web_version, 64));
  std::cout << "Robot: " << std::string(model, strnlen(model, 64)) << '\n'
            << "Software: " << version << '\n'
            << "Controller: " << std::string(controller_version, strnlen(controller_version, 64))
            << std::endl;
  if (version != "v3.9.8" && version != "V3.9.8") {
    std::cerr << "Expected controller software V3.9.8; stopping the probe" << std::endl;
    finish_probe(robot, 1, true);
  }

  // Allow the SDK's feedback receiver to obtain its first state packet.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  for (int sample = 0; sample < 3; ++sample) {
    JointPos joints;
    result = robot.GetActualJointPosDegree(0, &joints);
    if (result != 0) {
      std::cerr << "GetActualJointPosDegree failed: " << result << std::endl;
      finish_probe(robot, 1, true);
    }
    std::cout << "Joint degrees [" << sample + 1 << "]:" << std::fixed << std::setprecision(3);
    for (double angle : joints.jPos) {
      if (!std::isfinite(angle)) {
        std::cerr << "Non-finite joint feedback received" << std::endl;
        finish_probe(robot, 1, true);
      }
      std::cout << ' ' << angle;
    }
    std::cout << std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  finish_probe(robot, 0, true);
}
