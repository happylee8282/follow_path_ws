cmake_minimum_required(VERSION 3.22)
project(fairino_hardware_v3_9_7)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(fairino_msgs REQUIRED)
find_package(std_msgs REQUIRED)

set(FAIRINO_SDK_LIBRARY
  "${CMAKE_CURRENT_SOURCE_DIR}/libfairino/lib/aarch64/libfairino.so.2.3.8"
  CACHE FILEPATH "Fairino SDK 2.3.8 library for the target architecture")
if(NOT EXISTS "${FAIRINO_SDK_LIBRARY}")
  message(FATAL_ERROR "SDK library not found: ${FAIRINO_SDK_LIBRARY}")
endif()
file(READ "${FAIRINO_SDK_LIBRARY}" SDK_MAGIC OFFSET 0 LIMIT 4 HEX)
file(READ "${FAIRINO_SDK_LIBRARY}" SDK_MACHINE OFFSET 18 LIMIT 2 HEX)
if(NOT SDK_MAGIC STREQUAL "7f454c46")
  message(FATAL_ERROR "FAIRINO_SDK_LIBRARY must be an ELF shared library")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  if(NOT SDK_MACHINE STREQUAL "b700")
    message(FATAL_ERROR "ARM64 build requires an AArch64 SDK 2.3.8")
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  if(NOT SDK_MACHINE STREQUAL "3e00")
    message(FATAL_ERROR "Set FAIRINO_SDK_LIBRARY to an x86-64 SDK 2.3.8")
  endif()
else()
  message(FATAL_ERROR "Unsupported target CPU: ${CMAKE_SYSTEM_PROCESSOR}")
endif()
# A FAIRINO_SDK_LIBRARY cached by an older build tree survives the upgrade. AArch64
# builds hold "SDK V2.3.8.0-robot ..." as one string; x86-64 builds load it from 8-byte
# immediates, so only "SDK V2.3" and ".8.0-rob" appear there, as separate strings.
file(STRINGS "${FAIRINO_SDK_LIBRARY}" SDK_RELEASE REGEX "^(SDK V2\\.3|\\.8\\.0-rob)")
if(NOT SDK_RELEASE MATCHES "(^|;)SDK V2\\.3" OR
   NOT SDK_RELEASE MATCHES "(^|;)(SDK V2\\.3\\.8\\.0|\\.8\\.0-rob)")
  message(FATAL_ERROR "${FAIRINO_SDK_LIBRARY} is not Fairino SDK 2.3.8. Set FAIRINO_SDK_LIBRARY "
    "to an SDK 2.3.8 library; a path cached by an older build stays until you remove it "
    "from CMakeCache.txt or build with --cmake-clean-cache")
endif()

add_library(fairino_hardware SHARED src/fairino_hardware_interface.cpp)
target_include_directories(fairino_hardware PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(fairino_hardware
  rclcpp rclcpp_lifecycle hardware_interface pluginlib std_msgs)
target_link_libraries(fairino_hardware
  "$<BUILD_INTERFACE:${FAIRINO_SDK_LIBRARY}>"
  "$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/lib/libfairino.so.2>"
  ${CMAKE_DL_LIBS})

add_executable(sdk_state_probe src/sdk_state_probe.cpp)
add_executable(ros2_cmd_server src/command_server.cpp src/command_server_node.cpp)
target_include_directories(ros2_cmd_server PRIVATE include "${CMAKE_CURRENT_SOURCE_DIR}")
ament_target_dependencies(ros2_cmd_server rclcpp fairino_msgs std_msgs)
target_link_libraries(ros2_cmd_server "${FAIRINO_SDK_LIBRARY}")
target_include_directories(sdk_state_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sdk_state_probe "${FAIRINO_SDK_LIBRARY}")
set_target_properties(fairino_hardware sdk_state_probe ros2_cmd_server PROPERTIES
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "$ORIGIN;$ORIGIN/..")
# --symlink-install points the installed executables at these build-tree binaries,
# and their $ORIGIN resolves here, so the build tree needs the soname too.
file(CREATE_LINK "${FAIRINO_SDK_LIBRARY}" "${CMAKE_CURRENT_BINARY_DIR}/libfairino.so.2" SYMBOLIC)

pluginlib_export_plugin_description_file(hardware_interface fairino_hardware.xml)
install(TARGETS fairino_hardware EXPORT export_fairino_hardware
  LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS sdk_state_probe ros2_cmd_server DESTINATION lib/${PROJECT_NAME})
install(FILES fairino_remotecmdinterface_para.yaml DESTINATION share/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY libfairino/include/ DESTINATION include/libfairino/include)
install(FILES "${FAIRINO_SDK_LIBRARY}" DESTINATION lib RENAME libfairino.so.2.3.8)
install(FILES libfairino/manifest.json DESTINATION share/${PROJECT_NAME})
install(CODE [[
  file(CREATE_LINK "libfairino.so.2.3.8"
    "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libfairino.so.2" SYMBOLIC)
  file(CREATE_LINK "libfairino.so.2"
    "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libfairino.so" SYMBOLIC)
]])
ament_export_targets(export_fairino_hardware HAS_LIBRARY_TARGET)
ament_export_dependencies(rclcpp rclcpp_lifecycle hardware_interface pluginlib)
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  # Compile the real interface against an in-memory SDK double. No robot RPCs.
  ament_add_gtest(test_servo_lifecycle
    test/test_servo_lifecycle.cpp src/fairino_hardware_interface.cpp)
  target_include_directories(test_servo_lifecycle BEFORE PRIVATE
    test/fake_sdk include "${CMAKE_CURRENT_SOURCE_DIR}")
  ament_target_dependencies(test_servo_lifecycle
    rclcpp rclcpp_lifecycle hardware_interface pluginlib std_msgs)
  target_link_libraries(test_servo_lifecycle ${CMAKE_DL_LIBS})
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test_sdk")
  file(CREATE_LINK "${FAIRINO_SDK_LIBRARY}"
    "${CMAKE_CURRENT_BINARY_DIR}/test_sdk/libfairino.so.2" SYMBOLIC)
  set_tests_properties(test_servo_lifecycle PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/test_sdk:$ENV{LD_LIBRARY_PATH}")
endif()
ament_package()
