cmake_minimum_required(VERSION 3.22)
project(fairino5_v6_moveit2_config)
find_package(ament_cmake REQUIRED)
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/ros_domain_id.sh.in")
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY urdf DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(FILES .setup_assistant DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/fr5_goal_bridge.py scripts/capture_start.py scripts/preview_path.py scripts/execute_path.py scripts/path_error_report.py scripts/bond_runner.py
  scripts/fr5_recovery_operator.py
  scripts/tf_connect.py
  scripts/case_obstacle.py scripts/repeat_path.py scripts/split_path_strokes.py
  DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/initial_pose_save.py
  DESTINATION lib/${PROJECT_NAME} RENAME initial_pose_save)
install(PROGRAMS scripts/initial_pose_move.py
  DESTINATION lib/${PROJECT_NAME} RENAME initial_pose_move)
install(PROGRAMS scripts/init_set_save.py
  DESTINATION lib/${PROJECT_NAME} RENAME init_set_save)
install(PROGRAMS scripts/init_set_home.py
  DESTINATION lib/${PROJECT_NAME} RENAME init_set_home)
install(FILES scripts/init_set.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/chain_fk.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/path_preview_data.py scripts/path_preview_orientation.py scripts/path_trajectory.py
  scripts/path_nozzle_metrics.py scripts/repeat_stack.py scripts/joint_corridor.py
  scripts/label_path_config.py
  DESTINATION lib/${PROJECT_NAME})
ament_package()
