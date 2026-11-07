"""Execute one pinned 2.6 mm/s reference repeatedly with per-run captures."""

from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration


def launch_repeat(context):
    executable = Path(get_package_prefix("fairino5_v6_moveit2_config")) / (
        "lib/fairino5_v6_moveit2_config/repeat_path.py")
    command = [str(executable), "--params-file",
               LaunchConfiguration("params_file").perform(context)]
    count = LaunchConfiguration("count").perform(context)
    if count:
        command += ["--count", count]
    resume_batch = LaunchConfiguration("resume_batch").perform(context)
    if resume_batch:
        command += ["--resume-batch", resume_batch]
    if LaunchConfiguration("restart_stack_each_run").perform(context).lower() == "true":
        command += ["--restart-stack-each-run"]
    if LaunchConfiguration("refresh_reference_each_run").perform(context).lower() == "true":
        command += ["--refresh-reference-each-run"]
    return [ExecuteProcess(cmd=command, output="screen", sigterm_timeout="120", sigkill_timeout="10")]


def generate_launch_description():
    default = str(Path(get_package_share_directory("fairino5_v6_moveit2_config")) /
                  "config/path_repeat.yaml")
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        SetEnvironmentVariable("PYTHONNOUSERSITE", "1"),
        DeclareLaunchArgument("params_file", default_value=default),
        DeclareLaunchArgument("count", default_value=""),
        DeclareLaunchArgument("resume_batch", default_value=""),
        DeclareLaunchArgument("restart_stack_each_run", default_value="false",
                              choices=["true", "false"]),
        DeclareLaunchArgument("refresh_reference_each_run", default_value="false",
                              choices=["true", "false"]),
        OpaqueFunction(function=launch_repeat),
    ])
