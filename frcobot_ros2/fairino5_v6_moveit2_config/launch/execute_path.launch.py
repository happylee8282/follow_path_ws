"""Validate and execute the exact trajectory from a completed path preview."""
from pathlib import Path
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_executor(context):
    path=Path(LaunchConfiguration("params_file").perform(context)).expanduser().resolve()
    class UniqueKeyLoader(yaml.SafeLoader):
        def construct_mapping(self,node,deep=False):
            keys=[self.construct_object(k,deep=deep) for k,_ in node.value]
            if len(keys)!=len(set(keys)): raise ValueError("Duplicate execution YAML keys")
            return super().construct_mapping(node,deep=deep)
    document=yaml.load(path.read_text(),Loader=UniqueKeyLoader)
    if not isinstance(document,dict) or set(document)!={"execute_path"}:
        raise ValueError("Execution YAML must contain execute_path: ros__parameters:")
    settings=document["execute_path"].get("ros__parameters")
    known={"preview_result", "output_dir", "check_only", "wait_for_enter_at_path_start", "use_sim_time", "start_joint_tolerance_rad",
           "start_position_tolerance_m", "start_orientation_tolerance_rad", "path_joint_tolerance_rad",
           "fine_start_joint_tolerance_rad", "fine_start_position_tolerance_m",
           "fine_start_orientation_tolerance_rad", "fine_start_max_correction_rad",
           "fine_start_duration_sec", "fine_start_settle_sec",
           "goal_joint_tolerance_rad", "goal_position_tolerance_m", "goal_orientation_tolerance_rad",
           "goal_time_tolerance_sec", "timeout_margin_sec", "state_max_age_sec", "service_timeout_sec",
           "cancel_timeout_sec", "validation_step_sec", "validation_joint_step_rad",
           "approach_scale", "dispense_enabled", "dispense_with_mock", "wait_for_enter_each_label",
           "dispense_on_dwell_sec", "dispense_off_dwell_sec", "dispense_confirm_timeout_sec",
           "dispense_heartbeat_sec", "use_init_set", "init_set_file", "validation_mode",
           "minimal_service_interval_sec", "boundary_joint_tolerance_rad", "reuse_validation",
           "tracking_sample_period_sec"}
    if not isinstance(settings,dict) or set(settings)-known:
        raise ValueError("Unknown or invalid execution YAML parameters")
    parameters=[str(path)]
    overrides={}
    for name,kind in (("preview_result",str),("check_only",bool),("wait_for_enter_at_path_start",bool),("output_dir",str),
                      ("approach_scale",float),("dispense_enabled",bool),("dispense_with_mock",bool),
                      ("wait_for_enter_each_label",bool),("dispense_on_dwell_sec",float),
                      ("dispense_off_dwell_sec",float),("use_init_set",bool),("init_set_file",str),
                      ("validation_mode",str),("minimal_service_interval_sec",float),
                      ("reuse_validation",bool)):
        value=LaunchConfiguration(name).perform(context)
        if value: overrides[name]=ParameterValue(LaunchConfiguration(name),value_type=kind)
    parameters.append(overrides)
    return [Node(package="fairino5_v6_moveit2_config",executable="execute_path.py",name="execute_path",
                 parameters=parameters,output="screen",sigterm_timeout="20",sigkill_timeout="5")]


def generate_launch_description():
    path=Path(get_package_share_directory("fairino5_v6_moveit2_config"))/"config/path_execution.yaml"
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        SetEnvironmentVariable("PYTHONNOUSERSITE", "1"),
        DeclareLaunchArgument("params_file",default_value=str(path)),
        DeclareLaunchArgument("preview_result",default_value="",description="fin_json result.json or latest.json to validate/execute"),
        DeclareLaunchArgument("check_only",default_value="",description="true: validate only; false: execute"),
        DeclareLaunchArgument("wait_for_enter_at_path_start",default_value="",description="true: wait for Enter at path start before execution"),
        DeclareLaunchArgument("output_dir",default_value=""),
        DeclareLaunchArgument("approach_scale",default_value=""),
        DeclareLaunchArgument("dispense_enabled",default_value="",description="true: switch the dispenser on each label's start->end stroke"),
        DeclareLaunchArgument("dispense_with_mock",default_value="",description="true: drive the real DO even with mock hardware"),
        DeclareLaunchArgument("wait_for_enter_each_label",default_value="",description="true: wait for Enter at each label's dispense start"),
        DeclareLaunchArgument("dispense_on_dwell_sec",default_value="",description="hold at start after dispenser ON is confirmed"),
        DeclareLaunchArgument("dispense_off_dwell_sec",default_value="",description="hold at end after dispenser OFF is confirmed"),
        DeclareLaunchArgument("use_init_set",default_value="",description="true: move to init_set before the path start and after the path end"),
        DeclareLaunchArgument("init_set_file",default_value="",description="init_set YAML saved by init_set_save"),
        DeclareLaunchArgument("validation_mode",default_value="",description="minimal (default) or full pre-execution check"),
        DeclareLaunchArgument("minimal_service_interval_sec",default_value="",description="minimal mode: collision/tilt check spacing [s]"),
        DeclareLaunchArgument("reuse_validation",default_value="",description="true: skip the spline re-check of an already validated bundle in the same scene"),
        OpaqueFunction(function=launch_executor),
    ])
