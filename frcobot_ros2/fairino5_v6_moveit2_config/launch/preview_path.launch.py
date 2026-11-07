"""Preview a CSV path using editable YAML settings; never execute motion."""
import os
from pathlib import Path
import sys
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# Existing command-line overrides remain optional; YAML is the default source.
OVERRIDES = {"id": str, "id_real": str, "csv_file": str, "start_pose_file": str,
             "label_path_dir": str, "output_dir": str, "reference_dir": str,
             "required_tool_link": str,
             "csv_coordinate_mode": str,
             "csv_x_axis": str, "csv_z_axis": str, "csv_to_base_yaw_deg": float, "check_moveit": bool,
             "max_step_m": float, "max_joint_step_rad": float, "scale": float,
             "target_tcp_speed_mm_s": float, "tcp_acceleration_mm_s2": float,
             "default_approach_speed_m_s": float, "default_retreat_speed_m_s": float,
             "planned_tcp_speed_tolerance_mm_s": float,
             "tracking_joint_speed_rad_s": float,
             "move_knot_tolerance_mm": float, "move_knot_orientation_tolerance_deg": float,
             "tilt_fk_check_stride": int,
             "require_case_obstacle": bool,
             "service_attempt_sec": float,
             "step_between_labels": bool,
             "use_lead_segments": bool, "lead_distance_factor": float,
             "max_process_duration_sec": float,
             "service_timeout_sec": float, "use_sim_time": bool,
             "exit_after_plan": bool}
KNOWN = set(OVERRIDES) | {
    "orientation_mode", "preferred_direction_base", "target_max_tilt_deg", "max_tilt_deg", "cone_soft_transition_deg",
    "max_surface_normal_deviation_deg",
    "tangent_smoothing_window", "normal_smoothing_window", "roll_reference_mode", "roll_reference_base",
    "roll_offset_deg", "max_orientation_step_deg", "start_orientation", "start_blend_distance_m",
    "path_offset_m", "offset_direction",
    "joint_corridor_enabled", "joint_corridor_apply_to_approach",
    "joint_corridor_names", "joint_corridor_min_rad", "joint_corridor_max_rad",
}


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate YAML settings are not allowed")
        return super().construct_mapping(node, deep=deep)


def launch_preview(context):
    path = Path(LaunchConfiguration("params_file").perform(context)).expanduser().resolve()
    document = yaml.load(path.read_text(), Loader=UniqueKeyLoader)
    if not isinstance(document, dict) or not isinstance(document.get("preview_path"), dict):
        raise ValueError("Settings YAML must contain preview_path: ros__parameters:")
    settings = document["preview_path"].get("ros__parameters")
    if not isinstance(settings, dict) or set(settings)-KNOWN:
        raise ValueError(f"Unknown or invalid preview settings: {set(settings)-KNOWN if isinstance(settings,dict) else settings}")
    overrides = {"settings_file": str(path)}
    try:
        overrides["interactive_tty_path"] = (
            os.ttyname(sys.stdin.fileno()) if sys.stdin.isatty() else "")
    except OSError:
        overrides["interactive_tty_path"] = ""
    for name, kind in OVERRIDES.items():
        value = LaunchConfiguration(name).perform(context)
        if value:
            overrides[name] = ParameterValue(LaunchConfiguration(name), value_type=kind)
    return [Node(package="fairino5_v6_moveit2_config", executable="preview_path.py", name="preview_path",
                 output="screen", parameters=[str(path), overrides])]


def generate_launch_description():
    default = str(Path(get_package_share_directory("fairino5_v6_moveit2_config")) / "config/path_preview.yaml")
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        SetEnvironmentVariable("PYTHONNOUSERSITE", "1"),
        DeclareLaunchArgument("params_file", default_value=default, description="Editable preview settings YAML"),
        *[DeclareLaunchArgument(name, default_value="", description="Optional override of YAML setting") for name in OVERRIDES],
        OpaqueFunction(function=launch_preview),
    ])
