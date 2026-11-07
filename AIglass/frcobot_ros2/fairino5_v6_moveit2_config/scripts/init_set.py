"""Shared init_set rules: rounding, file format and joint-corridor checks."""
import math
from pathlib import Path

import yaml

from joint_corridor import parse_joint_corridor, require_positions

JOINTS = [f"j{i}" for i in range(1, 7)]
STEP_DEG = {"j1": 90, "j2": 10, "j3": 10, "j4": 10, "j5": 10, "j6": 10}
KIND = "fr5_init_set"


def round_init_set(positions_rad):
    """Return rounded whole-degree targets and their radians for j1..j6."""
    degrees = {}
    for joint in JOINTS:
        value = math.degrees(positions_rad[joint])
        if not math.isfinite(value):
            raise ValueError(f"{joint} is not finite")
        # Half-up, not Python's round-half-even: 45 deg -> 90 for j1, 5 deg -> 10.
        degrees[joint] = int(math.floor(value / STEP_DEG[joint] + 0.5) * STEP_DEG[joint])
    return degrees, {joint: math.radians(value) for joint, value in degrees.items()}


def init_set_document(measured_rad, stamp, now):
    degrees, radians = round_init_set(measured_rad)
    return {
        "schema_version": 1,
        "kind": KIND,
        "captured_at_utc": now.isoformat(),
        "source": "/joint_states",
        "planning_group": "fairino5_v6_group",
        "rounding_step_deg": dict(STEP_DEG),
        "joint_state_stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
        "measured_positions_deg": {j: round(math.degrees(measured_rad[j]), 3) for j in JOINTS},
        "joint_positions_deg": degrees,
        "joint_positions_rad": radians,
    }


def approach_corridor(corridor):
    """The corridor when it restricts approaches (to and from init_set), else None."""
    return corridor if corridor and corridor["enabled"] and corridor["apply_to_approach"] else None


def corridor_from_preview_params(path):
    settings = yaml.safe_load(Path(path).read_text())["preview_path"]["ros__parameters"]
    return parse_joint_corridor(settings)


def parse_init_set(raw, path, corridor=None):
    """Validate init_set YAML bytes/text; return {joint: rad}."""
    document = yaml.safe_load(raw)
    values = document.get("joint_positions_rad") if isinstance(document, dict) else None
    if (not isinstance(values, dict) or document.get("kind") != KIND
            or set(values) != set(JOINTS)
            or not all(isinstance(values[j], (int, float)) and math.isfinite(values[j]) for j in JOINTS)):
        raise ValueError(f"Invalid init_set file: {path}")
    init_set = {j: float(values[j]) for j in JOINTS}
    if approach_corridor(corridor):
        require_positions(corridor, JOINTS, [init_set[j] for j in JOINTS], "init_set")
    return init_set


def missing_init_set_message(path):
    return (f"init_set file not found: {path}; run "
            "`ros2 run fairino5_v6_moveit2_config init_set_save` from ~/unicon")
