"""Shared validation for the task-specific FR5 joint corridor."""

import math


JOINTS = tuple(f"j{i}" for i in range(1, 7))
CORRIDOR_KEYS = (
    "joint_corridor_enabled",
    "joint_corridor_apply_to_approach",
    "joint_corridor_names",
    "joint_corridor_min_rad",
    "joint_corridor_max_rad",
)

# Safe defaults for custom parameter files that predate corridor support. The
# shipped path_preview.yaml explicitly enables these values.
CORRIDOR_DEFAULTS = {
    "joint_corridor_enabled": False,
    "joint_corridor_apply_to_approach": True,
    "joint_corridor_names": list(JOINTS),
    "joint_corridor_min_rad": [
        0.957940, -1.500131, 1.300652, -1.000000, 0.954633, -0.051327,
    ],
    "joint_corridor_max_rad": [
        1.620655, -0.903241, 2.165689, -0.256277, 1.683244, 0.054194,
    ],
}


def parse_joint_corridor(settings):
    """Return a validated, serializable corridor description."""
    values = {**CORRIDOR_DEFAULTS, **{key: settings[key] for key in CORRIDOR_KEYS
                                     if key in settings}}
    enabled = values["joint_corridor_enabled"]
    apply_to_approach = values["joint_corridor_apply_to_approach"]
    if type(enabled) is not bool or type(apply_to_approach) is not bool:
        raise ValueError("joint corridor enable/apply flags must be boolean")

    names = list(values["joint_corridor_names"])
    lower = list(values["joint_corridor_min_rad"])
    upper = list(values["joint_corridor_max_rad"])
    if not names or len(names) != len(lower) or len(names) != len(upper):
        raise ValueError("joint corridor names/min/max must be nonempty equal-length arrays")
    if len(set(names)) != len(names) or any(name not in JOINTS for name in names):
        raise ValueError("joint corridor names must be unique members of j1..j6")
    bounds = {}
    for name, low, high in zip(names, lower, upper):
        if (type(low) not in (int, float) or type(high) not in (int, float)
                or not math.isfinite(low) or not math.isfinite(high) or low >= high):
            raise ValueError(f"invalid joint corridor bounds for {name}: {low}..{high}")
        bounds[name] = (float(low), float(high))
    return {
        "enabled": enabled,
        "apply_to_approach": apply_to_approach,
        "bounds_rad": bounds,
    }


def validate_against_robot_limits(corridor, robot_limits):
    """Reject corridor bounds outside the current URDF joint position limits."""
    if not corridor["enabled"]:
        return
    for name, (low, high) in corridor["bounds_rad"].items():
        robot_low, robot_high = robot_limits[name][:2]
        if low < robot_low or high > robot_high:
            raise ValueError(
                f"joint corridor {name}={low}..{high} rad exceeds robot limits "
                f"{robot_low}..{robot_high} rad")


def require_positions(corridor, names, positions, context, tolerance=1e-9):
    """Raise when a named joint vector leaves an enabled corridor."""
    if not corridor["enabled"]:
        return
    values = dict(zip(names, positions))
    missing = set(corridor["bounds_rad"]) - set(values)
    if missing:
        raise ValueError(f"{context} is missing corridor joints {sorted(missing)}")
    for name, (low, high) in corridor["bounds_rad"].items():
        value = float(values[name])
        if not math.isfinite(value) or value < low - tolerance or value > high + tolerance:
            raise ValueError(
                f"{context} leaves joint corridor: {name}={value:.6f} rad, "
                f"allowed {low:.6f}..{high:.6f} rad")


def constraint_specs(corridor):
    """Return (name, midpoint, tolerance) entries for MoveIt JointConstraint."""
    if not corridor["enabled"]:
        return []
    return [(name, (low + high) / 2.0, (high - low) / 2.0)
            for name, (low, high) in corridor["bounds_rad"].items()]
