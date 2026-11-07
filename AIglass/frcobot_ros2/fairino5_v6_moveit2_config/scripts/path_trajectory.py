"""Lossless FR5 joint trajectory JSON and spline validation helpers."""
import hashlib
import json
import math
import copy
import xml.etree.ElementTree as ET

import numpy as np
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

JOINTS = [f"j{i}" for i in range(1,7)]


def project_point_to_polyline(points, target):
    """Return the nearest segment, fraction along it, and Cartesian distance."""
    xyz = np.asarray(points, dtype=float)
    target = np.asarray(target, dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2
            or target.shape != (3,) or not np.all(np.isfinite(xyz))
            or not np.all(np.isfinite(target))):
        raise ValueError("Invalid TCP polyline projection inputs")
    segment = np.diff(xyz, axis=0)
    length2 = np.sum(segment * segment, axis=1)
    if np.any(length2 <= 1e-18):
        raise ValueError("TCP polyline has a stationary segment")
    fraction = np.clip(np.sum((target - xyz[:-1]) * segment, axis=1) / length2, 0.0, 1.0)
    closest = xyz[:-1] + fraction[:, None] * segment
    distance = np.linalg.norm(closest - target, axis=1)
    index = int(np.argmin(distance))
    return index, float(fraction[index]), float(distance[index])


def label_sample_ranges(tcp_xyz_m, source_xyz_m, point_metadata, stop_samples=None):
    """Map contiguous source labels onto ordered planned TCP sample ranges.

    stop_samples ({source row: planned sample}) pins rows that were planned as
    exact piece ends; other rows fall back to the arc-length fraction.
    """
    planned = np.asarray(tcp_xyz_m, dtype=float)
    source = np.asarray(source_xyz_m, dtype=float)
    if (planned.ndim != 2 or planned.shape[1:] != (3,) or len(planned) < 2
            or source.ndim != 2 or source.shape[1:] != (3,)
            or len(source) != len(point_metadata) or len(source) < 2
            or not np.all(np.isfinite(planned)) or not np.all(np.isfinite(source))):
        raise ValueError("Invalid label/sample range inputs")
    planned_distance = np.linalg.norm(np.diff(planned, axis=0), axis=1)
    source_distance = np.linalg.norm(np.diff(source, axis=0), axis=1)
    if np.any(planned_distance <= 1e-9) or np.any(source_distance <= 1e-9):
        raise ValueError("Label/sample paths contain stationary or duplicate points")
    planned_fraction = np.r_[0.0, np.cumsum(planned_distance)] / np.sum(planned_distance)
    source_fraction = np.r_[0.0, np.cumsum(source_distance)] / np.sum(source_distance)
    groups = []
    for index, row in enumerate(point_metadata):
        label = row.get("label")
        if not groups or groups[-1]["id"] != label:
            if any(group["id"] == label for group in groups):
                raise ValueError(f"Label {label} is not contiguous")
            groups.append({"id": label, "source_first": index, "source_last": index})
        else:
            groups[-1]["source_last"] = index
    previous_end = 0
    ranges = []
    for group_index, group in enumerate(groups):
        end = (stop_samples[group["source_last"]] if stop_samples and group["source_last"] in stop_samples
               else int(np.argmin(np.abs(planned_fraction - source_fraction[group["source_last"]]))))
        if group_index == len(groups) - 1:
            end = len(planned) - 1
        start = 0 if group_index == 0 else previous_end
        if end <= start:
            raise ValueError(f"Planned trajectory has no complete samples for label {group['id']}")
        ranges.append({"id": group["id"], "start_sample": start, "end_sample": end})
        previous_end = end
    return ranges


def dispense_windows(tcp_xyz_m, source_xyz_m, point_metadata, stop_samples=None):
    """Map each label's dispense start/end (and retract) rows onto ordered planned stop samples.

    With stop_samples ({source row: planned sample}, from planning the CSV in
    pieces that end on those rows) the rows map exactly. Without it, the same
    arc-length fraction as the per-label retiming stops is used. Every window
    boundary is a zero-velocity sample where the trajectory can be split.
    retract_sample is where execution waits before moving on to the next label.
    """
    planned = np.asarray(tcp_xyz_m, dtype=float)
    source = np.asarray(source_xyz_m, dtype=float)
    if (planned.ndim != 2 or planned.shape[1:] != (3,) or len(planned) < 3
            or source.ndim != 2 or source.shape[1:] != (3,)
            or len(source) != len(point_metadata) or len(source) < 2
            or not np.all(np.isfinite(planned)) or not np.all(np.isfinite(source))):
        raise ValueError("Invalid dispense window inputs")
    planned_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(planned, axis=0), axis=1))]
    source_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(source, axis=0), axis=1))]
    if planned_arc[-1] <= 1e-9 or source_arc[-1] <= 1e-9:
        raise ValueError("Dispense window paths have no length")
    planned_fraction = planned_arc / planned_arc[-1]

    def sample(source_index):
        if stop_samples is not None:
            if source_index not in stop_samples:
                raise ValueError(f"CSV row {source_index} has no planned stop sample")
            return int(stop_samples[source_index])
        fraction = source_arc[source_index] / source_arc[-1]
        return int(np.argmin(np.abs(planned_fraction - fraction)))

    rows = {}
    for index, row in enumerate(point_metadata):
        if row.get("type") in ("start", "end", "retract"):
            entry = rows.setdefault(row.get("label"), {})
            if row["type"] in entry:
                raise ValueError(f"Label {row.get('label')} has more than one {row['type']} row")
            entry[row["type"]] = index
    windows = []
    previous_off = 0
    for label, entry in rows.items():
        # path_preview_data already requires dispense=1 from start through end.
        if not {"start", "end"} <= set(entry) or entry["start"] >= entry["end"]:
            raise ValueError(f"Label {label} needs one start row before one end row")
        on, off = sample(entry["start"]), sample(entry["end"])
        if not previous_off < on < off < len(planned) or (windows and on <= previous_off):
            raise ValueError(
                f"Label {label} dispense start/end stops overlap on the planned samples; "
                "reduce max_step_m and rerun preview")
        window = {"id": label, "on_sample": on, "off_sample": off}
        if "retract" in entry:
            retract = sample(entry["retract"])
            if entry["retract"] <= entry["end"] or not off < retract < len(planned):
                raise ValueError(
                    f"Label {label} retract stop overlaps its end stop on the planned samples; "
                    "reduce max_step_m and rerun preview")
            window["retract_sample"] = retract
            off = retract
        windows.append(window)
        previous_off = off
    if not windows:
        raise ValueError("Path has no dispense start/end rows")
    return windows


def fine_alignment_trajectory(joint_names, current, target, duration_sec):
    """A small, at-rest joint correction with cubic controller interpolation."""
    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)
    if (len(joint_names) != 6 or set(joint_names) != set(JOINTS)
            or current.shape != (6,) or target.shape != (6,)
            or not np.all(np.isfinite(current)) or not np.all(np.isfinite(target))
            or not math.isfinite(duration_sec) or duration_sec <= 0.1):
        raise ValueError("Invalid fine alignment trajectory inputs")
    result = JointTrajectory(joint_names=list(joint_names))
    for values, seconds in ((current, 0.1), (target, 0.1 + duration_sec)):
        point = JointTrajectoryPoint(positions=values.tolist(), velocities=[0.0] * 6)
        nanoseconds = round(seconds * 1e9)
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(nanoseconds, 10**9)
        result.points.append(point)
    return result


def remove_redundant_tcp_samples(trajectory, tcp_xyz_m):
    """Discard only repeated Cartesian samples with the same joint target.

    A stationary TCP with changing joints is a real in-place rotation and cannot
    be assigned a nonzero translational TCP speed by arc-length retiming.
    """
    xyz = np.asarray(tcp_xyz_m, dtype=float)
    joints = np.asarray([point.positions for point in trajectory.points], dtype=float)
    if (xyz.shape != (len(trajectory.points), 3) or joints.shape != (len(trajectory.points), 6)
            or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(joints))):
        raise ValueError("Invalid trajectory/TCP reference samples")
    keep = [0]
    for index in range(1, len(xyz)):
        previous = keep[-1]
        if np.linalg.norm(xyz[index] - xyz[previous]) > 1e-9:
            keep.append(index)
            continue
        joint_change = float(np.max(np.abs(joints[index] - joints[previous])))
        if joint_change > 1e-6:
            raise ValueError(
                f"TCP stationary at samples {previous}->{index} while joints change "
                f"by {joint_change:.6g} rad; constant translational speed is impossible there")
        if index == len(xyz) - 1:
            keep[-1] = index  # Preserve the final endpoint when it is redundant.
    result = copy.deepcopy(trajectory)
    result.points = [copy.deepcopy(trajectory.points[index]) for index in keep]
    return result, xyz[keep], keep


def retime_for_tcp_speed(trajectory, tcp_xyz_m, speed_mm_s, acceleration_mm_s2):
    """Retain the Cartesian/IK samples; assign an arc-length speed profile.

    The first and last samples are at rest. The requested TCP speed applies only
    to the middle of the path, where the acceleration ramps have ended.
    Joint velocity/acceleration and collision limits must be checked afterwards.
    """
    speed = float(speed_mm_s) / 1000.0
    acceleration = float(acceleration_mm_s2) / 1000.0
    xyz = np.asarray(tcp_xyz_m, dtype=float)
    if (not math.isfinite(speed) or speed <= 0 or not math.isfinite(acceleration)
            or acceleration <= 0 or xyz.shape != (len(trajectory.points), 3)
            or not np.all(np.isfinite(xyz)) or len(xyz) < 3):
        raise ValueError("Invalid TCP speed profile inputs")
    distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    if np.any(distance <= 1e-9):
        raise ValueError("TCP reference contains stationary or duplicate points")
    arc = np.r_[0.0, np.cumsum(distance)]
    ramp_distance = speed * speed / (2.0 * acceleration)
    if 2.0 * ramp_distance >= arc[-1]:
        raise ValueError("Path is too short to reach the requested TCP cruise speed")
    knot_speed = np.minimum(speed, np.sqrt(2.0 * acceleration * np.minimum(arc, arc[-1] - arc)))
    dt = 2.0 * distance / (knot_speed[:-1] + knot_speed[1:])
    times = np.r_[0.0, np.cumsum(dt)]
    positions = np.asarray([point.positions for point in trajectory.points], dtype=float)
    if positions.shape != (len(xyz), 6) or not np.all(np.isfinite(positions)):
        raise ValueError("Invalid six-joint trajectory")
    joint_velocity = np.gradient(positions, times, axis=0)
    joint_velocity[0] = joint_velocity[-1] = 0.0
    result = copy.deepcopy(trajectory)
    for point, seconds, velocity in zip(result.points, times, joint_velocity):
        nanoseconds = round(float(seconds) * 1e9)
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(nanoseconds, 10**9)
        point.velocities = velocity.tolist()
        point.accelerations = []  # JTC cubic interpolation uses these joint velocities.
    start_index = int(np.searchsorted(arc, ramp_distance, side="left"))
    end_index = int(np.searchsorted(arc, arc[-1] - ramp_distance, side="right") - 1)
    if start_index >= end_index:
        raise ValueError("No complete cruise-speed interval exists between path samples")
    return result, {
        "target_tcp_speed_mm_s": float(speed_mm_s),
        "tcp_acceleration_mm_s2": float(acceleration_mm_s2),
        "path_length_mm": float(arc[-1] * 1000.0),
        "duration_sec": float(times[-1]),
        "cruise_start_time_sec": float(times[start_index]),
        "cruise_end_time_sec": float(times[end_index]),
        "cruise_start_sample": start_index,
        "cruise_end_sample": end_index,
    }


def joint_limited_durations(positions, stop_indices, joint_limits, margin=0.8):
    """Near time-optimal segment durations from joint velocity/acceleration limits alone.

    Uses a scalar progress s with ds_i = max_j |dq_ij| / a_j, so |s''| <= 1 keeps every
    joint within its acceleration limit (curvature terms ignored), and caps s' per
    segment by the joint velocity limits. A forward/backward pass then gives the
    fastest profile that is at rest at every stop. Residual spline violations are
    removed afterwards by stretch_for_joint_limits.
    """
    positions = np.asarray(positions, dtype=float)
    limits = np.asarray(joint_limits, dtype=float)
    dq = np.abs(np.diff(positions, axis=0))
    v_max, a_max = limits[:, 0] * margin, limits[:, 1] * margin
    ds = np.max(dq / a_max, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(dq > 1e-12, v_max * ds[:, None] / dq, np.inf)
    segment_cap = np.min(ratio, axis=1)
    knot_cap = np.r_[segment_cap[0], np.minimum(segment_cap[:-1], segment_cap[1:]), segment_cap[-1]]
    knot_cap[list(stop_indices)] = 0.0
    speed = knot_cap.copy()
    for i in range(len(ds)):
        speed[i + 1] = min(speed[i + 1], math.sqrt(speed[i] ** 2 + 2.0 * ds[i]))
    for i in range(len(ds) - 1, -1, -1):
        speed[i] = min(speed[i], math.sqrt(speed[i + 1] ** 2 + 2.0 * ds[i]))
    total = speed[:-1] + speed[1:]
    durations = np.where(total > 1e-12, 2.0 * ds / np.maximum(total, 1e-12), 2.0 * np.sqrt(ds))
    return np.where(ds > 0, durations, 0.0)


def spline_limit_scale(positions, times, stops, joint_limits, margin=0.95):
    """Per-segment time-scale factor the controller's cubic splines need (<= 1 means within limits).

    The trajectory controller interpolates each segment as a cubic from knot
    positions and velocities; its acceleration peaks at the segment ends and its
    speed at the ends or middle, so both are checked exactly.
    Returns (scale, joint_velocity).
    """
    limits = np.asarray(joint_limits, dtype=float)
    max_velocity, max_acceleration = limits[:, 0] * margin, limits[:, 1] * margin
    velocity = np.gradient(positions, times, axis=0)
    velocity[list(stops)] = 0.0
    dt = np.diff(times)[:, None]
    dq = np.diff(positions, axis=0)
    v0, v1 = velocity[:-1], velocity[1:]
    a0 = (6.0 * dq - (4.0 * v0 + 2.0 * v1) * dt) / dt ** 2
    a1 = (-6.0 * dq + (2.0 * v0 + 4.0 * v1) * dt) / dt ** 2
    v_mid = 1.5 * dq / dt - 0.25 * (v0 + v1)
    acceleration_ratio = np.max(np.maximum(np.abs(a0), np.abs(a1)) / max_acceleration, axis=1)
    velocity_ratio = np.max(np.maximum.reduce([np.abs(v0), np.abs(v1), np.abs(v_mid)]) / max_velocity, axis=1)
    return np.maximum(np.sqrt(np.maximum(acceleration_ratio, 0.0)), velocity_ratio), velocity


def joint_speed_caps(positions, distances, joint_limits, margin=0.9, smoothing=5):
    """TCP speed caps from joint limits along a stroke.

    For joint slope q' = dq/ds (rad/m) and curvature q'' (rad/m^2), joint speed is
    q' v and joint acceleration q' a + q'' v^2. Half of each joint's acceleration
    budget goes to the tangential term and half to curvature, giving per-segment
    caps on TCP speed and acceleration and a per-knot curvature speed cap.
    Curvature is averaged over a few knots so IK jitter does not dominate.
    Returns (segment_speed_cap m/s, segment_acceleration_cap m/s^2, knot_speed_cap m/s).
    """
    limits = np.asarray(joint_limits, dtype=float)
    v_max, a_max = limits[:, 0] * margin, limits[:, 1] * margin
    slope = np.diff(positions, axis=0) / distances[:, None]
    with np.errstate(divide="ignore"):
        segment_speed = np.min(v_max / np.abs(slope), axis=1)
        segment_accel = np.min(0.5 * a_max / np.abs(slope), axis=1)
    curvature = np.zeros_like(positions)
    curvature[1:-1] = (slope[1:] - slope[:-1]) / (0.5 * (distances[1:] + distances[:-1]))[:, None]
    if smoothing > 1 and len(curvature) > smoothing:
        kernel = np.ones(smoothing) / smoothing
        curvature = np.column_stack([np.convolve(curvature[:, j], kernel, mode="same")
                                     for j in range(curvature.shape[1])])
    with np.errstate(divide="ignore"):
        knot_speed = np.min(np.sqrt(0.5 * a_max / np.abs(curvature)), axis=1)
    return segment_speed, segment_accel, knot_speed


def stretch_for_joint_limits(positions, times, stop_indices, joint_limits, margin=0.95,
                             iterations=20):
    """Slow whole stop-to-stop blocks until the controller's cubic splines respect joint limits.

    The trajectory controller interpolates each segment as a cubic from knot
    positions and velocities. Its acceleration is extreme at the segment ends and
    its speed at the ends or middle, so both are checked exactly here. Every block
    between two stops (zero velocity at both ends) is time-scaled uniformly by its
    worst ratio: that divides its joint speeds by k and accelerations by k**2
    without disturbing neighbouring blocks, and keeps speed uniform inside a block.
    Returns (times, joint_velocity, stretched_segment_count).
    """
    positions = np.asarray(positions, dtype=float)
    times = np.asarray(times, dtype=float).copy()
    limits = np.asarray(joint_limits, dtype=float)
    if limits.shape != (positions.shape[1], 2) or not np.all(np.isfinite(limits)) or np.any(limits <= 0):
        raise ValueError("joint_limits must be (velocity, acceleration) per joint")
    stops = sorted(set(stop_indices) | {0, len(times) - 1})
    stretched = np.zeros(len(times) - 1, dtype=bool)
    for _ in range(iterations):
        scale, velocity = spline_limit_scale(positions, times, stops, limits, margin)
        if not np.any(scale > 1.0 + 1e-9):
            return times, velocity, int(np.count_nonzero(stretched))
        factor = np.ones(len(scale))
        for first, last in zip(stops[:-1], stops[1:]):
            worst = float(np.max(scale[first:last]))
            if worst > 1.0 + 1e-9:
                factor[first:last] = worst * 1.001
                stretched[first:last] = True
        times = np.r_[0.0, np.cumsum(np.diff(times) * factor)]
    raise ValueError("Could not retime the trajectory within joint velocity/acceleration limits")


def rotation_angle(first, second):
    """Angle (rad) between rotation matrices, row by row."""
    cosine = (np.einsum("nij,nij->n", np.asarray(first), np.asarray(second)) - 1.0) * 0.5
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def reduce_move_knots(positions, protected, move_segment, frames_of, tolerance_m,
                      orientation_tolerance_rad=math.inf):
    """Thin approach/retract knots: keep the fewest whose joint-linear chords stay near the dense TCP path.

    Dense 0.1 mm IK samples carry joint jitter that makes the controller's cubic
    splines accelerate hard, so whole move blocks get slowed. Only runs of move
    segments (move_segment[i] for samples i->i+1) are thinned; every protected
    sample (stops) and every sample touching a work segment is kept. A chord i->j
    is accepted when the TCP of each linearly interpolated joint sample is within
    tolerance_m (and orientation_tolerance_rad) of the dense sample with the same
    index. frames_of maps joint rows to (xyz (n,3), rotation (n,3,3)).
    Returns kept indices.
    """
    positions = np.asarray(positions, dtype=float)
    move_segment = np.asarray(move_segment, dtype=bool)
    count = len(positions)
    if move_segment.shape != (count - 1,) or not math.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Invalid move knot thinning inputs")
    anchors = set(int(i) for i in protected) | {0, count - 1}
    anchors |= {i for i in range(count - 1) if not move_segment[i]}
    anchors |= {i + 1 for i in range(count - 1) if not move_segment[i]}
    anchors = sorted(anchors)
    dense, dense_rotation = frames_of(positions)

    def chord_ok(first, last):
        u = np.arange(1, last - first)[:, None] / (last - first)
        rows = positions[first] + u * (positions[last] - positions[first])
        xyz, rotation = frames_of(rows)
        return (float(np.max(np.linalg.norm(xyz - dense[first + 1:last], axis=1))) <= tolerance_m
                and float(np.max(rotation_angle(rotation, dense_rotation[first + 1:last])))
                <= orientation_tolerance_rad)

    kept = []
    for first, last in zip(anchors[:-1], anchors[1:]):
        kept.append(first)
        current = first
        while last - current > 1:
            good, step = current + 1, 1
            while True:
                candidate = min(current + 2 * step, last)
                if not chord_ok(current, candidate):
                    bad = candidate
                    break
                good = candidate
                if candidate == last:
                    bad = None
                    break
                step *= 2
            if bad is not None:
                while bad - good > 1:
                    middle = (good + bad) // 2
                    if chord_ok(current, middle):
                        good = middle
                    else:
                        bad = middle
            if good != last:
                kept.append(good)
            current = good
    kept.append(anchors[-1])
    return kept


def _rotation_log(rotation):
    """Rotation vectors of matrices (n,3,3)."""
    angle = rotation_angle(rotation, np.broadcast_to(np.eye(3), rotation.shape))
    axis = np.stack([rotation[:, 2, 1] - rotation[:, 1, 2], rotation[:, 0, 2] - rotation[:, 2, 0],
                     rotation[:, 1, 0] - rotation[:, 0, 1]], axis=1)
    sine = np.sin(angle)
    factor = np.where(sine > 1e-9, angle / (2.0 * np.maximum(sine, 1e-12)), 0.5)
    return axis * factor[:, None]


def _rotation_exp(vector):
    angle = np.linalg.norm(vector, axis=1)
    axis = vector / np.maximum(angle, 1e-12)[:, None]
    k = np.zeros((len(vector), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k[:, 1, 0], k[:, 2, 0], k[:, 2, 1] = axis[:, 2], -axis[:, 1], axis[:, 0]
    return (np.eye(3) + np.sin(angle)[:, None, None] * k
            + (1.0 - np.cos(angle))[:, None, None] * (k @ k))


def spline_tcp_deviation(positions, times, velocity, kept, dense_tcp, dense_rotation, frames_of):
    """Per thinned segment: max distance (m) of its cubic spline TCP from the dense TCP
    polyline, and max angle (rad) from the dense orientation slerped at that projection.

    Segments that skip no dense sample get 0. positions/times/velocity are the
    thinned knots; kept maps them to dense sample indices.
    """
    deviation = np.zeros(len(kept) - 1)
    angle = np.zeros(len(kept) - 1)
    for index, (first, last) in enumerate(zip(kept[:-1], kept[1:])):
        if last - first < 2:
            continue
        h = times[index + 1] - times[index]
        u = np.linspace(0.0, 1.0, 2 * (last - first) + 1)[:, None]
        rows = ((2 * u ** 3 - 3 * u ** 2 + 1) * positions[index]
                + (u ** 3 - 2 * u ** 2 + u) * h * velocity[index]
                + (-2 * u ** 3 + 3 * u ** 2) * positions[index + 1]
                + (u ** 3 - u ** 2) * h * velocity[index + 1])
        points, rotation = frames_of(rows)
        polyline = dense_tcp[first:last + 1]
        segment = np.diff(polyline, axis=0)
        length2 = np.maximum(np.sum(segment * segment, axis=1), 1e-18)
        offset = points[:, None, :] - polyline[None, :-1, :]
        fraction = np.clip(np.sum(offset * segment[None], axis=2) / length2, 0.0, 1.0)
        closest = polyline[None, :-1, :] + fraction[..., None] * segment[None]
        distance = np.linalg.norm(points[:, None, :] - closest, axis=2)
        nearest = np.argmin(distance, axis=1)
        deviation[index] = float(np.max(distance[np.arange(len(nearest)), nearest]))
        left = dense_rotation[first + nearest]
        right = dense_rotation[first + nearest + 1]
        step = _rotation_log(np.transpose(left, (0, 2, 1)) @ right)
        share = fraction[np.arange(len(nearest)), nearest][:, None]
        reference = left @ _rotation_exp(step * share)
        angle[index] = float(np.max(rotation_angle(rotation, reference)))
    return deviation, angle


def apply_speed_zones(segment_caps, planned_xyz_m, source_xyz_m, point_metadata, label_configs, windows):
    """Lower the dispense-speed caps inside each label's speed_zones (in place).

    A zone {s_from_mm, s_to_mm, speed_m_s} is measured along the CSV stroke from the
    label's start row to its end row. Planned stroke samples (on_sample..off_sample) are
    mapped to that arc length by their own arc length, scaled to the CSV stroke length.
    Returns one record per zone with the number of planned segments it slowed.
    """
    planned = np.asarray(planned_xyz_m, dtype=float)
    source = np.asarray(source_xyz_m, dtype=float)
    source_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(source, axis=0), axis=1))]
    rows = {}
    for index, row in enumerate(point_metadata):
        if row.get("type") in ("start", "end"):
            rows.setdefault(row.get("label"), {})[row["type"]] = index
    applied = []
    for window in windows:
        label = window["id"]
        zones = (label_configs.get(label) or {}).get("speed_zones") or []
        if not zones:
            continue
        on, off = window["on_sample"], window["off_sample"]
        csv_length_mm = (source_arc[rows[label]["end"]] - source_arc[rows[label]["start"]]) * 1000.0
        stroke = planned[on:off + 1]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(stroke, axis=0), axis=1))]
        if arc[-1] <= 0:
            continue
        middle_mm = (arc[:-1] + arc[1:]) * 0.5 / arc[-1] * csv_length_mm
        for zone in zones:
            if zone["s_from_mm"] >= csv_length_mm:
                raise ValueError(
                    f"Label {label} speed zone starts at s={zone['s_from_mm']:g} mm, beyond its "
                    f"{csv_length_mm:.1f} mm stroke")
            inside = np.flatnonzero((middle_mm >= zone["s_from_mm"]) & (middle_mm <= zone["s_to_mm"]))
            segment_caps[on + inside] = np.minimum(segment_caps[on + inside], zone["speed_m_s"])
            applied.append({"label": label, **zone, "stroke_mm": float(csv_length_mm),
                            "segments": int(len(inside))})
    return applied


def retime_for_label_speeds(trajectory, tcp_xyz_m, source_xyz_m, point_metadata,
                            label_configs, acceleration_mm_s2, joint_limits=None,
                            frames_of=None, move_tolerance_m=0.0,
                            move_orientation_tolerance_rad=math.inf, stop_samples=None):
    """Assign per-phase speed caps and stop at every AIglass start/end point.

    YAML speeds are upper bounds. The acceleration limit can make a short
    approach, work stroke, or retreat slower than its configured speed.
    With joint_limits [(rad/s, rad/s^2) per joint], segments whose joint motion
    is large for their TCP distance (re-orientation at stops) are slowed further.
    With frames_of (joint rows -> TCP xyz, rotation) and move_tolerance_m > 0,
    approach/retract knots are thinned (reduce_move_knots) and the final splines are
    checked against the dense TCP path and orientation; work strokes keep every sample.
    stop_samples ({source row: planned sample}) gives the exact stop sample of every
    start/end/retract row; each piece between stops then takes its speed cap from
    the type of the row that ends it. Without it, rows map by arc-length fraction.
    """
    xyz = np.asarray(tcp_xyz_m, dtype=float)
    source = np.asarray(source_xyz_m, dtype=float)
    acceleration = float(acceleration_mm_s2) / 1000.0
    positions = np.asarray([point.positions for point in trajectory.points], dtype=float)
    if (xyz.shape != (len(trajectory.points), 3) or source.ndim != 2
            or source.shape[1:] != (3,) or len(source) != len(point_metadata)
            or len(source) < 5 or positions.shape != (len(xyz), 6)
            or len(xyz) < 3 or not np.all(np.isfinite(xyz))
            or not np.all(np.isfinite(source)) or not np.all(np.isfinite(positions))
            or not math.isfinite(acceleration) or acceleration <= 0):
        raise ValueError("Invalid per-label TCP speed profile inputs")
    planned_distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    source_distance = np.linalg.norm(np.diff(source, axis=0), axis=1)
    if np.any(planned_distance <= 1e-9) or np.any(source_distance <= 1e-9):
        raise ValueError("Per-label TCP reference contains stationary or duplicate points")
    planned_arc = np.r_[0.0, np.cumsum(planned_distance)]
    source_arc = np.r_[0.0, np.cumsum(source_distance)]

    def row_speed(row):
        label = row.get("label")
        kind = row.get("type")
        if label not in label_configs:
            raise ValueError(f"Missing speed settings for label {label}")
        config = label_configs[label]
        if kind in ("approach", "start"):
            value = config["approach_speed_m_s"]
        elif kind in ("path", "end"):
            value = config["work_speed_m_s"]
        elif kind == "retract":
            value = config["retreat_speed_m_s"]
        else:
            raise ValueError(f"Unsupported AIglass point type: {kind}")
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid speed for label {label} {kind}")
        return value

    # speed_mm_s means the speed used to reach a CSV row. Therefore each
    # source segment takes its cap from its destination row.
    source_segment_caps = np.asarray([row_speed(row) for row in point_metadata[1:]])
    source_mid_fraction = ((source_arc[:-1] + source_arc[1:]) * 0.5) / source_arc[-1]
    planned_mid_fraction = ((planned_arc[:-1] + planned_arc[1:]) * 0.5) / planned_arc[-1]
    source_segment_index = np.searchsorted(source_mid_fraction, planned_mid_fraction, side="right")
    source_segment_index = np.clip(source_segment_index, 0, len(source_segment_caps) - 1)
    segment_caps = source_segment_caps[source_segment_index]

    stop_source_indices = [index for index, row in enumerate(point_metadata)
                           if row.get("type") in ("start", "end", "retract")]
    stop_indices = {0, len(xyz) - 1}
    if stop_samples is not None:
        # Each piece between consecutive planned stops runs at the cap of the row that ends it.
        ends = sorted((int(sample), row) for row, sample in stop_samples.items())
        previous = 0
        for sample, row in ends:
            if sample > previous:
                segment_caps[previous:sample] = row_speed(point_metadata[row])
                previous = sample
        if previous < len(segment_caps):
            segment_caps[previous:] = row_speed(point_metadata[-1])
        stop_indices |= {int(stop_samples[index]) for index in stop_source_indices}
    else:
        for source_index in stop_source_indices:
            fraction = source_arc[source_index] / source_arc[-1]
            stop_indices.add(int(np.argmin(np.abs(planned_arc / planned_arc[-1] - fraction))))
    stops = sorted(stop_indices)
    dense_windows = dispense_windows(xyz, source, point_metadata, stop_samples)
    zones_applied = apply_speed_zones(segment_caps, xyz, source, point_metadata, label_configs,
                                      dense_windows)
    knot_caps = np.r_[segment_caps[0], np.minimum(segment_caps[:-1], segment_caps[1:]),
                      segment_caps[-1]]
    work = np.zeros(len(planned_distance), dtype=bool)
    if joint_limits is not None:
        for window in dense_windows:
            work[window["on_sample"]:window["off_sample"]] = True
        segment_speed, segment_accel, knot_speed = joint_speed_caps(
            positions, planned_distance, joint_limits)
        work_knot = np.zeros(len(knot_caps), dtype=bool)
        work_knot[:-1] |= work
        work_knot[1:] |= work
        dense_local_cap = np.full(len(knot_caps), np.inf)
        dense_local_cap[work_knot] = knot_speed[work_knot]
        bounded = np.r_[segment_speed[0], np.minimum(segment_speed[:-1], segment_speed[1:]), segment_speed[-1]]
        dense_local_cap[work_knot] = np.minimum(dense_local_cap[work_knot], bounded[work_knot])
        dense_segment_acceleration = np.where(work, np.minimum(acceleration, segment_accel), acceleration)
    else:
        dense_local_cap = np.full(len(knot_caps), np.inf)
        dense_segment_acceleration = np.full(len(planned_distance), acceleration)

    thinning = frames_of is not None and move_tolerance_m > 0
    if thinning:
        if joint_limits is None:
            raise ValueError("Move knot thinning needs joint limits")
        dense_frames = frames_of(positions)
        kept = reduce_move_knots(positions, stops, ~work, frames_of, move_tolerance_m,
                                 move_orientation_tolerance_rad)
    else:
        kept = list(range(len(xyz)))

    def solve(kept):
        """Retime the kept knots; stops and work samples are always among them."""
        kept = np.asarray(kept)
        k_positions = positions[kept]
        k_distance = np.linalg.norm(np.diff(xyz[kept], axis=0), axis=1)
        k_work = np.asarray([work[a:b].any() for a, b in zip(kept[:-1], kept[1:])], dtype=bool)
        k_caps = np.asarray([segment_caps[a:b].min() for a, b in zip(kept[:-1], kept[1:])])
        k_knot_caps = np.r_[k_caps[0], np.minimum(k_caps[:-1], k_caps[1:]), k_caps[-1]]
        k_acceleration = np.asarray([dense_segment_acceleration[a:b].min()
                                     for a, b in zip(kept[:-1], kept[1:])])
        local_cap = dense_local_cap[kept].copy()
        k_stops = [int(np.searchsorted(kept, stop)) for stop in stops]
        if joint_limits is not None:
            move_durations = joint_limited_durations(k_positions, k_stops, joint_limits)

        def plan(caps):
            speeds = np.minimum(k_knot_caps, caps)
            speeds[k_stops] = 0.0
            for index in range(1, len(speeds)):
                reachable = math.sqrt(max(0.0, speeds[index - 1] ** 2
                                          + 2.0 * k_acceleration[index - 1] * k_distance[index - 1]))
                speeds[index] = min(speeds[index], reachable)
            for index in range(len(speeds) - 2, -1, -1):
                reachable = math.sqrt(max(0.0, speeds[index + 1] ** 2
                                          + 2.0 * k_acceleration[index] * k_distance[index]))
                speeds[index] = min(speeds[index], reachable)
            durations = []
            for index, distance in enumerate(k_distance):
                total_speed = speeds[index] + speeds[index + 1]
                if total_speed > 1e-12:
                    duration = 2.0 * distance / total_speed
                else:
                    # A very short phase may have only its two stop knots. A rest-to-rest
                    # cubic needs these bounds to respect both speed and acceleration.
                    cap = k_caps[index]
                    duration = max(1.5 * distance / cap,
                                   math.sqrt(6.0 * distance / k_acceleration[index]))
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("Could not assign finite per-label trajectory timing")
                durations.append(duration)
            durations = np.asarray(durations)
            if joint_limits is not None:
                # Moves take the longer of TCP-speed and joint-limit time; strokes keep TCP timing.
                durations = np.where(k_work, durations, np.maximum(durations, move_durations))
            return durations, speeds

        durations, speeds = plan(local_cap)
        if joint_limits is not None:
            # Slow only the stroke knots whose splines still exceed a joint limit, then replan;
            # the TCP acceleration pass blends each local slowdown back to the work speed.
            for _ in range(30):
                scale, _ = spline_limit_scale(k_positions, np.r_[0.0, np.cumsum(durations)],
                                              k_stops, joint_limits)
                hot = k_work & (scale > 1.0 + 1e-9)
                if not np.any(hot):
                    break
                for index in np.flatnonzero(hot):
                    current = max(speeds[index], speeds[index + 1])
                    reduced = current / (scale[index] * 1.02)
                    local_cap[index] = min(local_cap[index], reduced)
                    local_cap[index + 1] = min(local_cap[index + 1], reduced)
                durations, speeds = plan(local_cap)
        times = np.r_[0.0, np.cumsum(durations)]
        limited = 0
        if joint_limits is not None:
            times, velocity, limited = stretch_for_joint_limits(
                k_positions, times, k_stops, joint_limits)
        else:
            velocity = np.gradient(k_positions, times, axis=0)
            velocity[k_stops] = 0.0
        return times, velocity, speeds, limited

    refinements, spline_deviation, spline_angle = 0, 0.0, 0.0
    while True:
        times, joint_velocity, planned_speeds, joint_limited_segments = solve(kept)
        if not thinning:
            break
        deviation, angle = spline_tcp_deviation(positions[kept], times, joint_velocity, kept,
                                                dense_frames[0], dense_frames[1], frames_of)
        spline_deviation = float(np.max(deviation, initial=0.0))
        spline_angle = float(np.max(angle, initial=0.0))
        bad = np.flatnonzero((deviation > move_tolerance_m)
                             | (angle > move_orientation_tolerance_rad))
        if bad.size == 0:
            break
        if refinements >= 12:
            raise ValueError(
                f"Thinned approach/retract splines stay {spline_deviation * 1000:.3f} mm / "
                f"{math.degrees(spline_angle):.3f} deg off the planned TCP path; "
                f"lower move_knot_tolerance_mm")
        # Split each offending span at its middle dense sample and retime again.
        kept = sorted(set(kept) | {(kept[i] + kept[i + 1]) // 2 for i in bad})
        refinements += 1
    stop_indices = {int(np.searchsorted(kept, stop)) for stop in stops}
    result = copy.deepcopy(trajectory)
    result.points = [copy.deepcopy(trajectory.points[index]) for index in kept]
    for point, seconds, velocity in zip(result.points, times, joint_velocity):
        nanoseconds = round(float(seconds) * 1e9)
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(nanoseconds, 10**9)
        point.velocities = velocity.tolist()
        point.accelerations = []

    def thinned(sample):
        """Kept index of a dense sample (nearest kept knot when it was dropped)."""
        index = int(np.searchsorted(kept, sample))
        if index == len(kept) or (index > 0 and sample - kept[index - 1] < kept[index] - sample):
            index -= 1
        return index

    label_profiles = []
    for label in dict.fromkeys(row["label"] for row in point_metadata):
        config = label_configs[label]
        label_profiles.append({
            "id": label,
            "work_speed_mm_s": float(config["work_speed_m_s"] * 1000.0),
            "approach_speed_mm_s": float(config["approach_speed_m_s"] * 1000.0),
            "retreat_speed_mm_s": float(config["retreat_speed_m_s"] * 1000.0),
        })
    ranges = label_sample_ranges(xyz, source, point_metadata, stop_samples)
    for item in ranges:
        item["start_sample"] = thinned(item["start_sample"])
        item["end_sample"] = thinned(item["end_sample"])
        item["start_time_sec"] = float(times[item["start_sample"]])
        item["end_time_sec"] = float(times[item["end_sample"]])
        item["duration_sec"] = item["end_time_sec"] - item["start_time_sec"]
    windows = [dict(item) for item in dense_windows]
    for item in windows:
        keys = [key for key in ("on_sample", "off_sample", "retract_sample") if key in item]
        for key in keys:
            if item[key] not in kept:
                raise ValueError(f"Label {item['id']} dispense boundary was thinned away")
            item[key] = thinned(item[key])
        if not {item[key] for key in keys} <= stop_indices:
            raise ValueError(f"Label {item['id']} dispense window is not on a trajectory stop")
        for key in keys:
            item[key.replace("_sample", "_time_sec")] = float(times[item[key]])
    return result, {
        "mode": "per_label",
        "tcp_acceleration_mm_s2": float(acceleration_mm_s2),
        "path_length_mm": float(planned_arc[-1] * 1000.0),
        "duration_sec": float(times[-1]),
        "stop_samples": sorted(stop_indices),
        "minimum_knot_speed_mm_s": float(np.min(planned_speeds) * 1000.0),
        "maximum_knot_speed_mm_s": float(np.max(planned_speeds) * 1000.0),
        "label_profiles": label_profiles,
        "label_sample_ranges": ranges,
        "dispense_windows": windows,
        "joint_limited_segments": joint_limited_segments,
        "speed_zones_applied": zones_applied,
        "move_knot_thinning": {
            "enabled": bool(thinning),
            "tolerance_mm": float(move_tolerance_m * 1000.0) if thinning else 0.0,
            "dense_samples": int(len(xyz)),
            "kept_samples": int(len(kept)),
            "orientation_tolerance_deg": (float(math.degrees(move_orientation_tolerance_rad))
                                          if thinning and math.isfinite(move_orientation_tolerance_rad)
                                          else None),
            "max_spline_deviation_mm": spline_deviation * 1000.0,
            "max_spline_orientation_deviation_deg": math.degrees(spline_angle),
            "refinement_rounds": refinements,
        },
        # Dense sample index of every kept knot; preview pops it to filter the TCP reference rows.
        "kept_dense_samples": [int(index) for index in kept],
    }


def tool_tcp_z_mm(tool_urdf_xml):
    """Nozzle TCP height (mm): z of the nozzle_mount_to_tcp joint origin in the tool URDF."""
    for joint in ET.fromstring(tool_urdf_xml).findall("joint"):
        if joint.get("name") == "nozzle_mount_to_tcp":
            origin = joint.find("origin")
            xyz = (origin.get("xyz") if origin is not None else None) or "0 0 0"
            return float(xyz.split()[2]) * 1000.0
    raise ValueError("Tool URDF has no nozzle_mount_to_tcp joint")


def stale_tool_joints(model_xml, tool_urdf_xml):
    """Joints of the tool URDF whose origin differs in the loaded robot model (e.g. an old TCP).

    Returns [(joint, loaded origin, file origin)]; a joint missing from the model is reported too.
    """
    def origin(joint):
        node = joint.find("origin")
        values = []
        for key in ("xyz", "rpy"):
            text = node.get(key) if node is not None else None
            values += [float(v) for v in (text or "0 0 0").split()]
        return values

    loaded = {joint.get("name"): joint for joint in ET.fromstring(model_xml).findall("joint")}
    stale = []
    for joint in ET.fromstring(tool_urdf_xml).findall("joint"):
        name = joint.get("name")
        expected = origin(joint)
        actual = origin(loaded[name]) if name in loaded else None
        if actual is None or any(abs(a - b) > 1e-9 for a, b in zip(actual, expected)):
            stale.append((name, actual, expected))
    return stale


def digest(data):
    return hashlib.sha256(data).hexdigest()


def model_fingerprint(xml):
    """Compare kinematics/collision geometry across read_only/real hardware modes."""
    root = ET.fromstring(xml)
    for child in list(root):
        if child.tag == "ros2_control":
            root.remove(child)
    canonical = ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)
    return digest(canonical.encode())


def semantic_fingerprint(xml):
    return digest(ET.canonicalize(xml, strip_text=True).encode())


def pack_trajectory(trajectory):
    if trajectory.multi_dof_joint_trajectory.points:
        raise ValueError("Only the six FR5 revolute joints are supported")
    joint = trajectory.joint_trajectory
    data = {"schema_version":1,"kind":"fr5_joint_trajectory","joint_names":list(joint.joint_names),
            "frame_id":joint.header.frame_id,"points":[]}
    for point in joint.points:
        data["points"].append({key:list(getattr(point,key)) for key in
                               ("positions","velocities","accelerations","effort")})
        data["points"][-1]["time_from_start"] = {
            "sec":point.time_from_start.sec,"nanosec":point.time_from_start.nanosec}
    unpack_trajectory(data)
    return data


def strict_json(raw):
    def pairs(items):
        data={}
        for key,value in items:
            if key in data: raise ValueError(f"Duplicate JSON key: {key}")
            data[key]=value
        return data
    def invalid(value):
        raise ValueError(f"Invalid JSON constant: {value}")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)


def unpack_trajectory(data):
    if not isinstance(data,dict) or data.get("schema_version")!=1 or data.get("kind")!="fr5_joint_trajectory":
        raise ValueError("Unsupported execution trajectory file")
    names=data.get("joint_names")
    if not isinstance(names,list) or len(names)!=6 or set(names)!=set(JOINTS):
        raise ValueError("Trajectory must contain exactly j1..j6")
    samples=data.get("points")
    if not isinstance(samples,list) or not 2<=len(samples)<=20000:
        raise ValueError("Trajectory must contain 2..20000 samples")
    result=JointTrajectory()
    result.joint_names=names
    result.header.frame_id=str(data.get("frame_id",""))
    previous=-1
    mode=None
    for sample in samples:
        point=JointTrajectoryPoint()
        dimensions=[]
        for key in ("positions","velocities","accelerations","effort"):
            values=sample.get(key)
            if (not isinstance(values,list) or len(values) not in (0,6)
                    or any(type(v) not in (int,float) or not math.isfinite(v) for v in values)):
                raise ValueError(f"Invalid trajectory {key}")
            if key=="positions" and len(values)!=6:
                raise ValueError("Every point needs all joint positions")
            setattr(point,key,[float(v) for v in values])
            dimensions.append(len(values))
        if dimensions[2] and not dimensions[1]:
            raise ValueError("Accelerations require velocities")
        if mode is None: mode=dimensions
        if dimensions!=mode: raise ValueError("Inconsistent derivative arrays")
        stamp=sample.get("time_from_start",{})
        sec,ns=stamp.get("sec"),stamp.get("nanosec")
        if type(sec) is not int or type(ns) is not int or not 0<=sec<2**31 or not 0<=ns<10**9:
            raise ValueError("Invalid trajectory time")
        time_ns=sec*10**9+ns
        if time_ns<=previous: raise ValueError("Trajectory times must strictly increase")
        if previous==-1 and time_ns!=0: raise ValueError("Trajectory must start at time zero")
        previous=time_ns
        point.time_from_start.sec,point.time_from_start.nanosec=sec,ns
        result.points.append(point)
    return result


def interpolation_samples(trajectory, max_dt, max_joint_step, max_samples=20000):
    """Match JTC splines: quintic with q/v/a, cubic with q/v, linear with q."""
    total=0
    for left,right in zip(trajectory.points,trajectory.points[1:]):
        t0=left.time_from_start.sec+left.time_from_start.nanosec/1e9
        t1=right.time_from_start.sec+right.time_from_start.nanosec/1e9
        h=t1-t0
        q0,q1=np.asarray(left.positions),np.asarray(right.positions)
        delta=q1-q0
        if left.accelerations:
            v0,v1=np.asarray(left.velocities)*h,np.asarray(right.velocities)*h
            a0,a1=np.asarray(left.accelerations)*h*h,np.asarray(right.accelerations)*h*h
            d=delta-v0-a0/2;v=v1-v0-a0;a=a1-a0
            c=np.array([q0,v0,a0/2,10*d-4*v+a/2,-15*d+7*v-a,6*d-3*v+a/2])
        elif left.velocities:
            v0,v1=np.asarray(left.velocities)*h,np.asarray(right.velocities)*h
            c=np.array([q0,v0,3*delta-2*v0-v1,-2*delta+v0+v1])
        else:
            c=np.array([q0,delta])
        # Include midpoints even when the original sample interval is short.
        count=max(2,math.ceil(h/max_dt),math.ceil(float(np.max(np.abs(delta)))/max_joint_step))
        total+=count+1
        if total>max_samples: raise ValueError("Trajectory requires too many validation samples")
        for u in np.linspace(0,1,count+1):
            q=sum(c[k]*u**k for k in range(len(c)))
            velocity=sum(k*c[k]*u**(k-1) for k in range(1,len(c)))/h
            acceleration=(sum(k*(k-1)*c[k]*u**(k-2) for k in range(2,len(c)))/(h*h)
                          if len(c)>2 else np.zeros(6))
            yield t0+u*h,q,velocity,acceleration
