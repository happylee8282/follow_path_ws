"""Surface normals and cone-limited tool poses, based on fr5_robot_control geometry.

Surface geometry is kept separate from tool orientation: tilt limits never change
normals used for positional clearance. All vectors are expressed in base_link.
"""
import math
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp
import yaml

ORIENTATION_KEYS = (
    "orientation_mode", "preferred_direction_base", "target_max_tilt_deg", "max_tilt_deg", "cone_soft_transition_deg",
    "max_surface_normal_deviation_deg",
    "tangent_smoothing_window", "normal_smoothing_window", "roll_reference_mode",
    "roll_reference_base", "roll_offset_deg", "max_orientation_step_deg",
    "start_orientation", "start_blend_distance_m", "path_offset_m", "offset_direction",
)


def load_defaults():
    source = Path(__file__).resolve().parent.parent / "config" / "path_preview.yaml"
    if not source.is_file():
        from ament_index_python.packages import get_package_share_directory
        source = Path(get_package_share_directory("fairino5_v6_moveit2_config")) / "config" / "path_preview.yaml"
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    settings = document["preview_path"]["ros__parameters"]
    return {key: settings[key] for key in ORIENTATION_KEYS}


DEFAULTS = load_defaults()


def unit(v, name):
    v = np.asarray(v, dtype=float)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.all(np.isfinite(v)) or np.any(norms < 1e-12):
        raise ValueError(f"{name} contains non-finite or zero vectors")
    return v / norms


def smooth(v, window, name):
    n = min(window, len(v) if len(v) % 2 else len(v)-1)
    if n >= 5:
        v = savgol_filter(v, n, 3, axis=0, mode="interp")
    return unit(v, name)


def angles(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a*b, axis=-1), -1.0, 1.0)))


def quaternion_angles(a, b):
    return np.degrees(2*np.arccos(np.clip(np.abs(np.sum(a*b, axis=-1)), 0.0, 1.0)))


def validate(settings):
    for key, choices in {
        "orientation_mode": ("surface_normal", "fixed_saved"),
        "offset_direction": ("base_z", "surface_normal"),
        "roll_reference_mode": ("saved_x", "base_vector"),
        "start_orientation": ("blend_saved", "surface_normal"),
    }.items():
        if settings[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    for key in ("preferred_direction_base", "roll_reference_base"):
        vector = np.asarray(settings[key], dtype=float)
        if vector.shape != (3,):
            raise ValueError(f"{key} must contain three numbers")
        unit(vector, key)
    for key in ("target_max_tilt_deg", "max_tilt_deg", "cone_soft_transition_deg", "max_surface_normal_deviation_deg", "roll_offset_deg",
                "max_orientation_step_deg", "start_blend_distance_m", "path_offset_m"):
        if type(settings[key]) not in (float, int) or not math.isfinite(settings[key]):
            raise ValueError(f"{key} must be a finite number")
    if not 0 <= settings["target_max_tilt_deg"] < 90:
        raise ValueError("target_max_tilt_deg must be in [0,90)")
    if not 0 <= settings["max_tilt_deg"] < 90:
        raise ValueError("max_tilt_deg must be in [0,90)")
    if settings["target_max_tilt_deg"] > settings["max_tilt_deg"]:
        raise ValueError("target_max_tilt_deg must not exceed max_tilt_deg")
    if not 0 <= settings["max_surface_normal_deviation_deg"] <= 180:
        raise ValueError("max_surface_normal_deviation_deg must be in [0,180]")
    soft, maximum = settings["cone_soft_transition_deg"], settings["target_max_tilt_deg"]
    if soft < 0 or (maximum == 0 and soft != 0) or (maximum > 0 and soft >= maximum):
        raise ValueError("cone_soft_transition_deg must be smaller than target_max_tilt_deg (both zero is allowed)")
    if not 0 < settings["max_orientation_step_deg"] <= 180:
        raise ValueError("max_orientation_step_deg must be in (0,180]")
    if settings["path_offset_m"] < 0 or settings["start_blend_distance_m"] <= 0:
        raise ValueError("path_offset_m must be nonnegative; start_blend_distance_m must be positive")
    for key in ("tangent_smoothing_window", "normal_smoothing_window"):
        value = settings[key]
        if type(value) is not int or value < 1 or value % 2 == 0:
            raise ValueError(f"{key} must be a positive odd integer")


def cone_limit(vectors, preferred, maximum_deg, transition_deg):
    dots = np.clip(vectors @ preferred, -1.0, 1.0)
    incoming = np.arccos(dots)
    maximum, transition = np.radians([maximum_deg, transition_deg])
    outgoing = np.minimum(incoming, maximum)
    if transition > 0:
        beginning = maximum-transition
        selected = incoming > beginning
        outgoing[selected] = beginning+transition*np.tanh((incoming[selected]-beginning)/transition)
    result = vectors.copy()
    for i in np.flatnonzero(outgoing < incoming-1e-12):
        side = vectors[i]-dots[i]*preferred
        if np.linalg.norm(side) < 1e-12:
            reference = np.eye(3)[np.argmin(np.abs(preferred))]
            side = reference-np.dot(reference, preferred)*preferred
        result[i] = math.cos(outgoing[i])*preferred+math.sin(outgoing[i])*unit(side, "cone lateral")
    return unit(result, "limited tool axis")


def generate(positions, surface, outer, inner, saved_q, settings):
    settings = {**DEFAULTS, **settings}
    validate(settings)
    p = np.asarray(positions, dtype=float)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if np.any(np.diff(distance) <= 1e-12):
        raise ValueError("Duplicate consecutive CSV points are not supported")
    preferred = unit(settings["preferred_direction_base"], "preferred direction")
    saved_rotation = Rotation.from_quat(saved_q)
    need_normals = settings["orientation_mode"] == "surface_normal" or (
        settings["offset_direction"] == "surface_normal" and settings["path_offset_m"] > 0)
    raw_normals = None
    if need_normals:
        if surface is None or outer is None or inner is None:
            raise ValueError("Surface-normal mode requires surface_center/outer/inner XYZ columns in mm")
        surface, outer, inner = (np.asarray(v, dtype=float) for v in (surface, outer, inner))
        surface_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(surface, axis=0), axis=1))]
        if np.any(np.diff(surface_s) <= 1e-12):
            raise ValueError("Duplicate consecutive surface centres")
        tangent = unit(np.gradient(surface, surface_s, axis=0, edge_order=1), "surface tangent")
        width = inner-outer
        raw_normals = unit(np.cross(tangent, width), "raw surface normal")
        raw_normals[(raw_normals @ preferred) < 0] *= -1
        # Do not reuse the tool-limited axes for surface clearance.
        tangent = smooth(tangent, settings["tangent_smoothing_window"], "tangent")
        width = width-np.sum(width*tangent, axis=1, keepdims=True)*tangent
        width = smooth(width, settings["normal_smoothing_window"], "surface width")
        normal = unit(np.cross(tangent, width), "surface normal")
        normal[(normal @ preferred) < 0] *= -1
        normal = smooth(normal, settings["normal_smoothing_window"], "smoothed normal")
        if np.any(normal @ preferred < -1e-10):
            raise ValueError("Smoothed normals leave the preferred hemisphere")
    offset_axis = np.repeat([[0., 0., 1.]], len(p), axis=0)
    if settings["offset_direction"] == "surface_normal" and settings["path_offset_m"] > 0:
        offset_axis = -raw_normals
    offset = settings["path_offset_m"]*offset_axis
    commanded = p+offset
    if settings["orientation_mode"] == "fixed_saved":
        quaternions = np.repeat([saved_q], len(p), axis=0)
    else:
        tool_z = cone_limit(normal, preferred, settings["target_max_tilt_deg"], settings["cone_soft_transition_deg"])
        reference = (saved_rotation.as_matrix()[:,0] if settings["roll_reference_mode"] == "saved_x"
                     else unit(settings["roll_reference_base"], "roll reference"))
        frames = []
        previous_x = None
        roll = math.radians(settings["roll_offset_deg"])
        for i,z in enumerate(tool_z):
            x = reference-np.dot(reference,z)*z
            if np.linalg.norm(x) < 1e-6:
                candidate = previous_x if previous_x is not None else tangent[i]
                x = candidate-np.dot(candidate,z)*z
            x = unit(x, "tool X")
            y = unit(np.cross(z,x), "tool Y")
            x = unit(np.cross(y,z), "orthogonal tool X")
            frames.append(np.column_stack((math.cos(roll)*x+math.sin(roll)*y,
                                           -math.sin(roll)*x+math.cos(roll)*y,z)))
            previous_x = x
        quaternions = Rotation.from_matrix(np.asarray(frames)).as_quat()
        if settings["start_orientation"] == "blend_saved":
            saved_tilt = float(angles(saved_rotation.as_matrix()[:,2], preferred))
            if saved_tilt > settings["target_max_tilt_deg"]+1e-6:
                raise ValueError(f"Saved TCP tilt {saved_tilt:.3f} deg exceeds target_max_tilt_deg={settings['target_max_tilt_deg']}; recapture, increase the target limit, or choose start_orientation: surface_normal")
            for i in np.flatnonzero(distance < settings["start_blend_distance_m"]):
                ratio = distance[i]/settings["start_blend_distance_m"]
                weight = ratio**3*(10-15*ratio+6*ratio**2)
                quaternions[i] = Slerp([0.,1.], Rotation.from_quat([saved_q, quaternions[i]]))([weight]).as_quat()[0]
            quaternions[0] = saved_q
    for i in range(1,len(quaternions)):
        if np.dot(quaternions[i-1],quaternions[i]) < 0:
            quaternions[i] *= -1
    actual_axes = Rotation.from_quat(quaternions).as_matrix()[:,:,2]
    tilt = angles(actual_axes, preferred)
    if settings["orientation_mode"] == "surface_normal" and np.max(tilt) > settings["target_max_tilt_deg"]+1e-6:
        raise ValueError("Orientation blending exceeds the tilt cone; adjust saved pose, roll reference, or start_orientation")
    deviation = angles(actual_axes, raw_normals) if raw_normals is not None else None
    if (settings["orientation_mode"] == "surface_normal" and
            np.max(deviation) > settings["max_surface_normal_deviation_deg"]+1e-6):
        raise ValueError(
            f"TCP axis differs from the CSV surface normal by {np.max(deviation):.3f} deg; "
            f"limit is {settings['max_surface_normal_deviation_deg']:.3f} deg. "
            "Adjust target_max_tilt_deg, smoothing, or start_orientation and rerun preview")
    steps = quaternion_angles(quaternions[1:],quaternions[:-1])
    if np.max(steps) > settings["max_orientation_step_deg"]+1e-6:
        raise ValueError(f"Orientation step {np.max(steps):.3f} deg exceeds max_orientation_step_deg")
    return {
        "positions": commanded.tolist(), "unoffset_positions": p.tolist(),
        "orientations_xyzw": quaternions.tolist(), "tool_axes_base": actual_axes.tolist(),
        "surface_normals_base": raw_normals.tolist() if raw_normals is not None else None,
        "orientation_settings": settings,
        "orientation_metrics": {
            "max_tilt_deg": float(np.max(tilt)), "max_step_deg": float(np.max(steps)),
            "max_surface_normal_deviation_deg": float(np.max(deviation)) if deviation is not None else None,
            "start_saved_orientation_difference_deg": float(quaternion_angles(quaternions[0],np.asarray(saved_q))),
        },
        "start_offset_base_m": offset[0].tolist(),
    }


def generate_from_normals(positions, normals, saved_q, settings):
    """Build TCP poses from an imported path that already carries surface normals."""
    settings = {**DEFAULTS, **settings}
    validate(settings)
    p = np.asarray(positions, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.all(np.isfinite(p)):
        raise ValueError("Imported path positions must be a finite Nx3 array")
    raw_normals = np.asarray(normals, dtype=float)
    if raw_normals.shape != p.shape:
        raise ValueError("Imported path normals must match the Nx3 positions")
    raw_normals = unit(raw_normals, "imported surface normals")
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if np.any(np.diff(distance) <= 1e-12):
        raise ValueError("Duplicate consecutive imported path points are not supported")

    preferred = unit(settings["preferred_direction_base"], "preferred direction")
    raw_normals[(raw_normals @ preferred) < 0] *= -1
    normal = smooth(raw_normals, settings["normal_smoothing_window"], "imported surface normal")
    if np.any(normal @ preferred < -1e-10):
        raise ValueError("Smoothed imported normals leave the preferred hemisphere")

    offset_axis = np.repeat([[0., 0., 1.]], len(p), axis=0)
    if settings["offset_direction"] == "surface_normal" and settings["path_offset_m"] > 0:
        offset_axis = -raw_normals
    offset = settings["path_offset_m"] * offset_axis
    commanded = p + offset

    saved_rotation = Rotation.from_quat(saved_q)
    if settings["orientation_mode"] == "fixed_saved":
        quaternions = np.repeat([saved_q], len(p), axis=0)
    else:
        tool_z = cone_limit(normal, preferred, settings["target_max_tilt_deg"],
                            settings["cone_soft_transition_deg"])
        tangent = unit(np.gradient(p, distance, axis=0, edge_order=1), "path tangent")
        reference = (saved_rotation.as_matrix()[:, 0] if settings["roll_reference_mode"] == "saved_x"
                     else unit(settings["roll_reference_base"], "roll reference"))
        frames, previous_x = [], None
        roll = math.radians(settings["roll_offset_deg"])
        for i, z in enumerate(tool_z):
            x = reference - np.dot(reference, z) * z
            if np.linalg.norm(x) < 1e-6:
                candidate = previous_x if previous_x is not None else tangent[i]
                x = candidate - np.dot(candidate, z) * z
            if np.linalg.norm(x) < 1e-6:
                basis = np.eye(3)[np.argmin(np.abs(z))]
                x = basis - np.dot(basis, z) * z
            x = unit(x, "tool X")
            y = unit(np.cross(z, x), "tool Y")
            x = unit(np.cross(y, z), "orthogonal tool X")
            frames.append(np.column_stack((math.cos(roll) * x + math.sin(roll) * y,
                                           -math.sin(roll) * x + math.cos(roll) * y, z)))
            previous_x = x
        quaternions = Rotation.from_matrix(np.asarray(frames)).as_quat()
        if settings["start_orientation"] == "blend_saved":
            saved_tilt = float(angles(saved_rotation.as_matrix()[:, 2], preferred))
            if saved_tilt > settings["target_max_tilt_deg"] + 1e-6:
                raise ValueError(
                    f"Saved TCP tilt {saved_tilt:.3f} deg exceeds target_max_tilt_deg="
                    f"{settings['target_max_tilt_deg']}; recapture, increase the target limit, or "
                    "choose start_orientation: surface_normal")
            for i in np.flatnonzero(distance < settings["start_blend_distance_m"]):
                ratio = distance[i] / settings["start_blend_distance_m"]
                weight = ratio**3 * (10 - 15 * ratio + 6 * ratio**2)
                quaternions[i] = Slerp([0., 1.], Rotation.from_quat(
                    [saved_q, quaternions[i]]))([weight]).as_quat()[0]
            quaternions[0] = saved_q

    for i in range(1, len(quaternions)):
        if np.dot(quaternions[i - 1], quaternions[i]) < 0:
            quaternions[i] *= -1
    actual_axes = Rotation.from_quat(quaternions).as_matrix()[:, :, 2]
    tilt = angles(actual_axes, preferred)
    deviation = angles(actual_axes, raw_normals) if settings["orientation_mode"] == "surface_normal" else None
    if settings["orientation_mode"] == "surface_normal" and np.max(tilt) > settings["target_max_tilt_deg"] + 1e-6:
        raise ValueError("Imported path orientation exceeds target_max_tilt_deg")
    if (deviation is not None and
            np.max(deviation) > settings["max_surface_normal_deviation_deg"] + 1e-6):
        raise ValueError(
            f"TCP axis differs from the imported surface normal by {np.max(deviation):.3f} deg; "
            f"limit is {settings['max_surface_normal_deviation_deg']:.3f} deg")
    steps = quaternion_angles(quaternions[1:], quaternions[:-1])
    if np.max(steps) > settings["max_orientation_step_deg"] + 1e-6:
        raise ValueError(
            f"Orientation step {np.max(steps):.3f} deg exceeds "
            "max_orientation_step_deg")
    return {
        "positions": commanded.tolist(), "unoffset_positions": p.tolist(),
        "orientations_xyzw": quaternions.tolist(), "tool_axes_base": actual_axes.tolist(),
        "surface_normals_base": raw_normals.tolist(), "orientation_settings": settings,
        "orientation_metrics": {
            "max_tilt_deg": float(np.max(tilt)),
            "max_step_deg": float(np.max(steps)),
            "max_surface_normal_deviation_deg": float(np.max(deviation)) if deviation is not None else None,
            "start_saved_orientation_difference_deg": float(quaternion_angles(quaternions[0], np.asarray(saved_q))),
        },
        "start_offset_base_m": offset[0].tolist(),
    }
