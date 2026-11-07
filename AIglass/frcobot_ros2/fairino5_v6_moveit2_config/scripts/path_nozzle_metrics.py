"""Measure an assumed Enter-to-CSV-end nozzle window from recorded TCP TF."""

from datetime import datetime
import math

import numpy as np


def preview_tcp_path_to_time(reference_tcp_rows, end_time_sec):
    """Return the planned FK TCP polyline through the CSV endpoint."""
    try:
        times = np.asarray([float(row["time_from_start_sec"])
                            for row in reference_tcp_rows], dtype=float)
        points = np.asarray([[float(row[f"{axis}_m"]) for axis in "xyz"]
                             for row in reference_tcp_rows], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid preview TCP reference") from error
    if (len(times) < 2 or points.shape != (len(times), 3)
            or not np.all(np.isfinite(times)) or not np.all(np.isfinite(points))
            or not np.all(np.diff(times) > 0)
            or not times[0] < end_time_sec <= times[-1]):
        raise ValueError("Invalid preview TCP reference or CSV end time")
    right = int(np.searchsorted(times, end_time_sec, side="right"))
    if times[right - 1] == end_time_sec:
        return points[:right]
    ratio = (end_time_sec - times[right - 1]) / (times[right] - times[right - 1])
    endpoint = points[right - 1] + ratio * (points[right] - points[right - 1])
    return np.concatenate((points[:right], endpoint[None, :]))


def _polyline(point, path):
    segments = np.diff(path, axis=0)
    lengths_squared = np.einsum("ij,ij->i", segments, segments)
    ratios = np.divide(
        np.einsum("ij,ij->i", point - path[:-1], segments), lengths_squared,
        out=np.zeros_like(lengths_squared), where=lengths_squared > 1e-18)
    closest = path[:-1] + np.clip(ratios, 0.0, 1.0)[:, None] * segments
    distances = np.linalg.norm(closest - point, axis=1)
    index = int(np.argmin(distances))
    return index, float(distances[index] * 1000.0)


def enter_to_csv_end_metrics(rows, full_path, csv_path, process_start_index,
                             process_end_index, enter_pressed_at_utc=None,
                             enter_tcp_to_csv_distance_mm=None,
                             reference="csv_only", preview_tcp_path=None,
                             include_sample_errors=False):
    """Use TF samples after Enter until the first observed CSV-end crossing.

    The first sample on the lead-out is excluded: OFF is assumed to occur when
    the actual TCP reaches the CSV endpoint, between that sample and its prior
    sample. ``reference='preview_tcp'`` measures path following against
    the planned FK TCP geometry up to that endpoint. Repeated TF
    stamps remain separate rows, matching tracking_metrics. No electrical
    nozzle state is inferred from these data.
    """
    full_path = np.asarray(full_path, dtype=float)
    csv_path = np.asarray(csv_path, dtype=float)
    if (full_path.ndim != 2 or csv_path.ndim != 2 or full_path.shape[1] != 3
            or csv_path.shape[1] != 3 or len(full_path) < 3 or len(csv_path) < 2
            or not np.all(np.isfinite(full_path)) or not np.all(np.isfinite(csv_path))
            or not 0 <= process_start_index < process_end_index < len(full_path) - 1):
        raise ValueError("Invalid Enter-to-CSV-end path geometry")
    if reference not in ("csv_only", "enter_to_csv_end", "preview_tcp"):
        raise ValueError(f"Invalid path metric reference: {reference}")
    if reference == "preview_tcp":
        distance_path = np.asarray(preview_tcp_path, dtype=float)
        if (distance_path.ndim != 2 or distance_path.shape[1] != 3
                or len(distance_path) < 2 or not np.all(np.isfinite(distance_path))):
            raise ValueError("Invalid preview TCP path")
    else:
        distance_path = (csv_path if reference == "csv_only"
                         else full_path[:process_end_index + 1])

    enter_stamp = None
    if enter_pressed_at_utc is not None:
        pressed = datetime.fromisoformat(enter_pressed_at_utc)
        if pressed.tzinfo is None:
            raise ValueError("Enter timestamp must have a timezone")
        enter_stamp = pressed.timestamp()

    samples = []
    for row in rows:
        try:
            point = np.array([float(row[f"tf_tcp_{axis}_m"]) for axis in "xyz"])
            elapsed = float(row["trajectory_time_sec"])
            stamp = float(row["tf_stamp_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        if (not np.all(np.isfinite(point)) or not math.isfinite(elapsed)
                or not math.isfinite(stamp) or
                (enter_stamp is not None and stamp < enter_stamp)):
            continue
        segment, _ = _polyline(point, full_path)
        _, distance_mm = _polyline(point, distance_path)
        samples.append((row, segment, distance_mm, elapsed, stamp))

    entered_csv = False
    off_index = None
    for index, (_, segment, _, _, _) in enumerate(samples):
        if process_start_index <= segment < process_end_index:
            entered_csv = True
        if entered_csv and segment >= process_end_index:
            off_index = index
            break

    selected = samples if off_index is None else samples[:off_index]
    distances = np.asarray([sample[2] for sample in selected], dtype=float)
    metric = {
        "status": "COMPLETE" if off_index is not None else "END_NOT_OBSERVED",
        "sample_count": int(len(distances)),
        "mae": float(np.mean(distances)) if len(distances) else None,
        "rmse": float(np.sqrt(np.mean(np.square(distances)))) if len(distances) else None,
        "p95_abs": float(np.percentile(distances, 95)) if len(distances) else None,
        "max_abs": float(np.max(distances)) if len(distances) else None,
        "first_recorded_distance_mm": selected[0][2] if selected else None,
        "first_recorded_trajectory_time_sec": selected[0][3] if selected else None,
        "last_on_trajectory_time_sec": selected[-1][3] if selected else None,
        "off_crossing_trajectory_time_bracket_sec":
            [selected[-1][3], samples[off_index][3]]
            if selected and off_index is not None else None,
        "enter_pressed_at_utc": enter_pressed_at_utc,
        "enter_tcp_to_csv_distance_mm": enter_tcp_to_csv_distance_mm,
        "unique_tf_sample_count": len({sample[4] for sample in selected}),
        "nozzle_state_observed": False,
        "definition": (
            "Assume nozzle ON at Enter and OFF when actual TCP crosses the CSV last point. "
            + ("Distance is from base_link->fr5_tool_tcp TF to the CSV-only polyline; "
               "the pre-CSV lead-in is included as distance from the CSV. "
               if reference == "csv_only" else
               "Distance is from base_link->fr5_tool_tcp TF to the planned "
               "Enter-to-CSV-end target polyline, including the lead-in. No time matching is used. "
               if reference == "enter_to_csv_end" else
               "Distance is from base_link->fr5_tool_tcp TF to the preview FK TCP "
               "polyline through the CSV endpoint, including the lead-in. "
               "No time matching is used. ")
            + "Tracking starts after Enter, so any unsampled time before the first TF row is excluded."
        ),
    }
    if include_sample_errors:
        metric["sample_errors_mm"] = distances.tolist()
    return metric
