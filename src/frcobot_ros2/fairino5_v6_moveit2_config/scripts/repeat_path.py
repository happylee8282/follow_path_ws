#!/usr/bin/env python3
"""Run a pinned TCP reference repeatedly and summarize geometric TF errors."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import numpy as np
import yaml

from path_nozzle_metrics import enter_to_csv_end_metrics, preview_tcp_path_to_time
from repeat_stack import RobotStack


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def settings_from_yaml(path, count_override=None):
    document = yaml.safe_load(path.read_text())
    settings = document.get("repeat_path") if isinstance(document, dict) else None
    required = {"repeat_count", "expected_tcp_speed_mm_s", "preview_result",
                "execution_params_file", "output_dir", "inter_run_delay_sec",
                "wait_for_enter_first", "check_only_first"}
    defaults = {"restart_stack_each_run": False, "restart_use_rviz": False,
                "stack_startup_timeout_sec": 90.0, "stack_shutdown_timeout_sec": 40.0,
                "refresh_reference_each_run": False,
                "preview_params_file": "src/frcobot_ros2/fairino5_v6_moveit2_config/config/path_preview.yaml"}
    if (not isinstance(settings, dict) or not required <= set(settings)
            or set(settings) - required - set(defaults)):
        raise ValueError(f"repeat_path YAML requires {sorted(required)} and allows {sorted(defaults)}")
    settings = {**defaults, **settings}
    count = settings["repeat_count"] if count_override is None else count_override
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 1000:
        raise ValueError("repeat_count must be an integer from 1 to 1000")
    for name in ("wait_for_enter_first", "check_only_first",
                 "restart_stack_each_run", "restart_use_rviz", "refresh_reference_each_run"):
        if not isinstance(settings[name], bool):
            raise ValueError(f"{name} must be true or false")
    speed = settings["expected_tcp_speed_mm_s"]
    delay = settings["inter_run_delay_sec"]
    if (isinstance(speed, bool) or isinstance(delay, bool)
            or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0
            or not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0):
        raise ValueError("expected speed must be positive and inter-run delay nonnegative")
    for name in ("preview_result", "preview_params_file", "execution_params_file", "output_dir"):
        if not isinstance(settings[name], str) or not settings[name].strip():
            raise ValueError(f"{name} must be a nonempty path")
    for name in ("stack_startup_timeout_sec", "stack_shutdown_timeout_sec"):
        value = settings[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite")
    return {**settings, "repeat_count": count}


def resolve_reference(path, expected_speed):
    path = path.expanduser().absolute()
    payload = json.loads(path.read_text())
    if "result_file" in payload:
        path = Path(payload["result_file"]).expanduser().absolute()
        payload = json.loads(path.read_text())
    if (payload.get("schema_version") != 1 or payload.get("status") != "PLANNED"
            or payload.get("reference_frame") != "base_link"
            or payload.get("tcp_frame") != "fr5_tool_tcp"
            or payload.get("cartesian_error_code") != 1
            or not 1.0 - 1e-6 <= payload.get("cartesian_fraction", -1) <= 1.0 + 1e-6):
        raise ValueError("A complete PLANNED preview reference is required")
    profile = payload.get("speed_profile") or {}
    if (not math.isclose(profile.get("target_tcp_speed_mm_s", -1), expected_speed,
                         rel_tol=0, abs_tol=1e-9)
            or not profile.get("process_end_time_sec")):
        raise ValueError(
            f"Preview must use {expected_speed:.3f} mm/s with a complete CSV process path; "
            "rerun: ros2 launch fairino5_v6_moveit2_config preview_path.launch.py "
            f"target_tcp_speed_mm_s:={expected_speed:g}")
    ref_dir = path.parent
    for filename_key, checksum_key in (
            ("reference_path_file", "reference_path_sha256"),
            ("reference_process_path_file", "reference_process_path_sha256"),
            ("reference_tcp_file", "reference_tcp_sha256")):
        filename, expected_digest = payload.get(filename_key), payload.get(checksum_key)
        if (not isinstance(filename, str) or Path(filename).name != filename
                or not isinstance(expected_digest, str)):
            raise ValueError(f"Preview is missing {filename_key} or its checksum")
        if hashlib.sha256((ref_dir / filename).read_bytes()).hexdigest() != expected_digest:
            raise ValueError(f"Preview reference file changed: {ref_dir / filename}")

    def positions(filename):
        with (ref_dir / filename).open(newline="") as stream:
            return np.asarray([[float(row[f"base_{axis}_m"]) for axis in "xyz"]
                               for row in csv.DictReader(stream)])
    full = positions(payload["reference_path_file"])
    process = positions(payload["reference_process_path_file"])
    if full.ndim != 2 or process.ndim != 2 or full.shape[1] != 3 or process.shape[1] != 3:
        raise ValueError("Invalid pinned preview path")
    start_matches = np.where(np.all(np.isclose(full, process[0], rtol=0, atol=1e-9), axis=1))[0]
    end_matches = np.where(np.all(np.isclose(full, process[-1], rtol=0, atol=1e-9), axis=1))[0]
    if len(start_matches) != 1 or len(end_matches) != 1:
        raise ValueError("CSV endpoints cannot be located uniquely in the preview path")
    start, end = int(start_matches[0]), int(end_matches[0])
    if not 0 <= start < end < len(full) - 1:
        raise ValueError("Preview does not contain complete lead-in, CSV, and lead-out")
    with (ref_dir / payload["reference_tcp_file"]).open(newline="") as stream:
        tcp_rows = list(csv.DictReader(stream))
    preview_tcp = preview_tcp_path_to_time(tcp_rows, profile["process_end_time_sec"])
    return path, full, process, start, end, preview_tcp


def summarize(errors, runs, reference_mode="pinned"):
    values = np.asarray(errors, dtype=float)
    if len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("No valid TF path-following errors were captured")
    p95_by_run = np.asarray([item["path_error_mm"]["p95_abs"] for item in runs], dtype=float)
    return {
        "completed_runs": len(runs),
        "sample_count": int(len(values)),
        "unique_tf_sample_count": int(sum(item["path_error_mm"]["unique_tf_sample_count"]
                                          for item in runs)),
        "mae": float(np.mean(values)),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "p95_abs": float(np.percentile(values, 95)),
        "max_abs": float(np.max(values)),
        "samples_over_0p03_mm": int(np.count_nonzero(values > 0.03)),
        "runs_with_p95_over_0p03_mm": int(np.count_nonzero(p95_by_run > 0.03)),
        "median_run_p95_mm": float(np.median(p95_by_run)),
        "worst_run_p95_mm": float(np.max(p95_by_run)),
        "definition": "Pooled base_link->fr5_tool_tcp TF distance to the nearest point "
                      + ("on each run's newly planned preview FK TCP path. "
                         if reference_mode == "per_cycle" else
                         "on the pinned preview FK TCP path. ")
                      + "The first cycle of each launch begins after Enter when enabled; "
                      "later cycles begin with the automatic path goal. Samples stop at actual CSV end. "
                      "Selected TF rows, including repeated stamps, are pooled. "
                      "No timestamp matching or external tool-to-workpiece measurement is used.",
    }


def write_run_table(path, runs):
    fields = ["run_index", "result_file", "reference_result", "reference_path_sha256",
              "sample_count", "mae", "rmse", "p95_abs", "max_abs",
              "tf_cruise_speed_median_mm_s", "tf_cruise_speed_error_p95_mm_s"]
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader()
    for item in runs:
        writer.writerow({"run_index": item["run_index"], "result_file": item["result_file"],
                         "reference_result": item.get("reference_result", ""),
                         "reference_path_sha256": item.get("reference_path_sha256", ""),
                         **{key: item["path_error_mm"][key] for key in
                            ("sample_count", "mae", "rmse", "p95_abs", "max_abs")},
                         "tf_cruise_speed_median_mm_s": item["tf_cruise_speed_median_mm_s"],
                         "tf_cruise_speed_error_p95_mm_s": item["tf_cruise_speed_error_p95_mm_s"]})
    path.write_text(text.getvalue())


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preview_inputs(reference):
    report = json.loads(Path(reference).read_text())
    keys = ("csv_sha256", "start_pose_sha256", "settings_file_sha256",
            "kinematic_model_sha256", "semantic_model_sha256")
    values = {key: report.get(key) for key in keys}
    if any(not isinstance(value, str) or not value for value in values.values()):
        raise ValueError("Per-cycle preview lacks source or robot-model checksums")
    return values


def measured_run(result, result_path, index, expected_speed, geometry):
    full, process, start, end, preview_tcp = geometry
    sample_file = Path(result["tracking_samples_file"])
    with sample_file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    metric = enter_to_csv_end_metrics(
        rows, full, process, start, end, result.get("enter_pressed_at_utc"),
        reference="preview_tcp", preview_tcp_path=preview_tcp,
        include_sample_errors=True)
    if metric["status"] != "COMPLETE" or not metric["sample_count"]:
        raise RuntimeError(f"Cycle {index} lacks a complete TCP trace through CSV end")
    tracking = json.loads(Path(result["tracking_metrics_file"]).read_text())
    if not math.isclose(tracking.get("target_tcp_speed_mm_s", -1),
                        expected_speed, rel_tol=0, abs_tol=1e-9):
        raise RuntimeError(f"Cycle {index} used a different target TCP speed")
    actual_speed = tracking.get("tf_cruise_speed_mm_s") or {}
    speed_error = tracking.get("tf_cruise_speed_error_mm_s") or {}
    errors = metric.pop("sample_errors_mm")
    run = {"run_index": index, "result_file": str(result_path),
           "path_error_mm": metric,
           "tf_cruise_speed_median_mm_s": actual_speed.get("median"),
           "tf_cruise_speed_error_p95_mm_s": speed_error.get("p95_abs")}
    return run, errors


def failed_attempt(result, result_path, attempt_index, run_index, geometry):
    record = {"attempt_index": attempt_index, "run_index": run_index,
              "result_file": str(result_path) if result_path else None,
              "status": result.get("status", "NO_RESULT"),
              "detail": result.get("detail"),
              "terminal_action_status": result.get("terminal_action_status"),
              "controller_error_code": result.get("controller_error_code")}
    sample_name = result.get("tracking_samples_file")
    if result.get("path_goal_sent") and sample_name and Path(sample_name).is_file():
        try:
            full, process, start, end, preview_tcp = geometry
            with Path(sample_name).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            metric = enter_to_csv_end_metrics(
                rows, full, process, start, end, result.get("enter_pressed_at_utc"),
                reference="preview_tcp", preview_tcp_path=preview_tcp)
            record["partial_path_error_mm"] = metric
        except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
            record["partial_metric_error"] = str(error)
    return record


def load_batch_for_resume(report_file, settings, reference, params_file, executable,
                          geometry, preview_params_file=None):
    report = json.loads(report_file.read_text())
    per_cycle = settings.get("refresh_reference_each_run", False)
    if (report.get("schema_version") != 1
            or report.get("status") not in ("FAILED", "INTERRUPTED")
            or report.get("requested_runs") != settings["repeat_count"]
            or report.get("expected_tcp_speed_mm_s") != settings["expected_tcp_speed_mm_s"]
            or report.get("reference_result") != (None if per_cycle else str(reference))
            or report.get("execution_params_file") != str(params_file)
            or report.get("first_run_requires_enter") != settings["wait_for_enter_first"]
            or report.get("restart_stack_each_run", False) != settings.get("restart_stack_each_run", False)
            or report.get("restart_use_rviz", False) != settings.get("restart_use_rviz", False)
            or report.get("refresh_reference_each_run", False) != per_cycle
            or (not per_cycle and report.get("reference_result_sha256") != file_sha256(reference))
            or (per_cycle and (
                report.get("preview_params_file") != str(preview_params_file)
                or report.get("preview_params_sha256") != file_sha256(preview_params_file)))
            or report.get("execution_params_sha256") != file_sha256(params_file)
            or report.get("executor_sha256") != file_sha256(executable)):
        raise ValueError("Cannot resume: batch state, count, reference, execution settings, "
                         "or executor changed; start a new batch after checking the robot")
    runs = report.get("runs")
    if (not isinstance(runs, list) or report.get("completed_runs") != len(runs)
            or len(runs) >= settings["repeat_count"]
            or not isinstance(report.get("attempted_runs"), int)
            or report["attempted_runs"] < len(runs)):
        raise ValueError("Cannot resume: batch run counts are inconsistent")
    errors = []
    for index, saved in enumerate(runs, start=1):
        result_path = Path(saved["result_file"])
        if result_path.parent.parent != report_file.parent / "runs":
            raise ValueError("Cannot resume: saved run is outside this batch")
        result = json.loads(result_path.read_text())
        if result.get("status") != "SUCCEEDED":
            raise ValueError("Cannot resume: a recorded complete run did not succeed")
        run_geometry = geometry
        if per_cycle:
            run_reference, *run_geometry = resolve_reference(
                Path(saved["reference_result"]), settings["expected_tcp_speed_mm_s"])
            if str(run_reference) != saved["reference_result"]:
                raise ValueError("Cannot resume: a run reference moved")
            run_preview = json.loads(run_reference.read_text())
            if (run_preview.get("reference_path_sha256") != saved["reference_path_sha256"]
                    or preview_inputs(run_reference) != report.get("preview_inputs")):
                raise ValueError("Cannot resume: a run reference or preview input changed")
        reconstructed, sample_errors = measured_run(
            result, result_path, index, settings["expected_tcp_speed_mm_s"], run_geometry)
        if per_cycle:
            reconstructed["reference_result"] = saved["reference_result"]
            reconstructed["reference_path_sha256"] = saved["reference_path_sha256"]
        if reconstructed != saved:
            raise ValueError("Cannot resume: a prior run or its measurements changed")
        errors.extend(sample_errors)
    if runs and report.get("aggregate_path_error_mm") != summarize(
            errors, runs, "per_cycle" if per_cycle else "pinned"):
        raise ValueError("Cannot resume: the saved batch summary differs from its run data")
    return report, errors


def run_child(command, output_dir, stop):
    output_dir.mkdir(parents=True, exist_ok=True)
    latest = output_dir / "latest.json"
    previous_result = json.loads(latest.read_text()).get("result_file") if latest.exists() else None
    print("Executing:", " ".join(command), flush=True)
    child = subprocess.Popen(command)
    sent_stop = False
    stop_at = None
    while child.poll() is None:
        if stop() and not sent_stop:
            child.send_signal(signal.SIGINT)
            sent_stop = True
            stop_at = time.monotonic()
        if sent_stop and time.monotonic() - stop_at > 30.0:
            raise RuntimeError("Child did not confirm termination after SIGINT; robot state is UNKNOWN")
        time.sleep(0.1)
    result_path = Path(json.loads(latest.read_text())["result_file"]) if latest.exists() else None
    if result_path is None or str(result_path) == previous_result:
        return child.returncode, {}, None
    if result_path.parent.parent != output_dir:
        raise ValueError(f"Child wrote a result outside its output directory: {result_path}")
    return child.returncode, json.loads(result_path.read_text()), result_path


def execute_command(executable, params_file, preview_result, output_dir,
                    check_only, wait_for_enter):
    return [sys.executable, str(executable), "--ros-args", "--params-file", str(params_file),
            "-p", f"preview_result:={preview_result}",
            "-p", f"output_dir:={output_dir}",
            "-p", f"check_only:={'true' if check_only else 'false'}",
            "-p", f"wait_for_enter_at_path_start:={'true' if wait_for_enter else 'false'}",
            "-p", f"wait_for_enter_each_label:={'true' if wait_for_enter else 'false'}"]


def preview_command(executable, params_file, output_dir, reference_dir, speed):
    return [sys.executable, str(executable), "--ros-args", "--params-file", str(params_file),
            "-p", f"settings_file:={params_file}",
            "-p", f"output_dir:={output_dir}",
            "-p", f"reference_dir:={reference_dir}",
            "-p", f"target_tcp_speed_mm_s:={speed}",
            "-p", "exit_after_plan:=true"]


def run_stacked_attempt(index, attempt_index, batch_dir, executable, params_file,
                        reference, runs_dir, settings, stop, wait_for_enter,
                        geometry=None, preview_executable=None, preview_params_file=None,
                        expected_inputs=None):
    """Own one real ROS stack from startup through checked path and shutdown."""
    cycle_dir = batch_dir / "stacks" / f"attempt_{attempt_index:04d}"
    stack = RobotStack(cycle_dir, stop, settings["restart_use_rviz"],
                       settings["stack_startup_timeout_sec"],
                       settings["stack_shutdown_timeout_sec"])
    print(f"Cycle {index}: starting real robot stack", flush=True)
    stack.start()
    stack_state_file = cycle_dir / "stack.json"
    stack_state = {"launch_pid": getattr(getattr(stack, "process", None), "pid", None),
                   "status": "RUNNING", "run_index": index,
                   "attempt_index": attempt_index}
    atomic_json(stack_state_file, stack_state)
    leave_running = False
    try:
        cycle_reference, cycle_geometry = reference, geometry
        input_fingerprint = None
        if settings.get("refresh_reference_each_run", False):
            preview_dir = batch_dir / "previews" / f"attempt_{attempt_index:04d}"
            reference_dir = batch_dir / "references" / f"attempt_{attempt_index:04d}"
            command = preview_command(
                preview_executable, preview_params_file, preview_dir, reference_dir,
                settings["expected_tcp_speed_mm_s"])
            preview_code, preview_result, preview_path = run_child(command, preview_dir, stop)
            if stop() or preview_code != 0 or preview_result.get("status") != "PLANNED":
                raise RuntimeError(
                    f"Cycle {index} preview failed: {preview_result.get('status', 'NO_RESULT')} "
                    f"{preview_result.get('detail', '')}; result={preview_path}")
            cycle_reference, *cycle_geometry = resolve_reference(
                reference_dir / "latest.json", settings["expected_tcp_speed_mm_s"])
            input_fingerprint = preview_inputs(cycle_reference)
            if expected_inputs is not None and input_fingerprint != expected_inputs:
                raise ValueError("CSV, start pose, preview settings, or robot model changed "
                                 "during the 100-run batch")
        check_dir = batch_dir / "checks" / f"attempt_{attempt_index:04d}"
        check_command = execute_command(
            executable, params_file, cycle_reference, check_dir, True, False)
        check_code, check_result, check_path = run_child(check_command, check_dir, stop)
        if stop() or check_code != 0 or check_result.get("status") != "CHECKED":
            raise RuntimeError(
                f"Cycle {index} precheck failed: {check_result.get('status', 'NO_RESULT')} "
                f"{check_result.get('detail', '')}; result={check_path}")
        command = execute_command(
            executable, params_file, cycle_reference, runs_dir, False, wait_for_enter)
        code, result, result_path = run_child(command, runs_dir, stop)
        leave_running = result.get("status") == "UNKNOWN"
        return (code, result, result_path, check_path,
                cycle_reference, cycle_geometry, input_fingerprint)
    except BaseException as error:
        if "robot state is UNKNOWN" in str(error):
            leave_running = True
        raise
    finally:
        if leave_running:
            stack_state["status"] = "UNKNOWN"
            atomic_json(stack_state_file, stack_state)
            print(f"Cycle {index}: robot state UNKNOWN; stack left running for inspection. "
                  f"Launch PID={stack.process.pid}", file=sys.stderr, flush=True)
        else:
            print(f"Cycle {index}: stopping robot stack", flush=True)
            try:
                stack.stop()
            except BaseException as error:
                stack_state["status"] = "UNKNOWN"
                atomic_json(stack_state_file, stack_state)
                raise RuntimeError(f"robot state is UNKNOWN: stack shutdown failed: {error}") from error
            stack_state["status"] = "STOPPED"
            atomic_json(stack_state_file, stack_state)


def main():
    os.environ["ROS_DOMAIN_ID"] = "119"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params-file", required=True, type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--resume-batch", type=Path,
                        help="Continue a stopped batch after inspecting the robot")
    parser.add_argument("--restart-stack-each-run", action="store_true",
                        help="Start and stop demo_gripper in real mode and reapply the case every cycle")
    parser.add_argument("--refresh-reference-each-run", action="store_true",
                        help="Plan a new preview after every robot-stack startup")
    args = parser.parse_args()
    settings = settings_from_yaml(args.params_file, args.count)
    if args.restart_stack_each_run:
        settings["restart_stack_each_run"] = True
    if args.refresh_reference_each_run:
        settings["refresh_reference_each_run"] = True
    if settings["refresh_reference_each_run"] and not settings["restart_stack_each_run"]:
        raise ValueError("Per-cycle preview requires per-cycle robot-stack restart")
    per_cycle_reference = settings["refresh_reference_each_run"]
    reference_input = Path(settings["preview_result"])
    if args.resume_batch and not per_cycle_reference:
        candidate = args.resume_batch.expanduser().resolve()
        previous_report_file = candidate / "batch_result.json" if candidate.is_dir() else candidate
        reference_input = Path(json.loads(previous_report_file.read_text())["reference_result"])
    if per_cycle_reference:
        reference, geometry = None, None
    else:
        reference, *geometry = resolve_reference(
            reference_input, settings["expected_tcp_speed_mm_s"])
    params_file = Path(settings["execution_params_file"]).expanduser().absolute()
    if not params_file.is_file():
        raise ValueError(f"Execution parameter file is missing: {params_file}")
    executable = Path(__file__).resolve().with_name("execute_path.py")
    if not executable.is_file():
        raise ValueError(f"Path executor is missing: {executable}")
    preview_executable = Path(__file__).resolve().with_name("preview_path.py")
    preview_params_file = Path(settings["preview_params_file"]).expanduser().absolute()
    if per_cycle_reference and (not preview_executable.is_file() or not preview_params_file.is_file()):
        raise ValueError("Per-cycle preview executable or settings YAML is missing")
    output_root = Path(settings["output_dir"]).expanduser().absolute()
    if args.resume_batch:
        candidate = args.resume_batch.expanduser().resolve()
        report_file = candidate / "batch_result.json" if candidate.is_dir() else candidate
        batch_dir = report_file.parent
        if report_file.name != "batch_result.json" or batch_dir.parent != output_root.resolve():
            raise ValueError("Resume file must be a batch_result.json under the configured output_dir")
    else:
        batch_dir = output_root / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex[:6])
        batch_dir.mkdir(parents=True)
        report_file = batch_dir / "batch_result.json"
    lock_file = (batch_dir / ".active.lock").open("a+")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume_batch:
            report, errors = load_batch_for_resume(
                report_file, settings, reference, params_file, executable,
                geometry, preview_params_file if per_cycle_reference else None)
            report.setdefault("resumed_at_utc", []).append(datetime.now(timezone.utc).isoformat())
            report.pop("detail", None)
            report["status"] = "PREPARING"
            if report["runs"]:
                write_run_table(batch_dir / "runs.csv", report["runs"])
            print(f"Resuming after {report['completed_runs']} complete runs and "
                  f"{report['attempted_runs'] - report['completed_runs']} failed attempts", flush=True)
        else:
            errors = []
            report = {"schema_version": 1, "status": "PREPARING",
                      "requested_runs": settings["repeat_count"], "completed_runs": 0,
                      "attempted_runs": 0, "expected_tcp_speed_mm_s": settings["expected_tcp_speed_mm_s"],
                      "reference_result": None if per_cycle_reference else str(reference),
                      "reference_result_sha256": (
                          None if per_cycle_reference else file_sha256(reference)),
                      "refresh_reference_each_run": per_cycle_reference,
                      "preview_params_file": str(preview_params_file) if per_cycle_reference else None,
                      "preview_params_sha256": (
                          file_sha256(preview_params_file) if per_cycle_reference else None),
                      "execution_params_file": str(params_file),
                      "execution_params_sha256": file_sha256(params_file),
                      "executor_sha256": file_sha256(executable),
                      "robot_motion_only": True,
                      "restart_stack_each_run": settings.get("restart_stack_each_run", False),
                      "restart_use_rviz": settings.get("restart_use_rviz", False),
                      "first_run_requires_enter": settings["wait_for_enter_first"],
                      "started_at_utc": datetime.now(timezone.utc).isoformat(),
                      "runs": [], "failed_attempts": []}
    except BaseException:
        lock_file.close()
        raise
    report_file = batch_dir / "batch_result.json"
    atomic_json(report_file, report)
    print(f"Batch result: {report_file}", flush=True)
    stopping = False
    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True
    previous = {number: signal.signal(number, request_stop)
                for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        if settings["check_only_first"] and not settings.get("restart_stack_each_run", False):
            check_dir = batch_dir / "check"
            command = execute_command(executable, params_file, reference, check_dir, True, False)
            code, result, result_path = run_child(command, check_dir, lambda: stopping)
            report["check_result_file"] = str(result_path) if result_path else None
            if stopping or code != 0 or result.get("status") != "CHECKED":
                raise RuntimeError(f"Initial check failed: {result.get('status', 'NO_RESULT')} {result.get('detail', '')}")
        report["status"] = "RUNNING"
        atomic_json(report_file, report)
        runs_dir = batch_dir / "runs"
        first_cycle_this_launch = True
        for index in range(report["completed_runs"] + 1, settings["repeat_count"] + 1):
            if stopping:
                raise InterruptedError("Repeat interrupted before the next cycle")
            print(f"Cycle {index}/{settings['repeat_count']}", flush=True)
            attempt_index = report["attempted_runs"] + 1
            wait_for_enter = first_cycle_this_launch and settings["wait_for_enter_first"]
            if settings.get("restart_stack_each_run", False):
                (code, result, result_path, check_path,
                 cycle_reference, cycle_geometry, input_fingerprint) = run_stacked_attempt(
                    index, attempt_index, batch_dir, executable, params_file, reference,
                    runs_dir, settings, lambda: stopping, wait_for_enter,
                    geometry, preview_executable, preview_params_file,
                    report.get("preview_inputs"))
                report.setdefault("checks", []).append(
                    {"run_index": index, "attempt_index": attempt_index,
                     "result_file": str(check_path)})
                report["check_result_file"] = str(check_path)
            else:
                command = execute_command(executable, params_file, reference, runs_dir,
                                          False, wait_for_enter)
                code, result, result_path = run_child(command, runs_dir, lambda: stopping)
                cycle_reference, cycle_geometry, input_fingerprint = reference, geometry, None
            report["attempted_runs"] = attempt_index
            if stopping:
                report["failed_attempts"].append(failed_attempt(
                    result, result_path, attempt_index, index, cycle_geometry))
                raise InterruptedError("Repeat interrupted during a cycle")
            if code != 0 or result.get("status") != "SUCCEEDED":
                report["failed_attempts"].append(failed_attempt(
                    result, result_path, attempt_index, index, cycle_geometry))
                atomic_json(report_file, report)
                if result.get("status") == "UNKNOWN":
                    raise RuntimeError(
                        f"Cycle {index} robot state is UNKNOWN; inspect the robot and "
                        "the running stack before retrying")
                raise RuntimeError(f"Cycle {index} failed: {result.get('status', 'NO_RESULT')} "
                                   f"{result.get('detail', '')}")
            try:
                run, sample_errors = measured_run(
                    result, result_path, index, settings["expected_tcp_speed_mm_s"],
                    cycle_geometry)
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
                failed = failed_attempt(result, result_path, attempt_index, index, cycle_geometry)
                failed["measurement_error"] = str(error)
                report["failed_attempts"].append(failed)
                atomic_json(report_file, report)
                raise
            if per_cycle_reference:
                report.setdefault("preview_inputs", input_fingerprint)
                run["reference_result"] = str(cycle_reference)
                run["reference_path_sha256"] = json.loads(
                    cycle_reference.read_text())["reference_path_sha256"]
            errors.extend(sample_errors)
            report["runs"].append(run)
            report["completed_runs"] = index
            report["aggregate_path_error_mm"] = summarize(
                errors, report["runs"], "per_cycle" if per_cycle_reference else "pinned")
            atomic_json(report_file, report)
            write_run_table(batch_dir / "runs.csv", report["runs"])
            metric = run["path_error_mm"]
            print(f"Cycle {index}/{settings['repeat_count']} measured: "
                  f"P95={metric['p95_abs']:.6f} mm, max={metric['max_abs']:.6f} mm; "
                  f"pooled P95={report['aggregate_path_error_mm']['p95_abs']:.6f} mm",
                  flush=True)
            first_cycle_this_launch = False
            if index < settings["repeat_count"]:
                delay_until = time.monotonic() + settings["inter_run_delay_sec"]
                while time.monotonic() < delay_until:
                    if stopping:
                        raise InterruptedError("Repeat interrupted between cycles")
                    time.sleep(min(0.1, delay_until - time.monotonic()))
        report["status"] = "SUCCEEDED"
    except BaseException as error:
        report["status"] = "INTERRUPTED" if stopping or isinstance(error, InterruptedError) else "FAILED"
        report["detail"] = str(error)
        if "robot state is UNKNOWN" in str(error):
            report["status"] = "UNKNOWN"
        print(f"Repeat stopped: {error}", file=sys.stderr, flush=True)
    finally:
        report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(report_file, report)
        for number, handler in previous.items():
            signal.signal(number, handler)
        lock_file.close()
        print(f"{report['status']}: {report_file}", flush=True)
    return 0 if report["status"] == "SUCCEEDED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
