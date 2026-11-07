"""Offline checks for pinned and independently recorded repeated path runs."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repeat_path
from repeat_path import (execute_command, failed_attempt, file_sha256,
                         load_batch_for_resume, resolve_reference, run_child,
                         run_stacked_attempt, settings_from_yaml, summarize)


def test_reference_must_be_complete_and_match_requested_speed(tmp_path):
    def write_csv(name, fields, rows):
        path = tmp_path / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    xyz = [dict(zip(("base_x_m", "base_y_m", "base_z_m"), (x, 0, 0)))
           for x in (-1, 0, 1, 2, 3)]
    sha_full = write_csv("path_base.csv", list(xyz[0]), xyz)
    sha_process = write_csv("process_path_base.csv", list(xyz[0]), xyz[1:4])
    tcp = [dict(zip(("time_from_start_sec", "x_m", "y_m", "z_m"), (t, x, 0, 0)))
           for t, x in ((0, -1), (1, 0), (2, 1), (3, 2), (4, 3))]
    sha_tcp = write_csv("tcp_reference.csv", list(tcp[0]), tcp)
    document = {
        "schema_version": 1, "status": "PLANNED", "reference_frame": "base_link",
        "tcp_frame": "fr5_tool_tcp", "cartesian_error_code": 1,
        "cartesian_fraction": 1.0,
        "speed_profile": {"target_tcp_speed_mm_s": 2.6, "process_end_time_sec": 3.0},
        "reference_path_file": "path_base.csv", "reference_path_sha256": sha_full,
        "reference_process_path_file": "process_path_base.csv",
        "reference_process_path_sha256": sha_process,
        "reference_tcp_file": "tcp_reference.csv", "reference_tcp_sha256": sha_tcp,
    }
    result = tmp_path / "result.json"
    result.write_text(json.dumps(document))
    _, full, process, start, end, preview_tcp = resolve_reference(result, 2.6)
    assert (len(full), len(process), start, end, len(preview_tcp)) == (5, 3, 1, 3, 4)
    with pytest.raises(ValueError, match="3.000 mm/s"):
        resolve_reference(result, 3.0)
    (tmp_path / "path_base.csv").write_text("tampered\n")
    with pytest.raises(ValueError, match="changed"):
        resolve_reference(result, 2.6)


def test_batch_summary_pools_samples_instead_of_averaging_run_percentiles():
    runs = [{"path_error_mm": {"p95_abs": 0.01, "unique_tf_sample_count": 2}},
            {"path_error_mm": {"p95_abs": 0.05, "unique_tf_sample_count": 1}}]
    summary = summarize([0.0, 0.01, 0.05], runs)
    assert summary["completed_runs"] == 2
    assert summary["sample_count"] == 3
    assert summary["unique_tf_sample_count"] == 3
    assert summary["samples_over_0p03_mm"] == 1
    assert summary["runs_with_p95_over_0p03_mm"] == 1
    assert summary["max_abs"] == 0.05
    assert summary["p95_abs"] == pytest.approx(np.percentile([0, 0.01, 0.05], 95))


def test_child_result_must_be_new_for_each_cycle(tmp_path, monkeypatch):
    output_dir = tmp_path / "runs"
    previous = output_dir / "previous" / "result.json"
    previous.parent.mkdir(parents=True)
    previous.write_text(json.dumps({"status": "SUCCEEDED"}))
    (output_dir / "latest.json").write_text(json.dumps({"result_file": str(previous)}))

    class FakeProcess:
        returncode = 0

        def poll(self):
            return 0

    monkeypatch.setattr("repeat_path.subprocess.Popen", lambda _command: FakeProcess())
    code, result, path = run_child(["fake"], output_dir, lambda: False)
    assert (code, result, path) == (0, {}, None)


def test_first_run_uses_enter_and_later_runs_do_not(tmp_path):
    command = execute_command("execute.py", tmp_path / "params.yaml",
                              tmp_path / "reference.json", tmp_path / "runs", False, True)
    assert "wait_for_enter_at_path_start:=true" in command
    later = execute_command("execute.py", tmp_path / "params.yaml",
                            tmp_path / "reference.json", tmp_path / "runs", False, False)
    assert "wait_for_enter_at_path_start:=false" in later
    assert "check_only:=false" in later


def test_restart_settings_are_validated(tmp_path):
    path = tmp_path / "repeat.yaml"
    path.write_text("""repeat_path:
  repeat_count: 100
  expected_tcp_speed_mm_s: 2.6
  preview_result: captures/reference/latest.json
  execution_params_file: execution.yaml
  output_dir: captures/path_repeat
  inter_run_delay_sec: 1.0
  wait_for_enter_first: true
  check_only_first: true
  restart_stack_each_run: true
  restart_use_rviz: false
  stack_startup_timeout_sec: 90.0
  stack_shutdown_timeout_sec: 40.0
""")
    settings = settings_from_yaml(path)
    assert settings["restart_stack_each_run"] is True
    assert settings["restart_use_rviz"] is False
    path.write_text(path.read_text().replace("stack_shutdown_timeout_sec: 40.0",
                                              "stack_shutdown_timeout_sec: -1"))
    with pytest.raises(ValueError, match="stack_shutdown_timeout_sec"):
        settings_from_yaml(path)


def test_stacked_attempt_checks_executes_and_shuts_down(tmp_path, monkeypatch):
    events = []

    class FakeStack:
        def __init__(self, *_args):
            pass

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")

    def fake_child(command, output_dir, _stop):
        checked = "check_only:=true" in command
        events.append("check" if checked else "execute")
        return 0, {"status": "CHECKED" if checked else "SUCCEEDED"}, output_dir / "result.json"

    monkeypatch.setattr(repeat_path, "RobotStack", FakeStack)
    monkeypatch.setattr(repeat_path, "run_child", fake_child)
    settings = {"restart_use_rviz": False, "stack_startup_timeout_sec": 90.0,
                "stack_shutdown_timeout_sec": 40.0}
    code, result, _path, check_path, _reference, _geometry, _inputs = run_stacked_attempt(
        1, 1, tmp_path, "execute.py", tmp_path / "execution.yaml",
        tmp_path / "reference.json", tmp_path / "runs", settings, lambda: False, True)
    assert (code, result["status"]) == (0, "SUCCEEDED")
    assert check_path.parent.name == "attempt_0001"
    assert events == ["start", "check", "execute", "stop"]


def test_stacked_attempt_leaves_unknown_robot_stack_for_inspection(tmp_path, monkeypatch):
    events = []

    class FakeStack:
        process = type("Process", (), {"pid": 12345})()

        def __init__(self, *_args):
            pass

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")

    def fake_child(command, output_dir, _stop):
        if "check_only:=true" in command:
            return 0, {"status": "CHECKED"}, output_dir / "result.json"
        return 1, {"status": "UNKNOWN"}, output_dir / "result.json"

    monkeypatch.setattr(repeat_path, "RobotStack", FakeStack)
    monkeypatch.setattr(repeat_path, "run_child", fake_child)
    settings = {"restart_use_rviz": False, "stack_startup_timeout_sec": 90.0,
                "stack_shutdown_timeout_sec": 40.0}
    code, result, _path, _check_path, _reference, _geometry, _inputs = run_stacked_attempt(
        1, 1, tmp_path, "execute.py", tmp_path / "execution.yaml",
        tmp_path / "reference.json", tmp_path / "runs", settings, lambda: False, True)
    assert (code, result["status"]) == (1, "UNKNOWN")
    assert events == ["start"]


def test_stacked_attempt_replans_and_pins_its_own_reference(tmp_path, monkeypatch):
    events = []
    reference = tmp_path / "new_reference.json"
    reference.write_text("{}")
    geometry = (np.zeros((4, 3)), np.zeros((2, 3)), 1, 2, np.zeros((3, 3)))

    class FakeStack:
        def __init__(self, *_args):
            pass

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")

    def fake_child(command, output_dir, _stop):
        if "exit_after_plan:=true" in command:
            events.append("preview")
            assert "target_tcp_speed_mm_s:=2.6" in command
            return 0, {"status": "PLANNED"}, output_dir / "result.json"
        assert f"preview_result:={reference}" in command
        checked = "check_only:=true" in command
        events.append("check" if checked else "execute")
        return 0, {"status": "CHECKED" if checked else "SUCCEEDED"}, output_dir / "result.json"

    monkeypatch.setattr(repeat_path, "RobotStack", FakeStack)
    monkeypatch.setattr(repeat_path, "run_child", fake_child)
    monkeypatch.setattr(repeat_path, "resolve_reference",
                        lambda *_args: (reference, *geometry))
    monkeypatch.setattr(repeat_path, "preview_inputs", lambda _path: {"csv_sha256": "same"})
    settings = {"restart_use_rviz": False, "stack_startup_timeout_sec": 90.0,
                "stack_shutdown_timeout_sec": 40.0, "refresh_reference_each_run": True,
                "expected_tcp_speed_mm_s": 2.6}
    result = run_stacked_attempt(
        1, 1, tmp_path, "execute.py", tmp_path / "execution.yaml",
        None, tmp_path / "runs", settings, lambda: False, True,
        preview_executable="preview.py", preview_params_file=tmp_path / "preview.yaml",
        expected_inputs={"csv_sha256": "same"})
    assert result[1]["status"] == "SUCCEEDED"
    assert result[4] == reference
    assert result[6] == {"csv_sha256": "same"}
    assert events == ["start", "preview", "check", "execute", "stop"]
    events.clear()
    with pytest.raises(ValueError, match="changed"):
        run_stacked_attempt(
            2, 2, tmp_path, "execute.py", tmp_path / "execution.yaml",
            None, tmp_path / "runs", settings, lambda: False, False,
            preview_executable="preview.py", preview_params_file=tmp_path / "preview.yaml",
            expected_inputs={"csv_sha256": "different"})
    assert events == ["start", "preview", "stop"]


def test_failed_attempt_keeps_partial_samples_separate_from_complete_runs(tmp_path):
    samples = tmp_path / "tracking_samples.csv"
    with samples.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["tf_tcp_x_m", "tf_tcp_y_m",
                                                  "tf_tcp_z_m", "trajectory_time_sec",
                                                  "tf_stamp_sec"])
        writer.writeheader()
        for index, x in enumerate((-0.5, 0.5, 1.5)):
            writer.writerow({"tf_tcp_x_m": x, "tf_tcp_y_m": 0, "tf_tcp_z_m": 0,
                             "trajectory_time_sec": index, "tf_stamp_sec": index})
    full = np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    record = failed_attempt({"status": "FAILED", "detail": "path tolerance violation",
                             "path_goal_sent": True,
                             "tracking_samples_file": str(samples),
                             "controller_error_code": -4}, None, 1, 1,
                            (full, full[1:4], 1, 3, full[:4]))
    assert record["controller_error_code"] == -4
    assert record["partial_path_error_mm"]["status"] == "END_NOT_OBSERVED"
    assert record["partial_path_error_mm"]["sample_count"] == 3


def test_resume_rebuilds_prior_measurements_and_rejects_changed_settings(tmp_path, monkeypatch):
    batch = tmp_path / "batch"
    result_path = batch / "runs" / "one" / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps({"status": "SUCCEEDED"}))
    reference = tmp_path / "reference.json"
    params = tmp_path / "execution.yaml"
    executor = tmp_path / "execute.py"
    for path in (reference, params, executor):
        path.write_text(path.name)
    saved = {"run_index": 1, "result_file": str(result_path),
             "path_error_mm": {"p95_abs": 0.01, "unique_tf_sample_count": 2}}
    report = {"schema_version": 1, "status": "FAILED", "requested_runs": 2,
              "completed_runs": 1, "attempted_runs": 2,
              "expected_tcp_speed_mm_s": 2.6,
              "reference_result": str(reference), "reference_result_sha256": file_sha256(reference),
              "execution_params_file": str(params), "execution_params_sha256": file_sha256(params),
              "executor_sha256": file_sha256(executor),
              "first_run_requires_enter": True, "runs": [saved],
              "aggregate_path_error_mm": summarize([0.01, 0.02], [saved])}
    report_file = batch / "batch_result.json"
    report_file.write_text(json.dumps(report))
    monkeypatch.setattr(repeat_path, "measured_run", lambda *_args: (saved, [0.01, 0.02]))
    settings = {"repeat_count": 2, "expected_tcp_speed_mm_s": 2.6,
                "wait_for_enter_first": True}
    loaded, errors = load_batch_for_resume(
        report_file, settings, reference, params, executor, ())
    assert loaded["completed_runs"] == 1
    assert errors == [0.01, 0.02]
    params.write_text("changed")
    with pytest.raises(ValueError, match="Cannot resume"):
        load_batch_for_resume(report_file, settings, reference, params, executor, ())
    params.write_text("execution.yaml")
    report["status"] = "UNKNOWN"
    report_file.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Cannot resume"):
        load_batch_for_resume(report_file, settings, reference, params, executor, ())


def test_batch_resumes_to_two_complete_runs_without_counting_failed_attempt(tmp_path, monkeypatch):
    reference = tmp_path / "reference.json"
    params = tmp_path / "execution.yaml"
    reference.write_text("reference")
    params.write_text("parameters")
    output = tmp_path / "batches"
    settings = {"repeat_count": 2, "expected_tcp_speed_mm_s": 2.6,
                "preview_result": str(reference), "execution_params_file": str(params),
                "output_dir": str(output), "inter_run_delay_sec": 0,
                "wait_for_enter_first": True, "check_only_first": True,
                "restart_stack_each_run": False, "refresh_reference_each_run": False,
                "preview_params_file": str(tmp_path / "preview.yaml")}
    monkeypatch.setattr(repeat_path, "settings_from_yaml", lambda *_args: settings)
    geometry = (np.zeros((4, 3)), np.zeros((2, 3)), 1, 2, np.zeros((3, 3)))
    monkeypatch.setattr(repeat_path, "resolve_reference",
                        lambda *_args: (reference, *geometry))
    child_statuses = iter(["CHECKED", "SUCCEEDED", "FAILED", "CHECKED", "SUCCEEDED"])
    commands = []

    def fake_child(command, output_dir, _stop):
        status = next(child_statuses)
        commands.append(command)
        result_path = output_dir / f"stub_{len(commands)}" / "result.json"
        result_path.parent.mkdir(parents=True)
        result = {"status": status, "detail": "path tolerance violation" if status == "FAILED" else ""}
        result_path.write_text(json.dumps(result))
        return (1 if status == "FAILED" else 0), result, result_path

    def fake_measured(result, result_path, index, _speed, _geometry):
        return ({"run_index": index, "result_file": str(result_path),
                 "path_error_mm": {"sample_count": 2, "unique_tf_sample_count": 2,
                                   "mae": 0.015, "rmse": 0.0158, "p95_abs": 0.0195,
                                   "max_abs": 0.02},
                 "tf_cruise_speed_median_mm_s": 2.6,
                 "tf_cruise_speed_error_p95_mm_s": 0.01}, [0.01, 0.02])

    monkeypatch.setattr(repeat_path, "run_child", fake_child)
    monkeypatch.setattr(repeat_path, "measured_run", fake_measured)
    monkeypatch.setattr(sys, "argv", ["repeat_path.py", "--params-file", str(tmp_path / "repeat.yaml")])
    assert repeat_path.main() == 1
    batch = next(output.iterdir())
    report_file = batch / "batch_result.json"
    first = json.loads(report_file.read_text())
    assert (first["completed_runs"], first["attempted_runs"]) == (1, 2)
    assert len(first["failed_attempts"]) == 1
    monkeypatch.setattr(sys, "argv", ["repeat_path.py", "--params-file",
                                  str(tmp_path / "repeat.yaml"), "--resume-batch", str(batch)])
    assert repeat_path.main() == 0
    final = json.loads(report_file.read_text())
    assert final["status"] == "SUCCEEDED"
    assert (final["completed_runs"], final["attempted_runs"]) == (2, 3)
    assert [item["run_index"] for item in final["runs"]] == [1, 2]
    assert final["aggregate_path_error_mm"]["sample_count"] == 4
    assert sum("wait_for_enter_at_path_start:=true" in cmd for cmd in commands) == 2


def test_batch_records_a_different_reference_for_each_completed_cycle(tmp_path, monkeypatch):
    params = tmp_path / "execution.yaml"
    preview_params = tmp_path / "preview.yaml"
    params.write_text("execution")
    preview_params.write_text("preview")
    settings = {"repeat_count": 2, "expected_tcp_speed_mm_s": 2.6,
                "preview_result": "unused.json", "preview_params_file": str(preview_params),
                "execution_params_file": str(params), "output_dir": str(tmp_path / "batches"),
                "inter_run_delay_sec": 0, "wait_for_enter_first": True,
                "check_only_first": True, "restart_stack_each_run": True,
                "refresh_reference_each_run": True, "restart_use_rviz": False}
    monkeypatch.setattr(repeat_path, "settings_from_yaml", lambda *_args: settings)
    geometry = (np.zeros((4, 3)), np.zeros((2, 3)), 1, 2, np.zeros((3, 3)))
    confirmations = []

    def fake_attempt(index, attempt_index, batch_dir, _executable, _params, _reference,
                     _runs_dir, _settings, _stop, wait_for_enter, *_args):
        confirmations.append(wait_for_enter)
        reference = batch_dir / f"reference_{index}.json"
        reference.write_text(json.dumps({"reference_path_sha256": f"path{index}"}))
        result_path = batch_dir / "runs" / f"run{index}" / "result.json"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps({"status": "SUCCEEDED"}))
        return (0, {"status": "SUCCEEDED"}, result_path,
                batch_dir / "checks" / f"check{index}" / "result.json",
                reference, geometry, {"csv_sha256": "same"})

    def fake_measured(_result, result_path, index, _speed, _geometry):
        return ({"run_index": index, "result_file": str(result_path),
                 "path_error_mm": {"sample_count": 2, "unique_tf_sample_count": 2,
                                   "mae": 0.015, "rmse": 0.0158, "p95_abs": 0.0195,
                                   "max_abs": 0.02},
                 "tf_cruise_speed_median_mm_s": 2.6,
                 "tf_cruise_speed_error_p95_mm_s": 0.01}, [0.01, 0.02])

    monkeypatch.setattr(repeat_path, "run_stacked_attempt", fake_attempt)
    monkeypatch.setattr(repeat_path, "measured_run", fake_measured)
    monkeypatch.setattr(sys, "argv", ["repeat_path.py", "--params-file", str(tmp_path / "repeat.yaml")])
    assert repeat_path.main() == 0
    batch = next((tmp_path / "batches").iterdir())
    report = json.loads((batch / "batch_result.json").read_text())
    assert report["completed_runs"] == 2
    assert report["reference_result"] is None
    assert [Path(run["reference_result"]).name for run in report["runs"]] == [
        "reference_1.json", "reference_2.json"]
    assert "each run's newly planned" in report["aggregate_path_error_mm"]["definition"]
    assert confirmations == [True, False]


def test_resume_rechecks_each_cycles_saved_preview(tmp_path, monkeypatch):
    batch = tmp_path / "batch"
    result_path = batch / "runs" / "one" / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps({"status": "SUCCEEDED"}))
    reference = batch / "references" / "one" / "result.json"
    reference.parent.mkdir(parents=True)
    reference.write_text(json.dumps({"reference_path_sha256": "path1"}))
    params, executor, preview_params = [tmp_path / name for name in
                                         ("execution.yaml", "execute.py", "preview.yaml")]
    for path in (params, executor, preview_params):
        path.write_text(path.name)
    core = {"run_index": 1, "result_file": str(result_path),
            "path_error_mm": {"p95_abs": 0.02, "unique_tf_sample_count": 2},
            "tf_cruise_speed_median_mm_s": 2.6,
            "tf_cruise_speed_error_p95_mm_s": 0.01}
    saved = {**core, "reference_result": str(reference), "reference_path_sha256": "path1"}
    report = {"schema_version": 1, "status": "FAILED", "requested_runs": 2,
              "completed_runs": 1, "attempted_runs": 2,
              "expected_tcp_speed_mm_s": 2.6, "reference_result": None,
              "execution_params_file": str(params), "execution_params_sha256": file_sha256(params),
              "executor_sha256": file_sha256(executor), "first_run_requires_enter": True,
              "restart_stack_each_run": True, "restart_use_rviz": False,
              "refresh_reference_each_run": True,
              "preview_params_file": str(preview_params),
              "preview_params_sha256": file_sha256(preview_params),
              "preview_inputs": {"csv_sha256": "same"}, "runs": [saved],
              "aggregate_path_error_mm": summarize([0.01, 0.02], [saved], "per_cycle")}
    report_file = batch / "batch_result.json"
    report_file.write_text(json.dumps(report))
    geometry = (np.zeros((4, 3)), np.zeros((2, 3)), 1, 2, np.zeros((3, 3)))
    monkeypatch.setattr(repeat_path, "resolve_reference",
                        lambda *_args: (reference, *geometry))
    monkeypatch.setattr(repeat_path, "preview_inputs", lambda _path: {"csv_sha256": "same"})
    monkeypatch.setattr(repeat_path, "measured_run", lambda *_args: (core, [0.01, 0.02]))
    settings = {"repeat_count": 2, "expected_tcp_speed_mm_s": 2.6,
                "wait_for_enter_first": True, "restart_stack_each_run": True,
                "restart_use_rviz": False, "refresh_reference_each_run": True}
    loaded, errors = load_batch_for_resume(
        report_file, settings, None, params, executor, None, preview_params)
    assert loaded["completed_runs"] == 1
    assert errors == [0.01, 0.02]
    reference.write_text(json.dumps({"reference_path_sha256": "changed"}))
    with pytest.raises(ValueError, match="reference or preview input changed"):
        load_batch_for_resume(report_file, settings, None, params, executor, None, preview_params)
