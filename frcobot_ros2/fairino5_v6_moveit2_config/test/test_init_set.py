"""No hardware: init_set rounding, file validation and approach planning order."""
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from execute_path import ExecutePath
from init_set import init_set_document, round_init_set
from init_set_save import check_corridor
from joint_corridor import parse_joint_corridor

JOINTS = [f"j{i}" for i in range(1, 7)]
# Robot pose read on 2026-10-20 11:35 (rad).
MEASURED = {"j1": -0.135689, "j2": -1.662163, "j3": 1.867401,
            "j4": -0.251953, "j5": 1.453378, "j6": -0.004374}
CORRIDOR = {"joint_corridor_enabled": True, "joint_corridor_apply_to_approach": True,
            "joint_corridor_names": ["j1", "j2", "j3"],
            "joint_corridor_min_rad": [-0.5, -1.74943, 1.300652],
            "joint_corridor_max_rad": [1.620655, -0.903241, 2.165689]}


def test_j1_rounds_to_90_and_others_to_10_degrees():
    degrees, radians = round_init_set(MEASURED)
    assert degrees == {"j1": 0, "j2": -100, "j3": 110, "j4": -10, "j5": 80, "j6": 0}
    assert radians["j3"] == pytest.approx(math.radians(110))


def test_ties_round_half_up():
    values = {j: 0.0 for j in JOINTS}
    values.update(j1=math.radians(45.0), j2=math.radians(5.0), j3=math.radians(-5.0))
    degrees, _ = round_init_set(values)
    assert (degrees["j1"], degrees["j2"], degrees["j3"]) == (90, 10, 0)


def test_document_keeps_measured_and_rounded_values():
    stamp = SimpleNamespace(sec=1, nanosec=2)
    data = init_set_document(MEASURED, stamp, SimpleNamespace(isoformat=lambda: "now"))
    assert data["kind"] == "fr5_init_set"
    assert data["measured_positions_deg"]["j2"] == pytest.approx(-95.235, abs=1e-3)
    assert data["joint_positions_deg"]["j2"] == -100


def test_corridor_check_accepts_inside_and_rejects_outside(tmp_path):
    params = tmp_path / "path_preview.yaml"
    params.write_text(yaml.safe_dump({"preview_path": {"ros__parameters": CORRIDOR}}))
    _, radians = round_init_set(MEASURED)
    assert "inside" in check_corridor(radians, params)
    radians["j1"] = math.radians(180)
    with pytest.raises(ValueError):
        check_corridor(radians, params)


def loader_state(path):
    return SimpleNamespace(value={"init_set_file": str(path)}.__getitem__, report={},
                           corridor=parse_joint_corridor(CORRIDOR),
                           checked_file=lambda p: Path(p).read_bytes())


def write_init_set(tmp_path, **changes):
    _, radians = round_init_set(MEASURED)
    data = {"kind": "fr5_init_set", "joint_positions_rad": radians, **changes}
    path = tmp_path / "init_set.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_loader_accepts_saved_init_set(tmp_path):
    path = write_init_set(tmp_path)
    loaded = ExecutePath.load_init_set(loader_state(path))
    assert loaded["j2"] == pytest.approx(math.radians(-100))


def test_loader_rejects_missing_wrong_kind_and_out_of_corridor(tmp_path):
    with pytest.raises(ValueError, match="init_set_save"):
        ExecutePath.load_init_set(loader_state(tmp_path / "missing.yaml"))
    with pytest.raises(ValueError, match="Invalid init_set"):
        ExecutePath.load_init_set(loader_state(write_init_set(tmp_path, kind="other")))
    _, radians = round_init_set(MEASURED)
    radians["j1"] = math.radians(180)
    with pytest.raises(ValueError):
        ExecutePath.load_init_set(loader_state(write_init_set(tmp_path, joint_positions_rad=radians)))


def test_check_plans_start_path_and_return_from_fixed_poses():
    calls = []
    start = [0.1 * i for i in range(6)]
    end = [0.2 * i for i in range(6)]
    init = {j: -0.01 * i for i, j in enumerate(JOINTS)}
    state = SimpleNamespace(
        report={}, init_set=init, get_logger=lambda: SimpleNamespace(info=lambda *_: None),
        trajectory=SimpleNamespace(joint_names=JOINTS, points=[
            SimpleNamespace(positions=start), SimpleNamespace(positions=end)]),
        move_joint_target=lambda target, stage, execute, explicit_start=None, **_: calls.append(
            (stage, execute, explicit_start)))
    ExecutePath.plan_approaches(state)
    assert [(stage, execute) for stage, execute, _ in calls] == [
        ("init_set_start", False), ("path_start", False), ("init_set_end", False)]
    assert calls[0][2] is None
    assert calls[1][2] == init
    assert calls[2][2] == dict(zip(JOINTS, end))
    assert state.report["approach_plans_checked"]


# --- /fr5/home service (init_set_home) ---------------------------------------
from concurrent.futures import Future
import threading

from init_set_home import HomeError, InitSetHome


def ready(value):
    future = Future()
    future.set_result(value)
    return future


def home_state(tmp_path, current, accepted=True, code=1):
    path = write_init_set(tmp_path)
    settings = {"init_set_file": str(path), "scale": 0.05,
                "arrival_tolerance_rad": 0.01, "state_max_age_sec": 0.5, "settle_sec": 0.0,
                "planning_time_sec": 1.0, "result_timeout_sec": 1.0}
    sent = []
    result = SimpleNamespace(status=4, result=SimpleNamespace(error_code=SimpleNamespace(val=code)))
    handle = SimpleNamespace(accepted=accepted, get_result_async=lambda: ready(result),
                             cancel_goal_async=lambda: None)
    state = SimpleNamespace(
        value=settings.__getitem__, sent=sent, current=lambda: dict(current),
        action=SimpleNamespace(wait_for_server=lambda timeout_sec: True,
                               send_goal_async=lambda goal: sent.append(goal) or ready(handle)),
        wait=InitSetHome.wait, require_execution=lambda: sent.append("checked"))
    state.goal = lambda target, execute: InitSetHome.goal(state, target, execute)
    return state


def test_home_plan_sends_plan_only_goal_without_corridor(tmp_path):
    _, target = round_init_set(MEASURED)
    current = dict(target, j5=target["j5"] + 0.05)
    state = home_state(tmp_path, current)
    result = InitSetHome.home(state, execute=False)
    assert result["status"] == "PLANNED"
    goal = state.sent[0]
    assert goal.planning_options.plan_only
    assert goal.request.path_constraints.joint_constraints == []
    assert {c.joint_name: c.position for c in goal.request.goal_constraints[0].joint_constraints} == target


def test_home_execute_checks_permission_then_verifies_arrival(tmp_path):
    _, target = round_init_set(MEASURED)
    readings = iter([dict(target, j5=target["j5"] + 0.05), dict(target)])
    state = home_state(tmp_path, {})
    state.current = lambda: next(readings)
    assert InitSetHome.home(state, execute=True)["status"] == "AT_INIT_SET"
    assert state.sent[0] == "checked" and not state.sent[1].planning_options.plan_only


def test_home_accepts_current_pose_outside_corridor_and_skips_when_already_there(tmp_path):
    _, target = round_init_set(MEASURED)
    # j1=170 deg is far outside the execute_path corridor; home still plans and moves.
    state = home_state(tmp_path, dict(target, j1=math.radians(170)))
    readings = iter([dict(target, j1=math.radians(170)), dict(target)])
    state.current = lambda: next(readings)
    assert InitSetHome.home(state, execute=True)["status"] == "AT_INIT_SET"
    assert state.sent[0] == "checked" and state.sent[1].request.path_constraints.joint_constraints == []
    state = home_state(tmp_path, dict(target))
    assert InitSetHome.home(state, execute=True)["status"] == "ALREADY_AT_INIT_SET"
    assert state.sent == []


def test_home_reports_moveit_failure_and_busy(tmp_path):
    _, target = round_init_set(MEASURED)
    state = home_state(tmp_path, dict(target, j5=target["j5"] + 0.05), code=-1)
    with pytest.raises(HomeError, match="MoveIt failed"):
        InitSetHome.home(state, execute=False)
    busy = SimpleNamespace(lock=threading.Lock(), get_logger=lambda: SimpleNamespace(info=lambda *_: None))
    busy.lock.acquire()
    response = InitSetHome.on_home(busy, SimpleNamespace(success=None, message=""), True)
    assert not response.success and "Busy" in response.message
