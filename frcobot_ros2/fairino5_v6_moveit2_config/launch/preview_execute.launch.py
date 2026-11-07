"""Preview selected labels, then check or execute the fresh bundle in one launch.

Runs preview_path.launch.py (exit_after_plan, no label stepping). When it ends
PLANNED with an execution bundle, starts execute_path.launch.py on exactly that
bundle. check_only defaults to true here; pass check_only:=false to move.

With reuse_preview:=true (default) the preview is skipped when an earlier bundle was
planned from identical inputs: preview settings and overrides, CSV, label YAML files,
robot/URDF config and preview code. execute_path still re-verifies that bundle
(file hashes, robot model, case obstacle, current pose) before it moves.

The YAML paths (src/frcobot_ros2/..., captures/...) are relative to the workspace
root, so both nodes run from it whatever directory the launch was started in.
"""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, LogInfo, OpaqueFunction, RegisterEventHandler,
                            SetEnvironmentVariable, SetLaunchConfiguration)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
import yaml

SHARE = Path(get_package_share_directory("fairino5_v6_moveit2_config"))
# <workspace>/install/<package>/share/<package>
WORKSPACE = SHARE.parents[3]
# execute_path arguments forwarded unchanged when given.
EXECUTE_ARGS = ("wait_for_enter_at_path_start", "wait_for_enter_each_label", "dispense_enabled",
                "dispense_with_mock", "dispense_on_dwell_sec", "dispense_off_dwell_sec",
                "approach_scale", "use_init_set", "init_set_file", "validation_mode",
                "minimal_service_interval_sec", "reuse_validation")


def load_launch(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), SHARE / "launch" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREVIEW = load_launch("preview_path.launch.py")
EXECUTE = load_launch("execute_path.launch.py")


def preview_output_dir(context):
    """The preview's output_dir as preview_path.py resolves it (override, else YAML, relative to cwd)."""
    value = LaunchConfiguration("output_dir").perform(context)
    if not value:
        path = Path(LaunchConfiguration("preview_params_file").perform(context)).expanduser()
        value = yaml.safe_load(path.read_text())["preview_path"]["ros__parameters"]["output_dir"]
    return Path(value).expanduser().absolute()


def fresh_bundle(output_dir, started):
    """Return the execution bundle result.json written by this launch's preview run."""
    latest = output_dir / "latest.json"
    if not latest.is_file() or latest.stat().st_mtime < started:
        raise RuntimeError(f"Preview wrote no new {latest}")
    report_path = Path(json.loads(latest.read_text())["result_file"])
    report = json.loads(report_path.read_text())
    if report.get("status") != "PLANNED":
        raise RuntimeError(f"Preview status is {report.get('status')}: {report.get('detail')}")
    if not report.get("execution_bundle_requested") or not report.get("reference_dir"):
        raise RuntimeError("Preview made no execution bundle; use id_real:=N-M or id:=all")
    bundle = Path(report["reference_dir"]) / "result.json"
    if not bundle.is_file():
        raise RuntimeError(f"Execution bundle is missing: {bundle}")
    return bundle


LIB = SHARE.parents[1] / "lib" / "fairino5_v6_moveit2_config"
# Installed modules whose code shapes the preview bundle.
PREVIEW_CODE = ("preview_path.py", "path_trajectory.py", "path_preview_data.py",
                "path_preview_orientation.py", "chain_fk.py", "label_path_config.py",
                "joint_corridor.py", "capture_start.py", "case_obstacle.py")
# Config files that only execute_path reads; editing them must not force a new preview.
EXECUTE_ONLY_CONFIG = ("path_execution.yaml", "init_set.yaml")


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preview_inputs(context):
    """Everything the preview bundle depends on, as {overrides, files: {path: sha256}}."""
    params = Path(LaunchConfiguration("preview_params_file").perform(context)).expanduser().resolve()
    settings = yaml.safe_load(params.read_text())["preview_path"]["ros__parameters"]
    overrides = {name: LaunchConfiguration(name).perform(context) for name in PREVIEW.OVERRIDES}
    overrides = {name: value for name, value in overrides.items() if value}

    def value(name):
        return str(overrides.get(name, settings.get(name, "")))

    files = [params, Path(value("csv_file"))]
    if value("start_pose_file"):
        files.append(Path(value("start_pose_file")))
    files += sorted((Path(value("label_path_dir")) / "yaml_file").glob("*.yaml"))
    files += sorted(path for path in (SHARE / "urdf").rglob("*") if path.is_file())
    files += sorted(path for path in (SHARE / "config").rglob("*")
                    if path.is_file() and path.name not in EXECUTE_ONLY_CONFIG)
    files += [LIB / name for name in PREVIEW_CODE]
    return {"overrides": overrides,
            "files": {str(path.absolute()): file_digest(path) for path in files}}


def inputs_key(inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def reference_root(context):
    value = LaunchConfiguration("reference_dir").perform(context)
    if not value:
        path = Path(LaunchConfiguration("preview_params_file").perform(context)).expanduser()
        value = yaml.safe_load(path.read_text())["preview_path"]["ros__parameters"]["reference_dir"]
    return Path(value).expanduser().absolute()


def reusable_bundle(root, key):
    """Newest PLANNED bundle (planned with the case obstacle) whose preview_inputs.json carries this key."""
    markers = sorted(root.glob("*/preview_inputs.json"), key=lambda path: path.stat().st_mtime,
                     reverse=True)
    for marker in markers:
        try:
            if json.loads(marker.read_text()).get("key") != key:
                continue
            bundle = marker.parent / "result.json"
            report = json.loads(bundle.read_text())
            # A bundle planned without the case obstacle is never reused.
            if report.get("status") == "PLANNED" and report.get("case_obstacle_sha256"):
                return bundle
        except (OSError, ValueError):
            continue
    return None


def start_execute(context, output_dir, started, inputs=None):
    try:
        bundle = fresh_bundle(output_dir, started)
        if inputs is not None:
            (bundle.parent / "preview_inputs.json").write_text(json.dumps(
                {"key": inputs_key(inputs), "inputs": inputs}, indent=2, sort_keys=True) + "\n")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        return [LogInfo(msg=f"[preview_execute] Not executing: {error}")]
    return execute_actions(bundle)


def execute_actions(bundle):
    actions = [LogInfo(msg=f"[preview_execute] preview_result:={bundle}"),
               SetLaunchConfiguration("params_file", LaunchConfiguration("execution_params_file")),
               SetLaunchConfiguration("preview_result", str(bundle)),
               SetLaunchConfiguration("output_dir", LaunchConfiguration("execute_output_dir"))]
    return actions + [OpaqueFunction(function=EXECUTE.launch_executor)]


PATH_DIV = "src/frcobot_ros2/fairino5_v6_moveit2_config/path_div"


def part_selections(part):
    """CSV, label YAML folder and preview output folder of part:=N or part:=test."""
    if part == "test":
        # Dispense test line on the aluminium plate (path_div/dispense_test_path.csv).
        return {"csv_file": f"{PATH_DIV}/dispense_test_path.csv",
                "label_path_dir": f"{PATH_DIV}/dispense_test_path",
                "output_dir": "captures/path_preview_test"}
    if not part.isdigit():
        raise RuntimeError(f"part must be a number or test, got {part!r}")
    # 2026-11-03 aiglass_ws(보정 대시보드 승인 기준): 1030 → 1103 (11-02·03 현장 조정 경로, 이전 파일 path_div/before_1103_20261103/)
    return {"csv_file": f"{PATH_DIV}/bonding_path1103/path{part}.csv",
            "label_path_dir": f"{PATH_DIV}/part{part}_path",
            "output_dir": f"captures/path_preview_part{part}"}


def select_part(context):
    """part:=N picks bonding_path1103/pathN.csv, path_div/partN_path labels and captures/path_preview_partN;
    part:=test picks path_div/dispense_test_path.csv with path_div/dispense_test_path labels."""
    part = LaunchConfiguration("part").perform(context).strip()
    if not part:
        return
    selections = part_selections(part)
    if not (WORKSPACE / selections["csv_file"]).is_file():
        raise RuntimeError(f"No CSV for part {part}: {selections['csv_file']}")
    if not (WORKSPACE / selections["label_path_dir"] / "yaml_file").is_dir():
        raise RuntimeError(f"No label YAML folder for part {part}: {selections['label_path_dir']}/yaml_file")
    for name, value in selections.items():
        if not LaunchConfiguration(name).perform(context):
            context.launch_configurations[name] = value
    if not LaunchConfiguration("id_real").perform(context) and not LaunchConfiguration("id").perform(context):
        # Default: every label of this part, as one execution bundle.
        context.launch_configurations["id_real"] = part_labels(WORKSPACE / selections["csv_file"])


def part_labels(csv_file):
    with open(csv_file, encoding="utf-8") as stream:
        labels = sorted({int(row["label"]) for row in csv.DictReader(
            line for line in stream if not line.startswith("#"))})
    if labels != list(range(labels[0], labels[-1] + 1)):
        # 2026-10-30: path1 drops labels 3, 9, 15 from the CSV (same as aiglass_ws); a range selector
        # cannot express the gaps, so select every label in the CSV.
        return "all"
    return str(labels[0]) if len(labels) == 1 else f"{labels[0]}-{labels[-1]}"


def start_preview(context):
    if not (WORKSPACE / "src/frcobot_ros2/fairino5_v6_moveit2_config").is_dir():
        raise RuntimeError(f"Workspace root not found from {SHARE}")
    # Child processes inherit this cwd, so relative YAML paths resolve inside the workspace.
    os.chdir(WORKSPACE)
    select_part(context)
    started = time.time()
    output_dir = preview_output_dir(context)
    context.launch_configurations["params_file"] = LaunchConfiguration(
        "preview_params_file").perform(context)
    context.launch_configurations["exit_after_plan"] = "true"
    context.launch_configurations["step_between_labels"] = "false"
    inputs = preview_inputs(context)
    if LaunchConfiguration("reuse_preview").perform(context).lower() == "true":
        bundle = reusable_bundle(reference_root(context), inputs_key(inputs))
        if bundle is not None:
            return [LogInfo(msg="[preview_execute] Inputs unchanged (CSV, label YAML, settings, "
                                "URDF, code); reusing the planned bundle without preview")
                    ] + execute_actions(bundle)
        actions = [LogInfo(msg="[preview_execute] No bundle planned from these inputs; running preview")]
    else:
        actions = [LogInfo(msg="[preview_execute] reuse_preview:=false; running preview")]
    preview = PREVIEW.launch_preview(context)[0]
    return actions + [preview, RegisterEventHandler(OnProcessExit(
        target_action=preview,
        on_exit=lambda event, ctx: (
            start_execute(ctx, output_dir, started, inputs) if event.returncode == 0 else
            [LogInfo(msg=f"[preview_execute] Preview failed (exit {event.returncode}); not executing")])))]


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        SetEnvironmentVariable("PYTHONNOUSERSITE", "1"),
        DeclareLaunchArgument("preview_params_file", default_value=str(SHARE / "config/path_preview.yaml")),
        DeclareLaunchArgument("execution_params_file", default_value=str(SHARE / "config/path_execution.yaml")),
        *[DeclareLaunchArgument(name, default_value="", description="Optional preview override")
          for name in PREVIEW.OVERRIDES],
        DeclareLaunchArgument("part", default_value="",
                              description="N: use bonding_path1103/pathN.csv with path_div/partN_path labels "
                                          "(test: path_div/dispense_test_path.csv); "
                                          "without id_real every label of that part is run"),
        DeclareLaunchArgument("reuse_preview", default_value="true", choices=["true", "false"],
                              description="true: skip preview when a bundle was planned from identical "
                                          "inputs; false: always plan again"),
        DeclareLaunchArgument("check_only", default_value="true",
                              description="true (default): validate only; false: execute the path"),
        DeclareLaunchArgument("execute_output_dir", default_value=""),
        *[DeclareLaunchArgument(name, default_value="", description="Optional execute_path override")
          for name in EXECUTE_ARGS],
        OpaqueFunction(function=start_preview),
    ])
