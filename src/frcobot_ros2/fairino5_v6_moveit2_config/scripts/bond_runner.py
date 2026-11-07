#!/usr/bin/env python3
"""Bonding runner: type a part number and press Enter to run that part's path.

  ros2 run fairino5_v6_moveit2_config bond_runner.py [name:=value ...]

Each entry N runs
  ros2 launch fairino5_v6_moveit2_config preview_execute.launch.py part:=N
      service_timeout_sec:=300.0 check_only:=false [name:=value ...]
in this terminal (preview is reused when its inputs are unchanged), then prints the
result and waits for the next entry. Anything typed while a part runs is discarded.
test + Enter runs the dispense test line (part:=test, path_div/dispense_test_path.csv).
h + Enter moves to the saved init_set (home) through MoveIt. q + Enter quits. Ctrl+C during a run stops that run (the robot launch stops the motion);
Ctrl+C at the prompt quits.
"""
import csv
import json
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import termios
import time

# This package's src dir (installed scripts are symlinks into src with --symlink-install), so a copied
# workspace runs its own path set and reads its own results instead of ~/unicon.
PACKAGE_SRC = Path(__file__).resolve().parents[1]
PATH_SET = PACKAGE_SRC / "path_div/bonding_path1103"   # 2026-11-03 aiglass_ws: 1030 → 1103
RUNS_DIR = PACKAGE_SRC / "path_div/fin_json/execution_runs"
TEST_CSV = PACKAGE_SRC / "path_div/dispense_test_path.csv"
DEFAULT_ARGS = ["service_timeout_sec:=300.0", "check_only:=false"]


def available_parts(path_set=PATH_SET):
    """{key: part number} for every pathN.csv with a one-digit N."""
    parts = {}
    for csv_file in sorted(path_set.glob("path*.csv")):
        match = re.fullmatch(r"path(\d)", csv_file.stem)
        if match:
            parts[match.group(1)] = int(match.group(1))
    return parts


def launch_command(part, extra_args):
    """ros2 launch command for one part; later name:=value arguments override earlier ones."""
    merged = {}
    for item in [f"part:={part}"] + DEFAULT_ARGS + list(extra_args):
        name, sep, _ = item.partition(":=")
        if not sep or not name:
            raise ValueError(f"Launch arguments must look like name:=value, got {item!r}")
        merged[name] = item
    return ["ros2", "launch", "fairino5_v6_moveit2_config", "preview_execute.launch.py"] + list(merged.values())


def label_count(part, path_set=PATH_SET):
    csv_file = TEST_CSV if part == "test" else path_set / f"path{part}.csv"
    with open(csv_file, encoding="utf-8") as stream:
        rows = csv.DictReader(line for line in stream if not line.startswith("#"))
        return len({row["label"] for row in rows})


def last_result(after):
    """(status, path error summary) of the newest execute result written after `after` (epoch s)."""
    latest = RUNS_DIR / "latest.json"
    try:
        if latest.stat().st_mtime < after:
            return None, None
        report = json.loads(Path(json.loads(latest.read_text())["result_file"]).read_text())
    except (OSError, ValueError, KeyError):
        return None, None
    return report.get("status"), report.get("path_error_overall_mm")


def read_entry(stream):
    """One line typed and confirmed with Enter; input typed before the prompt is discarded."""
    try:
        termios.tcflush(stream.fileno(), termios.TCIFLUSH)
    except (OSError, termios.error):
        pass
    while True:
        readable, _, _ = select.select([stream], [], [], 0.2)
        if readable:
            line = stream.readline()
            if line == "":
                raise EOFError("terminal closed")
            return line.strip()


def run_part(part, extra_args):
    started = time.time()
    command = launch_command(part, extra_args)
    print(f"\n=== part {part} ({label_count(part)} labels) 시작: {' '.join(command[2:])}\n", flush=True)
    # Ctrl+C reaches the launch through the terminal's process group.
    code = run_child(command)
    status, error = last_result(started)
    line = f"=== part {part} 종료: exit {code}, 실행 결과 {status or '없음(실행 전 중단)'}"
    if error and error.get("error", {}).get("n"):
        line += (f", CSV 대비 오차 평균 {error['error']['mean']:.3f} / p95 {error['error']['p95_abs']:.3f}"
                 f" / 최대 {error['error']['max_abs']:.3f} mm")
    print(line, flush=True)
    return code


WORKSPACE = PACKAGE_SRC.parents[2]  # <ws>/src/frcobot_ros2/<package>


def run_child(command, **kwargs):
    """Run a child in this terminal; Ctrl+C goes to it, the runner survives."""
    # A handler (not SIG_IGN): an ignored SIGINT would be inherited by the child.
    previous = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        return subprocess.call(command, **kwargs)
    finally:
        signal.signal(signal.SIGINT, previous)


def go_home():
    print("\n=== home(init_set)으로 이동", flush=True)
    # init_set_home resolves config/init_set.yaml relative to the workspace.
    code = run_child(["ros2", "run", "fairino5_v6_moveit2_config", "init_set_home", "--once"],
                     cwd=str(WORKSPACE))
    print(f"=== home 종료: {'완료' if code == 0 else f'실패(exit {code})'}", flush=True)
    return code


def main(argv=None):
    extra_args = list(sys.argv[1:] if argv is None else argv)
    launch_command(1, extra_args)  # validate the extra arguments once
    parts = available_parts()
    if not parts:
        print(f"No pathN.csv in {PATH_SET}", file=sys.stderr)
        return 1
    try:
        stream = open("/dev/tty", "r")
    except OSError:
        print("bond_runner needs an interactive terminal", file=sys.stderr)
        return 1
    keys = "/".join(parts)
    try:
        while True:
            print(f"\n[{keys}] 번호 + Enter = 해당 part 본딩, test + Enter = 토출 테스트 경로, "
                  f"h + Enter = home 이동, q + Enter = 종료"
                  + (f"  | 추가 인자: {' '.join(extra_args)}" if extra_args else ""), flush=True)
            try:
                entry = read_entry(stream)
            except (KeyboardInterrupt, EOFError):
                print("\n종료합니다.")
                return 0
            if entry in ("q", "Q"):
                print("종료합니다.")
                return 0
            if entry in ("h", "H"):
                go_home()
            elif entry.lower() == "test":
                if TEST_CSV.is_file():
                    run_part("test", extra_args)
                else:
                    print(f"토출 테스트 경로가 없습니다: {TEST_CSV}", flush=True)
            elif entry in parts:
                run_part(parts[entry], extra_args)
            elif entry:
                print(f"'{entry}'는 없는 번호입니다.", flush=True)
    finally:
        stream.close()


if __name__ == "__main__":
    sys.exit(main())
