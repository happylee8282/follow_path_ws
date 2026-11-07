#!/usr/bin/env python3
"""Compare the executed TCP with the CSV dispensing path and report the error per label.

For every tracking sample inside a label's dispense window (start -> end), the
measured TCP (TF of base_link -> fr5_tool_tcp, i.e. FK of the joint encoders) is
projected onto that label's CSV polyline. The error vector is split into
  height  = along the CSV surface normal (+ means above the surface),
  lateral = across the path in the surface plane (+ means left of travel),
and the same is done for the planned TCP at that instant, which separates
planning error (planned vs CSV) from tracking error (actual vs CSV).

The actual TCP is FK of the recorded /joint_states (50 Hz) when the robot model is
available (robot_description.urdf saved by execute, else the installed xacro, checked
against the planned samples); otherwise the TF sample, which robot_state_publisher
only refreshes about every 50 ms.

Usage:
  path_error_report.py RUN_DIR [RUN_DIR ...]      # execution_runs/<run> folders
  path_error_report.py --parts 1-5                # latest finished run of each part
Each run folder gets path_error_samples.csv and path_error_summary.{json,md}.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import subprocess

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chain_fk import ChainFK  # noqa: E402

# This package's src dir (installed scripts are symlinks into src with --symlink-install), so a copied
# workspace reads and writes its own path_div instead of ~/unicon.
PACKAGE_SRC = Path(__file__).resolve().parents[1]
RUNS_DIR = PACKAGE_SRC / "path_div/fin_json/execution_runs"
FINISHED = ("SUCCEEDED", "FAILED", "INTERRUPTED", "ABORTED")


def bundle_csv(bundle):
    """The path CSV a bundle was planned from: its csv_file, or (after that file was edited or
    replaced) any CSV under path_div with the bundle's recorded csv_sha256."""
    import hashlib
    path = Path(bundle["csv_file"])
    want = bundle.get("csv_sha256")
    if not want or (path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == want):
        return path
    for candidate in sorted(PACKAGE_SRC.glob("path_div/**/*.csv")):
        if hashlib.sha256(candidate.read_bytes()).hexdigest() == want:
            return candidate
    raise ValueError(f"{path} changed since the run and no copy with its sha256 is left in path_div")


def csv_rows(path, labels):
    """AIglass CSV rows (comments skipped) of the selected labels, in file order."""
    with open(path, encoding="utf-8") as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    return [row for row in rows if int(row["label"]) in set(labels)]


def project(point, polyline):
    """Nearest point on a polyline: (segment index, fraction, closest point)."""
    starts, ends = polyline[:-1], polyline[1:]
    segment = ends - starts
    length2 = np.maximum(np.sum(segment * segment, axis=1), 1e-18)
    fraction = np.clip(np.sum((point - starts) * segment, axis=1) / length2, 0.0, 1.0)
    closest = starts + fraction[:, None] * segment
    index = int(np.argmin(np.linalg.norm(closest - point, axis=1)))
    return index, float(fraction[index]), closest[index]


def decompose(point, polyline, normals, arc):
    """(distance, height, lateral, s) of point against the polyline, in mm."""
    index, fraction, closest = project(point, polyline)
    tangent = polyline[index + 1] - polyline[index]
    tangent /= max(np.linalg.norm(tangent), 1e-12)
    normal = normals[index] * (1.0 - fraction) + normals[index + 1] * fraction
    normal -= np.dot(normal, tangent) * tangent
    normal /= max(np.linalg.norm(normal), 1e-12)
    side = np.cross(normal, tangent)
    error = point - closest
    s = arc[index] + fraction * (arc[index + 1] - arc[index])
    return (float(np.linalg.norm(error) * 1000.0), float(np.dot(error, normal) * 1000.0),
            float(np.dot(error, side) * 1000.0), float(s * 1000.0))


def stats(values):
    values = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "p95_abs": None, "max_abs": None}
    return {"n": int(len(values)), "mean": float(np.mean(values)),
            "p95_abs": float(np.percentile(np.abs(values), 95)),
            "max_abs": float(np.max(np.abs(values)))}


def wall(text):
    return datetime.fromisoformat(text).timestamp()


def dispense_intervals(report):
    """{label: (start, end)} wall-clock intervals in which each dispense segment ran.

    A segment starts when the previous one finished. Trajectory time cannot be used
    alone: while the controller waits for the goal tolerance at the end of an
    approach, its feedback time keeps advancing past the dispense start.
    """
    intervals = {}
    previous = wall(report["tracking_started_at_utc"]) if report.get("tracking_started_at_utc") else -math.inf
    for segment in report.get("segments", []):
        finished = wall(segment["finished_utc"])
        if segment.get("kind") == "dispense":
            intervals[segment["label"]] = (previous, finished)
        previous = finished
    return intervals


JOINTS = [f"j{i}" for i in range(1, 7)]


def installed_urdf():
    """Robot model of the installed package (same xacro mappings as demo_gripper)."""
    from ament_index_python.packages import get_package_share_directory
    share = Path(get_package_share_directory("fairino5_v6_moveit2_config"))
    return subprocess.run(
        ["xacro", str(share / "config/fairino5_v6_with_dispenser.urdf.xacro"), "use_mock_hardware:=true",
         "read_only:=true", "fallback_to_initial_positions:=false", "controller_ip:=0.0.0.0",
         f"initial_positions_file:={share / 'config/initial_positions_dispenser.yaml'}"],
        capture_output=True, text=True, check=True, timeout=60).stdout


def joint_fk(run_dir, bundle_dir, bundle):
    """(ChainFK, source text) whose FK reproduces the bundle's planned TCP knots, else (None, why)."""
    saved = run_dir / "robot_description.urdf"
    candidates = []
    if saved.is_file():
        candidates.append((saved.read_text(), "saved robot_description.urdf"))
    try:
        candidates.append((installed_urdf(), "installed URDF"))
    except (OSError, subprocess.SubprocessError, ImportError) as error:
        reason = f"installed URDF unavailable ({error})"
    else:
        reason = "no URDF reproduces the planned TCP"
    trajectory = json.loads((bundle_dir / "execution_trajectory.json").read_text())
    order = [trajectory["joint_names"].index(j) for j in JOINTS]
    joints = [[point["positions"][i] for i in order] for point in trajectory["points"][:300]]
    with open(bundle_dir / bundle["reference_tcp_file"], encoding="utf-8") as stream:
        planned = np.asarray([[float(r[f"{a}_m"]) for a in "xyz"] for r in csv.DictReader(stream)])[:len(joints)]
    for xml, source in candidates:
        chain = ChainFK(xml, "base_link", "fr5_tool_tcp", JOINTS)
        if float(np.max(np.linalg.norm(chain.positions(joints) - planned, axis=1))) < 1e-6:
            return chain, source
    return None, reason


def load_run(run_dir):
    run_dir = Path(run_dir)
    if run_dir.is_file():
        run_dir = run_dir.parent
    report = json.loads((run_dir / "result.json").read_text())
    return run_dir, report


def analyze_run(run_dir, report=None):
    """Write path_error_* files into run_dir and return the summary dict."""
    run_dir = Path(run_dir)
    if report is None:
        run_dir, report = load_run(run_dir)
    bundle_path = Path(report["preview_result"])
    bundle = json.loads(bundle_path.read_text())
    labels = bundle["selected_labels"]
    rows = csv_rows(bundle_csv(bundle), labels)
    with open(bundle_path.parent / bundle["reference_path_file"], encoding="utf-8") as stream:
        base = np.asarray([[float(r[f"base_{a}_m"]) for a in "xyz"] for r in csv.DictReader(stream)])
    if len(base) != len(rows):
        raise ValueError(f"path_base.csv has {len(base)} rows but the CSV selection has {len(rows)}")
    yaw = math.radians(float(bundle.get("effective_parameters", {}).get("csv_to_base_yaw_deg", 0.0)))
    turn = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]])
    normals = np.asarray([[float(r[k]) for k in ("nx", "ny", "nz")] for r in rows]) @ turn.T
    windows = report.get("dispense_windows") or bundle["speed_profile"]["dispense_windows"]
    strokes = {}
    for window in windows:
        index = [i for i, r in enumerate(rows) if int(r["label"]) == window["id"] and r["dispense"] == "1"]
        line = base[index]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        strokes[window["id"]] = {"window": window, "line": line, "normals": normals[index], "arc": arc}

    with open(run_dir / "tracking_samples.csv", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    intervals = dispense_intervals(report)
    chain, chain_source = joint_fk(run_dir, bundle_path.parent, bundle)
    out = []
    for sample in samples:
        try:
            t = float(sample["trajectory_time_sec"])
            when = wall(sample["sample_time_utc"])
            if chain is not None:
                actual = chain.positions([[float(sample[f"joint_state_{j}_rad"]) for j in JOINTS]])[0]
            else:
                actual = np.array([float(sample[f"tf_tcp_{a}_m"]) for a in "xyz"])
            planned = np.array([float(sample[f"reference_tcp_{a}_m"]) for a in "xyz"])
        except (KeyError, ValueError):
            continue
        for label, stroke in strokes.items():
            start, end = intervals.get(label, (math.inf, -math.inf))
            if start < when <= end:
                d, h, lat, s = decompose(actual, stroke["line"], stroke["normals"], stroke["arc"])
                # The planned TCP follows the controller feedback time, which can still be in
                # the approach for the first samples of a stroke; compare it only inside the window.
                window = stroke["window"]
                pd = ph = plat = None
                if window["on_time_sec"] <= t <= window["off_time_sec"]:
                    pd, ph, plat, _ = decompose(planned, stroke["line"], stroke["normals"], stroke["arc"])
                out.append({"label": label, "sample_time": when, "trajectory_time_sec": t, "s_mm": s,
                            "error_mm": d, "height_mm": h, "lateral_mm": lat,
                            "planned_error_mm": pd, "planned_height_mm": ph, "planned_lateral_mm": plat,
                            "time_lag_mm": float(sample.get("tf_tcp_error_mm") or "nan"),
                            "tcp_speed_mm_s": float(sample.get("tf_tcp_speed_mm_s") or "nan"),
                            "actual_x_m": actual[0], "actual_y_m": actual[1], "actual_z_m": actual[2]})
                break
    if out:
        with open(run_dir / "path_error_samples.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)

    stops = {}
    for segment in report.get("segments", []):
        verification = segment.get("boundary_verification")
        if isinstance(verification, dict) and "position_error_m" in verification:
            stops[segment["end_sample"]] = verification["position_error_m"] * 1000.0
    work_speed = {item["id"]: item["work_speed_mm_s"]
                  for item in bundle.get("speed_profile", {}).get("label_profiles", [])}
    per_label = []
    for label, stroke in strokes.items():
        rows_l = [r for r in out if r["label"] == label]
        window = stroke["window"]
        per_label.append({
            "label": label, "work_speed_mm_s": work_speed.get(label),
            "stroke_mm": float(stroke["arc"][-1] * 1000.0),
            "samples": len(rows_l),
            "error": stats(r["error_mm"] for r in rows_l),
            "height": stats(r["height_mm"] for r in rows_l),
            "lateral": stats(r["lateral_mm"] for r in rows_l),
            "planned_error": stats(r["planned_error_mm"] for r in rows_l),
            "start_stop_error_mm": stops.get(window["on_sample"]),
            "end_stop_error_mm": stops.get(window["off_sample"]),
        })
    summary = {
        "run_dir": str(run_dir), "status": report.get("status"), "csv_file": bundle["csv_file"],
        "labels": labels, "samples_in_strokes": len(out),
        "sample_period_sec": (float(np.median(np.diff([r["sample_time"] for r in out])))
                              if len(out) > 1 else None),
        "actual_source": (f"FK of /joint_states ({chain_source})" if chain is not None
                          else f"TF base_link->fr5_tool_tcp ({chain_source})"),
        "overall": {"error": stats(r["error_mm"] for r in out),
                    "height": stats(r["height_mm"] for r in out),
                    "lateral": stats(r["lateral_mm"] for r in out),
                    "planned_error": stats(r["planned_error_mm"] for r in out)},
        "per_label": per_label,
    }
    (run_dir / "path_error_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / "path_error_summary.md").write_text(markdown([summary]))
    return summary


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def markdown(summaries):
    lines = ["# CSV 경로 대비 TCP 오차 (도포 구간)", "",
             "실제 TCP = 관절 엔코더 값(/joint_states)의 FK. 높이 = CSV 법선 방향(+는 표면 위), 횡방향 = 진행 방향 기준 좌우.",
             "계획 = 계획 궤적 TCP와 CSV의 차이(계획 오차). 단위 mm.", ""]
    for summary in summaries:
        overall = summary["overall"]
        lines += [f"## {Path(summary['csv_file']).name} ({summary['status']})", "",
                  f"- 실행: `{summary['run_dir']}`",
                  f"- 도포 구간 샘플 {summary['samples_in_strokes']}개, 간격 "
                  f"{fmt(summary['sample_period_sec'], 3)} s, 실제 TCP: {summary['actual_source']}",
                  f"- 전체: 거리 평균 {fmt(overall['error']['mean'])} / p95 {fmt(overall['error']['p95_abs'])}"
                  f" / 최대 {fmt(overall['error']['max_abs'])}, 높이 평균 {fmt(overall['height']['mean'])}"
                  f" / p95 {fmt(overall['height']['p95_abs'])}, 횡방향 p95 {fmt(overall['lateral']['p95_abs'])},"
                  f" 계획 오차 최대 {fmt(overall['planned_error']['max_abs'])}", "",
                  "| label | 길이 | 샘플 | 거리 평균 | 거리 p95 | 거리 최대 | 높이 평균 | 높이 p95 | 횡 p95 "
                  "| 계획 최대 | 시작점 | 끝점 |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for item in summary["per_label"]:
            lines.append(
                f"| {item['label']} | {item['stroke_mm']:.1f} | {item['samples']} | "
                f"{fmt(item['error']['mean'])} | {fmt(item['error']['p95_abs'])} | "
                f"{fmt(item['error']['max_abs'])} | {fmt(item['height']['mean'])} | "
                f"{fmt(item['height']['p95_abs'])} | {fmt(item['lateral']['p95_abs'])} | "
                f"{fmt(item['planned_error']['max_abs'])} | {fmt(item['start_stop_error_mm'])} | "
                f"{fmt(item['end_stop_error_mm'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def latest_runs(parts):
    """Latest finished run (with tracking samples) per pathN.csv."""
    chosen = {}
    for result in sorted(RUNS_DIR.glob("*/result.json"), reverse=True):
        try:
            report = json.loads(result.read_text())
        except ValueError:
            continue
        if report.get("check_only") or report.get("status") not in FINISHED:
            continue
        if not (result.parent / "tracking_samples.csv").is_file():
            continue
        bundle = json.loads(Path(report["preview_result"]).read_text())
        name = Path(bundle["csv_file"]).stem
        for part in parts:
            if name == f"path{part}" and part not in chosen:
                chosen[part] = result.parent
    return [chosen[part] for part in parts if part in chosen]


def parse_parts(text):
    parts = []
    for piece in text.split(","):
        first, _, last = piece.partition("-")
        parts += list(range(int(first), int(last or first) + 1))
    return parts


LABEL_FIELDS = ["part", "csv_file", "run_dir", "status", "label", "work_speed_mm_s", "stroke_mm", "samples",
                "error_mean_mm", "error_p95_mm", "error_max_mm", "height_mean_mm", "height_p95_abs_mm",
                "height_max_abs_mm", "lateral_mean_mm", "lateral_p95_abs_mm", "lateral_max_abs_mm",
                "planned_error_max_mm", "start_stop_error_mm", "end_stop_error_mm"]


def label_rows(summary):
    part = Path(summary["csv_file"]).stem
    for item in summary["per_label"]:
        yield {"part": part, "csv_file": summary["csv_file"], "run_dir": summary["run_dir"],
               "status": summary["status"], "label": item["label"],
               "work_speed_mm_s": item.get("work_speed_mm_s"), "stroke_mm": round(item["stroke_mm"], 3),
               "samples": item["samples"],
               "error_mean_mm": item["error"]["mean"], "error_p95_mm": item["error"]["p95_abs"],
               "error_max_mm": item["error"]["max_abs"], "height_mean_mm": item["height"]["mean"],
               "height_p95_abs_mm": item["height"]["p95_abs"], "height_max_abs_mm": item["height"]["max_abs"],
               "lateral_mean_mm": item["lateral"]["mean"], "lateral_p95_abs_mm": item["lateral"]["p95_abs"],
               "lateral_max_abs_mm": item["lateral"]["max_abs"],
               "planned_error_max_mm": item["planned_error"]["max_abs"],
               "start_stop_error_mm": item["start_stop_error_mm"], "end_stop_error_mm": item["end_stop_error_mm"]}


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:  # BOM: opens cleanly in Excel
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export(summaries, folder):
    """One folder per report: summary.md, labels.csv (all parts) and partN_labels/samples.csv."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.md").write_text(markdown(summaries))
    every = []
    for summary in summaries:
        part = Path(summary["csv_file"]).stem
        rows = list(label_rows(summary))
        every += rows
        write_csv(folder / f"{part}_labels.csv", LABEL_FIELDS, rows)
        samples_file = Path(summary["run_dir"]) / "path_error_samples.csv"
        if samples_file.is_file():
            with open(samples_file, encoding="utf-8") as stream:
                samples = list(csv.DictReader(stream))
            for sample in samples:
                sample["part"] = part
            if samples:
                write_csv(folder / f"{part}_samples.csv", ["part"] + [k for k in samples[0] if k != "part"],
                          samples)
    write_csv(folder / "labels.csv", LABEL_FIELDS, every)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="execution_runs/<run> folders or their result.json")
    parser.add_argument("--parts", help="e.g. 1-5: use the latest finished run of each part")
    parser.add_argument("--tag", default="", help="suffix of the report folder name, e.g. 5mm_s")
    args = parser.parse_args(argv)
    runs = [Path(run) for run in args.runs]
    if args.parts:
        runs += latest_runs(parse_parts(args.parts))
    if not runs:
        parser.error("give run folders or --parts")
    summaries = []
    for run in runs:
        try:
            summaries.append(analyze_run(*load_run(run)))
        except (OSError, KeyError, ValueError) as error:
            print(f"{run}: skipped ({error})", file=sys.stderr)
    if not summaries:
        return 1
    text = markdown(summaries)
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + (f"_{args.tag}" if args.tag else "")
    folder = export(summaries, RUNS_DIR / "path_error_reports" / name)
    text += f"\n(CSV·요약 저장: {folder})\n"
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
