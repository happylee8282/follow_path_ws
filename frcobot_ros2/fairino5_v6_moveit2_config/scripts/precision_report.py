#!/usr/bin/env python3
"""Control precision of all finished bonding runs: actual TCP vs the CSV path, per path and setup.

Every SUCCEEDED, non check_only run with tracking samples is re-analysed with
path_error_report (actual TCP = FK of /joint_states with the run's saved robot model)
and grouped by identical setup: CSV file content, dispense speed, nozzle TCP (x, y, z)
and per-label tcp_z_mm overrides. For each group:
  accuracy      distance / height (CSV normal) / lateral of the actual TCP from the CSV
                stroke, pooled over the group's runs, plus start/end stop errors;
  repeatability path RT (ISO 9283 style) and start point RP when the group has >= 2 runs;
  situations    error at stroke start (first 1 s), end (last 0.3 s) and in the middle by
                CSV corner radius.
Runs without a saved robot model (before 2026-10-21 08:00) are reported as legacy:
their actual TCP may come from the 20 Hz TF and their stops were not yet exact.

  precision_report.py [--tag NAME]
Writes execution_runs/precision_reports/<time>[_tag]/ (summary.md, groups.csv,
labels.csv, situations.csv, runs.csv).
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from path_error_report import RUNS_DIR, analyze_run, bundle_csv, csv_rows  # noqa: E402
from path_repeatability import repeatability  # noqa: E402


def stats(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {"n": 0}
    a = np.abs(v)
    return {"n": int(len(v)), "mean": float(v.mean()), "p50_abs": float(np.percentile(a, 50)),
            "p95_abs": float(np.percentile(a, 95)), "p99_abs": float(np.percentile(a, 99)),
            "max_abs": float(a.max())}


def tcp_of(run_dir):
    path = run_dir / "robot_description.urdf"
    if not path.is_file():
        return None
    origin = ET.fromstring(path.read_text()).find("joint[@name='nozzle_mount_to_tcp']/origin")
    return tuple(round(float(v) * 1000.0, 3) for v in origin.get("xyz").split())


def finished_runs():
    runs = []
    for result in sorted(RUNS_DIR.glob("*/result.json")):
        try:
            report = json.loads(result.read_text())
            bundle = json.loads(Path(report["preview_result"]).read_text())
        except (OSError, ValueError, KeyError):
            continue
        if (report.get("check_only") or report.get("status") != "SUCCEEDED"
                or not (result.parent / "tracking_samples.csv").is_file()):
            continue
        csv_file = bundle["csv_file"]
        name = csv_file.split("path_div/")[-1]
        speeds = sorted({p["work_speed_mm_s"] for p in bundle["speed_profile"]["label_profiles"]})
        overrides = {r["id"]: r.get("tcp_z_mm") for r in bundle.get("label_config_files", [])
                     if r.get("tcp_z_mm") is not None}
        runs.append({"run_dir": result.parent, "report": report, "bundle": bundle,
                     "bundle_dir": Path(report["preview_result"]).parent, "path": name,
                     "csv_sha": bundle["csv_sha256"][:8], "speed": "/".join(f"{s:g}" for s in speeds),
                     "tcp": tcp_of(result.parent), "overrides": overrides})
    return runs


def corner_radius_mm(points):
    """Smallest CSV corner radius (mm) within 1 mm of every vertex of a stroke polyline (mm)."""
    seg = np.diff(points, axis=0)
    length = np.linalg.norm(seg, axis=1)
    tangent = seg / np.maximum(length, 1e-9)[:, None]
    turn = np.r_[0.0, np.arccos(np.clip(np.sum(tangent[:-1] * tangent[1:], axis=1), -1, 1)), 0.0]
    span = np.r_[length[0], 0.5 * (length[:-1] + length[1:]), length[-1]]
    radius = span / np.maximum(turn, 1e-9)
    arc = np.r_[0.0, np.cumsum(length)]
    return arc, np.array([radius[np.abs(arc - s) <= 1.0].min() for s in arc])


def situations(group_runs):
    """Error classes of all samples of a group: stroke start/end and corner radius."""
    out = {"start 0-1 s": [], "end last 0.3 s": [], "middle R<3 mm": [], "middle R 3-10 mm": [],
           "middle R>=10 mm": []}
    for run in group_runs:
        rows = list(csv.DictReader(open(run["run_dir"] / "path_error_samples.csv", encoding="utf-8")))
        if not rows:
            continue
        source = csv_rows(bundle_csv(run["bundle"]), run["bundle"]["selected_labels"])
        by_label = {}
        for r in rows:
            by_label.setdefault(int(r["label"]), []).append(r)
        for label, samples in by_label.items():
            pts = np.array([[float(r[k]) for k in "xyz"] for r in source
                            if int(r["label"]) == label and r["dispense"] == "1"])
            if len(pts) < 3:
                continue
            arc, radius = corner_radius_mm(pts)
            t0, t1 = float(samples[0]["sample_time"]), float(samples[-1]["sample_time"])
            for r in samples:
                t, e = float(r["sample_time"]), float(r["error_mm"])
                if t - t0 < 1.0:
                    out["start 0-1 s"].append(e)
                elif t1 - t < 0.3:
                    out["end last 0.3 s"].append(e)
                else:
                    rad = float(np.interp(float(r["s_mm"]), arc, radius))
                    key = "middle R<3 mm" if rad < 3 else "middle R 3-10 mm" if rad < 10 else "middle R>=10 mm"
                    out[key].append(e)
    return out


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)
    runs = finished_runs()
    run_rows, analysed = [], []
    for run in runs:
        try:
            summary = analyze_run(run["run_dir"], run["report"])
        except (OSError, KeyError, ValueError, IndexError) as error:
            print(f"{run['run_dir'].name}: skipped ({error})", file=sys.stderr)
            continue
        if not summary["overall"]["error"]["n"]:
            continue
        run["summary"] = summary
        analysed.append(run)
        o = summary["overall"]
        stops = [v for item in summary["per_label"]
                 for v in (item["start_stop_error_mm"], item["end_stop_error_mm"]) if v is not None]
        run_rows.append({"run": run["run_dir"].name, "path": run["path"], "csv_sha": run["csv_sha"],
                         "speed_mm_s": run["speed"], "tcp_xyz_mm": run["tcp"] or "legacy",
                         "label_tcp_z_overrides": json.dumps(run["overrides"]) if run["overrides"] else "",
                         "samples": o["error"]["n"], "error_mean": o["error"].get("mean"),
                         "error_p95": o["error"].get("p95_abs"), "error_max": o["error"].get("max_abs"),
                         "height_mean": o["height"].get("mean"), "height_p95": o["height"].get("p95_abs"),
                         "lateral_p95": o["lateral"].get("p95_abs"),
                         "stop_error_max": max(stops) if stops else None,
                         "actual_source": summary["actual_source"]})
    groups = {}
    for run in analysed:
        key = (run["path"], run["csv_sha"], run["speed"], run["tcp"],
               hashlib.sha1(json.dumps(run["overrides"], sort_keys=True).encode()).hexdigest()[:6]
               if run["overrides"] else "")
        groups.setdefault(key, []).append(run)
    group_rows, label_rows, situation_rows = [], [], []
    for (path, sha, speed, tcp, override), members in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[1][0]["run_dir"].name)):
        samples = []
        for run in members:
            samples += list(csv.DictReader(open(run["run_dir"] / "path_error_samples.csv", encoding="utf-8")))
        err = stats(float(r["error_mm"]) for r in samples)
        hgt = stats(float(r["height_mm"]) for r in samples)
        lat = stats(float(r["lateral_mm"]) for r in samples)
        stops = [v for run in members for item in run["summary"]["per_label"]
                 for v in (item["start_stop_error_mm"], item["end_stop_error_mm"]) if v is not None]
        row = {"path": path, "csv_sha": sha, "speed_mm_s": speed, "tcp_xyz_mm": tcp or "legacy",
               "label_tcp_z": "yes" if override else "", "runs": len(members),
               "first_run": members[0]["run_dir"].name[:15], "last_run": members[-1]["run_dir"].name[:15],
               "samples": err["n"], "error_mean": err.get("mean"), "error_p50": err.get("p50_abs"),
               "error_p95": err.get("p95_abs"), "error_p99": err.get("p99_abs"), "error_max": err.get("max_abs"),
               "height_mean": hgt.get("mean"), "height_p95": hgt.get("p95_abs"), "height_max": hgt.get("max_abs"),
               "lateral_p95": lat.get("p95_abs"), "lateral_max": lat.get("max_abs"),
               "stop_error_mean": float(np.mean(stops)) if stops else None,
               "stop_error_max": float(np.max(stops)) if stops else None,
               "rt_mm": None, "spread_p95": None, "start_rp_mm": None}
        if len(members) >= 2 and tcp is not None:
            try:
                _, pooled = repeatability(0, [m["run_dir"] for m in members], members[0]["bundle"])
                row.update(rt_mm=pooled["rt_mm"], spread_p95=pooled["spread_p95_mm"],
                           start_rp_mm=pooled["start_rp_mm"])
            except (ValueError, KeyError, IndexError) as error:
                print(f"{path}: repeatability skipped ({error})", file=sys.stderr)
        group_rows.append(row)
        if tcp is not None:
            for name, values in situations(members).items():
                s = stats(values)
                situation_rows.append({"path": path, "speed_mm_s": speed, "tcp_xyz_mm": tcp, "situation": name,
                                       "samples": s["n"], "error_p50": s.get("p50_abs"),
                                       "error_p95": s.get("p95_abs"), "error_max": s.get("max_abs")})
            per = {}
            for run in members:
                for item in run["summary"]["per_label"]:
                    per.setdefault(item["label"], []).append(item)
            for label, items in sorted(per.items()):
                label_rows.append({
                    "path": path, "speed_mm_s": speed, "tcp_xyz_mm": tcp, "label": label, "runs": len(items),
                    "stroke_mm": items[0]["stroke_mm"],
                    "error_mean": float(np.mean([i["error"]["mean"] for i in items if i["error"]["n"]] or [np.nan])),
                    "error_p95_worst": max((i["error"]["p95_abs"] for i in items if i["error"]["n"]), default=None),
                    "error_max": max((i["error"]["max_abs"] for i in items if i["error"]["n"]), default=None),
                    "height_mean": float(np.mean([i["height"]["mean"] for i in items if i["height"]["n"]] or [np.nan])),
                    "stop_error_max": max((v for i in items for v in (i["start_stop_error_mm"], i["end_stop_error_mm"])
                                           if v is not None), default=None)})
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + (f"_{args.tag}" if args.tag else "")
    folder = RUNS_DIR / "precision_reports" / name
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "groups.csv", group_rows)
    write_csv(folder / "labels.csv", label_rows)
    write_csv(folder / "situations.csv", situation_rows)
    write_csv(folder / "runs.csv", run_rows)
    lines = ["# 제어 정밀도: CSV 좌표 대비 실제 TCP (도포 구간)", "",
             "실제 TCP = 실행별 저장 모델로 계산한 /joint_states FK(50 Hz). legacy = 모델 미저장(10/21 오전 이전, TF·멈춤점 버그 시기).",
             "오차 = 실제 TCP와 CSV 경로의 거리(mm). 높이 = CSV 법선 방향(+ 표면 위). RT = 경로 반복 정밀도(평균+3σ).", "",
             "| path | 속도 | TCP x,y,z | 실행 | 오차 평균 | p50 | p95 | p99 | 최대 | 높이 평균 | 높이 p95 | 횡 p95 | 정지점 최대 | RT | 시작점 RP |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in group_rows:
        tcp = r["tcp_xyz_mm"] if r["tcp_xyz_mm"] == "legacy" else ",".join(f"{v:g}" for v in r["tcp_xyz_mm"])
        lines.append(f"| {r['path']}{' *' if r['label_tcp_z'] else ''} | {r['speed_mm_s']} | {tcp} | {r['runs']} | "
                     f"{fmt(r['error_mean'])} | {fmt(r['error_p50'])} | {fmt(r['error_p95'])} | {fmt(r['error_p99'])} | "
                     f"{fmt(r['error_max'])} | {fmt(r['height_mean'])} | {fmt(r['height_p95'])} | {fmt(r['lateral_p95'])} | "
                     f"{fmt(r['stop_error_max'])} | {fmt(r['rt_mm'])} | {fmt(r['start_rp_mm'])} |")
    lines += ["", "* = label별 tcp_z_mm 적용", ""]
    (folder / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"(저장: {folder})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
