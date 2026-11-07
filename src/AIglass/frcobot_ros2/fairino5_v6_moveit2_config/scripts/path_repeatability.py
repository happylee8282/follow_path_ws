#!/usr/bin/env python3
"""Accuracy against the CSV and run-to-run repeatability of repeated bonding runs.

Runs are grouped by their preview bundle (same CSV, same TCP/robot model, same plan);
only SUCCEEDED, non check_only runs with path_error_samples.csv are used.

Accuracy   : actual TCP vs CSV in the dispense strokes, pooled over the runs
             (distance, height along the CSV normal, lateral).
Repeatability (path, ISO 9283 style): every run's actual TCP is resampled on a common
             arc-length grid of each stroke; at each grid point the runs' positions
             are compared with their mean position. RT = mean + 3*std of those
             distances; also the per-point spread of height and lateral.
Repeatability (start point): actual TCP of each run while held at the dispense start.

  path_repeatability.py [--parts 1-5] [--min-runs 2] [--tag NAME]
Writes execution_runs/repeatability_reports/<time>[_tag]/ with summary.md,
parts.csv, labels.csv and runs.csv.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from path_error_report import RUNS_DIR, analyze_run, bundle_csv, csv_rows, load_run, parse_parts  # noqa: E402

GRID_MM = 0.2


def finished_runs(parts):
    """{(part, bundle): [run_dir, ...]} oldest first."""
    groups = {}
    for result in sorted(RUNS_DIR.glob("*/result.json")):
        try:
            report = json.loads(result.read_text())
            bundle = json.loads(Path(report["preview_result"]).read_text())
        except (OSError, ValueError, KeyError):
            continue
        if report.get("check_only") or report.get("status") != "SUCCEEDED":
            continue
        name = Path(bundle["csv_file"]).stem
        if not name.startswith("path") or int(name[4:]) not in parts:
            continue
        groups.setdefault((int(name[4:]), str(Path(report["preview_result"]).parent)), []).append(result.parent)
    return groups


def load_samples(run_dir):
    with open(run_dir / "path_error_samples.csv", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for row in rows:
        out.setdefault(int(row["label"]), []).append(row)
    return out


def resample(rows, grid):
    """Actual xyz (mm) of one run on the arc-length grid (mm), NaN outside its coverage."""
    s = np.array([float(r["s_mm"]) for r in rows])
    xyz = np.array([[float(r[f"actual_{a}_m"]) * 1000.0 for a in "xyz"] for r in rows])
    order = np.argsort(s, kind="stable")
    s, xyz = s[order], xyz[order]
    keep = np.r_[True, np.diff(s) > 1e-6]
    s, xyz = s[keep], xyz[keep]
    if len(s) < 2:
        return np.full((len(grid), 3), np.nan)
    out = np.column_stack([np.interp(grid, s, xyz[:, k]) for k in range(3)])
    out[(grid < s[0]) | (grid > s[-1])] = np.nan
    return out


def stroke_frame(part, label, grid, bundle):
    """CSV normal and lateral unit vectors of a stroke on the grid."""
    rows = csv_rows(bundle_csv(bundle), bundle["selected_labels"])
    index = [i for i, r in enumerate(rows) if int(r["label"]) == label and r["dispense"] == "1"]
    points = np.array([[float(rows[i][k]) for k in "xyz"] for i in index])
    normals = np.array([[float(rows[i][k]) for k in ("nx", "ny", "nz")] for i in index])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)[:, None]
    n = np.column_stack([np.interp(grid, arc, normals[:, k]) for k in range(3)])
    t = np.column_stack([np.interp(grid, arc, tangent[:, k]) for k in range(3)])
    n -= np.sum(n * t, axis=1)[:, None] * t
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    side = np.cross(n, t)
    return n, side, float(arc[-1])


def repeatability(part, runs, bundle):
    """Per-label and pooled repeatability of one bundle's runs."""
    samples = [load_samples(run) for run in runs]
    labels = sorted(set().union(*[set(s) for s in samples]))
    per_label, pooled_dist, pooled_h, pooled_lat, starts_all = [], [], [], [], []
    for label in labels:
        if not all(label in s for s in samples):
            continue
        n, side, length = stroke_frame(part, label, np.array([0.0]), bundle)
        grid = np.arange(0.0, length + 1e-9, GRID_MM)
        n, side, _ = stroke_frame(part, label, grid, bundle)
        stack = np.stack([resample(s[label], grid) for s in samples])  # runs x grid x 3
        valid = np.all(np.isfinite(stack[..., 0]), axis=0)
        if valid.sum() < 2:
            continue
        stack, n, side = stack[:, valid], n[valid], side[valid]
        mean = stack.mean(axis=0)
        offset = stack - mean
        dist = np.linalg.norm(offset, axis=2)                 # runs x points
        height = np.sum(offset * n[None], axis=2)
        lateral = np.sum(offset * side[None], axis=2)
        rt = dist.mean(axis=0) + 3.0 * dist.std(axis=0, ddof=1)
        starts = np.array([[float(s[label][0][f"actual_{a}_m"]) * 1000.0 for a in "xyz"] for s in samples])
        start_dist = np.linalg.norm(starts - starts.mean(axis=0), axis=1)
        starts_all.append(starts - starts.mean(axis=0))
        pooled_dist.append(dist.ravel())
        pooled_h.append(height.std(axis=0, ddof=1))
        pooled_lat.append(lateral.std(axis=0, ddof=1))
        per_label.append({
            "part": f"path{part}", "label": label, "runs": len(runs), "stroke_mm": round(length, 3),
            "grid_points": int(valid.sum()),
            "rt_mean_mm": float(rt.mean()), "rt_max_mm": float(rt.max()),
            "spread_p95_mm": float(np.percentile(dist, 95)), "spread_max_mm": float(dist.max()),
            "height_std_mean_mm": float(height.std(axis=0, ddof=1).mean()),
            "lateral_std_mean_mm": float(lateral.std(axis=0, ddof=1).mean()),
            "start_spread_max_mm": float(start_dist.max()),
        })
    dist = np.concatenate(pooled_dist) if pooled_dist else np.array([np.nan])
    starts = np.concatenate(starts_all) if starts_all else np.full((1, 3), np.nan)
    start_dist = np.linalg.norm(starts, axis=1)
    pooled = {
        "rt_mm": float(np.nanmean(dist) + 3.0 * np.nanstd(dist, ddof=1)) if len(dist) > 1 else None,
        "spread_mean_mm": float(np.nanmean(dist)), "spread_p95_mm": float(np.nanpercentile(dist, 95)),
        "spread_max_mm": float(np.nanmax(dist)),
        "height_std_mean_mm": float(np.mean(np.concatenate(pooled_h))) if pooled_h else None,
        "lateral_std_mean_mm": float(np.mean(np.concatenate(pooled_lat))) if pooled_lat else None,
        "start_rp_mm": float(start_dist.mean() + 3.0 * start_dist.std(ddof=1)) if len(start_dist) > 1 else None,
        "start_spread_max_mm": float(np.nanmax(start_dist)),
    }
    return per_label, pooled


def accuracy(runs):
    """Accuracy vs CSV pooled over runs, plus one row per run."""
    per_run, err, height, lateral = [], [], [], []
    for run in runs:
        summary = analyze_run(*load_run(run))
        with open(run / "path_error_samples.csv", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        e = np.array([float(r["error_mm"]) for r in rows])
        h = np.array([float(r["height_mm"]) for r in rows])
        lat = np.array([float(r["lateral_mm"]) for r in rows])
        err.append(e), height.append(h), lateral.append(lat)
        per_run.append({"run_dir": str(run), "samples": len(e), "error_mean_mm": float(e.mean()),
                        "error_p95_mm": float(np.percentile(e, 95)), "error_max_mm": float(e.max()),
                        "height_mean_mm": float(h.mean()), "height_p95_abs_mm": float(np.percentile(abs(h), 95)),
                        "lateral_p95_abs_mm": float(np.percentile(abs(lat), 95)),
                        "actual_source": summary["actual_source"]})
    e, h, lat = np.concatenate(err), np.concatenate(height), np.concatenate(lateral)
    return per_run, {"samples": int(len(e)), "error_mean_mm": float(e.mean()),
                     "error_p95_mm": float(np.percentile(e, 95)), "error_p99_mm": float(np.percentile(e, 99)),
                     "error_max_mm": float(e.max()), "height_mean_mm": float(h.mean()),
                     "height_p95_abs_mm": float(np.percentile(abs(h), 95)),
                     "lateral_p95_abs_mm": float(np.percentile(abs(lat), 95))}


def write_csv(path, rows):
    if not rows:
        return
    fields = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    return "-" if value is None or (isinstance(value, float) and not np.isfinite(value)) else f"{value:.3f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", default="1-5")
    parser.add_argument("--min-runs", type=int, default=2, help="runs needed for repeatability")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)
    groups = finished_runs(parse_parts(args.parts))
    # Newest bundle of each part (the current TCP model and plan).
    latest = {}
    for (part, bundle), runs in groups.items():
        if part not in latest or Path(bundle).name > Path(latest[part][0]).name:
            latest[part] = (bundle, runs)
    part_rows, label_rows, run_rows = [], [], []
    for part in sorted(latest):
        bundle_dir, runs = latest[part]
        bundle = json.loads((Path(bundle_dir) / "result.json").read_text())
        per_run, acc = accuracy(runs)
        for row in per_run:
            run_rows.append({"part": f"path{part}", "bundle": Path(bundle_dir).name, **row})
        row = {"part": f"path{part}", "bundle": Path(bundle_dir).name, "runs": len(runs),
               **{f"acc_{k}": v for k, v in acc.items()}}
        if len(runs) >= args.min_runs:
            per_label, pooled = repeatability(part, runs, bundle)
            label_rows += per_label
            row.update({f"rep_{k}": v for k, v in pooled.items()})
        part_rows.append(row)
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + (f"_{args.tag}" if args.tag else "")
    folder = RUNS_DIR / "repeatability_reports" / name
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "parts.csv", part_rows)
    write_csv(folder / "labels.csv", label_rows)
    write_csv(folder / "runs.csv", run_rows)
    lines = ["# 반복 실행: CSV 대비 정확도와 반복 정밀도", "",
             "실제 TCP = /joint_states FK. 정확도는 같은 묶음의 모든 실행을 합친 값, 단위 mm.",
             "반복 정밀도 RT = (각 위치에서 실행별 위치와 평균 위치의 거리) 평균 + 3σ (ISO 9283 방식).",
             "시작점 RP = 도포 시작점에서 정지했을 때 위치의 같은 지표.", "",
             "| part | 실행 수 | 오차 평균 | 오차 p95 | 오차 최대 | 높이 평균 | 높이 p95 | 횡 p95 "
             "| 경로 RT | 산포 p95 | 산포 최대 | 높이 σ | 횡 σ | 시작점 RP |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in part_rows:
        lines.append(
            f"| {row['part']} | {row['runs']} | {fmt(row['acc_error_mean_mm'])} | {fmt(row['acc_error_p95_mm'])} | "
            f"{fmt(row['acc_error_max_mm'])} | {fmt(row['acc_height_mean_mm'])} | {fmt(row['acc_height_p95_abs_mm'])} | "
            f"{fmt(row['acc_lateral_p95_abs_mm'])} | {fmt(row.get('rep_rt_mm'))} | {fmt(row.get('rep_spread_p95_mm'))} | "
            f"{fmt(row.get('rep_spread_max_mm'))} | {fmt(row.get('rep_height_std_mean_mm'))} | "
            f"{fmt(row.get('rep_lateral_std_mean_mm'))} | {fmt(row.get('rep_start_rp_mm'))} |")
    lines += ["", f"반복 정밀도는 실행이 {args.min_runs}번 이상인 part만 계산했다. label별 값은 labels.csv, 실행별 값은 runs.csv.", ""]
    (folder / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"(저장: {folder})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
