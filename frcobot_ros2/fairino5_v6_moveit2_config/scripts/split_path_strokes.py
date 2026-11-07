#!/usr/bin/env python3
"""Cut one AIglass stroke (label) into separate strokes at its U / ㄱ sections.

At a tight corner the bead lags behind the nozzle and lands inside the turn. Giving the
corner its own stroke fixes that: the piece before it stops (end -> dispenser OFF ->
retract), the corner piece approaches overlap_mm before the cut, stops, switches the
dispenser ON, holds (its label YAML dispense_on_dwell_sec) so the bead anchors, then runs
the corner; the piece after the corner restarts the same way.

  python3 split_path_strokes.py path4.csv --label 2 --zones 140.1-149.4,286.5-292.8 \
      --out ../bonding_path1030/path4.csv --yaml-dir ../part4_path/yaml_file

--zones a-b,...   U/ㄱ sections as s (mm along the stroke from its start row, the same s as
                  speed_zones). A zone touching the stroke start or end is cut on its other
                  side only. Each zone becomes one label.
--cut-at s,...    extra single cuts (the stroke simply restarts there).
--mid-of a-b,...  cut once in the middle of each corner lying in a-b: where the XY heading has
                  turned half of its net change over a-b (so both pieces keep their straight
                  parts and end/start inside the corner). 2026-10-30 bonding_path1030 uses this.
--overlap-mm      the piece after a cut starts this far before it (default 0.5).
--lift-mm         approach/retract height of the new stops along the surface normal
                  (default: lift_mm from the CSV header, else 2).
--yaml-dir        rewrite that folder's label_N.yaml for the new numbering: every piece
                  inherits its parent label's YAML; a zone piece gets the zone's speed
                  (--zone-speed-m-s, else the parent speed_zones value covering it); every
                  piece that restarts at a cut, and every zone piece, gets --hold-sec as
                  dispense_on_dwell_sec; speed_zones / tcp_z_zones are re-based to each piece
                  and dropped where they no longer change anything.
--parent-csv      the CSV the label YAML s values and --zones/--mid-of/--cut-at s values were
                  measured on, when the input is a moved copy of it with the same rows (e.g.
                  recenter_on_land.py output); those s values are mapped row by row onto the input.
--fixed-speed-m-s every rewritten label (pieces and untouched labels alike) gets this work
                  speed and no speed_zones (2026-10-30: path4/5 at a fixed 3 mm/s).
Labels after the split are renumbered 1..M in file order; the mapping is written to the
CSV's second comment line and printed.
"""
import argparse
import csv
import datetime as _dt
import io
from pathlib import Path
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_path_config import UniqueKeyLoader, config_text, validate_config  # noqa: E402

import yaml  # noqa: E402

COLUMNS = ["seq", "label", "type", "x", "y", "z", "nx", "ny", "nz", "s_mm", "speed_mm_s", "dispense"]
STROKE = ("start", "path", "end")
# Points closer than this (mm) to a cut are not duplicated by an interpolated one.
SNAP_MM = 0.05
# Two cuts, or a cut and a stroke end, must leave at least this much stroke (mm).
MIN_PIECE_MM = 1.0
# First-line mark of a label YAML this tool wrote; such a file is never used as a parent.
GENERATED_MARK = "split_path_strokes.py"


def read_rows(path):
    """(comment lines, rows as dicts of strings) of an AIglass CSV."""
    comments, body = [], []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        (comments if line.lstrip().startswith("#") else body).append(line)
    reader = csv.DictReader(body)
    if reader.fieldnames is None or [c for c in COLUMNS if c not in reader.fieldnames]:
        raise ValueError(f"{path}: AIglass CSV needs the columns {COLUMNS}")
    return comments, list(reader)


def groups_of(rows):
    """[(label, rows)] in file order; a label must be one contiguous approach..retract block."""
    groups, seen = [], set()
    for row in rows:
        label = int(row["label"])
        if not groups or groups[-1][0] != label:
            if label in seen:
                raise ValueError(f"label {label} appears in two separate sections")
            seen.add(label)
            groups.append((label, []))
        groups[-1][1].append(row)
    for label, group in groups:
        types = [r["type"] for r in group]
        if (len(types) < 5 or types[0] != "approach" or types[1] != "start"
                or types[-2:] != ["end", "retract"] or any(t != "path" for t in types[2:-2])):
            raise ValueError(f"label {label} must be approach, start, path*, end, retract")
    return groups


def parse_ranges(text):
    zones = []
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        match = re.fullmatch(r"([0-9.]+)\s*-\s*([0-9.]+)", item)
        if not match:
            raise ValueError(f"--zones expects a-b,c-d in mm, got {item!r}")
        a, b = float(match.group(1)), float(match.group(2))
        if not 0 <= a < b:
            raise ValueError(f"zone {item}: need 0 <= a < b")
        zones.append((a, b))
    return sorted(zones)


def parse_numbers(text):
    return sorted(float(v) for v in (text or "").split(",") if v.strip())


def header_lift_mm(comments):
    for line in comments:
        match = re.search(r"lift_mm=([0-9.]+)", line)
        if match:
            return float(match.group(1))
    return None


def fmt(value):
    return f"{value:.5f}"


class Stroke:
    """The dispensing rows of one label with arc length and interpolation."""

    def __init__(self, group):
        self.approach, self.retract = group[0], group[-1]
        self.rows = [r for r in group if r["type"] in STROKE]
        self.xyz = np.array([[float(r[k]) for k in "xyz"] for r in self.rows])
        normals = np.array([[float(r["n" + k]) for k in "xyz"] for r in self.rows])
        self.normals = normals / np.linalg.norm(normals, axis=1)[:, None]
        steps = np.linalg.norm(np.diff(self.xyz, axis=0), axis=1)
        if np.any(steps <= 1e-9):
            raise ValueError("the stroke contains duplicate consecutive points")
        self.s = np.r_[0.0, np.cumsum(steps)]
        self.length = float(self.s[-1])
        self.travel_speed = group[0]["speed_mm_s"]
        self.work_speed = next(r["speed_mm_s"] for r in self.rows if r["type"] == "path")

    def point(self, s_value):
        """(xyz, normal, speed text, original row index or None) at arc length s_value."""
        s_value = min(max(s_value, 0.0), self.length)
        k = int(np.searchsorted(self.s, s_value, side="right") - 1)
        k = min(max(k, 0), len(self.s) - 2)
        for index in (k, k + 1):
            if abs(self.s[index] - s_value) <= SNAP_MM:
                return self.xyz[index], self.normals[index], self.rows[index]["speed_mm_s"], index
        t = (s_value - self.s[k]) / (self.s[k + 1] - self.s[k])
        xyz = self.xyz[k] + t * (self.xyz[k + 1] - self.xyz[k])
        normal = self.normals[k] + t * (self.normals[k + 1] - self.normals[k])
        normal /= np.linalg.norm(normal)
        return xyz, normal, self.rows[k + 1]["speed_mm_s"], None


MID_MIN_TURN_DEG = 20.0
MID_SMOOTH_MM = 1.0


def heading_mid_cut(stroke, a, b):
    """s in [a, b] where the XY heading has turned half of its net change over [a, b].

    The heading is smoothed over MID_SMOOTH_MM. A range that turns less than MID_MIN_TURN_DEG
    has no corner to centre on and is refused.
    """
    a, b = max(a, 0.0), min(b, stroke.length)
    seg = np.flatnonzero((stroke.s[:-1] >= a - SNAP_MM) & (stroke.s[1:] <= b + SNAP_MM))
    if len(seg) < 3:
        raise ValueError(f"--mid-of {a:g}-{b:g} covers fewer than 3 segments of the stroke")
    d = np.diff(stroke.xyz, axis=0)[seg]
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    win = max(1, int(round(MID_SMOOTH_MM / max(float(np.mean(np.linalg.norm(d, axis=1))), 1e-6))))
    k = np.arange(len(heading))
    lo, hi = np.maximum(k - win // 2, 0), np.minimum(k + win // 2 + 1, len(heading))
    sums = np.r_[0.0, np.cumsum(heading)]
    smooth = (sums[hi] - sums[lo]) / (hi - lo)
    net = smooth[-1] - smooth[0]
    if abs(net) < np.radians(MID_MIN_TURN_DEG):
        raise ValueError(f"--mid-of {a:g}-{b:g} turns only {np.degrees(abs(net)):.0f} deg; no corner to cut in the middle")
    target = smooth[0] + net / 2.0
    middle = (stroke.s[seg] + stroke.s[seg + 1]) / 2.0
    j = int(np.flatnonzero(np.sign(net) * (smooth - target) >= 0)[0])
    if j == 0:
        return float(middle[0])
    t = (target - smooth[j - 1]) / (smooth[j] - smooth[j - 1])
    return float(middle[j - 1] + t * (middle[j] - middle[j - 1]))


def plan_cuts(stroke, zones, cut_at, overlap_mm):
    """Sorted cut positions and the (from, to) of every zone clamped to the stroke."""
    length = stroke.length
    cuts = set()
    clamped = []
    for a, b in zones:
        if a >= length - SNAP_MM:
            raise ValueError(f"zone {a:g}-{b:g} starts beyond the {length:.1f} mm stroke")
        b = min(b, length)
        clamped.append((a, b))
        if a > SNAP_MM:
            cuts.add(a)
        if b < length - SNAP_MM:
            cuts.add(b)
    for value in cut_at:
        if not SNAP_MM < value < length - SNAP_MM:
            raise ValueError(f"--cut-at {value:g} is outside the {length:.1f} mm stroke")
        cuts.add(value)
    cuts = sorted(cuts)
    bounds = [0.0] + cuts + [length]
    gap = max(MIN_PIECE_MM, overlap_mm + 2 * SNAP_MM)
    for first, second in zip(bounds[:-1], bounds[1:]):
        if second - first < gap:
            raise ValueError(f"cuts at {first:g} and {second:g} mm leave less than {gap:g} mm of stroke")
    for i in range(1, len(clamped)):
        if clamped[i][0] < clamped[i - 1][1] - SNAP_MM:
            raise ValueError("zones must not overlap")
    return cuts, clamped


def split_stroke(group, zones, cut_at, overlap_mm, lift_mm, mid_of=()):
    """Pieces [{rows, s_from, s_to, start_s, zone, mid}] of one label; rows are dicts of strings."""
    stroke = Stroke(group)
    mid_cuts = [heading_mid_cut(stroke, a, b) for a, b in mid_of]
    cuts, zones = plan_cuts(stroke, zones, sorted(list(cut_at) + mid_cuts), overlap_mm)
    bounds = [0.0] + cuts + [stroke.length]
    pieces = []
    for index, (s_from, s_to) in enumerate(zip(bounds[:-1], bounds[1:])):
        start_s = max(0.0, s_from - overlap_mm) if index else 0.0
        head = stroke.point(start_s)
        tail = stroke.point(s_to)
        inner = [k for k in range(len(stroke.rows))
                 if start_s + SNAP_MM < stroke.s[k] < s_to - SNAP_MM
                 and k not in (head[3], tail[3])]
        points = [head] + [(stroke.xyz[k], stroke.normals[k], stroke.rows[k]["speed_mm_s"], k)
                           for k in inner] + [tail]
        rows = []

        def stop_row(kind, xyz, normal, dispense, speed, s_text=""):
            rows.append({"type": kind, "x": fmt(xyz[0]), "y": fmt(xyz[1]), "z": fmt(xyz[2]),
                         "nx": fmt(normal[0]), "ny": fmt(normal[1]), "nz": fmt(normal[2]),
                         "s_mm": s_text, "speed_mm_s": speed, "dispense": str(dispense)})

        if index == 0:
            rows.append({key: stroke.approach[key] for key in COLUMNS[2:]})
        else:
            stop_row("approach", head[0] + lift_mm * head[1], head[1], 0, stroke.travel_speed)
        s_acc = 0.0
        for n, (xyz, normal, speed, _) in enumerate(points):
            if n:
                s_acc += float(np.linalg.norm(xyz - points[n - 1][0]))
            kind = "start" if n == 0 else ("end" if n == len(points) - 1 else "path")
            stop_row(kind, xyz, normal, 1, stroke.travel_speed if n == 0 else speed, f"{s_acc:.4f}")
        if index == len(bounds) - 2:
            rows.append({key: stroke.retract[key] for key in COLUMNS[2:]})
        else:
            stop_row("retract", tail[0] + lift_mm * tail[1], tail[1], 0, stroke.travel_speed)
        is_zone = any(abs(a - s_from) <= SNAP_MM and abs(b - s_to) <= SNAP_MM for a, b in zones)
        pieces.append({"rows": rows, "s_from": s_from, "s_to": s_to, "start_s": start_s,
                       "zone": is_zone, "mid": any(abs(m - s_from) <= SNAP_MM for m in mid_cuts),
                       "length": s_acc})
    return pieces, stroke


def split_file(rows, label, zones, cut_at, overlap_mm, lift_mm, mid_of=()):
    """New rows (labels renumbered 1..M, seq 0..) and the mapping new label -> piece info."""
    groups = groups_of(rows)
    if label not in [g[0] for g in groups]:
        raise ValueError(f"label {label} is not in the CSV; labels are {[g[0] for g in groups]}")
    out, mapping, new_label, seq = [], {}, 0, 0
    stroke_length = None
    for old_label, group in groups:
        if old_label == label:
            pieces, stroke = split_stroke(group, zones, cut_at, overlap_mm, lift_mm, mid_of)
            stroke_length = stroke.length
            blocks = [(piece["rows"], piece) for piece in pieces]
        else:
            blocks = [([{key: r[key] for key in COLUMNS[2:]} for r in group], None)]
        for block, piece in blocks:
            new_label += 1
            mapping[new_label] = {"old": old_label, **({k: piece[k] for k in
                                  ("s_from", "s_to", "start_s", "zone", "mid", "length")} if piece else {})}
            for row in block:
                out.append({"seq": str(seq), "label": str(new_label), **row})
                seq += 1
    return out, mapping, stroke_length


def describe(mapping, label, stroke_length, overlap_mm, lift_mm):
    pieces = [(new, info) for new, info in mapping.items() if info["old"] == label]
    cuts = sorted({round(v, 2) for _, i in pieces for v in (i["s_from"], i["s_to"])
                   if SNAP_MM < v < stroke_length - SNAP_MM})
    parts = []
    for new, info in pieces:
        kind = "U/ㄱ 구간" if info["zone"] else ("코너 가운데서 다시 시작" if info["mid"] else "직선")
        parts.append(f"label {new} = s {info['s_from']:.1f}~{info['s_to']:.1f} mm ({kind}"
                     + (f", 시작 {info['start_s']:.1f} 부터 겹침" if info["start_s"] < info["s_from"] else "") + ")")
    renumber = ", ".join(f"{new}←{info['old']}" for new, info in mapping.items() if info["old"] != label)
    return (f"# split_path_strokes.py {_dt.date.today().isoformat()}: 옛 label {label} ({stroke_length:.1f} mm) 을 "
            f"s={', '.join(f'{c:g}' for c in cuts)} mm 에서 끊음 (겹침 {overlap_mm:g} mm, 새 접근·이탈 리프트 {lift_mm:g} mm) "
            f"| {'; '.join(parts)} | 나머지 label 번호 새←옛: {renumber}")


def write_csv(path, comments, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(comments) + "\n" + text.getvalue(), encoding="utf-8")


def rebase_zones(zones, start_s, s_from, s_to, key):
    """Parent zones clipped to the piece's own stroke [s_from, s_to] (the overlap lead-in before
    s_from belongs to the previous piece's zone) and measured from the piece start start_s."""
    result = []
    for zone in zones:
        a, b = max(zone["s_from_mm"], s_from), min(zone["s_to_mm"], s_to)
        if b - a <= SNAP_MM:
            continue
        result.append({"s_from_mm": round(a - start_s, 2), "s_to_mm": round(b - start_s, 2), key: zone[key]})
    return result


def load_parent_configs(parent_dir, labels):
    """Validated label YAMLs of the un-split CSV; files written by this tool are refused."""
    parents = {}
    for old in labels:
        path = Path(parent_dir) / f"label_{old}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is needed to derive the new label settings")
        text = path.read_text(encoding="utf-8")
        if GENERATED_MARK in (text.splitlines() or [""])[0]:
            raise ValueError(
                f"{path} was written by this tool for an already split CSV; pass --parent-yaml-dir "
                f"with the settings of the un-split CSV (the before_split_* folder under {parent_dir})")
        parents[old] = validate_config(yaml.load(text, Loader=UniqueKeyLoader), old, str(path))
    return parents


def stroke_s_map(rows, parent_rows, label):
    """Function mapping s on the parent CSV's stroke `label` to s on the input's, row by row."""
    def arc(rs):
        P = np.array([[float(r[k]) for k in "xyz"] for r in rs
                      if int(r["label"]) == label and r["type"] in STROKE])
        return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    a, b = arc(parent_rows), arc(rows)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError(f"--parent-csv label {label} has {len(a)} stroke rows, the input {len(b)}; "
                         "they must be the same rows")
    return lambda v: float(np.interp(v, a, b, left=v - a[0] + b[0], right=v - a[-1] + b[-1]))


def map_zones(zones, f):
    return [{**z, "s_from_mm": round(f(z["s_from_mm"]), 2), "s_to_mm": round(f(z["s_to_mm"]), 2)} for z in zones]


def rewrite_yamls(yaml_dir, mapping, label, zone_speed, hold_sec, today, parent_dir=None, backup_name=None,
                  fixed_speed=None, s_map=None):
    """label_N.yaml for the new numbering, derived from the parent labels' files.

    With parent_dir None the parents are read from yaml_dir itself and, when backup_name is
    given, copied to yaml_dir/backup_name first (re-runs then use --parent-yaml-dir on it).
    """
    yaml_dir = Path(yaml_dir)
    parent_dir = Path(parent_dir) if parent_dir else yaml_dir
    parents = load_parent_configs(parent_dir, sorted({info["old"] for info in mapping.values()}))
    if parent_dir == yaml_dir and backup_name:
        backup = yaml_dir / backup_name
        backup.mkdir(exist_ok=True)
        for old in parents:
            shutil.copy2(yaml_dir / f"label_{old}.yaml", backup / f"label_{old}.yaml")
    written = []
    for new, info in mapping.items():
        parent = parents[info["old"]]
        if s_map is not None and info["old"] == label:
            parent = {**parent, "speed_zones": map_zones(parent["speed_zones"], s_map),
                      "tcp_z_zones": map_zones(parent["tcp_z_zones"], s_map)}
        config = {**parent, "id": new}
        note = f"# {today} split_path_strokes.py: 옛 label {info['old']} 설정을 그대로 가져옴"
        if "s_from" in info:
            start_s, s_from, s_to = info["start_s"], info["s_from"], info["s_to"]
            config["speed_zones"] = rebase_zones(parent["speed_zones"], start_s, s_from, s_to, "speed_m_s")
            config["tcp_z_zones"] = rebase_zones(parent["tcp_z_zones"], start_s, s_from, s_to, "lift_mm")
            if info["zone"]:
                covering = [z["speed_m_s"] for z in parent["speed_zones"]
                            if z["s_from_mm"] <= info["s_from"] + SNAP_MM and z["s_to_mm"] >= info["s_to"] - SNAP_MM]
                config["work_speed_m_s"] = zone_speed if zone_speed is not None else (
                    min(covering) if covering else parent["work_speed_m_s"])
            restarts = info["s_from"] > SNAP_MM
            if hold_sec is not None and (info["zone"] or restarts):
                config["dispense_on_dwell_sec"] = hold_sec
            config["speed_zones"] = [z for z in config["speed_zones"] if z["speed_m_s"] < config["work_speed_m_s"]]
            kind = ("U/ㄱ 구간 — 따로 한 획" if info["zone"] else
                    (f"코너 가운데 s {info['s_from']:.1f} 에서 끊어 다시 시작" if info["mid"] else "직선"))
            note = (f"# {today} split_path_strokes.py: 옛 label {info['old']} 의 s {info['s_from']:.1f}~{info['s_to']:.1f} mm"
                    f" ({kind}" + (f", s {start_s:.1f} 부터 겹쳐 시작" if start_s < info["s_from"] else "") + ")")
        if fixed_speed is not None:
            config["work_speed_m_s"] = fixed_speed
            config["speed_zones"] = []
            note += f" | 속도 고정 {fixed_speed * 1000:g} mm/s (speed_zones 없음)"
        config = validate_config(yaml.safe_load(config_text(config)), new, f"label_{new}")
        path = yaml_dir / f"label_{new}.yaml"
        path.write_text(note + "\n" + config_text(config), encoding="utf-8")
        written.append(path)
    stale = sorted(p for p in yaml_dir.glob("label_*.yaml") if p not in written)
    return written, stale, (yaml_dir / backup_name if parent_dir == yaml_dir and backup_name else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv")
    parser.add_argument("--label", type=int, required=True, help="label (stroke) to cut")
    parser.add_argument("--zones", default="", help="U/ㄱ sections a-b,c-d in mm along the stroke")
    parser.add_argument("--cut-at", default="", help="extra cut positions in mm")
    parser.add_argument("--mid-of", default="", help="corner ranges a-b,c-d; each is cut once at its half-turn point")
    parser.add_argument("--overlap-mm", type=float, default=0.5)
    parser.add_argument("--lift-mm", type=float, default=None)
    parser.add_argument("--out", required=True, help="output CSV")
    parser.add_argument("--yaml-dir", default=None, help="label YAML folder to rewrite for the new numbering")
    parser.add_argument("--parent-yaml-dir", default=None,
                        help="label YAMLs of the un-split CSV (default: --yaml-dir itself, backed up to "
                             "<yaml-dir>/before_split_<csv folder>/ first)")
    parser.add_argument("--zone-speed-m-s", type=float, default=None,
                        help="work speed of the zone labels (default: the parent speed_zones value)")
    parser.add_argument("--fixed-speed-m-s", type=float, default=None,
                        help="work speed of every rewritten label, with speed_zones removed")
    parser.add_argument("--parent-csv", default=None,
                        help="CSV (same rows) on which the YAML s and the --zones/--mid-of/--cut-at s were measured")
    parser.add_argument("--hold-sec", type=float, default=0.5,
                        help="dispense_on_dwell_sec of every restarting piece and zone label; negative = parent value")
    args = parser.parse_args(argv)
    zones, cut_at, mid_of = parse_ranges(args.zones), parse_numbers(args.cut_at), parse_ranges(args.mid_of)
    if not zones and not cut_at and not mid_of:
        parser.error("give --zones, --mid-of and/or --cut-at")
    if args.overlap_mm < 0 or (args.lift_mm is not None and args.lift_mm <= 0):
        parser.error("--overlap-mm must be >= 0 and --lift-mm > 0")
    comments, rows = read_rows(args.csv)
    s_map = None
    if args.parent_csv:
        s_map = stroke_s_map(rows, read_rows(args.parent_csv)[1], args.label)
        zones = [(s_map(a), s_map(b)) for a, b in zones]
        mid_of = [(s_map(a), s_map(b)) for a, b in mid_of]
        cut_at = [s_map(v) for v in cut_at]
    lift_mm = args.lift_mm if args.lift_mm is not None else (header_lift_mm(comments) or 2.0)
    out, mapping, length = split_file(rows, args.label, zones, cut_at, args.overlap_mm, lift_mm, mid_of)
    note = describe(mapping, args.label, length, args.overlap_mm, lift_mm)
    write_csv(args.out, comments + [note], out)
    print(f"{args.out}: {len(out)} rows, labels 1..{len(mapping)}")
    print(note)
    if args.yaml_dir:
        hold = None if args.hold_sec is not None and args.hold_sec < 0 else args.hold_sec
        backup_name = f"before_split_{Path(args.csv).resolve().parent.name}"
        written, stale, backup = rewrite_yamls(args.yaml_dir, mapping, args.label, args.zone_speed_m_s, hold,
                                               _dt.date.today().isoformat(), args.parent_yaml_dir, backup_name,
                                               args.fixed_speed_m_s, s_map)
        print(f"{args.yaml_dir}: wrote {', '.join(p.name for p in written)}")
        if backup is not None:
            print(f"  parent YAMLs copied to {backup} (re-run with --parent-yaml-dir {backup})")
        if stale:
            print(f"  not used by the new CSV (left as they are): {', '.join(p.name for p in stale)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
