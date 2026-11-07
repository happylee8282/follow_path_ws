"""Per-label AIglass path settings and quaternion CSV output."""

import csv
import hashlib
import io
import math
import os
from pathlib import Path
import tempfile

import yaml


FIELDS = (
    "id", "work_speed_m_s", "approach_speed_m_s", "retreat_speed_m_s",
    "target_max_tilt_deg", "max_tilt_deg", "max_surface_normal_deviation_deg",
)
# Optional keys; a missing or null value keeps the default behaviour.
#   tcp_z_mm: nozzle TCP height (mm, nozzle_mount -> dispenser_tcp z) used for this label.
#             The label's targets move along the tool axis by (tcp_z_mm - URDF value),
#             exactly as if the URDF TCP had that height while this label runs.
#   speed_zones: dispense-speed caps on parts of the stroke, a list of
#             {s_from_mm, s_to_mm, speed_m_s}; s is measured along the CSV stroke from its start row.
#   tcp_z_zones: extra nozzle lift on parts of the stroke, a list of {s_from_mm, s_to_mm, lift_mm};
#             s as for speed_zones. Inside a zone the nozzle is held lift_mm higher along the
#             tool axis than the label's tcp_z_mm (or the URDF value) gives, i.e. the TCP height
#             used there is tcp_z_mm + lift_mm (negative lift_mm lowers). The lift blends
#             linearly over TCP_Z_BLEND_MM before and after each zone. Zones must not overlap.
#   skip: true leaves this label out of every multi-label run (N-M, all, part:=N); the
#             previous label's retract goes straight to the next kept label's approach.
#             A single-label selection (id:=N) still loads and previews it.
#   dispense_on_dwell_sec: hold (s) at this label's start after the dispenser ON is confirmed,
#             before the stroke moves, so the bead anchors first (U/ㄱ strokes cut out by
#             split_path_strokes.py). null uses the launch setting dispense_on_dwell_sec.
OPTIONAL_FIELDS = ("tcp_z_mm", "speed_zones", "tcp_z_zones", "skip", "dispense_on_dwell_sec")
MAX_START_HOLD_SEC = 10.0
ZONE_KEYS = ("s_from_mm", "s_to_mm", "speed_m_s")
TCP_Z_ZONE_KEYS = ("s_from_mm", "s_to_mm", "lift_mm")
MAX_ZONE_LIFT_MM = 3.0
TCP_Z_BLEND_MM = 3.0
TCP_Z_RANGE_MM = (0.0, 30.0)
# Upper bounds (m/s) that catch mm/s typed into the m/s fields.
MAX_SPEED_M_S = {"work_speed_m_s": 0.02, "approach_speed_m_s": 0.1, "retreat_speed_m_s": 0.1}


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate label YAML keys are not allowed")
        return super().construct_mapping(node, deep=deep)


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def available_labels(csv_file):
    """Return contiguous label order after light CSV validation."""
    path = Path(csv_file).expanduser().absolute()
    lines = (line for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip() and not line.lstrip().startswith("#"))
    reader = csv.DictReader(lines)
    if reader.fieldnames is None or not {"seq", "label", "type"}.issubset(reader.fieldnames):
        raise ValueError("id selection requires an AIglass CSV with seq,label,type columns")
    labels, closed = [], set()
    current = None
    for row_number, row in enumerate(reader, 3):
        try:
            label = int(row["label"])
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"Invalid label at CSV row {row_number}") from error
        if label != current:
            if label in closed:
                raise ValueError(f"AIglass label {label} appears in multiple sections")
            if current is not None:
                closed.add(current)
            labels.append(label)
            current = label
    if not labels:
        raise ValueError("AIglass CSV contains no labels")
    return labels


def parse_selector(value, labels):
    text = str(value).strip().lower()
    if text == "all":
        return list(labels), "all"
    if "-" in text:
        parts = text.split("-")
        if len(parts) != 2:
            raise ValueError("id must be 'all', one label N, or an inclusive range N-M")
        try:
            first, last = (int(part.strip()) for part in parts)
        except ValueError as error:
            raise ValueError("id range must contain integer labels, for example 2-4") from error
        if first > last:
            raise ValueError("id range must be ascending, for example 2-4")
        selected = list(range(first, last + 1))
        missing = [label for label in selected if label not in labels]
        if missing:
            raise ValueError(
                f"id range {first}-{last} contains absent labels {missing}; available labels are {labels}")
        return selected, f"{first}-{last}"
    try:
        selected = int(text)
    except ValueError as error:
        raise ValueError("id must be 'all', one label N, or an inclusive range N-M") from error
    if selected not in labels:
        raise ValueError(f"id={selected} is absent; available labels are {labels}")
    return [selected], str(selected)


def _number(document, key, path):
    value = document.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{path}: {key} must be a finite number")
    return float(value)


def validate_config(document, expected_id, path="label YAML"):
    if (not isinstance(document, dict) or not set(FIELDS) <= set(document)
            or set(document) - set(FIELDS) - set(OPTIONAL_FIELDS)):
        raise ValueError(f"{path}: keys must be {list(FIELDS)} plus optional {list(OPTIONAL_FIELDS)}")
    if type(document["id"]) is not int or document["id"] != expected_id:
        raise ValueError(f"{path}: id must equal label {expected_id}")
    result = {"id": expected_id}
    for key in ("work_speed_m_s", "approach_speed_m_s", "retreat_speed_m_s"):
        result[key] = _number(document, key, path)
        if result[key] <= 0:
            raise ValueError(f"{path}: {key} must be positive")
        # Speeds are in m/s; a value above the cap is almost always mm/s typed by mistake.
        if result[key] > MAX_SPEED_M_S[key]:
            raise ValueError(
                f"{path}: {key} {result[key]:g} m/s exceeds {MAX_SPEED_M_S[key]:g} m/s; "
                f"speeds are in m/s, e.g. 0.002 for 2 mm/s")
    result["target_max_tilt_deg"] = _number(document, "target_max_tilt_deg", path)
    result["max_tilt_deg"] = _number(document, "max_tilt_deg", path)
    result["max_surface_normal_deviation_deg"] = _number(
        document, "max_surface_normal_deviation_deg", path)
    if not 0 <= result["target_max_tilt_deg"] < 90:
        raise ValueError(f"{path}: target_max_tilt_deg must be 0..90")
    if not 0 <= result["max_tilt_deg"] < 90:
        raise ValueError(f"{path}: max_tilt_deg must be 0..90")
    if result["target_max_tilt_deg"] > result["max_tilt_deg"]:
        raise ValueError(f"{path}: target_max_tilt_deg must not exceed max_tilt_deg")
    if not 0 <= result["max_surface_normal_deviation_deg"] <= 180:
        raise ValueError(f"{path}: max_surface_normal_deviation_deg must be 0..180")
    result["tcp_z_mm"] = None
    if document.get("tcp_z_mm") is not None:
        result["tcp_z_mm"] = _number(document, "tcp_z_mm", path)
        low, high = TCP_Z_RANGE_MM
        if not low < result["tcp_z_mm"] <= high:
            raise ValueError(f"{path}: tcp_z_mm must be in ({low:g}, {high:g}] mm or null")
    zones = document.get("speed_zones")
    if zones is None:
        zones = []
    if not isinstance(zones, list):
        raise ValueError(f"{path}: speed_zones must be a list of {{s_from_mm, s_to_mm, speed_m_s}}")
    result["speed_zones"] = []
    for number, zone in enumerate(zones, 1):
        where = f"{path}: speed_zones[{number}]"
        if not isinstance(zone, dict) or set(zone) != set(ZONE_KEYS):
            raise ValueError(f"{where} keys must be exactly {list(ZONE_KEYS)}")
        item = {key: _number(zone, key, where) for key in ZONE_KEYS}
        if not 0 <= item["s_from_mm"] < item["s_to_mm"]:
            raise ValueError(f"{where}: need 0 <= s_from_mm < s_to_mm")
        if not 0 < item["speed_m_s"] <= MAX_SPEED_M_S["work_speed_m_s"]:
            raise ValueError(
                f"{where}: speed_m_s must be in (0, {MAX_SPEED_M_S['work_speed_m_s']:g}] m/s, "
                f"e.g. 0.001 for 1 mm/s")
        result["speed_zones"].append(item)
    zones = document.get("tcp_z_zones")
    if zones is None:
        zones = []
    if not isinstance(zones, list):
        raise ValueError(f"{path}: tcp_z_zones must be a list of {{s_from_mm, s_to_mm, lift_mm}}")
    result["tcp_z_zones"] = []
    for number, zone in enumerate(zones, 1):
        where = f"{path}: tcp_z_zones[{number}]"
        if not isinstance(zone, dict) or set(zone) != set(TCP_Z_ZONE_KEYS):
            raise ValueError(f"{where} keys must be exactly {list(TCP_Z_ZONE_KEYS)}")
        item = {key: _number(zone, key, where) for key in TCP_Z_ZONE_KEYS}
        if not 0 <= item["s_from_mm"] < item["s_to_mm"]:
            raise ValueError(f"{where}: need 0 <= s_from_mm < s_to_mm")
        if abs(item["lift_mm"]) > MAX_ZONE_LIFT_MM:
            raise ValueError(f"{where}: lift_mm must be within ±{MAX_ZONE_LIFT_MM:g} mm (positive = nozzle higher)")
        previous = result["tcp_z_zones"][-1] if result["tcp_z_zones"] else None
        if previous is not None and item["s_from_mm"] < previous["s_to_mm"]:
            raise ValueError(f"{where}: tcp_z_zones must be ascending and must not overlap")
        result["tcp_z_zones"].append(item)
    skip = document.get("skip")
    if skip is not None and type(skip) is not bool:
        raise ValueError(f"{path}: skip must be true, false or absent")
    result["skip"] = bool(skip)
    result["dispense_on_dwell_sec"] = None
    if document.get("dispense_on_dwell_sec") is not None:
        result["dispense_on_dwell_sec"] = _number(document, "dispense_on_dwell_sec", path)
        if not 0 <= result["dispense_on_dwell_sec"] <= MAX_START_HOLD_SEC:
            raise ValueError(
                f"{path}: dispense_on_dwell_sec must be 0..{MAX_START_HOLD_SEC:g} s or null")
    return result


TCP_Z_TEXT = ("# 5. 노즐 TCP 높이 (mm, nozzle_mount -> 노즐 끝 z)\n"
              "# null: URDF 값 사용. 숫자(mm, 예: 5.5): 이 label만 TCP 높이를 그 값으로 계산 (URDF와 ±3 mm 이내)\n")


ZONES_TEXT = ("# 6. 도포 구간 일부 감속 (선택): s = 도포 시작점(start)부터 CSV 경로를 따라 잰 거리(mm)\n"
              "#    속도 단위는 m/s(0.001 = 1 mm/s). 여러 구간을 적을 수 있고, 겹치면 느린 값을 쓴다.\n"
              "# speed_zones:\n"
              "#   - {s_from_mm: 130, s_to_mm: 165, speed_m_s: 0.001}\n")


def zones_text(zones):
    if not zones:
        return ZONES_TEXT + "speed_zones: []\n"
    lines = "".join(f"  - {{s_from_mm: {z['s_from_mm']:.9g}, s_to_mm: {z['s_to_mm']:.9g}, "
                    f"speed_m_s: {z['speed_m_s']:.9g}}}\n" for z in zones)
    return ZONES_TEXT + "speed_zones:\n" + lines


TCP_Z_ZONES_TEXT = ("# 5b. 도포 구간 일부 노즐 추가 들기 (선택): s는 speed_zones와 같은 도포 거리(mm),\n"
                    "#    lift_mm는 그 구간에서 노즐을 label 높이보다 얼마나 더 들지(mm, 음수면 내림, ±3 이내)\n"
                    "#    구간 앞뒤 3 mm에서 0으로 직선으로 돌아온다. 겹치면 안 된다.\n"
                    "# tcp_z_zones:\n"
                    "#   - {s_from_mm: 34, s_to_mm: 67, lift_mm: 1.5}\n")


def tcp_z_zones_text(zones):
    if not zones:
        return TCP_Z_ZONES_TEXT + "tcp_z_zones: []\n"
    lines = "".join(f"  - {{s_from_mm: {z['s_from_mm']:.9g}, s_to_mm: {z['s_to_mm']:.9g}, "
                    f"lift_mm: {z['lift_mm']:.9g}}}\n" for z in zones)
    return TCP_Z_ZONES_TEXT + "tcp_z_zones:\n" + lines


SKIP_TEXT = ("# 7. 이 label 건너뛰기 (선택): true면 N-M/all/part 실행에서 이 label을 빼고 앞 label의\n"
             "#    retract에서 다음 label의 approach로 바로 간다. 단일 label(id:=N) 미리보기는 그대로 된다.\n")
HOLD_TEXT = ("# 8. 시작점 정지 시간 (초, 선택): 토출 ON 확인 뒤 이 시간만큼 멈춰 본딩액이 먼저 붙게 한 다음 출발한다.\n"
             "#    null: 실행 설정 dispense_on_dwell_sec(path_execution.yaml / 런치 인자)를 쓴다. 끊어 낸 U자·ㄱ자 획에 쓴다.\n")


def hold_text(value):
    return HOLD_TEXT + f"dispense_on_dwell_sec: {'null' if value is None else format(value, '.9g')}\n"


def config_text(config):
    return f"""# label {config['id']} 경로 설정 (속도 단위: m/s)\n\n# 0. 경로 번호\nid: {config['id']}\n\n# 1. 작업 경로 추종 속도 (m/s)\nwork_speed_m_s: {config['work_speed_m_s']:.9g}\n\n# 2. 작업 시작 위치로 접근하는 속도 (m/s)\napproach_speed_m_s: {config['approach_speed_m_s']:.9g}\n\n# 3. 작업 종료 후 후퇴하는 속도 (m/s)\nretreat_speed_m_s: {config['retreat_speed_m_s']:.9g}\n\n# 4. TCP 자세 제한 (deg)\n# 목표 자세 생성 한계: 실제 안전 한계보다 안쪽으로 설정\ntarget_max_tilt_deg: {config['target_max_tilt_deg']:.9g}\n# 계획 후 FK로 검사하는 절대 안전 한계\nmax_tilt_deg: {config['max_tilt_deg']:.9g}\nmax_surface_normal_deviation_deg: {config['max_surface_normal_deviation_deg']:.9g}\n\n{TCP_Z_TEXT}tcp_z_mm: {'null' if config.get('tcp_z_mm') is None else format(config['tcp_z_mm'], '.9g')}\n\n{tcp_z_zones_text(config.get('tcp_z_zones') or [])}\n{zones_text(config.get('speed_zones') or [])}\n{SKIP_TEXT}skip: {'true' if config.get('skip') else 'false'}\n\n{hold_text(config.get('dispense_on_dwell_sec'))}"""


def load_label_configs(csv_file, selector, root_dir, defaults):
    """Load selected settings; only a single-label edit may create a YAML file."""
    labels = available_labels(csv_file)
    selected, normalized = parse_selector(selector, labels)
    edit_mode = len(selected) == 1 and normalized != "all"
    root = Path(root_dir).expanduser().absolute()
    yaml_dir = root / "yaml_file"
    default_document = validate_config({"id": 0, **defaults}, 0, "path_preview defaults")
    configs, records, created = {}, [], []
    for label in selected:
        path = yaml_dir / f"label_{label}.yaml"
        if not path.exists():
            generated = {**default_document, "id": label}
            if edit_mode:
                _atomic_write(path, config_text(generated))
                created.append(str(path))
            else:
                config = generated
                configs[label] = config
                records.append({
                    "id": label, "file": None, "sha256": None,
                    "source": "path_preview_defaults_in_memory", **config,
                })
                continue
        raw = path.read_bytes()
        document = yaml.load(raw, Loader=UniqueKeyLoader)
        config = validate_config(document, label, str(path))
        configs[label] = config
        records.append({
            "id": label, "file": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(), "source": "label_yaml", **config,
        })
    # skip: true drops a label from multi-label runs; an explicit single label still runs.
    skipped = [] if edit_mode else [label for label in selected if configs[label]["skip"]]
    if skipped:
        selected = [label for label in selected if label not in skipped]
        if not selected:
            raise ValueError(f"every selected label is skipped (skip: true): {skipped}")
        configs = {label: configs[label] for label in selected}
        # execute_path requires one record per planned label, in order.
        records = [record for record in records if record["id"] in configs]
    return {
        "available_labels": labels, "selected_labels": selected, "skipped_labels": skipped,
        "selector": normalized, "root_dir": str(root), "configs": configs,
        "records": records, "created_files": created, "edit_mode": edit_mode,
    }


def speed_for_row(kind, config):
    if kind in ("approach", "start"):
        return config["approach_speed_m_s"]
    if kind in ("path", "end"):
        return config["work_speed_m_s"]
    if kind == "retract":
        return config["retreat_speed_m_s"]
    raise ValueError(f"Unsupported AIglass point type: {kind}")


def quaternion_csv_payload(data, label, config):
    segment = next((row for row in data["path_segments"] if row["label"] == label), None)
    if segment is None:
        raise ValueError(f"Planned data does not contain label {label}")
    fields = ["seq", "label", "type", "x", "y", "z", "nx", "ny", "nz",
              "qx", "qy", "qz", "qw", "s_mm", "speed_mm_s", "dispense"]
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for index in range(segment["first_index"], segment["last_index"] + 1):
        source = data["point_metadata"][index]
        position = data["positions"][index]
        normal = data["surface_normals_base"][index]
        quaternion = data["orientations_xyzw"][index]
        row = {
            "seq": source["seq"], "label": label, "type": source["type"],
            "x": f"{position[0] * 1000.0:.8f}",
            "y": f"{position[1] * 1000.0:.8f}",
            "z": f"{position[2] * 1000.0:.8f}",
            "nx": f"{normal[0]:.9f}", "ny": f"{normal[1]:.9f}",
            "nz": f"{normal[2]:.9f}",
            "qx": f"{quaternion[0]:.12g}", "qy": f"{quaternion[1]:.12g}",
            "qz": f"{quaternion[2]:.12g}", "qw": f"{quaternion[3]:.12g}",
            "s_mm": "" if source["s_mm"] is None else f"{source['s_mm']:.4f}",
            "speed_mm_s": f"{speed_for_row(source['type'], config) * 1000.0:.9g}",
            "dispense": source["dispense"],
        }
        writer.writerow(row)
    return text.getvalue()


def write_quaternion_csvs(data, config_bundle):
    """Publish per-label CSVs only after the caller's complete preview succeeds."""
    output_dir = Path(config_bundle["root_dir"]) / "qun_path"
    records = []
    for label in config_bundle["selected_labels"]:
        payload = quaternion_csv_payload(data, label, config_bundle["configs"][label])
        path = output_dir / f"path_{label}.csv"
        _atomic_write(path, payload)
        records.append({"id": label, "file": str(path),
                        "sha256": hashlib.sha256(payload.encode()).hexdigest()})
    return records


def should_publish_quaternion_csvs(config_bundle):
    """Single-label tuning and a verified all-label run may publish CSVs.

    A numeric range is intentionally display-only, so checking 1-3 can never
    replace any existing per-label quaternion CSV.
    """
    return bool(config_bundle["edit_mode"] or config_bundle["selector"] == "all")
