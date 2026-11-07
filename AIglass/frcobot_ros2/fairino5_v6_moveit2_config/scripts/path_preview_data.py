"""Pure input validation and rigid placement of the supplied local-mm path."""

import csv
import hashlib
import io
import math
import copy
from pathlib import Path

import numpy as np

import yaml

from path_preview_orientation import DEFAULTS, generate, generate_from_normals, validate


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False): #postion 값 받아서
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value] #key 값 즉 x,y,z 받음
        if len(keys) != len(set(keys)): #중복 검사 
            raise ValueError("Duplicate YAML keys are not allowed")
        return super().construct_mapping(node, deep=deep)


def axis_vector(label):
    label = label.strip().lower() #문자열 정리 " x " -> 'x'
    if label in ("x", "y", "z"):
        label = "+" + label
    if label not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError("Axis must be +x, -x, +y, -y, +z or -z")
    #axis_vector("+x")  # [1.0, 0.0, 0.0]
    #axis_vector("-x")  # [-1.0, 0.0, 0.0]
    #axis_vector("+y")  # [0.0, 1.0, 0.0]
    #axis_vector("-z")  # [0.0, 0.0, -1.0]
    return [(-1.0 if label[0] == "-" else 1.0) if i == "xyz".index(label[1]) else 0.0
            for i in range(3)]

#두 축을 알고 있을 때 나머지 직교축을 만드는 데 사용(3D 벡터의 외적 Cross Product)
def cross(a, b):
    return [
        a[1]*b[2]-a[2]*b[1],
        a[2]*b[0]-a[0]*b[2],
        a[0]*b[1]-a[1]*b[0]
    ]

def axis_matrix(x_label, z_label):
    x, z = axis_vector(x_label), axis_vector(z_label)
    if sum(a*b for a, b in zip(x, z)) != 0: #x,z가 직각인지 검사
        raise ValueError("CSV X and Z must map to perpendicular base axes")
    y = cross(z, x) #x,z가 결정되면 y 선정
    return [[x[i], y[i], z[i]] for i in range(3)] #회전행렬 생성


def planar_yaw_rotation(yaw_deg):
    """Return the source-frame -> base_link rotation about +Z.

    Some recorded CSVs use the old, 90-degree rebased ``base_link``.  The
    robot, URDF camera and collision objects now use the native FR5 axes, so
    the complete CSV frame (position, normal and roll reference) must be
    rotated together.  A positive value is counter-clockwise about +Z.
    """
    try:
        yaw_deg = float(yaw_deg)
    except (TypeError, ValueError) as error:
        raise ValueError("csv_to_base_yaw_deg must be a finite number") from error
    if not math.isfinite(yaw_deg):
        raise ValueError("csv_to_base_yaw_deg must be a finite number")
    radians = math.radians(yaw_deg)
    cosine, sine = math.cos(radians), math.sin(radians)
    return np.asarray([[cosine, -sine, 0.0],
                       [sine, cosine, 0.0],
                       [0.0, 0.0, 1.0]], dtype=float), yaw_deg

#YAML에 들어 있는 position이나 quaternion을 안전하게 읽는 함수
def finite_vector(mapping, keys):
    if not isinstance(mapping, dict) or any(k not in mapping for k in keys): #dict인가? #key가 전부 있는가?
        raise ValueError(f"Missing pose components: {keys}")
    values = [mapping[k] for k in keys]
    if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        raise ValueError("Pose components must be finite numbers")
    return [float(v) for v in values] 


def extend_motion_path(data, speed_mm_s, acceleration_mm_s2, lead_distance_factor):
    """Keep the CSV as the process path and put acceleration outside its ends.

    Straight tangent leads are only candidates: MoveIt must check every pose and
    the execution validator must check the resulting controller spline.
    """
    if (not all(math.isfinite(v) and v > 0 for v in
                (speed_mm_s, acceleration_mm_s2, lead_distance_factor))
            or lead_distance_factor <= 1.0):
        raise ValueError("Lead distance factor must exceed 1 and speed/acceleration must be positive")
    result = copy.deepcopy(data)
    work = np.asarray(data["positions"], dtype=float)
    if work.ndim != 2 or work.shape[1] != 3 or len(work) < 2:
        raise ValueError("Invalid CSV process path for tangent leads")
    ramp_m = (speed_mm_s / 1000.0) ** 2 / (2.0 * acceleration_mm_s2 / 1000.0)
    lead_m = ramp_m * lead_distance_factor
    start_tangent = work[1] - work[0]
    end_tangent = work[-1] - work[-2]
    start_tangent /= np.linalg.norm(start_tangent)
    end_tangent /= np.linalg.norm(end_tangent)
    if not np.all(np.isfinite(start_tangent)) or not np.all(np.isfinite(end_tangent)):
        raise ValueError("CSV endpoints lack finite tangent directions")
    count = max(2, math.ceil(lead_m / 0.002))
    before = [work[0] - start_tangent * distance for distance in
              np.linspace(lead_m, lead_m / count, count)]
    after = [work[-1] + end_tangent * distance for distance in
             np.linspace(lead_m / count, lead_m, count)]
    result["process_positions"] = work.tolist()
    result["process_length_m"] = data["length_m"]
    result["process_start_index"] = count
    result["process_end_index"] = count + len(work) - 1
    result["lead_in_distance_m"] = lead_m
    result["lead_out_distance_m"] = lead_m
    result["positions"] = [p.tolist() for p in before] + work.tolist() + [p.tolist() for p in after]
    for key in ("unoffset_positions", "orientations_xyzw", "tool_axes_base", "surface_normals_base"):
        original = data.get(key)
        if original is None:
            continue
        if key == "unoffset_positions":
            raw = np.asarray(original, dtype=float)
            extra_before = [raw[0] - start_tangent * d for d in
                            np.linspace(lead_m, lead_m / count, count)]
            extra_after = [raw[-1] + end_tangent * d for d in
                           np.linspace(lead_m / count, lead_m, count)]
            result[key] = [p.tolist() for p in extra_before] + raw.tolist() + [p.tolist() for p in extra_after]
        else:
            result[key] = [copy.deepcopy(original[0]) for _ in before] + copy.deepcopy(original) + [
                copy.deepcopy(original[-1]) for _ in after]
    result["length_m"] = data["length_m"] + 2.0 * lead_m
    return result

#로봇에 대한 csv 경로와 statr를 받아서 들어가는것
# A label tcp_z_mm further than this from the URDF TCP is refused: it is almost always a
# unit slip (0.55 meant as 5.5 mm), which would drive the nozzle into the part.
MAX_TCP_Z_SHIFT_MM = 3.0
# Length over which a tcp_z_zones height blends into the label height on each side.
TCP_Z_BLEND_MM = 3.0


def load_path(csv_file, start_file, x_axis, z_axis, orientation_settings=None,
              coordinate_mode="anchor_first", selected_labels=None, label_settings=None,
              csv_to_base_yaw_deg=0.0, tcp_z_reference_mm=None):
    """Load a path CSV as base_link TCP targets.

    tcp_z_reference_mm is the URDF nozzle TCP height. A label setting tcp_z_mm moves
    that label's targets by (tcp_z_mm - reference) against the tool axis (fr5_tool_tcp +Z),
    which is how a nozzle TCP of that height would place the arm.
    """
    if coordinate_mode not in ("anchor_first", "base_link_absolute"):
        raise ValueError("csv_coordinate_mode must be anchor_first or base_link_absolute")
    if coordinate_mode == "base_link_absolute" and (x_axis, z_axis) != ("+x", "+z"):
        raise ValueError("base_link_absolute requires csv_x_axis=+x and csv_z_axis=+z")
    settings = {**DEFAULTS, **({"orientation_mode": "fixed_saved"} if orientation_settings is None else orientation_settings)}
    validate(settings)
    frame_rotation, csv_to_base_yaw_deg = planar_yaw_rotation(csv_to_base_yaw_deg)
    # ``roll_reference_base`` belongs to the source CSV frame as well.  Move
    # it with the data so a legacy CSV has exactly the same physical TCP roll
    # after changing to the native FR5 base frame.
    if settings["roll_reference_mode"] == "base_vector":
        settings = dict(settings)
        settings["roll_reference_base"] = (
            frame_rotation @ np.asarray(settings["roll_reference_base"], dtype=float)).tolist()
        validate(settings)
    csv_file = Path(csv_file).expanduser().absolute()
    csv_bytes = csv_file.read_bytes()
    if start_file:
        start_file = Path(start_file).expanduser().absolute()
        start_bytes = start_file.read_bytes()
        start = yaml.load(start_bytes, Loader=UniqueKeyLoader)
        if (not isinstance(start, dict) or start.get("schema_version") != 1
                or start.get("reference_frame") != "base_link" or start.get("tcp_frame") != "fr5_tool_tcp"
                or start.get("units") != {"position": "m", "orientation": "quaternion_xyzw"}):
            raise ValueError("start_pose_file must be the TCP YAML saved by capture_start.launch.py")
        anchor = finite_vector(start.get("position"), "xyz")
        quaternion = finite_vector(start.get("orientation"), "xyzw")
        norm = math.sqrt(sum(v*v for v in quaternion))
        if abs(norm - 1.0) > 0.01:
            raise ValueError("Start quaternion must have unit length")
        quaternion = [v/norm for v in quaternion]
    else:
        if not (coordinate_mode == "base_link_absolute"
                and settings["orientation_mode"] == "surface_normal"
                and settings["start_orientation"] == "surface_normal"
                and settings["roll_reference_mode"] == "base_vector"):
            raise ValueError("start_pose_file is required unless absolute base coordinates, "
                             "surface_normal orientation/start and base_vector roll are selected")
        start_file, start_bytes = "", b""
        # Unused by this orientation mode; do not report these as a captured pose.
        anchor, quaternion = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
    need_normals = settings["orientation_mode"] == "surface_normal" or (
        settings["offset_direction"] == "surface_normal" and settings["path_offset_m"] > 0)
    csv_text = csv_bytes.decode("utf-8-sig")
    declared_frames = [line.lstrip()[8:].strip().split()
                       for line in csv_text.splitlines()
                       if line.lstrip().startswith("# frame=")]
    if coordinate_mode == "base_link_absolute" and not any(
            fields and fields[0] in ("robot_base", "base_link")
            for fields in declared_frames):
        raise ValueError("base_link_absolute requires a '# frame=robot_base' or '# frame=base_link' CSV comment")
    # AIglass exports include a descriptive comment before the CSV header.
    csv_lines = (line for line in csv_text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    reader = csv.DictReader(csv_lines)
    if reader.fieldnames is not None and {
            "seq", "label", "type", "x", "y", "z", "nx", "ny", "nz", "speed_mm_s", "dispense"
    }.issubset(reader.fieldnames):
        return _load_ai_glass_path(
            reader, csv_file, start_file, csv_bytes, start_bytes, anchor, quaternion,
            x_axis, z_axis, settings, coordinate_mode, selected_labels, label_settings,
            frame_rotation, csv_to_base_yaw_deg, tcp_z_reference_mm)

    if selected_labels is not None or label_settings is not None:
        raise ValueError("id selection and label YAML settings require an AIglass CSV")

    columns = ["global_x_mm", "global_y_mm", "global_z_mm"]
    groups = {key: [f"{key}_{axis}_mm" for axis in "xyz"] for key in ("surface_center", "outer", "inner")}
    required = columns + ([column for group in groups.values() for column in group] if need_normals else [])
    if (reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames)
            or not set(required).issubset(reader.fieldnames)):
        raise ValueError(f"CSV must have unique columns including {required}")
    original = []
    surfaces = {key: [] for key in groups}
    for row_number, row in enumerate(reader, 2):
        try:
            point = [float(row[c]) / 1000.0 for c in columns]
            if need_normals:
                for key, group in groups.items():
                    values = [float(row[c])/1000.0 for c in group]
                    if not all(math.isfinite(v) for v in values):
                        raise ValueError("Non-finite surface coordinate")
                    surfaces[key].append(values)
            if not all(math.isfinite(v) for v in point):
                raise ValueError("Non-finite coordinate")
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid CSV coordinates at row {row_number}: {error}") from error
        original.append(point)
    if not 2 <= len(original) <= 10000:
        raise ValueError("CSV must contain 2..10000 points")
    rotation = np.asarray(axis_matrix(x_axis, z_axis), dtype=float)
    source_to_base = frame_rotation @ rotation
    def transform(points):
        transformed = []

        for point in points:
            if coordinate_mode == "base_link_absolute":
                transformed.append((source_to_base @ np.asarray(point, dtype=float)).tolist())
                continue
            # CSV 첫 번째 점을 기준으로 상대 좌표 계산
            delta = [
                point[i] - original[0][i]
                for i in range(3)
            ]

            # CSV 좌표축 → base_link 좌표축으로 회전
            rotated = source_to_base @ np.asarray(delta, dtype=float)

            # 시작 TCP 위치(anchor)에 경로 배치
            new_point = [
                anchor[i] + float(rotated[i])
                for i in range(3)
            ]

            transformed.append(new_point)

        return transformed


    # 1. CSV 경로를 base_link 기준으로 변환
    positions = transform(original)


    # 2. 원본 경로 길이 계산
    length = sum(
        math.dist(positions[i], positions[i + 1])
        for i in range(len(positions) - 1)
    )

    if length <= 1e-9 or not math.isfinite(length):
        raise ValueError("CSV path has no finite nonzero length")


    # 3. Surface Normal용 좌표 변환
    if need_normals:
        surface_center = transform(surfaces["surface_center"])
        outer = transform(surfaces["outer"])
        inner = transform(surfaces["inner"])
    else:
        surface_center = None
        outer = None
        inner = None


    # 4. 최종 Pose 생성
    poses = generate(
        positions,
        surface_center,
        outer,
        inner,
        quaternion,
        settings
    )
    if not start_file:
        poses["orientation_metrics"]["start_saved_orientation_difference_deg"] = None


    # 5. 최종 Offset 경로 길이 계산
    final_positions = poses["positions"]

    offset_length = sum(
        math.dist(final_positions[i], final_positions[i + 1])
        for i in range(len(final_positions) - 1)
    )


    # 6. 결과 반환
    return {
        **poses,

        "source_length_m": length,
        "length_m": offset_length,

        "saved_position_m": anchor if start_file else None,
        "orientation_xyzw": quaternion if start_file else None,

        "positions": final_positions,
        "rotation_csv_to_base": source_to_base.tolist(),

        "csv_file": str(csv_file),
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),

        "start_pose_file": str(start_file),
        "start_pose_sha256": hashlib.sha256(start_bytes).hexdigest() if start_file else None,

        "csv_first_point_m": positions[0],
        "csv_first_point_source_m": original[0],
        "csv_coordinate_mode": coordinate_mode,
        "csv_to_base_yaw_deg": csv_to_base_yaw_deg,
    }


def _load_ai_glass_path(reader, csv_file, start_file, csv_bytes, start_bytes,
                        anchor, quaternion, x_axis, z_axis, settings, coordinate_mode,
                        selected_labels=None, label_settings=None, frame_rotation=None,
                        csv_to_base_yaw_deg=0.0, tcp_z_reference_mm=None):
    """Load AIglass xyz/normals in saved-TCP-relative or absolute base coordinates."""
    required = {"seq", "label", "type", "x", "y", "z", "nx", "ny", "nz",
                "speed_mm_s", "dispense"}
    if (reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames)
            or not required.issubset(reader.fieldnames)):
        raise ValueError(f"AIglass CSV must have unique columns including {sorted(required)}")

    rows, previous_seq = [], None
    allowed_types = {"approach", "start", "path", "end", "retract"}
    for row_number, row in enumerate(reader, 3):
        try:
            seq = int(row["seq"])
            label = int(row["label"])
            kind = row["type"].strip().lower()
            xyz = np.asarray([float(row[key]) / 1000.0 for key in "xyz"])
            normal = np.asarray([float(row[f"n{key}"]) for key in "xyz"])
            speed = float(row["speed_mm_s"])
            dispense = int(row["dispense"])
            s_mm = None if not row.get("s_mm", "").strip() else float(row["s_mm"])
            if (not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(normal))
                    or not math.isfinite(speed) or speed <= 0):
                raise ValueError("coordinates, normal and speed must be finite; speed must be positive")
            if s_mm is not None and (not math.isfinite(s_mm) or s_mm < 0):
                raise ValueError("s_mm must be blank or a finite nonnegative number")
            if np.linalg.norm(normal) < 1e-12:
                raise ValueError("surface normal must be nonzero")
            if kind not in allowed_types or dispense not in (0, 1):
                raise ValueError("unsupported type or dispense value")
            if previous_seq is not None and seq <= previous_seq:
                raise ValueError("seq values must be strictly increasing")
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Invalid AIglass CSV row {row_number}: {error}") from error
        previous_seq = seq
        rows.append({"seq": seq, "label": label, "type": kind, "xyz": xyz,
                     "normal": normal, "s_mm": s_mm,
                     "speed_mm_s": speed, "dispense": dispense})
    if not 2 <= len(rows) <= 10000:
        raise ValueError("AIglass CSV must contain 2..10000 points")

    # Preserve stroke order and reject labels that reappear later in the file.
    groups, seen_labels = [], set()
    for row in rows:
        if not groups or groups[-1][0]["label"] != row["label"]:
            if row["label"] in seen_labels:
                raise ValueError(f"AIglass label {row['label']} appears in multiple non-contiguous sections")
            seen_labels.add(row["label"])
            groups.append([])
        groups[-1].append(row)
    for group in groups:
        types = [row["type"] for row in group]
        if (len(types) < 5 or types[0] != "approach" or types[1] != "start"
                or types[-2:] != ["end", "retract"]
                or any(kind != "path" for kind in types[2:-2])):
            raise ValueError(
                f"AIglass label {group[0]['label']} must be approach, start, path*, end, retract")
        if group[0]["dispense"] != 0 or group[-1]["dispense"] != 0:
            raise ValueError(f"AIglass label {group[0]['label']} approach/retract must have dispense=0")
        if any(row["dispense"] != 1 for row in group[1:-1]):
            raise ValueError(f"AIglass label {group[0]['label']} start/path/end points must have dispense=1")

    available_labels = [group[0]["label"] for group in groups]
    if selected_labels is not None:
        if (not isinstance(selected_labels, (list, tuple)) or not selected_labels
                or any(type(label) is not int for label in selected_labels)
                or len(set(selected_labels)) != len(selected_labels)
                or any(label not in available_labels for label in selected_labels)):
            raise ValueError("selected_labels must be unique labels present in the AIglass CSV")
        requested = set(selected_labels)
        groups = [group for group in groups if group[0]["label"] in requested]
        groups.sort(key=lambda group: selected_labels.index(group[0]["label"]))
    selected_labels = [group[0]["label"] for group in groups]
    if label_settings is None:
        label_settings = {}
    if not isinstance(label_settings, dict) or set(label_settings) - set(selected_labels):
        raise ValueError("label_settings must contain only selected AIglass labels")

    source_first = rows[0]["xyz"]
    rows = [row for group in groups for row in group]

    rotation = np.asarray(axis_matrix(x_axis, z_axis), dtype=float)
    if frame_rotation is None:
        frame_rotation, csv_to_base_yaw_deg = planar_yaw_rotation(csv_to_base_yaw_deg)
    source_to_base = frame_rotation @ rotation
    if coordinate_mode == "base_link_absolute":
        positions = np.asarray([source_to_base @ row["xyz"] for row in rows])
    else:
        positions = np.asarray([np.asarray(anchor) + source_to_base @ (row["xyz"] - source_first)
                                for row in rows])
    normals = np.asarray([source_to_base @ row["normal"] for row in rows])
    if not np.all(np.isfinite(positions)):
        raise ValueError("Transformed AIglass path contains non-finite coordinates")

    pose_chunks, normal_chunks, axis_chunks = [], [], []
    orientations, labels_metadata = [], []
    max_tilt = max_step = max_deviation = start_difference = 0.0
    index = 0
    for group in groups:
        count = len(group)
        label = group[0]["label"]
        group_settings = dict(settings)
        if label in label_settings:
            group_settings.update({
                "target_max_tilt_deg": label_settings[label]["target_max_tilt_deg"],
                "max_tilt_deg": label_settings[label]["max_tilt_deg"],
                "max_surface_normal_deviation_deg":
                    label_settings[label]["max_surface_normal_deviation_deg"],
            })
        validate(group_settings)
        chunk = generate_from_normals(positions[index:index+count], normals[index:index+count],
                                      quaternion, group_settings)
        tcp_z_mm = (label_settings.get(label) or {}).get("tcp_z_mm")
        tcp_z_zones = (label_settings.get(label) or {}).get("tcp_z_zones") or []
        tcp_shift_m = 0.0
        shift_range_mm = [0.0, 0.0]
        if tcp_z_mm is not None or tcp_z_zones:
            if tcp_z_reference_mm is None:
                raise ValueError(f"Label {label} sets tcp_z_mm/tcp_z_zones but the URDF TCP height is unknown")
            base_mm = float(tcp_z_reference_mm) if tcp_z_mm is None else float(tcp_z_mm)
            tcp_shift_m = (base_mm - float(tcp_z_reference_mm)) / 1000.0
            if abs(tcp_shift_m) * 1000.0 > MAX_TCP_Z_SHIFT_MM:
                raise ValueError(
                    f"Label {label}: tcp_z_mm {float(tcp_z_mm):g} is {tcp_shift_m * 1000.0:+.2f} mm from the "
                    f"URDF TCP {float(tcp_z_reference_mm):g} mm (limit ±{MAX_TCP_Z_SHIFT_MM:g} mm). "
                    f"tcp_z_mm is in millimetres, e.g. 5.5 for 5.5 mm")
            # Per-row TCP height: the label value everywhere; inside a zone the nozzle is held
            # lift_mm higher (height = label value + lift_mm), blending linearly to the label
            # value over TCP_Z_BLEND_MM before and after it (approach/retract rows have no
            # s_mm and keep the label value).
            heights_mm = np.full(count, base_mm)
            for i, row in enumerate(group):
                s_mm = row.get("s_mm")
                if s_mm is None:
                    continue
                for zone in tcp_z_zones:
                    start, end, value = zone["s_from_mm"], zone["s_to_mm"], base_mm + zone["lift_mm"]
                    if start <= s_mm <= end:
                        heights_mm[i] = value
                    elif start - TCP_Z_BLEND_MM < s_mm < start:
                        heights_mm[i] = base_mm + (value - base_mm) * (s_mm - (start - TCP_Z_BLEND_MM)) / TCP_Z_BLEND_MM
                    elif end < s_mm < end + TCP_Z_BLEND_MM:
                        heights_mm[i] = value + (base_mm - value) * (s_mm - end) / TCP_Z_BLEND_MM
            for zone in tcp_z_zones:
                if abs(base_mm + zone["lift_mm"] - float(tcp_z_reference_mm)) > MAX_TCP_Z_SHIFT_MM:
                    raise ValueError(
                        f"Label {label}: tcp_z_zones lift_mm {zone['lift_mm']:g} puts the TCP height at "
                        f"{base_mm + zone['lift_mm']:g} mm, more than ±{MAX_TCP_Z_SHIFT_MM:g} mm from the "
                        f"URDF TCP {float(tcp_z_reference_mm):g} mm")
            shifts_m = (heights_mm - float(tcp_z_reference_mm)) / 1000.0
            shift_range_mm = [float(shifts_m.min() * 1000.0), float(shifts_m.max() * 1000.0)]
            axes = np.asarray(chunk["tool_axes_base"], dtype=float)
            chunk["positions"] = (np.asarray(chunk["positions"], dtype=float)
                                  - shifts_m[:, None] * axes).tolist()
        chunk_q = np.asarray(chunk["orientations_xyzw"], dtype=float)
        if orientations and np.dot(orientations[-1], chunk_q[0]) < 0:
            chunk_q *= -1
        if orientations:
            cross_step = float(np.max(np.degrees(2*np.arccos(np.clip(
                np.abs(np.sum(chunk_q[0] * orientations[-1])), 0.0, 1.0)))))
            max_step = max(max_step, cross_step)
        orientations.extend(chunk_q.tolist())
        pose_chunks.extend(chunk["positions"])
        normal_chunks.extend(chunk["surface_normals_base"])
        axis_chunks.extend(chunk["tool_axes_base"])
        metrics = chunk["orientation_metrics"]
        max_tilt = max(max_tilt, metrics["max_tilt_deg"])
        max_step = max(max_step, metrics["max_step_deg"])
        max_deviation = max(max_deviation, metrics["max_surface_normal_deviation_deg"] or 0.0)
        start_difference = max(start_difference, metrics["start_saved_orientation_difference_deg"])
        labels_metadata.append({
            "label": label, "first_index": index, "last_index": index + count - 1,
            "point_count": count, "process_length_m": sum(
                math.dist(positions[i], positions[i+1])
                for i in range(index+1, index+count-2)),
            "source_speed_mm_s": sorted(set(row["speed_mm_s"] for row in group)),
            "tcp_z_mm": None if tcp_z_mm is None else float(tcp_z_mm),
            "tcp_shift_mm": tcp_shift_m * 1000.0,
            "tcp_z_zones": [dict(zone) for zone in tcp_z_zones],
            "tcp_shift_range_mm": shift_range_mm,
        })
        index += count
    if max_step > settings["max_orientation_step_deg"] + 1e-6:
        raise ValueError(
            f"Orientation step between AIglass strokes is {max_step:.3f} deg; "
            f"limit is {settings['max_orientation_step_deg']:.3f} deg")

    final_positions = np.asarray(pose_chunks)
    length = float(np.sum(np.linalg.norm(np.diff(final_positions, axis=0), axis=1)))
    if not math.isfinite(length) or length <= 1e-9:
        raise ValueError("AIglass path has no finite nonzero length")
    source_length = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    return {
        "positions": final_positions.tolist(), "unoffset_positions": positions.tolist(),
        "orientations_xyzw": orientations, "tool_axes_base": axis_chunks,
        "surface_normals_base": normal_chunks, "orientation_settings": settings,
        "orientation_metrics": {"max_tilt_deg": max_tilt, "max_step_deg": max_step,
                                "max_surface_normal_deviation_deg": max_deviation,
                                "start_saved_orientation_difference_deg": start_difference if start_file else None},
        "start_offset_base_m": [float(v) for v in (final_positions[0] - positions[0])],
        "source_length_m": source_length, "length_m": length,
        "saved_position_m": anchor if start_file else None,
        "orientation_xyzw": quaternion if start_file else None,
        "rotation_csv_to_base": source_to_base.tolist(), "csv_file": str(csv_file),
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "start_pose_file": str(start_file),
        "start_pose_sha256": hashlib.sha256(start_bytes).hexdigest() if start_file else None,
        "csv_first_point_m": positions[0].tolist(),
        "csv_first_point_source_m": source_first.tolist(),
        "csv_coordinate_mode": coordinate_mode,
        "csv_to_base_yaw_deg": csv_to_base_yaw_deg,
        "path_format": "aiglass_xyz_normals_v1", "path_segments": labels_metadata,
        "tcp_z_reference_mm": tcp_z_reference_mm,
        "available_labels": available_labels, "selected_labels": selected_labels,
        "point_metadata": [{key: (value.tolist() if isinstance(value, np.ndarray) else value)
                            for key, value in row.items() if key not in ("xyz", "normal")}
                           for row in rows],
        "dispense_point_count": sum(row["dispense"] for row in rows),
        "source_process_speed_mm_s": sorted(set(
            row["speed_mm_s"] for row in rows if row["dispense"] == 1)),
    }


'''
CSV가 다음이라고 하겠습니다.
global_x_mm  global_y_mm  global_z_mm
100          200          300
110          200          300
120          210          300

meter로 바꾸면:
original = [    [0.100, 0.200, 0.300],    [0.110, 0.200, 0.300],    [0.120, 0.210, 0.300]]


Start TCP가:
anchor = [    0.500,    0.100,    0.400]


이라고 합시다.
그리고:
x_axis = "+x"z_axis = "+z"


라면 rotation은 identity입니다.
첫 점:
\[
P_0-P_0=(0,0,0)
\]
따라서:
Robot P0 =
[0.500, 0.100, 0.400]

두 번째 점:
\[
P_1-P_0
=
(0.010,0,0)
\]
따라서:
Robot P1 =
[0.510, 0.100, 0.400]

세 번째 점:
\[
P_2-P_0
=
(0.020,0.010,0)
\]
따라서:
Robot P2 =
[0.520, 0.110, 0.400]

결과:
CSV:
100,200,300
110,200,300
120,210,300

↓ 상대 형태만 뽑음

0,0,0
10,0,0
20,10,0 mm

↓ Robot Start TCP에 배치

500,100,400
510,100,400
520,110,400 mm
'''
