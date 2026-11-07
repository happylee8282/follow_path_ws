"""Per-label configuration, selection, and quaternion export without hardware."""

import csv
import io
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))

from label_path_config import (load_label_configs, should_publish_quaternion_csvs,
                               write_quaternion_csvs)
from path_preview_data import load_path
from path_preview_orientation import DEFAULTS


def settings():
    return yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())[
        "preview_path"]["ros__parameters"]


def defaults(config):
    return {
        "work_speed_m_s": config["target_tcp_speed_mm_s"] / 1000.0,
        "approach_speed_m_s": config["default_approach_speed_m_s"],
        "retreat_speed_m_s": config["default_retreat_speed_m_s"],
        "target_max_tilt_deg": config["target_max_tilt_deg"],
        "max_tilt_deg": config["max_tilt_deg"],
        "max_surface_normal_deviation_deg":
            config["max_surface_normal_deviation_deg"],
    }


def test_single_creates_yaml_and_never_overwrites_tuning(tmp_path):
    config = settings()
    source = PACKAGE / "test/data/bonding_path1019_part1_path.csv"
    bundle = load_label_configs(source, "2", tmp_path, defaults(config))
    assert bundle["selected_labels"] == [2]
    assert len(bundle["created_files"]) == 1
    tuned = tmp_path / "yaml_file/label_2.yaml"
    document = yaml.safe_load(tuned.read_text())
    document["work_speed_m_s"] = 0.002
    tuned.write_text(yaml.safe_dump(document, sort_keys=False))
    loaded = load_label_configs(source, "2", tmp_path, defaults(config))
    assert loaded["created_files"] == []
    assert loaded["configs"][2]["work_speed_m_s"] == 0.002
    assert loaded["configs"][2]["target_max_tilt_deg"] == config["target_max_tilt_deg"]


def test_inclusive_range_loads_each_yaml_in_csv_order(tmp_path):
    config = settings()
    source = PACKAGE / "test/data/bonding_path1019_part1_path.csv"
    bundle = load_label_configs(source, "2-4", tmp_path, defaults(config))
    assert bundle["selector"] == "2-4"
    assert bundle["selected_labels"] == [2, 3, 4]
    assert bundle["edit_mode"] is False
    assert bundle["created_files"] == []
    assert not (tmp_path / "yaml_file").exists()
    assert [record["id"] for record in bundle["records"]] == [2, 3, 4]
    assert {record["source"] for record in bundle["records"]} == {
        "path_preview_defaults_in_memory"}
    data = load_path(
        source, "", config["csv_x_axis"], config["csv_z_axis"],
        {key: config[key] for key in DEFAULTS}, config["csv_coordinate_mode"],
        bundle["selected_labels"], bundle["configs"], config["csv_to_base_yaw_deg"])
    assert [segment["label"] for segment in data["path_segments"]] == [2, 3, 4]
    assert {row["label"] for row in data["point_metadata"]} == {2, 3, 4}


def test_skip_true_drops_a_label_from_multi_label_runs_but_not_single(tmp_path):
    config = settings()
    source = PACKAGE / "test/data/bonding_path1019_part1_path.csv"
    load_label_configs(source, "3", tmp_path, defaults(config))  # creates label_3.yaml
    tuned = tmp_path / "yaml_file/label_3.yaml"
    assert "skip: false" in tuned.read_text()
    tuned.write_text(tuned.read_text().replace("skip: false", "skip: true"))
    bundle = load_label_configs(source, "2-4", tmp_path, defaults(config))
    assert bundle["selected_labels"] == [2, 4]
    assert bundle["skipped_labels"] == [3]
    assert set(bundle["configs"]) == {2, 4}
    assert [record["id"] for record in bundle["records"]] == [2, 4]
    data = load_path(
        source, "", config["csv_x_axis"], config["csv_z_axis"],
        {key: config[key] for key in DEFAULTS}, config["csv_coordinate_mode"],
        bundle["selected_labels"], bundle["configs"], config["csv_to_base_yaw_deg"])
    assert [segment["label"] for segment in data["path_segments"]] == [2, 4]
    single = load_label_configs(source, "3", tmp_path, defaults(config))
    assert single["selected_labels"] == [3] and single["skipped_labels"] == []
    tuned.write_text(tuned.read_text().replace("skip: true", "skip: yes_please"))
    with pytest.raises(ValueError, match="skip must be"):
        load_label_configs(source, "3", tmp_path, defaults(config))


def test_all_check_uses_defaults_without_creating_yaml(tmp_path):
    config = settings()
    source = PACKAGE / "test/data/bonding_path1019_part1_path.csv"
    bundle = load_label_configs(source, "all", tmp_path, defaults(config))
    assert bundle["selected_labels"] == list(range(1, 21))
    assert bundle["edit_mode"] is False
    assert bundle["created_files"] == []
    assert not (tmp_path / "yaml_file").exists()


def test_only_single_and_complete_all_are_allowed_to_publish_quaternion_csvs(tmp_path):
    config = settings()
    source = PACKAGE / "test/data/bonding_path1019_part1_path.csv"
    single = load_label_configs(source, "2", tmp_path / "single", defaults(config))
    ranged = load_label_configs(source, "2-4", tmp_path / "range", defaults(config))
    complete = load_label_configs(source, "all", tmp_path / "all", defaults(config))
    assert should_publish_quaternion_csvs(single)
    assert not should_publish_quaternion_csvs(ranged)
    assert should_publish_quaternion_csvs(complete)


def test_selected_label_and_success_csv_have_requested_schema_and_speeds(tmp_path):
    config = settings()
    source = PACKAGE / "test/data/bonding_path1019_part1_path.csv"
    bundle = load_label_configs(source, "2", tmp_path, defaults(config))
    data = load_path(
        source, "", config["csv_x_axis"], config["csv_z_axis"],
        {key: config[key] for key in DEFAULTS}, config["csv_coordinate_mode"],
        bundle["selected_labels"], bundle["configs"], config["csv_to_base_yaw_deg"])
    assert data["selected_labels"] == [2]
    assert len(data["path_segments"]) == 1
    assert all(row["label"] == 2 for row in data["point_metadata"])
    outputs = write_quaternion_csvs(data, bundle)
    assert len(outputs) == 1
    rows = list(csv.DictReader(io.StringIO(Path(outputs[0]["file"]).read_text())))
    assert list(rows[0]) == ["seq", "label", "type", "x", "y", "z", "nx", "ny", "nz",
                            "qx", "qy", "qz", "qw", "s_mm", "speed_mm_s", "dispense"]
    assert len(rows) == data["path_segments"][0]["point_count"]
    assert {int(row["label"]) for row in rows} == {2}
    assert float(rows[0]["speed_mm_s"]) == config["default_approach_speed_m_s"] * 1000.0
    assert float(next(row for row in rows if row["type"] == "path")["speed_mm_s"]) == config["target_tcp_speed_mm_s"]
    assert float(rows[-1]["speed_mm_s"]) == config["default_retreat_speed_m_s"] * 1000.0
    quaternion = np.asarray([float(rows[0][key]) for key in ("qx", "qy", "qz", "qw")])
    assert abs(np.linalg.norm(quaternion) - 1.0) < 1e-9
