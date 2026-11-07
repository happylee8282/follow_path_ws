"""No hardware: reuse of an unchanged preview bundle and of a passed validation."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from launch import LaunchContext

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
from execute_path import ExecutePath


def load_launch():
    spec = importlib.util.spec_from_file_location(
        "preview_execute_launch", PACKAGE / "launch/preview_execute.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreviewReuseTest(unittest.TestCase):
    def setUp(self):
        self.launch = load_launch()

    def test_package_preview_settings_are_all_known(self):
        # preview_path.launch.py refuses the whole YAML on one unknown key (2026-11-03 verify failure).
        import yaml
        settings = yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())
        self.assertEqual(set(settings["preview_path"]["ros__parameters"]) - self.launch.PREVIEW.KNOWN, set())

    def context(self, tmp, **values):
        params = tmp / "path_preview.yaml"
        params.write_text(
            "preview_path:\n  ros__parameters:\n"
            f"    csv_file: {tmp / 'path1.csv'}\n    label_path_dir: {tmp / 'labels'}\n"
            f"    reference_dir: {tmp / 'fin_json'}\n    start_pose_file: ''\n")
        (tmp / "path1.csv").write_text("seq,label\n0,1\n")
        (tmp / "labels/yaml_file").mkdir(parents=True)
        (tmp / "labels/yaml_file/label_1.yaml").write_text("id: 1\n")
        context = LaunchContext()
        context.launch_configurations.update({name: "" for name in self.launch.PREVIEW.OVERRIDES})
        context.launch_configurations.update(preview_params_file=str(params), **values)
        return context

    def test_inputs_change_with_csv_label_yaml_and_overrides(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            context = self.context(tmp, id_real="1")
            key = self.launch.inputs_key(self.launch.preview_inputs(context))
            self.assertEqual(key, self.launch.inputs_key(self.launch.preview_inputs(context)))
            (tmp / "labels/yaml_file/label_1.yaml").write_text("id: 1\nwork_speed_m_s: 0.004\n")
            after_yaml = self.launch.inputs_key(self.launch.preview_inputs(context))
            self.assertNotEqual(key, after_yaml)
            (tmp / "path1.csv").write_text("seq,label\n0,1\n1,1\n")
            after_csv = self.launch.inputs_key(self.launch.preview_inputs(context))
            self.assertNotEqual(after_yaml, after_csv)
            context.launch_configurations["id_real"] = "1-2"
            self.assertNotEqual(after_csv, self.launch.inputs_key(self.launch.preview_inputs(context)))

    def test_reusable_bundle_needs_matching_key_and_planned_result(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for run, key, status, case in (("a", "k1", "PLANNED", "c"), ("b", "k2", "PLANNED", "c"),
                                           ("c", "k3", "FAILED", "c"), ("d", "k4", "PLANNED", None)):
                (root / run).mkdir()
                (root / run / "preview_inputs.json").write_text(json.dumps({"key": key}))
                (root / run / "result.json").write_text(json.dumps(
                    {"status": status, "case_obstacle_sha256": case}))
            self.assertEqual(self.launch.reusable_bundle(root, "k2"), root / "b/result.json")
            self.assertIsNone(self.launch.reusable_bundle(root, "k3"))
            self.assertIsNone(self.launch.reusable_bundle(root, "k4"))  # planned without the case
            self.assertIsNone(self.launch.reusable_bundle(root, "missing"))


class ValidationReuseTest(unittest.TestCase):
    def node(self, tmp, mode="minimal"):
        values = {"validation_mode": mode, "minimal_service_interval_sec": 1.0,
                  "validation_step_sec": 0.05, "validation_joint_step_rad": 0.02}
        warnings = []
        node = SimpleNamespace(
            reference_dir=str(tmp), value=values.__getitem__,
            preview={"execution_trajectory_sha256": "t", "kinematic_model_sha256": "k",
                     "semantic_model_sha256": "s"},
            limits={"j1": [-3.0, 3.0, 0.6, 1.4]},
            get_logger=lambda: SimpleNamespace(warning=warnings.append))
        for name in ("validation_cache_key", "cached_validations", "remember_validation"):
            setattr(node, name, getattr(ExecutePath, name).__get__(node))
        return node

    def test_key_depends_on_scene_limits_and_mode(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            node = self.node(Path(name))
            key = node.validation_cache_key("scene-a")
            self.assertEqual(key, node.validation_cache_key("scene-a"))
            self.assertNotEqual(key, node.validation_cache_key("scene-b"))
            self.assertNotEqual(key, self.node(Path(name), "full").validation_cache_key("scene-a"))
            node.limits = {"j1": [-3.0, 3.0, 0.6, 0.7]}
            self.assertNotEqual(key, node.validation_cache_key("scene-a"))

    def test_remembered_keys_round_trip_and_stay_bounded(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            node = self.node(Path(name))
            self.assertEqual(node.cached_validations(), [])
            for index in range(25):
                node.remember_validation(f"k{index}")
            node.remember_validation("k3")
            keys = node.cached_validations()
            self.assertEqual(len(keys), 20)
            self.assertEqual(keys[-1], "k3")
            self.assertNotIn("k0", keys)
            (Path(name) / "validation_cache.json").write_text("not json")
            self.assertEqual(node.cached_validations(), [])


class PreviewServiceRetryTest(unittest.TestCase):
    def test_unanswered_request_is_resent_through_a_new_client(self):
        import itertools
        from concurrent.futures import Future
        from unittest.mock import patch
        sys.path.insert(0, str(PACKAGE / "scripts"))
        import preview_path
        created, destroyed, calls = [], [], []

        class Client:
            def __init__(self, answer):
                self.answer = answer

            def wait_for_service(self, timeout_sec):
                return True

            def call_async(self, request):
                calls.append(request)
                future = Future()
                if self.answer:
                    future.set_result("reply")
                return future

        answers = iter([False, True])  # first client never answers, second does
        values = {"service_timeout_sec": 10.0, "service_attempt_sec": 0.2}
        warnings = []
        node = SimpleNamespace(value=values.__getitem__,
                               create_client=lambda kind, name: created.append(name) or Client(next(answers)),
                               destroy_client=destroyed.append,
                               get_logger=lambda: SimpleNamespace(warn=warnings.append, info=lambda m: None))
        clock = itertools.count(0.0, 0.05)
        with patch.object(preview_path.rclpy, "spin_once", lambda *a, **k: None), \
                patch.object(preview_path.rclpy, "ok", lambda: True), \
                patch.object(preview_path.time, "monotonic", lambda: next(clock)):
            reply = preview_path.PreviewPath.service(node, object, "/compute_ik", "request")
        self.assertEqual(reply, "reply")
        self.assertEqual(created, ["/compute_ik", "/compute_ik"])
        self.assertEqual(len(destroyed), 1)
        self.assertEqual(calls, ["request", "request"])
        self.assertTrue(warnings)


class InputChangeDuringMotionTest(unittest.TestCase):
    def node(self, tmp, goal_sent):
        from execute_path import digest
        files = {}
        for name in ("path1.csv", "label_1.yaml", "execution_trajectory.json"):
            path = tmp / name
            path.write_text("v1")
            files[path] = digest(b"v1")
        warnings = []
        node = SimpleNamespace(files=files, editable_after_motion={tmp / "path1.csv", tmp / "label_1.yaml"},
                               report={"goal_sent": goal_sent},
                               get_logger=lambda: SimpleNamespace(warn=warnings.append))
        node.recheck_files = ExecutePath.recheck_files.__get__(node)
        return node, warnings

    def test_before_motion_any_change_stops(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            node, _ = self.node(Path(name), goal_sent=False)
            (Path(name) / "label_1.yaml").write_text("v2")
            with self.assertRaises(ValueError):
                node.recheck_files()

    def test_after_motion_csv_and_label_yaml_edits_only_warn(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            node, warnings = self.node(Path(name), goal_sent=True)
            (Path(name) / "label_1.yaml").write_text("v2")
            (Path(name) / "path1.csv").unlink()
            node.recheck_files()
            node.recheck_files()  # warned once per file
            self.assertEqual(len(warnings), 2)
            self.assertEqual(len(node.report["inputs_changed_during_motion"]), 2)

    def test_after_motion_bundle_files_still_stop(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            node, _ = self.node(Path(name), goal_sent=True)
            (Path(name) / "execution_trajectory.json").write_text("v2")
            with self.assertRaises(ValueError):
                node.recheck_files()


if __name__ == "__main__":
    unittest.main()
