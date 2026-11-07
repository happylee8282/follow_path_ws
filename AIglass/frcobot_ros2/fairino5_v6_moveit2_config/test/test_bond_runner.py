"""No hardware: hot-key runner command building and part discovery."""
from pathlib import Path
import signal
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bond_runner


def load_preview_execute():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "preview_execute_launch", Path(__file__).resolve().parents[1] / "launch/preview_execute.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BondRunnerTest(unittest.TestCase):
    def test_command_runs_the_part_for_real_and_lets_overrides_win(self):
        command = bond_runner.launch_command(3, ["dispense_enabled:=false", "check_only:=true"])
        self.assertEqual(command[:4], ["ros2", "launch", "fairino5_v6_moveit2_config",
                                       "preview_execute.launch.py"])
        self.assertIn("part:=3", command)
        self.assertIn("service_timeout_sec:=300.0", command)
        self.assertIn("dispense_enabled:=false", command)
        self.assertIn("check_only:=true", command)
        self.assertNotIn("check_only:=false", command)

    def test_default_run_moves_the_robot(self):
        self.assertIn("check_only:=false", bond_runner.launch_command(1, []))

    def test_bad_extra_argument_is_rejected(self):
        with self.assertRaises(ValueError):
            bond_runner.launch_command(1, ["dispense_enabled=false"])

    def test_parts_come_from_the_current_path_set(self):
        parts = bond_runner.available_parts()
        self.assertEqual(parts, {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5})
        with open(bond_runner.PATH_SET / "path1.csv", encoding="utf-8") as stream:
            labels = {line.split(",")[1] for line in stream
                      if not line.startswith("#") and not line.startswith("seq")}
        self.assertEqual(bond_runner.label_count(1), len(labels))

    def test_test_entry_runs_the_dispense_test_path(self):
        command = bond_runner.launch_command("test", [])
        self.assertIn("part:=test", command)
        self.assertIn("check_only:=false", command)
        self.assertTrue(bond_runner.TEST_CSV.is_file())
        self.assertEqual(bond_runner.label_count("test"), 1)
        launch = load_preview_execute()
        selection = launch.part_selections("test")
        self.assertTrue(selection["csv_file"].endswith("path_div/dispense_test_path.csv"))
        package = Path(__file__).resolve().parents[1]
        label_dir = package / selection["label_path_dir"].split("fairino5_v6_moveit2_config/", 1)[1]
        self.assertTrue((label_dir / "yaml_file/label_1.yaml").is_file())
        with self.assertRaises(RuntimeError):
            launch.part_selections("x")

    def test_launch_does_not_inherit_an_ignored_ctrl_c(self):
        seen = {}

        def fake_call(command, **kwargs):
            seen["handler"] = signal.getsignal(signal.SIGINT)
            return 0

        with patch.object(bond_runner.subprocess, "call", fake_call), \
                patch.object(bond_runner, "last_result", lambda after: ("SUCCEEDED", None)):
            bond_runner.run_part(3, [])
        self.assertTrue(callable(seen["handler"]))  # reset to default in the exec'd launch
        self.assertIsNot(seen["handler"], signal.SIG_IGN)

    def test_home_runs_init_set_home_once_from_the_workspace(self):
        seen = {}

        def fake_call(command, **kwargs):
            seen.update(command=command, cwd=kwargs.get("cwd"), handler=signal.getsignal(signal.SIGINT))
            return 0

        with patch.object(bond_runner.subprocess, "call", fake_call):
            self.assertEqual(bond_runner.go_home(), 0)
        self.assertEqual(seen["command"], ["ros2", "run", "fairino5_v6_moveit2_config",
                                           "init_set_home", "--once"])
        self.assertEqual(seen["cwd"], str(bond_runner.WORKSPACE))
        self.assertIsNot(seen["handler"], signal.SIG_IGN)


if __name__ == "__main__":
    unittest.main()
