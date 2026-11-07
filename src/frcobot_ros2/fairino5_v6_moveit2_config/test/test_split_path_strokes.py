"""No hardware: cutting a stroke into separate labels at U/ㄱ zones (split_path_strokes.py)."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
import split_path_strokes as split  # noqa: E402
from label_path_config import config_text, load_label_configs, validate_config  # noqa: E402
from path_preview_data import load_path  # noqa: E402
from path_preview_orientation import DEFAULTS  # noqa: E402

BASE = {"work_speed_m_s": 0.003, "approach_speed_m_s": 0.02, "retreat_speed_m_s": 0.02,
        "target_max_tilt_deg": 10, "max_tilt_deg": 12, "max_surface_normal_deviation_deg": 80}
HEADER = "# frame=robot_base test | side_offset_mm=0 nozzle_standoff_mm=0 overlap_mm=3 lift_mm=2"


def stroke_rows(label, seq, x0, length, y, step=0.3):
    """approach, start, path*, end, retract of a straight +x stroke on z=0 with normal +z."""
    count = int(round(length / step))
    rows = [[seq, label, "approach", x0, y, 2.0, 0, 0, 1, "", 120, 0]]
    for i in range(count + 1):
        kind = "start" if i == 0 else ("end" if i == count else "path")
        rows.append([seq + 1 + i, label, kind, x0 + i * step, y, 0.0, 0, 0, 1, f"{i * step:.4f}",
                     120 if i == 0 else 3.3, 1])
    rows.append([seq + count + 2, label, "retract", x0 + count * step, y, 2.0, 0, 0, 1, "", 120, 0])
    return rows


def write_csv(path):
    rows = stroke_rows(1, 0, -600.0, 30.0, 10.0)
    rows += stroke_rows(2, rows[-1][0] + 1, -600.0, 6.0, 20.0)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        stream.write(HEADER + "\n")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(split.COLUMNS)
        writer.writerows(rows)


def write_yamls(folder):
    folder.mkdir(parents=True)
    one = validate_config({"id": 1, **BASE, "tcp_z_mm": 6.75,
                           "speed_zones": [{"s_from_mm": 10, "s_to_mm": 15, "speed_m_s": 0.002},
                                           {"s_from_mm": 20, "s_to_mm": 22, "speed_m_s": 0.0015}],
                           "tcp_z_zones": [{"s_from_mm": 5, "s_to_mm": 25, "lift_mm": 1.0}]}, 1)
    (folder / "label_1.yaml").write_text("# tuned by hand\n" + config_text(one), encoding="utf-8")
    two = validate_config({"id": 2, **BASE, "work_speed_m_s": 0.002}, 2)
    (folder / "label_2.yaml").write_text(config_text(two), encoding="utf-8")


def read(path):
    return [row for row in csv.DictReader(line for line in open(path, encoding="utf-8") if not line.startswith("#"))]


def by_label(rows):
    labels = {}
    for row in rows:
        labels.setdefault(int(row["label"]), []).append(row)
    return labels


def xyz(row):
    return np.array([float(row[k]) for k in "xyz"])


class SplitTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        self.source = self.tmp / "set_a" / "path9.csv"
        self.source.parent.mkdir()
        write_csv(self.source)
        self.yaml_dir = self.tmp / "part9_path" / "yaml_file"
        write_yamls(self.yaml_dir)
        self.out = self.tmp / "set_b" / "path9.csv"

    def run_tool(self, *extra):
        split.main([str(self.source), "--label", "1", "--zones", "10-15", "--out", str(self.out),
                    "--yaml-dir", str(self.yaml_dir), *extra])

    def test_zone_becomes_its_own_label_and_the_rest_is_renumbered(self):
        self.run_tool()
        labels = by_label(read(self.out))
        self.assertEqual(sorted(labels), [1, 2, 3, 4])
        for rows in labels.values():
            types = [r["type"] for r in rows]
            self.assertEqual(types[:2] + types[-2:], ["approach", "start", "end", "retract"])
            self.assertTrue(all(t == "path" for t in types[2:-2]))
            self.assertEqual([r["dispense"] for r in rows[:1] + rows[-1:]], ["0", "0"])
            self.assertEqual(rows[1]["s_mm"], "0.0000")
            self.assertEqual(rows[1]["speed_mm_s"], "120")
            self.assertEqual(rows[2]["speed_mm_s"], "3.3")
        seqs = [int(r["seq"]) for rows in labels.values() for r in rows]
        self.assertEqual(seqs, list(range(len(seqs))))
        # Piece 1: 0..10 mm, piece 2 (the zone): restarts 0.5 mm before the cut and ends at 15 mm.
        self.assertAlmostEqual(xyz(labels[1][-2])[0], -590.0, places=4)
        self.assertAlmostEqual(xyz(labels[2][1])[0], -590.5, places=4)
        self.assertAlmostEqual(xyz(labels[2][-2])[0], -585.0, places=4)
        self.assertAlmostEqual(float(labels[2][-2]["s_mm"]), 5.5, places=3)
        self.assertAlmostEqual(xyz(labels[3][1])[0], -585.5, places=4)
        self.assertAlmostEqual(xyz(labels[3][-2])[0], -570.0, places=4)
        # New stops lift 2 mm along the normal; the original first approach and last retract are kept.
        np.testing.assert_allclose(xyz(labels[1][-1]) - xyz(labels[1][-2]), [0, 0, 2.0], atol=1e-4)
        np.testing.assert_allclose(xyz(labels[2][0]) - xyz(labels[2][1]), [0, 0, 2.0], atol=1e-4)
        np.testing.assert_allclose(xyz(labels[1][0]), [-600.0, 10.0, 2.0], atol=1e-4)
        np.testing.assert_allclose(xyz(labels[3][-1]), [-570.0, 10.0, 2.0], atol=1e-4)
        # Label 4 is the untouched old label 2.
        self.assertEqual(len(labels[4]), 21 + 2)
        # No interpolated point sits on top of an original one.
        for rows in labels.values():
            points = np.array([xyz(r) for r in rows[1:-1]])
            self.assertGreater(np.linalg.norm(np.diff(points, axis=0), axis=1).min(), split.SNAP_MM)

    def test_yamls_follow_the_new_numbering_with_rebased_zones(self):
        self.run_tool()
        docs = {n: yaml.safe_load((self.yaml_dir / f"label_{n}.yaml").read_text()) for n in (1, 2, 3, 4)}
        self.assertEqual([docs[n]["id"] for n in (1, 2, 3, 4)], [1, 2, 3, 4])
        self.assertEqual(docs[1]["work_speed_m_s"], 0.003)
        self.assertEqual(docs[1]["speed_zones"], [])
        self.assertEqual(docs[1]["tcp_z_zones"], [{"s_from_mm": 5.0, "s_to_mm": 10.0, "lift_mm": 1.0}])
        self.assertIsNone(docs[1]["dispense_on_dwell_sec"])
        # The zone piece takes the zone speed and the start hold; its own zone is gone.
        self.assertEqual(docs[2]["work_speed_m_s"], 0.002)
        self.assertEqual(docs[2]["dispense_on_dwell_sec"], 0.5)
        self.assertEqual(docs[2]["speed_zones"], [])
        self.assertEqual(docs[2]["tcp_z_zones"], [{"s_from_mm": 0.5, "s_to_mm": 5.5, "lift_mm": 1.0}])
        self.assertEqual(docs[2]["tcp_z_mm"], 6.75)
        # The piece after it: zones measured from its own start (14.5 mm of the parent stroke).
        self.assertEqual(docs[3]["speed_zones"], [{"s_from_mm": 5.5, "s_to_mm": 7.5, "speed_m_s": 0.0015}])
        self.assertEqual(docs[3]["tcp_z_zones"], [{"s_from_mm": 0.5, "s_to_mm": 10.5, "lift_mm": 1.0}])
        self.assertEqual(docs[3]["dispense_on_dwell_sec"], 0.5)   # every restart holds
        self.assertIsNone(docs[4]["dispense_on_dwell_sec"])
        self.assertEqual(docs[4]["work_speed_m_s"], 0.002)
        for n in (1, 2, 3, 4):
            self.assertIn("split_path_strokes.py", (self.yaml_dir / f"label_{n}.yaml").read_text().splitlines()[0])
        # The hand-tuned parents were backed up.
        backup = self.yaml_dir / "before_split_set_a"
        self.assertTrue((backup / "label_1.yaml").read_text().startswith("# tuned by hand"))
        self.assertTrue((backup / "label_2.yaml").is_file())

    def test_generated_yamls_are_refused_as_parents_but_the_backup_works(self):
        self.run_tool()
        first = {n: (self.yaml_dir / f"label_{n}.yaml").read_text() for n in (1, 2, 3, 4)}
        with self.assertRaisesRegex(ValueError, "parent-yaml-dir"):
            self.run_tool()
        self.run_tool("--parent-yaml-dir", str(self.yaml_dir / "before_split_set_a"))
        self.assertEqual({n: (self.yaml_dir / f"label_{n}.yaml").read_text() for n in (1, 2, 3, 4)}, first)

    def test_zone_options_and_plain_cuts(self):
        self.run_tool("--zone-speed-m-s", "0.001", "--hold-sec", "1.5", "--cut-at", "25", "--overlap-mm", "0")
        labels = by_label(read(self.out))
        self.assertEqual(sorted(labels), [1, 2, 3, 4, 5])
        self.assertAlmostEqual(xyz(labels[3][1])[0], -585.0, places=4)   # no overlap
        self.assertAlmostEqual(xyz(labels[4][1])[0], -575.0, places=4)   # plain cut at 25 mm
        docs = {n: yaml.safe_load((self.yaml_dir / f"label_{n}.yaml").read_text()) for n in (2, 4)}
        self.assertEqual((docs[2]["work_speed_m_s"], docs[2]["dispense_on_dwell_sec"]), (0.001, 1.5))
        self.assertEqual((docs[4]["work_speed_m_s"], docs[4]["dispense_on_dwell_sec"]), (0.003, 1.5))

    def test_mid_of_cuts_a_corner_at_its_half_turn_point(self):
        # An L: 15 mm along +x, then 15 mm along +y; the corner is at s = 15.
        rows = [[0, 1, "approach", -600.0, 0.0, 2.0, 0, 0, 1, "", 120, 0]]
        points = [(-600.0 + 0.3 * i, 0.0) for i in range(51)] + [(-585.0, 0.3 * i) for i in range(1, 51)]
        for i, (x, y) in enumerate(points):
            kind = "start" if i == 0 else ("end" if i == len(points) - 1 else "path")
            rows.append([i + 1, 1, kind, x, y, 0.0, 0, 0, 1, f"{0.3 * i:.4f}", 120 if i == 0 else 3.3, 1])
        rows.append([len(points) + 1, 1, "retract", -585.0, 15.0, 2.0, 0, 0, 1, "", 120, 0])
        with open(self.source, "w", encoding="utf-8", newline="") as stream:
            stream.write(HEADER + "\n")
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(split.COLUMNS)
            writer.writerows(rows)
        split.main([str(self.source), "--label", "1", "--mid-of", "10-20", "--out", str(self.out),
                    "--yaml-dir", str(self.yaml_dir)])
        labels = by_label(read(self.out))
        self.assertEqual(sorted(labels), [1, 2])
        end1, start2 = xyz(labels[1][-2]), xyz(labels[2][1])
        self.assertLess(abs(end1[0] - -585.0) + abs(end1[1]), 0.5)          # cut at the corner
        self.assertAlmostEqual(np.linalg.norm(start2 - end1), 0.5, places=2)  # overlap back along +x
        docs = {n: yaml.safe_load((self.yaml_dir / f"label_{n}.yaml").read_text()) for n in (1, 2)}
        self.assertIsNone(docs[1]["dispense_on_dwell_sec"])
        self.assertEqual(docs[2]["dispense_on_dwell_sec"], 0.5)
        self.assertEqual(docs[2]["speed_zones"], [{"s_from_mm": 5.5, "s_to_mm": 7.5, "speed_m_s": 0.0015}])
        split.main([str(self.source), "--label", "1", "--mid-of", "10-20", "--out", str(self.out),
                    "--yaml-dir", str(self.yaml_dir), "--parent-yaml-dir", str(self.yaml_dir / "before_split_set_a"),
                    "--fixed-speed-m-s", "0.003"])
        docs = {n: yaml.safe_load((self.yaml_dir / f"label_{n}.yaml").read_text()) for n in (1, 2)}
        self.assertEqual([(d["work_speed_m_s"], d["speed_zones"]) for d in docs.values()], [(0.003, [])] * 2)
        self.assertEqual(docs[2]["dispense_on_dwell_sec"], 0.5)
        with self.assertRaisesRegex(ValueError, "no corner"):
            split.main([str(self.source), "--label", "1", "--mid-of", "2-8", "--out", str(self.out)])

    def test_parent_csv_maps_s_values_onto_a_moved_copy(self):
        # A copy of the source stretched 10 % along x (same rows): s on it is 1.1 x the parent's.
        rows = read(self.source)
        moved = self.tmp / "moved" / "path9.csv"
        moved.parent.mkdir()
        with open(moved, "w", encoding="utf-8", newline="") as stream:
            stream.write(HEADER + "\n")
            writer = csv.DictWriter(stream, fieldnames=split.COLUMNS, lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({**r, "x": f"{-600.0 + (float(r['x']) + 600.0) * 1.1:.5f}"})
        split.main([str(moved), "--parent-csv", str(self.source), "--label", "1", "--zones", "10-15",
                    "--out", str(self.out), "--yaml-dir", str(self.yaml_dir)])
        labels = by_label(read(self.out))
        self.assertAlmostEqual(xyz(labels[1][-2])[0], -589.0, places=3)   # parent s 10 -> 11 mm
        self.assertAlmostEqual(xyz(labels[2][-2])[0], -583.5, places=3)   # parent s 15 -> 16.5 mm
        docs = {n: yaml.safe_load((self.yaml_dir / f"label_{n}.yaml").read_text()) for n in (1, 3)}
        # Parent tcp_z_zone 5~25 mm and speed zone 20~22 mm are mapped too (x1.1), then rebased.
        self.assertEqual(docs[1]["tcp_z_zones"], [{"s_from_mm": 5.5, "s_to_mm": 11.0, "lift_mm": 1.0}])
        self.assertEqual(docs[3]["speed_zones"], [{"s_from_mm": 6.0, "s_to_mm": 8.2, "speed_m_s": 0.0015}])
        short = self.tmp / "short.csv"
        short.write_text("\n".join([HEADER, ",".join(split.COLUMNS)] +
                                    [",".join(r[c] for c in split.COLUMNS) for r in rows if r["type"] != "path" or int(r["seq"]) % 2]))
        with self.assertRaisesRegex(ValueError, "same rows"):
            split.main([str(moved), "--parent-csv", str(short), "--label", "1", "--zones", "10-15", "--out", str(self.out)])

    def test_bad_cuts_are_rejected(self):
        for zones in ("40-45", "9.8-10.2,10.5-15"):
            with self.assertRaises(ValueError):
                split.main([str(self.source), "--label", "1", "--zones", zones, "--out", str(self.out)])
        with self.assertRaises(ValueError):
            split.main([str(self.source), "--label", "7", "--zones", "10-15", "--out", str(self.out)])

    def test_output_loads_like_any_aiglass_csv(self):
        self.run_tool()
        cfg = yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())["preview_path"]["ros__parameters"]
        bundle = load_label_configs(self.out, "all", self.yaml_dir.parent, {**BASE})
        self.assertEqual(bundle["selected_labels"], [1, 2, 3, 4])
        data = load_path(self.out, "", cfg["csv_x_axis"], cfg["csv_z_axis"], {k: cfg[k] for k in DEFAULTS},
                         cfg["csv_coordinate_mode"], bundle["selected_labels"], bundle["configs"],
                         cfg["csv_to_base_yaw_deg"], 6.7)
        self.assertEqual([s["label"] for s in data["path_segments"]], [1, 2, 3, 4])
        steps = np.linalg.norm(np.diff(np.asarray(data["positions"]), axis=0), axis=1)
        self.assertGreater(steps.min(), 1e-5)


if __name__ == "__main__":
    unittest.main()
