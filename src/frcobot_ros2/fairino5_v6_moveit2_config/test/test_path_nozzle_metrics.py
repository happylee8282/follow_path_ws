"""The assumed nozzle window must include the lead-in and stop at the actual CSV end."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from path_nozzle_metrics import enter_to_csv_end_metrics, preview_tcp_path_to_time


FULL = np.array([[-2., 0., 0.], [-1., 0., 0.], [0., 0., 0.],
                 [1., 0., 0.], [2., 0., 0.]])
CSV = FULL[2:4]


def row(x, seconds, stamp=None):
    return {"tf_tcp_x_m": x, "tf_tcp_y_m": 0., "tf_tcp_z_m": 0.,
            "trajectory_time_sec": seconds,
            "tf_stamp_sec": seconds if stamp is None else stamp}


def test_enter_includes_lead_and_stops_before_first_lead_out_sample():
    rows = [row(-2., 0.0), row(-0.5, 0.1), row(-0.5, 0.2, 0.1),
            row(0.5, 0.3), row(1.1, 0.4), row(1.5, 0.5)]
    metric = enter_to_csv_end_metrics(rows, FULL, CSV, 2, 3,
                                      "1970-01-01T00:00:00+00:00", 2000.)
    assert metric["status"] == "COMPLETE"
    assert metric["sample_count"] == 4
    assert metric["unique_tf_sample_count"] == 3
    assert metric["mae"] == 750.
    assert metric["max_abs"] == 2000.
    assert metric["off_crossing_trajectory_time_bracket_sec"] == [0.3, 0.4]
    assert metric["enter_pressed_at_utc"] == "1970-01-01T00:00:00+00:00"
    assert not metric["nozzle_state_observed"]


def test_enter_path_following_uses_planned_lead_in_and_csv_geometry():
    rows = [row(-2., 0.0), row(-0.5, 0.1), row(0.5, 0.2),
            row(0.5, 0.3), row(1.1, 0.4), row(1.5, 0.5)]
    rows[2]["tf_tcp_y_m"] = 0.002
    metric = enter_to_csv_end_metrics(rows, FULL, CSV, 2, 3,
                                      reference="enter_to_csv_end")
    assert metric["status"] == "COMPLETE"
    assert metric["sample_count"] == 4
    assert metric["max_abs"] == 2.
    assert metric["p95_abs"] < 2.
    assert metric["first_recorded_distance_mm"] == 0.
    assert metric["off_crossing_trajectory_time_bracket_sec"] == [0.3, 0.4]
    assert "No time matching is used" in metric["definition"]


def test_preview_tcp_path_interpolates_csv_endpoint_and_ignores_time_matching():
    preview = [{"time_from_start_sec": t, "x_m": x, "y_m": 0., "z_m": 0.}
               for t, x in [(0., -2.), (1., 0.), (2., 2.)]]
    path = preview_tcp_path_to_time(preview, 1.5)
    np.testing.assert_allclose(path[:, 0], [-2., 0., 1.])
    rows = [row(-1., 0.), row(0.5, 1.), row(1.1, 2.)]
    metric = enter_to_csv_end_metrics(rows, FULL, CSV, 2, 3,
                                      reference="preview_tcp", preview_tcp_path=path)
    assert metric["status"] == "COMPLETE"
    assert metric["sample_count"] == 2
    assert metric["max_abs"] == 0.
    assert "preview FK TCP" in metric["definition"]


def test_spatial_sample_errors_can_be_collected_for_repeated_runs():
    rows = [row(-2., 0.), row(-0.5, 1.), row(0.5, 2.), row(1.1, 3.)]
    rows[1]["tf_tcp_y_m"] = 0.001
    metric = enter_to_csv_end_metrics(
        rows, FULL, CSV, 2, 3, reference="preview_tcp",
        preview_tcp_path=FULL[:4], include_sample_errors=True)
    assert metric["status"] == "COMPLETE"
    np.testing.assert_allclose(metric["sample_errors_mm"], [0., 1., 0.])


def test_missing_csv_end_is_reported_as_incomplete():
    metric = enter_to_csv_end_metrics([row(-1., 0.), row(0.5, 1.)],
                                      FULL, CSV, 2, 3)
    assert metric["status"] == "END_NOT_OBSERVED"
    assert metric["sample_count"] == 2
    assert metric["off_crossing_trajectory_time_bracket_sec"] is None


def test_tf_from_before_enter_is_excluded():
    metric = enter_to_csv_end_metrics([row(-2., 0., 0.), row(-0.5, 1., 1.),
                                       row(0.5, 2., 2.), row(1.1, 3., 3.)],
                                      FULL, CSV, 2, 3,
                                      "1970-01-01T00:00:00.500000+00:00")
    assert metric["status"] == "COMPLETE"
    assert metric["sample_count"] == 2
    assert metric["max_abs"] == 500.
