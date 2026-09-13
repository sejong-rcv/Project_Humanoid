import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "artifacts/left_calibration_elbow_out_bank_20260913/pose_bank.json"


def test_elbow_out_bank_has_predeclared_fit_and_held_out_roles():
    bank = json.loads(BANK.read_text())
    assert bank["counts"] == {"fit": 12, "held_out": 3, "total": 15}
    assert len(bank["roles"]["fit"]) == 12
    assert len(bank["roles"]["held_out"]) == 3
    assert len(set(bank["plan_order"])) == 15
    assert bank["plan_order"] == [
        row["id"] for row in bank["roles"]["fit"] + bank["roles"]["held_out"]
    ]


def test_every_published_pose_meets_offline_gates():
    bank = json.loads(BANK.read_text())
    thresholds = bank["thresholds"]
    rows = bank["roles"]["fit"] + bank["roles"]["held_out"]
    for row in rows:
        assert row["scalar_limits_ok"]
        assert row["manufacturer_safe_set_reasons"] == []
        assert row["nominal_detected_charuco_corners"] == thresholds["nominal_charuco_corners"]
        assert row["noise_qualification"]["valid_rate"] >= thresholds["minimum_noise_valid_rate"]
        assert row["minimum_self_collision_distance_m"] >= thresholds["minimum_self_collision_distance_m"]
        assert row["minimum_mounted_board_distance_m"] >= thresholds["minimum_mounted_board_distance_m"]
        assert row["endpoint_elbow_point_pelvis_m"][1] >= thresholds["minimum_left_elbow_lateral_y_m"]
        assert len(row["segments"]) == 2
        assert all(segment["pyroki"]["samples"] == thresholds["route_samples_per_segment"]
                   for segment in row["segments"])
        assert all(segment["mounted_board"]["samples"] == thresholds["route_samples_per_segment"]
                   for segment in row["segments"])
        assert Path(row["camera_preview"]).is_file()
        assert Path(row["external_preview"]).is_file()
        assert row["hardware_approved"] is False


def test_bank_is_explicitly_offline_and_old_bank_not_reused():
    bank = json.loads(BANK.read_text())
    assert bank["commands_sent"] == 0
    assert bank["hardware_executed"] is False
    assert bank["automatic_execution"] is False
    assert bank["valid_for_live_execution"] is False
    assert bank["sources"]["quarantined_old_bank"]["reused"] is False
