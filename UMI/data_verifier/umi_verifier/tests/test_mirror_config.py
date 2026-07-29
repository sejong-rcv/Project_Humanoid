import pytest

from umi_verifier.config import load_config


def test_mirror_yaml_timing_coupling():
    cfg = load_config("config/umi_lift_mirror.yaml")
    jc = cfg["jtc"]
    assert cfg["physics"]["dt"] * jc["substeps"] == pytest.approx(1.0 / jc["control_rate_hz"])
    assert jc["control_rate_hz"] == 100.0            # = 실기 ros2_control update_rate
    assert cfg["scene"]["kinematic_replay"] is False  # 미러는 물리 모드
    assert cfg["physics"]["lift_limit_margin"] == 0.0


def test_mirror_yaml_tolerances_match_real():
    jc = load_config("config/umi_lift_mirror.yaml")["jtc"]
    assert (jc["path_tolerance_arm"], jc["goal_tolerance_arm"]) == (0.35, 0.05)
    assert (jc["path_tolerance_lift"], jc["goal_tolerance_lift"]) == (0.05, 0.01)
    assert (jc["path_tolerance_head"], jc["goal_tolerance_head"]) == (0.35, 0.05)
    assert jc["goal_time_s"] == 1.0 and jc["setup_duration_s"] == 5.0


def test_mirror_yaml_gain_keys():
    ph = load_config("config/umi_lift_mirror.yaml")["physics"]
    for k in ("lift_drive_stiffness", "lift_drive_damping",
              "head_drive_stiffness", "head_drive_damping"):
        assert k in ph
