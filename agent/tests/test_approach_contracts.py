import math

import pytest

from robot_agent_monitor.approach_config import APPROACH_DEMO_CONFIG
from robot_agent_monitor.approach_contracts import (
    ApproachActiveSkill,
    CameraId,
    TrackingState,
    VlaStatus,
    parse_approach_sample,
)
from robot_agent_monitor.contracts import TraceLoadError


def valid_payload() -> dict[str, object]:
    left = {
        "schema_version": "0.1",
        "camera_id": "LEFT_WRIST",
        "frame_id": "left-1",
        "seq": 1,
        "capture_t_s": 1.00,
        "target_id": "box-left-grasp-target",
        "reference_id": "left-reference-v1",
        "tracking_state": "VISIBLE",
        "center_error_uv": [0.01, -0.02],
        "scale_error": 0.03,
        "rotation_error_rad": 0.04,
        "perspective_error": 0.02,
        "quality_flags": [],
        "future_marker": 17,
    }
    right = {
        **left,
        "camera_id": "RIGHT_WRIST",
        "frame_id": "right-1",
        "target_id": "box-right-grasp-target",
        "reference_id": "right-reference-v1",
        "future_marker": 18,
    }
    return {
        "schema_version": "0.1",
        "run_id": "approach-1",
        "data_origin": "SYNTHETIC",
        "source_id": "test:approach-1",
        "seq": 1,
        "t_s": 1.05,
        "active_skill": "VLA_APPROACH",
        "left": left,
        "right": right,
        "torso": {
            "schema_version": "0.1",
            "frame_id": "torso-1",
            "seq": 1,
            "capture_t_s": 1.01,
            "box_visible": True,
            "box_displaced_before_grasp": False,
            "scene_occluded": False,
            "quality_flags": [],
            "future_torso": "kept",
        },
        "vla_status": "RUNNING",
        "future_top": "kept",
    }


def test_parse_complete_visible_sample_and_preserve_unknown_fields() -> None:
    sample = parse_approach_sample(valid_payload(), line_number=3)
    assert sample.active_skill is ApproachActiveSkill.VLA_APPROACH
    assert sample.left is not None
    assert sample.left.camera_id is CameraId.LEFT_WRIST
    assert sample.left.tracking_state is TrackingState.VISIBLE
    assert sample.left.extra == {"future_marker": 17}
    assert sample.torso is not None
    assert sample.torso.extra == {"future_torso": "kept"}
    assert sample.vla_status is VlaStatus.RUNNING
    assert sample.extra == {"future_top": "kept"}
    serialized = sample.to_dict()
    assert serialized["left"]["future_marker"] == 17  # type: ignore[index]
    assert serialized["torso"]["future_torso"] == "kept"  # type: ignore[index]


def test_absent_observation_object_is_valid_runtime_input() -> None:
    payload = valid_payload()
    payload["left"] = None
    assert parse_approach_sample(payload).left is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01, 1.06])
def test_capture_time_must_be_finite_nonnegative_and_not_after_sample(
    bad: float,
) -> None:
    payload = valid_payload()
    payload["left"]["capture_t_s"] = bad  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="capture_t_s"):
        parse_approach_sample(payload)


def test_visible_marker_requires_all_readiness_metrics() -> None:
    payload = valid_payload()
    payload["left"]["scale_error"] = None  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="scale_error"):
        parse_approach_sample(payload)


def test_lost_marker_allows_null_readiness_metrics() -> None:
    payload = valid_payload()
    left = payload["left"]
    assert isinstance(left, dict)
    left["tracking_state"] = "LOST"
    for name in (
        "center_error_uv",
        "scale_error",
        "rotation_error_rad",
        "perspective_error",
    ):
        left[name] = None
    sample = parse_approach_sample(payload)
    assert sample.left is not None
    assert sample.left.tracking_state is TrackingState.LOST


@pytest.mark.parametrize(
    ("path", "bad", "match"),
    [
        (("seq",), True, "seq"),
        (("active_skill",), "GRASP", "active_skill"),
        (("left", "camera_id"), "RIGHT_WRIST", "left.camera_id"),
        (("torso", "box_visible"), 1, "box_visible"),
        (("right", "quality_flags"), ["ok", 3], "quality_flags"),
        (("left", "center_error_uv"), [0.1], "center_error_uv"),
    ],
)
def test_strict_field_validation(
    path: tuple[str, ...], bad: object, match: str
) -> None:
    payload = valid_payload()
    target = payload
    for name in path[:-1]:
        nested = target[name]
        assert isinstance(nested, dict)
        target = nested
    target[path[-1]] = bad
    with pytest.raises(TraceLoadError, match=match):
        parse_approach_sample(payload, line_number=7)


def test_demo_config_is_explicitly_non_safety_configuration() -> None:
    assert APPROACH_DEMO_CONFIG.version == "approach-demo-v0"
    assert APPROACH_DEMO_CONFIG.demo_only is True
    assert APPROACH_DEMO_CONFIG.freshness_limit_s == 0.20
    assert APPROACH_DEMO_CONFIG.approach_ready_dwell_s == 0.40
    assert APPROACH_DEMO_CONFIG.settle_dwell_s == 0.30
    assert APPROACH_DEMO_CONFIG.vla_stop_timeout_s == 2.00
