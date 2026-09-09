import json

import numpy as np
import pytest

from igris_ik.realtime.zmq_source import parse_pose_message


def payload():
    pose = {"pos": [0, 0, 0], "quat": [0, 0, 0, 1]}
    arm = {"shoulder": [0, 0, 0], "elbow": [1, 0, 0], "wrist": [1, 1, 0]}
    return dict(seq=1, t_capture=10., ee_frame="robot_base", left=pose, right=pose,
                arms=dict(version=1, frame="robot_base", origin_id="session-1", t_capture=10.,
                          valid=True, left=arm, right=arm))


def test_body_contract_checks_freshness_frame_and_tracking_loss():
    data = payload()
    body = parse_pose_message(json.dumps(data)).arms
    assert body.points.shape == (2, 3, 3)
    for key, value in [("t_capture", 9.), ("frame", "head"), ("version", 2)]:
        bad = payload()
        bad["arms"][key] = value
        with pytest.raises(ValueError):
            parse_pose_message(json.dumps(bad))
    data["arms"] = {"version": 1, "valid": False}
    assert parse_pose_message(json.dumps(data)).arms is None
    del data["arms"]
    assert parse_pose_message(json.dumps(data)).arms is None


def test_arm_lengths_and_clutch_offsets_are_robot_specific():
    from igris_ik.realtime.arm_retarget import ArmRetargeter

    human = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]]] * 2, dtype=float)
    robot = np.array([[[0, 0, 0], [.2, 0, 0], [.2, .3, 0]]] * 2)
    mapping = ArmRetargeter(human, robot, yaw=0.)
    np.testing.assert_allclose(mapping.map(human), robot[:, 1:])
    changed = human.copy()
    changed[0, 1:] = [[0, .8, 0], [0, .8, .9]]
    result = mapping.map(changed)
    np.testing.assert_allclose(result[0], [[0, .2, 0], [0, .2, .3]], atol=1e-7)
    np.testing.assert_allclose(result[1], robot[1, 1:])
    with pytest.raises(ValueError):
        mapping.map(np.zeros((2, 3, 3)))


from tests.cuda import CUDA_AVAILABLE


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_elbow_cost_changes_posture_while_hands_stay_near_targets():
    from igris_ik import IKConfig, UpperBodyIK

    ik = UpperBodyIK(IKConfig(waist_mode="fixed", elbow_position_weight=.5))
    q = ik.default_configuration()
    ik.warmup(q)
    hands = ik.forward(q)
    original = ik.arm_landmarks(q)[:, 1]
    desired = original + np.array([[0, .04, 0], [0, -.04, 0]])
    baseline = ik.solve(q, hands)
    baseline_error = np.linalg.norm(ik.arm_landmarks(baseline.configuration)[:, 1] - desired)
    for _ in range(15):
        result = ik.solve(q, hands, elbow_targets=desired)
    actual = ik.arm_landmarks(result.configuration)[:, 1]
    assert np.linalg.norm(actual - desired) < baseline_error * .95
    assert result.diagnostics.max_hand_position_error_m < .02
    np.testing.assert_array_equal(result.q_sdk[:15], q.q_sdk[:15])
    ik.solve(q, hands)  # lost/disabled elbow input must turn its cost off
    assert not ik._elbow_active
