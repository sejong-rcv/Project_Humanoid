from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from view_zmq_poses import PosePacket


def packet(*, frame: str = "robot_base") -> bytes:
    return json.dumps(
        {
            "schema": "igris_ee_pose_v1",
            "seq": 7,
            "t_capture": 123.5,
            "ee_frame": frame,
            "left": {"pos": [1.0, 2.0, 3.0], "quat": [0.1, 0.2, 0.3, 0.9]},
            "right": {"pos": [4.0, 5.0, 6.0], "quat": [0.0, 0.0, 0.0, 1.0]},
            "head": {"pos": [0.0, 0.0, 1.6], "quat": [0.0, 0.0, 0.0, 1.0]},
            "seed_qpos": {},
        }
    ).encode()


def test_pose_packet_converts_unity_xyzw_to_viser_wxyz() -> None:
    # Given: a current HmdIgrisScene pose-only message.
    message = packet()

    # When: the browser viewer parses the ZMQ payload.
    parsed = PosePacket.model_validate_json(message)

    # Then: the pose remains in robot_base and its quaternion becomes wxyz.
    assert parsed.ee_frame == "robot_base"
    assert parsed.left.position == (1.0, 2.0, 3.0)
    assert parsed.left.wxyz == (0.9, 0.1, 0.2, 0.3)


def test_pose_packet_rejects_a_non_robot_base_frame() -> None:
    # Given: a pose packet whose coordinate frame is not robot_base.
    message = packet(frame="world")

    # When / Then: boundary parsing rejects the incompatible packet.
    with pytest.raises(ValidationError):
        PosePacket.model_validate_json(message)

