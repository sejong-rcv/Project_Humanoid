from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.realtime.neutral import (
    MountConfiguration,
    NeutralMapper,
    NeutralMapperConfig,
)
from igris_pyroki.realtime.tracker_packet import (
    TrackedPose,
    TrackerPacket,
    TrackerRole,
)


def _quaternion_x(angle: float) -> np.ndarray:
    return np.asarray([np.cos(angle / 2.0), np.sin(angle / 2.0), 0.0, 0.0])


def _quaternion_angle(left: np.ndarray, right: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(left, right)), 0.0, 1.0))
    return 2.0 * float(np.arccos(dot))


def _robot_home_targets() -> UpperBodyPoses:
    return UpperBodyPoses(
        torso=Pose([0.0, 0.0, 0.35], [1.0, 0.0, 0.0, 0.0]),
        left=Pose([0.30, 0.30, 0.20], [1.0, 0.0, 0.0, 0.0]),
        right=Pose([0.30, -0.30, 0.20], [1.0, 0.0, 0.0, 0.0]),
    )


def _raw_packet(
    *,
    sequence: int = 0,
    timestamp_ns: int = 0,
    session_id: str = "session-a",
    chest: tuple[float, float, float] = (0.0, 0.0, 1.0),
    left: tuple[float, float, float] = (0.0, 0.3, 1.0),
    right: tuple[float, float, float] = (0.0, -0.3, 1.0),
    chest_wxyz: np.ndarray | tuple[float, ...] = (1.0, 0.0, 0.0, 0.0),
    left_wxyz: np.ndarray | tuple[float, ...] = (1.0, 0.0, 0.0, 0.0),
    right_wxyz: np.ndarray | tuple[float, ...] = (1.0, 0.0, 0.0, 0.0),
    invalid_role: TrackerRole | None = None,
) -> TrackerPacket:
    values = (
        (TrackerRole.CHEST, "c", chest, chest_wxyz),
        (TrackerRole.LEFT_WRIST, "l", left, left_wxyz),
        (TrackerRole.RIGHT_WRIST, "r", right, right_wxyz),
    )
    trackers = tuple(
        TrackedPose(
            role,
            serial,
            role is not invalid_role,
            Pose(position, wxyz),
        )
        for role, serial, position, wxyz in values
    )
    return TrackerPacket(
        1,
        sequence,
        timestamp_ns,
        timestamp_ns + 100,
        "standing",
        session_id,
        trackers,
    )


def _stable_packets(duration_s: float = 2.0) -> list[TrackerPacket]:
    count = int(duration_s * 90.0) + 1
    return [
        _raw_packet(sequence=index, timestamp_ns=int(index * 1.0e9 / 90.0))
        for index in range(count)
    ]


def _mapper() -> NeutralMapper:
    return NeutralMapper(
        MountConfiguration.identity(
            chest_serial="c", left_serial="l", right_serial="r"
        ),
        RobotConfiguration.from_sdk(np.zeros(31)),
        _robot_home_targets(),
        config=NeutralMapperConfig(capture_duration_s=2.0),
    )


class TrackerNeutralMapperTest(unittest.TestCase):
    def test_mount_json_loads_strict_schema_and_rejects_boolean_axis_map(self) -> None:
        raw = {
            "version": "mount-v1",
            "chest_serial": "c",
            "left_serial": "l",
            "right_serial": "r",
            "chest_tracker_to_body": {
                "position": [0.0, 0.0, 0.0],
                "wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "left_tracker_to_wrist": {
                "position": [0.0, 0.0, 0.0],
                "wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "right_tracker_to_wrist": {
                "position": [0.0, 0.0, 0.0],
                "wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "axis_map": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mount.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            mounts = MountConfiguration.load_json(path)
            np.testing.assert_array_equal(mounts.axis_map, np.eye(3))
            self.assertFalse(mounts.axis_map.flags.writeable)

            raw["axis_map"] = [
                [True, False, False],
                [False, True, False],
                [False, False, True],
            ]
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "axis_map"):
                MountConfiguration.load_json(path)

    def test_common_chest_world_motion_cancels_from_wrist_targets(self) -> None:
        mapper = _mapper()
        mapper.capture(_stable_packets())
        moved = _raw_packet(
            sequence=200,
            timestamp_ns=3_000_000_000,
            chest=(1.0, 0.0, 1.0),
            left=(1.0, 0.3, 1.0),
            right=(1.0, -0.3, 1.0),
        )

        result = mapper.map(moved)

        self.assertTrue(result.accepted, result.reasons)
        np.testing.assert_allclose(
            result.targets.left.position, _robot_home_targets().left.position
        )
        np.testing.assert_allclose(
            result.targets.right.position, _robot_home_targets().right.position
        )
        np.testing.assert_array_equal(
            result.targets.torso.position, _robot_home_targets().torso.position
        )

    def test_wrist_delta_maps_separately_from_orientation(self) -> None:
        mapper = _mapper()
        mapper.capture(_stable_packets())
        moved = _raw_packet(
            sequence=200,
            timestamp_ns=3_000_000_000,
            left=(0.02, 0.3, 1.0),
            left_wxyz=_quaternion_x(np.deg2rad(10.0)),
        )

        result = mapper.map(moved)

        self.assertTrue(result.accepted, result.reasons)
        np.testing.assert_allclose(
            result.targets.left.position - _robot_home_targets().left.position,
            [0.02, 0.0, 0.0],
            atol=1.0e-12,
        )
        self.assertAlmostEqual(
            _quaternion_angle(
                result.targets.left.wxyz, _robot_home_targets().left.wxyz
            ),
            np.deg2rad(10.0),
            places=10,
        )
        np.testing.assert_allclose(
            result.targets.right.position, _robot_home_targets().right.position
        )

    def test_invalid_tracker_is_rejected(self) -> None:
        mapper = _mapper()
        mapper.capture(_stable_packets())

        result = mapper.map(
            _raw_packet(
                sequence=200,
                timestamp_ns=3_000_000_000,
                invalid_role=TrackerRole.LEFT_WRIST,
            )
        )

        self.assertFalse(result.accepted)
        self.assertEqual(result.reasons, ("left_wrist_invalid",))

    def test_wrong_serial_invalidates_neutral(self) -> None:
        mapper = _mapper()
        mapper.capture(_stable_packets())
        packet = _raw_packet(sequence=200, timestamp_ns=3_000_000_000)
        changed = replace(
            packet,
            trackers=tuple(
                replace(value, serial="other")
                if value.role is TrackerRole.LEFT_WRIST
                else value
                for value in packet.trackers
            ),
        )

        result = mapper.map(changed)

        self.assertFalse(result.accepted)
        self.assertEqual(result.reasons, ("tracker_serial_mismatch",))
        self.assertFalse(mapper.captured)

    def test_session_change_invalidates_neutral(self) -> None:
        mapper = _mapper()
        mapper.capture(_stable_packets())

        result = mapper.map(
            _raw_packet(
                sequence=0,
                timestamp_ns=3_000_000_000,
                session_id="session-b",
            )
        )

        self.assertFalse(result.accepted)
        self.assertEqual(result.reasons, ("tracker_session_changed",))
        self.assertFalse(mapper.captured)

    def test_position_and_orientation_jumps_are_rejected(self) -> None:
        mapper = _mapper()
        mapper.capture(_stable_packets())

        position = mapper.map(
            _raw_packet(
                sequence=200,
                timestamp_ns=3_000_000_000,
                left=(0.09, 0.3, 1.0),
            )
        )
        orientation = mapper.map(
            _raw_packet(
                sequence=201,
                timestamp_ns=3_100_000_000,
                left_wxyz=_quaternion_x(np.deg2rad(26.0)),
            )
        )

        self.assertEqual(position.reasons, ("left_position_jump",))
        self.assertEqual(orientation.reasons, ("left_orientation_jump",))

    def test_workspace_failure_preserves_last_target(self) -> None:
        mapper = NeutralMapper(
            MountConfiguration.identity(
                chest_serial="c", left_serial="l", right_serial="r"
            ),
            RobotConfiguration.from_sdk(np.zeros(31)),
            _robot_home_targets(),
            config=NeutralMapperConfig(
                capture_duration_s=2.0,
                max_position_jump_m=1.0,
            ),
        )
        mapper.capture(_stable_packets())
        accepted = mapper.map(
            _raw_packet(sequence=200, timestamp_ns=3_000_000_000, left=(0.01, 0.3, 1.0))
        )
        rejected = mapper.map(
            _raw_packet(sequence=201, timestamp_ns=3_100_000_000, left=(0.50, 0.3, 1.0))
        )

        self.assertTrue(accepted.accepted)
        self.assertFalse(rejected.accepted)
        self.assertEqual(
            rejected.reasons,
            ("left_workspace_max_radius", "left_workspace_x_max"),
        )
        np.testing.assert_array_equal(
            rejected.targets.left.position, accepted.targets.left.position
        )

    def test_capture_requires_two_seconds(self) -> None:
        mapper = _mapper()

        with self.assertRaisesRegex(RuntimeError, "two-second capture window"):
            mapper.capture(_stable_packets(duration_s=1.99))


if __name__ == "__main__":
    unittest.main()
