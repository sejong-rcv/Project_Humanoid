from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.object_pose import (
    ObjectPoseSample,
    ObjectTeleopFault,
    ObjectTeleopState,
    RigidBimanualGrasp,
)
from igris_pyroki.realtime.transforms import compose_pose, relative_pose


IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])


def sample(
    pose: Pose,
    sequence: int = 1,
    *,
    valid: bool = True,
) -> ObjectPoseSample:
    return ObjectPoseSample(pose, 10.0, 10.01, sequence, valid, "viser")


def assert_pose_close(
    testcase: unittest.TestCase,
    actual: Pose,
    expected: Pose,
    *,
    atol: float = 1e-10,
) -> None:
    np.testing.assert_allclose(actual.position, expected.position, atol=atol)
    alignment = abs(float(actual.wxyz @ expected.wxyz))
    testcase.assertAlmostEqual(alignment, 1.0, places=10)


class ObjectPoseSampleTest(unittest.TestCase):
    def test_accepts_complete_finite_sample(self) -> None:
        value = sample(IDENTITY, 7)

        self.assertEqual(value.sequence, 7)
        self.assertEqual(value.source, "viser")
        self.assertTrue(value.valid)
        self.assertAlmostEqual(value.received_at_s - value.source_timestamp_s, 0.01)

    def test_rejects_invalid_fields_by_name(self) -> None:
        valid = dict(
            marker=IDENTITY,
            source_timestamp_s=10.0,
            received_at_s=10.01,
            sequence=1,
            valid=True,
            source="viser",
        )
        cases = (
            ("marker", {**valid, "marker": object()}),
            ("source_timestamp_s", {**valid, "source_timestamp_s": -1.0}),
            ("received_at_s", {**valid, "received_at_s": float("nan")}),
            ("sequence", {**valid, "sequence": -1}),
            ("sequence", {**valid, "sequence": True}),
            ("valid", {**valid, "valid": 1}),
            ("source", {**valid, "source": ""}),
        )
        for field, values in cases:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    ObjectPoseSample(**values)


class RigidBimanualGraspTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lock_object = Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0])
        self.lock_hands = HandPoses(
            Pose([0.3, 0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, -0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )

    def test_places_robot_aligned_object_between_hands(self) -> None:
        marker_object = Pose([0.10, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        grasp = RigidBimanualGrasp(marker_object)
        hands = HandPoses(
            Pose([0.20, 0.30, 0.40], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.40, -0.10, 0.20], [1.0, 0.0, 0.0, 0.0]),
        )

        marker = grasp.place_marker_between_hands(hands)
        world_object = compose_pose(marker, marker_object)

        np.testing.assert_allclose(world_object.position, [0.30, 0.10, 0.30])
        np.testing.assert_allclose(world_object.wxyz, [1.0, 0.0, 0.0, 0.0])
        self.assertIs(grasp.state, ObjectTeleopState.UNLOCKED)

    def test_capture_and_object_motion_preserve_both_grasps(self) -> None:
        grasp = RigidBimanualGrasp(IDENTITY)

        record = grasp.capture(
            sample(self.lock_object, 4),
            self.lock_hands,
            configuration_id="q-home",
        )
        moved = Pose(
            [0.4, 0.1, 0.5],
            [0.9238795325, 0.0, 0.0, 0.3826834324],
        )
        targets = grasp.targets(sample(moved, 5))

        self.assertEqual(record.session_id, 1)
        self.assertEqual(record.configuration_id, "q-home")
        self.assertAlmostEqual(record.pose_age_s, 0.01)
        self.assertIs(grasp.state, ObjectTeleopState.LOCKED)
        assert_pose_close(
            self,
            relative_pose(moved, targets.left),
            record.object_hands.left,
        )
        assert_pose_close(
            self,
            relative_pose(moved, targets.right),
            record.object_hands.right,
        )

    def test_targets_while_unlocked_do_not_change_state(self) -> None:
        grasp = RigidBimanualGrasp(IDENTITY)

        with self.assertRaisesRegex(ObjectTeleopFault, "object_not_locked"):
            grasp.targets(sample(self.lock_object, 1))

        self.assertIs(grasp.state, ObjectTeleopState.UNLOCKED)

    def test_invalid_capture_enters_fault_locked(self) -> None:
        grasp = RigidBimanualGrasp(IDENTITY)

        with self.assertRaisesRegex(ObjectTeleopFault, "invalid_object_pose"):
            grasp.capture(
                sample(self.lock_object, 1, valid=False),
                self.lock_hands,
                configuration_id="q-home",
            )

        self.assertIs(grasp.state, ObjectTeleopState.FAULT_LOCKED)
        self.assertIsNone(grasp.record)

    def test_out_of_order_locked_sample_enters_fault_locked(self) -> None:
        grasp = RigidBimanualGrasp(IDENTITY)
        grasp.capture(
            sample(self.lock_object, 4),
            self.lock_hands,
            configuration_id="q-home",
        )

        with self.assertRaisesRegex(ObjectTeleopFault, "out_of_order_object_pose"):
            grasp.targets(sample(self.lock_object, 4))

        self.assertIs(grasp.state, ObjectTeleopState.FAULT_LOCKED)
        self.assertIsNotNone(grasp.record)

    def test_unlock_allows_new_session_with_new_grasps(self) -> None:
        grasp = RigidBimanualGrasp(IDENTITY)
        first = grasp.capture(
            sample(self.lock_object, 4),
            self.lock_hands,
            configuration_id="q-home",
        )

        grasp.unlock()

        self.assertIs(grasp.state, ObjectTeleopState.UNLOCKED)
        self.assertIsNone(grasp.record)
        shifted_hands = HandPoses(
            self.lock_hands.left.translated([0.01, 0.0, 0.0]),
            self.lock_hands.right.translated([-0.01, 0.0, 0.0]),
        )
        second = grasp.capture(
            sample(self.lock_object, 1),
            shifted_hands,
            configuration_id="q-shifted",
        )

        self.assertEqual(first.session_id, 1)
        self.assertEqual(second.session_id, 2)
        self.assertFalse(
            np.allclose(first.object_hands.left.position, second.object_hands.left.position)
        )

    def test_capture_requires_nonempty_configuration_id(self) -> None:
        grasp = RigidBimanualGrasp(IDENTITY)

        with self.assertRaisesRegex(ValueError, "configuration_id"):
            grasp.capture(
                sample(self.lock_object, 1),
                self.lock_hands,
                configuration_id="",
            )

        self.assertIs(grasp.state, ObjectTeleopState.UNLOCKED)


if __name__ == "__main__":
    unittest.main()
