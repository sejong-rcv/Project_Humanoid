from __future__ import annotations

import math
import unittest

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.result import (
    HandIKDiagnostics,
    IKDiagnostics,
    SolveResult,
    WaistAssistDiagnostics,
)


def _pose() -> Pose:
    return Pose([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0])


class TargetsTest(unittest.TestCase):
    def test_targets_validate(self) -> None:
        t = UpperBodyTargets(_pose(), _pose(), _pose())
        self.assertIsNone(t.torso_yaw)
        self.assertIsNone(t.torso)
        self.assertEqual(UpperBodyTargets(_pose(), _pose(), _pose(), torso_yaw=0.5).torso_yaw, 0.5)
        with self.assertRaises(ValueError):
            UpperBodyTargets(_pose(), _pose(), "head")
        with self.assertRaises(ValueError):
            UpperBodyTargets(_pose(), _pose(), _pose(), torso_yaw=math.nan)

    def test_third_keypoint_may_be_head_or_torso_but_not_neither(self) -> None:
        torso_only = UpperBodyTargets(_pose(), _pose(), torso=_pose())
        self.assertIsNone(torso_only.head)
        self.assertIsNotNone(torso_only.torso)
        both = UpperBodyTargets(_pose(), _pose(), _pose(), _pose())   # head, then torso
        self.assertIsNotNone(both.head)
        self.assertIsNotNone(both.torso)
        with self.assertRaises(ValueError):
            UpperBodyTargets(_pose(), _pose())
        with self.assertRaises(ValueError):
            UpperBodyTargets(_pose(), _pose(), torso="torso")


class ResultTest(unittest.TestCase):
    def test_diagnostics_and_result(self) -> None:
        d = IKDiagnostics(0.01, 0.001, 0.002, 0.01, 0.02, 0.03, used_global=True)
        self.assertAlmostEqual(d.max_hand_position_error_m, 0.002)
        r = SolveResult(RobotConfiguration(np.zeros(31)), True, True, (), d)
        self.assertEqual(r.q_sdk.shape, (31,))
        self.assertEqual(r.left_arm_q.shape, (7,))
        with self.assertRaises(ValueError):
            IKDiagnostics(-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, used_global=False)
        with self.assertRaises(ValueError):
            SolveResult(RobotConfiguration(np.zeros(31)), True, True, ("",), d)


class HandDiagnosticsTest(unittest.TestCase):
    def test_hand_ik_diagnostics_properties(self) -> None:
        d = HandIKDiagnostics(0.01, 0.001, 0.002, 0.03, 0.04, used_global=False)

        self.assertEqual(d.max_position_error_m, 0.002)
        self.assertEqual(d.max_hand_position_error_m, 0.002)
        self.assertEqual(d.max_orientation_error_rad, 0.04)
        self.assertEqual(d.max_hand_orientation_error_rad, 0.04)
        with self.assertRaises(ValueError):
            HandIKDiagnostics(0.01, -0.001, 0.002, 0.03, 0.04, used_global=False)
        with self.assertRaises(ValueError):
            HandIKDiagnostics(0.01, 0.001, 0.002, 0.03, 0.04, used_global=1)

    def test_waist_assist_diagnostics_validate_extra_fields(self) -> None:
        w = WaistAssistDiagnostics(
            0.01, 0.001, 0.002, 0.03, 0.04, used_global=True, pitch_assistance=0.5
        )

        self.assertEqual(w.pitch_assistance, 0.5)
        self.assertEqual(w.hand_separation_m, 0.0)
        self.assertEqual(w.max_position_error_m, 0.002)
        with self.assertRaises(ValueError):
            WaistAssistDiagnostics(
                0.01, 0.001, 0.002, 0.03, 0.04, used_global=True, pitch_assistance=1.5
            )
        with self.assertRaises(ValueError):
            WaistAssistDiagnostics(
                0.01, 0.001, 0.002, 0.03, 0.04, used_global=True, hand_separation_m=-1.0
            )

    def test_solve_result_accepts_hand_diagnostics(self) -> None:
        d = HandIKDiagnostics(0.01, 0.001, 0.002, 0.03, 0.04, used_global=False)
        q = RobotConfiguration.from_sdk(np.zeros(31))

        self.assertIs(SolveResult(q, True, True, (), d).diagnostics, d)
        with self.assertRaises(ValueError):
            SolveResult(q, True, True, (), "not diagnostics")


if __name__ == "__main__":
    unittest.main()
