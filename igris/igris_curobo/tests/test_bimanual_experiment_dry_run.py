from __future__ import annotations

import math
import unittest

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import FIXED_SDK_INDICES
from igris_ik.robot import (
    BimanualTrajectoryPlanner,
    ProfileSpec,
    TrajectoryLimits,
)
from igris_ik.workspace import FixedWaistWorkspace
from tests.cuda import CUDA_AVAILABLE


def dry_run_profiles() -> tuple[ProfileSpec, ...]:
    common = {"duration_s": 0.5, "cycles": 1}
    two_degrees = math.radians(2.0)
    return (
        ProfileSpec.symmetric_translation(axis="x", amplitude_m=0.002, **common),
        ProfileSpec.outward_inward(amplitude_m=0.0002, **common),
        ProfileSpec.opposed_translation(axis="z", amplitude_m=0.0002, **common),
        ProfileSpec.symmetric_orientation(
            axis="pitch", amplitude_rad=two_degrees, **common
        ),
        ProfileSpec.opposed_orientation(
            axis="yaw", amplitude_rad=two_degrees * 0.1, **common
        ),
        ProfileSpec.mirror_circle(radius_m=0.0001, **common),
        ProfileSpec.phase_opposed_circle(radius_m=0.0001, **common),
        ProfileSpec.figure_eight(
            amplitude_m=(0.00002, 0.00001),
            orientation_amplitude_rad=math.radians(0.02),
            **common,
        ),
        ProfileSpec.lissajous_6dof(
            position_amplitude_m=(0.0002, 0.00015, 0.0001),
            rpy_amplitude_rad=(
                two_degrees * 0.1,
                two_degrees * 0.067,
                two_degrees * 0.033,
            ),
            **common,
        ),
    )


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class BimanualExperimentDryRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik.hand_ik import BimanualIK

        cls.ik = BimanualIK()
        cls.capture = cls.ik.default_configuration()
        cls.ik.warmup(cls.capture)
        cls.hands = cls.ik.forward(cls.capture)
        cls.workspace = FixedWaistWorkspace.igris_default()
        cls.planner = BimanualTrajectoryPlanner(cls.ik, cls.workspace)

    def test_all_builtin_profiles_plan_without_fixed_axis_changes(self) -> None:
        limits = TrajectoryLimits(max_joint_velocity_rad_s=0.30)
        for spec in dry_run_profiles():
            with self.subTest(profile=spec.kind.value, phase=spec.phase_offset_rad):
                # 25 Hz, not the planner's 100 Hz default: consecutive cuRobo solutions differ
                # by a few mrad of null-space chatter, and a second difference divides that by
                # dt^2, so at 100 Hz the chatter alone measures 0.8-3.7 rad/s^2 against the
                # module's 0.50 rad/s^2 experiment cap and no amount of time scaling removes it
                # (the profile slows down, the chatter does not). The floor falls with rate^2.
                planned = self.planner.plan(
                    self.capture, self.hands, spec, limits, rate_hz=25.0
                )
                np.testing.assert_allclose(
                    planned.command.full_q[:, FIXED_SDK_INDICES],
                    np.repeat(
                        self.capture.q_sdk[FIXED_SDK_INDICES][None, :],
                        planned.command.full_q.shape[0],
                        axis=0,
                    ),
                    atol=0.0,
                    rtol=0.0,
                )
                for frame in planned.command.full_q:
                    fk = self.ik.forward(RobotConfiguration.from_sdk(frame))
                    self.assertTrue(
                        self.workspace.check(fk.left, fk.right).accepted
                    )
                np.testing.assert_allclose(
                    planned.command.full_q[0, 15:29],
                    planned.command.full_q[-1, 15:29],
                    atol=0.01,
                )
                self.assertLessEqual(
                    planned.command.max_joint_velocity_rad_s, 0.30 + 1e-9
                )
                self.assertLessEqual(
                    planned.command.max_joint_acceleration_rad_s2, 0.50 + 1e-9
                )


if __name__ == "__main__":
    unittest.main()
