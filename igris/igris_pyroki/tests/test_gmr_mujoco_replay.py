from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki import GmrTrajectory, UpperBodyIK
from igris_pyroki.constants import UPPER_BODY_FIXED_SDK_INDICES
from igris_pyroki.sim import FixedPelvisGmrSimulator


class GmrMujocoReplayTest(unittest.TestCase):
    def test_tracks_reconstructed_frame_with_fixed_pelvis_model(self) -> None:
        ik = UpperBodyIK()
        q = np.tile(ik.default_configuration().q_sdk, (2, 1))
        q[1, [0, 15, 22]] += [0.02, 0.02, -0.02]
        q[1, 3:15] += np.linspace(-0.005, 0.005, 12)
        trajectory = GmrTrajectory(
            fps=30.0,
            root_pos=np.zeros((2, 3)),
            root_rot=np.tile([1, 0, 0, 0], (2, 1)),
            dof_pos=q,
        )
        simulation = FixedPelvisGmrSimulator(ik, trajectory)
        np.testing.assert_allclose(
            simulation.measured_configuration().q_sdk,
            simulation.initial_result.q_sdk,
            atol=0.0,
        )
        result = simulation.track_frame(1)
        self.assertTrue(result.success, result.reasons)
        self.assertTrue(np.isfinite(simulation.data.qpos).all())
        self.assertLess(
            float(np.max(np.abs(simulation.measured_configuration().q_sdk - result.q_sdk))),
            0.02,
        )
        np.testing.assert_array_equal(
            result.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
            q[1, UPPER_BODY_FIXED_SDK_INDICES],
        )


if __name__ == "__main__":
    unittest.main()
