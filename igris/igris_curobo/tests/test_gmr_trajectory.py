from __future__ import annotations

import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np

from igris_ik import GmrTrajectory, GmrUpperBodyReplay, Pose, UpperBodyIK, UpperBodyTargets
from igris_ik.result import IKDiagnostics, SolveResult
from tests.cuda import CUDA_AVAILABLE

LEG_SDK_INDICES = list(range(3, 15))


def _payload(frames: int = 3) -> dict[str, object]:
    return {
        "fps": 30.0,
        "root_pos": np.zeros((frames, 3)),
        "root_rot": np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)),
        "dof_pos": np.tile(UpperBodyIK.default_configuration().q_sdk, (frames, 1)),
    }


class _RecordingIK(UpperBodyIK):
    """An UpperBodyIK that records its call order instead of building cuRobo solvers."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def warmup(self, q_sdk) -> None:
        self.calls.append("warmup")

    def reset(self, q_sdk=None) -> None:
        self.calls.append("reset")

    def forward(self, q_sdk) -> UpperBodyTargets:
        pose = Pose([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0])
        return UpperBodyTargets(pose, pose, pose)

    def solve(self, q_sdk, targets) -> SolveResult:
        self.calls.append("solve")
        return SolveResult(
            self.default_configuration(), True, True, (),
            IKDiagnostics(0.001, 0.0, 0.0, 0.0, 0.0, 0.0, used_global=False),
        )


class GmrTrajectoryTest(unittest.TestCase):
    def _write(self, payload: object, directory: str) -> Path:
        path = Path(directory) / "trajectory.pkl"
        with path.open("wb") as stream:
            pickle.dump(payload, stream)
        return path

    def test_loads_minimal_valid_gmr_schema_as_read_only_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trajectory = GmrTrajectory.load_pickle(self._write(_payload(), directory))
        self.assertEqual(trajectory.frame_count, 3)
        self.assertEqual(trajectory.fps, 30.0)
        self.assertFalse(trajectory.dof_pos.flags.writeable)

    def test_rejects_missing_or_malformed_fields(self) -> None:
        cases = (_payload() | {"fps": 0.0}, _payload() | {"dof_pos": np.zeros((3, 30))})
        for payload in cases:
            with self.subTest(payload=payload.keys()), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    GmrTrajectory.load_pickle(self._write(payload, directory))

    def test_replay_warms_the_solver_before_the_first_solve(self) -> None:
        # The first solve of each cuRobo solver runs with a zero rest target until
        # warmup() pins the package pose, so no replay path may solve unwarmed.
        ik = _RecordingIK()
        trajectory = GmrTrajectory(
            fps=30.0,
            root_pos=np.zeros((1, 3)),
            root_rot=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
            dof_pos=np.asarray([ik.default_configuration().q_sdk]),
        )
        replay = GmrUpperBodyReplay(ik, trajectory)
        self.assertEqual(ik.calls, ["warmup"])
        replay.solve_all()
        self.assertLess(ik.calls.index("warmup"), ik.calls.index("solve"))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_replay_extracts_fk_targets_and_preserves_gmr_legs(self) -> None:
        ik = UpperBodyIK()
        payload = _payload(2)
        q = np.asarray(payload["dof_pos"]).copy()
        q[1, [0, 1, 2, 15, 22]] += [0.04, -0.02, 0.03, 0.03, -0.03]
        q[1, 3:15] += np.linspace(-0.02, 0.02, 12)
        payload["dof_pos"] = q
        with tempfile.TemporaryDirectory() as directory:
            trajectory = GmrTrajectory.load_pickle(self._write(payload, directory))
        replay = GmrUpperBodyReplay(ik, trajectory)
        targets = replay.targets(1)
        expected = ik.forward(q[1])
        np.testing.assert_allclose(targets.left.position, expected.left.position)
        np.testing.assert_allclose(targets.head.wxyz, expected.head.wxyz)
        result = replay.solve_frame(1)
        self.assertTrue(result.success, result.reasons)
        # legs are locked in the cuRobo model, so they pass straight through the seed
        np.testing.assert_array_equal(result.q_sdk[LEG_SDK_INDICES], q[1, LEG_SDK_INDICES])

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_solve_all_returns_one_result_per_frame(self) -> None:
        ik = UpperBodyIK()
        trajectory = GmrTrajectory(
            fps=30.0,
            root_pos=np.zeros((2, 3)),
            root_rot=np.tile([1, 0, 0, 0], (2, 1)),
            dof_pos=np.tile(ik.default_configuration().q_sdk, (2, 1)),
        )
        progress: list[tuple[int, int]] = []
        results = GmrUpperBodyReplay(ik, trajectory).solve_all(
            lambda done, total: progress.append((done, total))
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result.success for result in results))
        self.assertEqual(progress, [(1, 2), (2, 2)])


if __name__ == "__main__":
    unittest.main()
