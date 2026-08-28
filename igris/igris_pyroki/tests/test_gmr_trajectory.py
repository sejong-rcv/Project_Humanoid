from __future__ import annotations

import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np

from igris_pyroki import GmrTrajectory, GmrUpperBodyReplay, UpperBodyIK
from igris_pyroki.constants import UPPER_BODY_FIXED_SDK_INDICES


def _payload(frames: int = 3) -> dict[str, object]:
    return {
        "fps": 30.0,
        "root_pos": np.zeros((frames, 3)),
        "root_rot": np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)),
        "dof_pos": np.tile(UpperBodyIK.default_configuration().q_sdk, (frames, 1)),
    }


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

    def test_replay_extracts_fk_targets_and_preserves_gmr_legs_and_neck(self) -> None:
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
        np.testing.assert_allclose(targets.torso.position, expected.torso.position)
        result = replay.solve_frame(1)
        self.assertTrue(result.success, result.reasons)
        np.testing.assert_array_equal(
            result.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
            q[1, UPPER_BODY_FIXED_SDK_INDICES],
        )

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
