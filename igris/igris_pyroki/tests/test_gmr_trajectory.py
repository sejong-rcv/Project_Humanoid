from __future__ import annotations

import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np

from igris_pyroki import GmrTrajectory, UpperBodyIK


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

    def test_exposes_configuration_root_pose_and_duration(self) -> None:
        payload = _payload(2)
        payload["root_pos"] = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 1.0]])
        trajectory = GmrTrajectory(**payload)
        np.testing.assert_allclose(
            trajectory.configuration(1).q_sdk,
            np.asarray(payload["dof_pos"])[1],
        )
        np.testing.assert_allclose(trajectory.root_pose(1).position, [0.2, -0.1, 1.0])
        self.assertAlmostEqual(trajectory.duration_s, 2.0 / 30.0)
        with self.assertRaises(IndexError):
            trajectory.configuration(2)


if __name__ == "__main__":
    unittest.main()
