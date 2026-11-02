import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "igris"))

from prepare_umi_act_dataset import (
    _fixed_list,
    build_episode_table,
    canonicalize_quaternion_signs,
    tukey_lower_fence,
)


class PrepareUmiActDatasetTest(unittest.TestCase):
    def test_arrow_list_columns_convert_to_dense_arrays_after_merge(self):
        values = pa.array([[1.0, 2.0], [3.0, 4.0]], type=pa.list_(pa.float32()))

        np.testing.assert_array_equal(_fixed_list(values), [[1.0, 2.0], [3.0, 4.0]])

    def test_manifest_stays_consecutive_and_tukey_filter_catches_short_runs(self):
        with __import__("tempfile").TemporaryDirectory() as directory:
            parts = []
            lengths = [100, 102, 98, 101, 99, 10]
            logical_start = 1
            for part_index, part_lengths in enumerate((lengths[:3], lengths[3:])):
                root = Path(directory) / f"part_{part_index}"
                episodes = root / "meta" / "episodes" / "chunk-000"
                episodes.mkdir(parents=True)
                pd.DataFrame(
                    {
                        "episode_index": np.arange(len(part_lengths)),
                        "length": part_lengths,
                        "tasks": [["task"]] * len(part_lengths),
                    }
                ).to_parquet(episodes / "file-000.parquet")
                parts.append((logical_start, root, None))
                logical_start += len(part_lengths)

            table = build_episode_table(parts, expected_last=6)
            lower_fence = tukey_lower_fence(table["frames"].to_numpy())

            self.assertEqual(table["logical_episode"].tolist(), [1, 2, 3, 4, 5, 6])
            self.assertEqual(lower_fence, 94.5)
            self.assertEqual(table.loc[table["frames"] < lower_fence, "logical_episode"].tolist(), [6])

    def test_quaternion_signs_are_continuous_and_state_action_stay_equal(self):
        state = np.zeros((3, 15), dtype=np.float32)
        state[:, 3:7] = [[0, 0, 0, 1], [0, 0, 0, -1], [0, 0, 0.1, 0.995]]
        state[:, 10:14] = [[0, 0, 0, 1], [0, 0, 0, -1], [0, 0.2, 0, 0.98]]

        continuous_state, continuous_action, flips = canonicalize_quaternion_signs(
            state, state.copy()
        )

        self.assertEqual(flips, {"left": 1, "right": 1})
        np.testing.assert_array_equal(continuous_state, continuous_action)
        for quaternion_slice in (slice(3, 7), slice(10, 14)):
            dots = np.sum(
                continuous_state[:-1, quaternion_slice]
                * continuous_state[1:, quaternion_slice],
                axis=1,
            )
            self.assertTrue(np.all(dots >= 0))


if __name__ == "__main__":
    unittest.main()
