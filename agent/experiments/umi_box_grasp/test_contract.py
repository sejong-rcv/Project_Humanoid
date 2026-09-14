"""Focused checks for relative-pose convention and scheduled chunk playback."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from umi_box_grasp import encode_chunk, decode_chunk, sample_poses


class RelativeTrajectoryTest(unittest.TestCase):
    def test_chunk_roundtrip_with_rotated_translated_anchor(self):
        anchor = np.repeat(np.eye(4)[None], 2, axis=0)
        anchor[:, :3, :3] = Rotation.from_euler('z', 65, degrees=True).as_matrix()
        anchor[:, :3, 3] = [[.3, .2, 1.], [.3, -.2, 1.]]
        future = np.repeat(anchor[None], 3, axis=0)
        future[:, :, 0, 3] += np.array([.01, .03, .07])[:, None]
        chunk = encode_chunk(anchor, future, [1., 1.1, 1.2])
        np.testing.assert_allclose(decode_chunk(chunk), future, atol=1e-12)
        self.assertLess(chunk['relative_poses'][0][0][1][3], 0.)

    def test_interpolation_preserves_future_waypoints(self):
        poses = np.tile(np.eye(4), (3, 2, 1, 1))
        poses[:, :, 0, 3] = [[0, 0], [1, 1], [3, 3]]
        result = sample_poses(np.array([0., 1., 2.]), poses, .5)
        np.testing.assert_allclose(result[:, 0, 3], .5)
        np.testing.assert_allclose(sample_poses(np.array([0., 1., 2.]), poses, 1.5)[:, 0, 3], 2.)


if __name__ == '__main__':
    unittest.main()
