import unittest

import numpy as np

from vr_lerobot_recorder.vr_messages import VR_STATE_NAMES, build_vr_features, decode_message
from vr_lerobot_recorder.record_vr_v1 import FrameShifter


class VRHeadPoseTests(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "seq": 7,
            "t_capture": 123.5,
            "image": {"h": 1, "w": 1, "c": 3, "order": "RGB", "flip_v": False},
            "left": {"pos": [1, 2, 3], "quat": [0, 0, 0, 1]},
            "right": {"pos": [4, 5, 6], "quat": [0, 0, 0, 1]},
            "head": {"pos": [7, 8, 9], "quat": [0, 0, 0, 2]},
        }

    def test_head_pose_extends_state_and_action_to_23d(self):
        self.assertEqual(
            VR_STATE_NAMES[-7:],
            ["head.x", "head.y", "head.z", "head.qx", "head.qy", "head.qz", "head.qw"],
        )
        self.assertEqual(len(VR_STATE_NAMES), 23)
        features = build_vr_features(width=1, height=1)
        self.assertEqual(features["observation.state"]["shape"], (23,))
        self.assertEqual(features["action"]["shape"], (23,))

    def test_decode_message_records_normalized_head_pose(self):
        frame = decode_message(self.meta, np.array([10, 20, 30], dtype=np.uint8).tobytes())
        self.assertEqual(
            [frame.pose_values[name] for name in VR_STATE_NAMES[-7:]],
            [7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 1.0],
        )

    def test_decode_message_requires_head_pose(self):
        del self.meta["head"]
        with self.assertRaises(KeyError):
            decode_message(self.meta, np.array([10, 20, 30], dtype=np.uint8).tobytes())

    def test_decode_pose_only_message(self):
        frame = decode_message(self.meta)
        self.assertIsNone(frame.image_rgb)
        self.assertEqual(frame.pose_values["head.z"], 9.0)

    def test_pose_only_features_omit_vr_head_image(self):
        features = build_vr_features(include_vr_head_image=False)
        self.assertNotIn("observation.images.head", features)

    def test_record_v1_frame_contains_23d_state_and_action(self):
        features = build_vr_features(width=1, height=1, use_video=False)
        pose_values = {name: float(index) for index, name in enumerate(VR_STATE_NAMES)}
        obs_values = {"head": np.zeros((1, 1, 3), dtype=np.uint8), **pose_values}
        frame = FrameShifter(features, task="test", shift_action=False).push(obs_values, pose_values)
        self.assertEqual(frame["observation.state"].shape, (23,))
        self.assertEqual(frame["action"].shape, (23,))
        self.assertEqual(frame["action"][-1], pose_values["head.qw"])


if __name__ == "__main__":
    unittest.main()
