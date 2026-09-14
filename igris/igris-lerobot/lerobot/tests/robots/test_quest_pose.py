"""Run with python -m unittest discover -s tests/robots -p test_quest_pose.py."""
import copy
import unittest

import numpy as np
import zmq

from lerobot.robots.igris_c.vive import ViveSubscriber, parse_poses
from lerobot.teleoperators.vive import ViveTeleop, ViveTeleopConfig


def packet():
    return {"schema": "igris_ee_pose_v1", "seq": 21495, "ee_frame": "robot_base",
            "left": {"pos": [3.000975, -0.591115, -0.186073],
                     "quat": [-0.6044293, 0.3128842, 0.7058932, 0.1961721]},
            "right": {"pos": [2.968379, -0.64294, -0.189011],
                      "quat": [0.2317015, 0.6666366, -0.3419994, 0.6204407]},
            "head": {}, "seed_qpos": {}}


class QuestPoseTest(unittest.TestCase):
    def test_parse_and_validation(self):
        msg = packet()
        poses = parse_poses(msg)
        for side in ("left", "right"):
            np.testing.assert_allclose(poses[f"{side}_ee"], msg[side]["pos"] + msg[side]["quat"])
        for key, value in (("pos", [float("nan"), 0, 0]), ("quat", [0, 0, 0, 0]),
                           ("pos", [0, 0]), ("quat", None)):
            bad = copy.deepcopy(msg)
            bad["left"][key] = value
            with self.assertRaises(ValueError):
                parse_poses(bad)
        del msg["right"]
        with self.assertRaises(ValueError):
            parse_poses(msg)
        msg = packet()
        msg["ee_frame"] = "standing"
        with self.assertRaises(ValueError):
            parse_poses(msg)

    def test_zmq_action_and_frame_guard(self):
        ctx = zmq.Context()
        # XPUB subscription notification avoids arbitrary sleep for PUB/SUB startup.
        pub = ctx.socket(zmq.XPUB)
        port = pub.bind_to_random_port("tcp://127.0.0.1")
        rx = ViveSubscriber(f"tcp://127.0.0.1:{port}", timeout_s=0.2)
        try:
            rx.connect()
            self.assertTrue(pub.poll(2000))
            pub.recv()
            msg = packet()
            pub.send_json(msg)
            self.assertTrue(rx.socket.poll(2000))
            teleop = ViveTeleop(ViveTeleopConfig())
            teleop._rx = rx
            action = teleop.get_action()
            obs = teleop.observation_from_action(action)
            self.assertEqual(rx.coordinate_frame, "robot_base")
            np.testing.assert_array_equal(obs["left_ee"], parse_poses(msg)["left_ee"])
            self.assertEqual(len(action), 14)
            msg["seq"] += 1
            msg["left"]["pos"][0] = 7
            pub.send_json(msg)
            self.assertTrue(rx.socket.poll(2000))
            self.assertEqual(rx.get()["left_ee"][0], 7)
            msg["left"]["pos"][0] = 9  # Duplicate seq does not overwrite the cached sample.
            pub.send_json(msg)
            self.assertTrue(rx.socket.poll(2000))
            self.assertEqual(rx.get()["left_ee"][0], 7)
            pub.send_json({"schema_version": 1, "origin": "standing", "trackers": {},
                           "stream_id": "vive", "sequence": 1})
            self.assertTrue(rx.socket.poll(2000))
            with self.assertRaisesRegex(ValueError, "coordinate frame changed"):
                rx.get()
        finally:
            rx.disconnect()
            pub.close(0)
            ctx.term()
        self.assertIsNone(rx.coordinate_frame)


if __name__ == "__main__":
    unittest.main()
