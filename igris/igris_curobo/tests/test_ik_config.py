from __future__ import annotations

import unittest

from igris_ik.ik_config import IKConfig


class IKConfigTest(unittest.TestCase):
    def test_defaults(self) -> None:
        cfg = IKConfig()
        self.assertFalse(cfg.torso_yaw_only)
        self.assertEqual(cfg.waist_mode, "ik")
        self.assertEqual(cfg.neck_mode, "fixed")
        self.assertEqual(cfg.third_keypoint, "torso")
        # the URDF limits less a 2 deg margin (yaw +-90, pitch -50..+16.5, roll +-18)
        self.assertEqual(cfg.waist_limits_deg["waist_yaw"], (-88.0, 88.0))
        self.assertEqual(cfg.waist_limits_deg["waist_pitch"], (-48.0, 14.5))
        self.assertEqual(cfg.waist_limits_deg["waist_roll"], (-16.0, 16.0))
        # the third keypoint is the torso link: its orientation is the goal and the head
        # carries none at all
        self.assertEqual(cfg.torso_axes_weight, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
        self.assertEqual(cfg.head_axes_weight, (0.0,) * 6)
        self.assertEqual(cfg.null_space_weight["waist_pitch"], 0.2)
        self.assertEqual(cfg.null_space_weight["waist_roll"], 0.2)
        self.assertEqual(cfg.null_space_weight["waist_yaw"], 0.1)
        self.assertEqual(cfg.null_space_weight["arm"], 0.08)
        self.assertAlmostEqual(cfg.control_dt_s, 1.0 / 90.0)

    def test_neck_ik_mode_keeps_the_yaw_pitch_head_goal(self) -> None:
        cfg = IKConfig(neck_mode="ik", third_keypoint="head")
        self.assertEqual(cfg.head_axes_weight, (0.0, 0.0, 0.0, 0.0, 1.0, 1.0))
        self.assertEqual(cfg.null_space_weight["waist_pitch"], 1.0)
        self.assertEqual(cfg.null_space_weight["waist_roll"], 1.0)

    def test_head_keypoint_with_a_locked_neck_keeps_the_full_head_goal(self) -> None:
        cfg = IKConfig(third_keypoint="head")
        self.assertEqual(cfg.head_axes_weight, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
        # the torso frame is back to the yaw-only hint, off by default
        self.assertEqual(cfg.torso_axes_weight, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(IKConfig(third_keypoint="head", torso_yaw_weight=2.0).torso_axes_weight,
                         (0.0, 0.0, 0.0, 0.0, 0.0, 2.0))

    def test_torso_keypoint_needs_a_locked_neck(self) -> None:
        # a solved neck turns the head without the torso, so an HMD orientation cannot
        # stand in for both
        with self.assertRaises(ValueError):
            IKConfig(neck_mode="ik")                              # torso is the default
        with self.assertRaises(ValueError):
            IKConfig(neck_mode="ik", third_keypoint="torso")
        self.assertEqual(IKConfig(neck_mode="ik", third_keypoint="head").third_keypoint, "head")

    def test_explicit_values_win_over_the_mode_defaults(self) -> None:
        cfg = IKConfig(
            head_axes_weight=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            null_space_weight={
                "waist_yaw": 0.3, "waist_pitch": 0.4, "waist_roll": 0.5, "arm": 0.6, "neck": 0.7
            },
        )
        self.assertEqual(cfg.head_axes_weight, (1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
        self.assertEqual(cfg.null_space_weight["waist_pitch"], 0.4)

    def test_invalid_limits_rejected(self) -> None:
        with self.assertRaises(ValueError):
            IKConfig(third_keypoint="head", torso_yaw_only=True)
        with self.assertRaises(ValueError):
            IKConfig(waist_limits_deg={"waist_yaw": (10.0, -10.0), "waist_pitch": (-20.0, 10.0), "waist_roll": (-8.0, 8.0)})
        with self.assertRaises(ValueError):
            IKConfig(control_dt_s=0.0)
        with self.assertRaises(ValueError):
            IKConfig(waist_mode="free")
        with self.assertRaises(ValueError):
            IKConfig(neck_mode="free")
        with self.assertRaises(ValueError):
            IKConfig(rest_weight=0.0)   # a zero weight would silently disable the rest pin
        with self.assertRaises(ValueError):
            IKConfig(third_keypoint="chest")
        with self.assertRaises(ValueError):
            IKConfig(torso_axes_weight=(0.0, 0.0, 0.0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
