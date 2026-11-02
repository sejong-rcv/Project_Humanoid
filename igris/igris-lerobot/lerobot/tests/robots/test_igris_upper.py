"""Run without hardware: uv run --no-sync python tests/robots/test_igris_upper.py."""
from types import SimpleNamespace

import numpy as np

from lerobot.robots.igris_c import IgrisCConfig, IgrisCUpperConfig
from lerobot.robots.utils import make_robot_from_config
from lerobot.teleoperators.igris_c import IgrisCTeleopConfig, IgrisCUpperTeleopConfig
from lerobot.teleoperators.utils import make_teleoperator_from_config
from lerobot.utils.feature_utils import build_dataset_frame, dataset_to_policy_features, hw_to_dataset_features


def test_upper_contract():
    sdk_names = (
        "Waist_Yaw Waist_Roll Waist_Pitch "
        "Hip_Pitch_L Hip_Roll_L Hip_Yaw_L Knee_Pitch_L Ankle_Pitch_L Ankle_Roll_L "
        "Hip_Pitch_R Hip_Roll_R Hip_Yaw_R Knee_Pitch_R Ankle_Pitch_R Ankle_Roll_R "
        "Shoulder_Pitch_L Shoulder_Roll_L Shoulder_Yaw_L Elbow_Pitch_L Wrist_Yaw_L Wrist_Roll_L Wrist_Pitch_L "
        "Shoulder_Pitch_R Shoulder_Roll_R Shoulder_Yaw_R Elbow_Pitch_R Wrist_Yaw_R Wrist_Roll_R Wrist_Pitch_R "
        "Neck_Yaw Neck_Pitch"
    ).split()
    expected = [
        ("left_" + n[:-2].lower() if n.endswith("_L") else
         "right_" + n[:-2].lower() if n.endswith("_R") else n.lower()) + ".pos"
        for n in sdk_names
    ]
    for rc, tc, indices in (
        (IgrisCConfig, IgrisCTeleopConfig, range(31)),
        (IgrisCUpperConfig, IgrisCUpperTeleopConfig, range(15, 29)),
    ):
        robot = make_robot_from_config(rc(cam_channels=(), tactile_channels=()))
        teleop = make_teleoperator_from_config(tc())
        robot._rx = SimpleNamespace(get=lambda: {"joint_pos": np.arange(31), "images": {}, "tactile": {}})
        teleop._latest = list(range(31))
        obs = robot.get_observation()
        action = teleop.get_action()
        assert robot.name == robot.robot_type == robot.config.type
        assert list(obs) == list(action) == list(robot.action_features)
        assert list(obs) == [expected[i] for i in indices]
        assert list(obs.values()) == list(action.values()) == list(indices)
        for prefix, features, values, key in (
            ("observation", robot.observation_features, obs, "observation.state"),
            ("action", robot.action_features, action, "action"),
        ):
            schema = hw_to_dataset_features(features, prefix)
            frame = build_dataset_frame(schema, values, prefix)
            assert schema[key]["shape"] == (len(indices),)
            assert schema[key]["names"] == [expected[i] for i in indices]
            assert dataset_to_policy_features(schema)[key].shape == (len(indices),)
            np.testing.assert_array_equal(frame[key], list(indices))
        assert robot.send_action(action) == action
        if rc is IgrisCUpperConfig:
            for invalid in ({}, {**action, "waist_yaw.pos": 0}, {**action, "left_shoulder_pitch.pos": float("nan")}):
                try:
                    robot.send_action(invalid)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Invalid upper action accepted")
            robot.config.allow_control = True
            try:
                robot.send_action(action)
            except NotImplementedError:
                pass
            else:
                raise AssertionError("Unimplemented deployment silently accepted")

    assert IgrisCUpperConfig().cam_channels == IgrisCUpperConfig().tactile_channels == ()
    # Legacy proprietary DDS sensors remain available through explicit channel selection.
    robot = make_robot_from_config(IgrisCUpperConfig(
        cam_channels=("eyes_stereo",), tactile_channels=("rcv_tactile_left", "rcv_tactile_right")
    ))
    assert robot.observation_features["tactile_left_raw"] == (256,)
    assert robot.observation_features["tactile_right_heatmap"] == (80, 320, 3)
    assert robot.observation_features["cam_egoview"] == (240, 640, 3)
    teleop = make_teleoperator_from_config(IgrisCUpperTeleopConfig())
    msg = SimpleNamespace(motors=[SimpleNamespace(q=i) for i in range(31)],
                          kinematic_modes=[SimpleNamespace(name="PJS")] * 5)
    teleop._extract_lowcmd(msg)
    assert list(teleop.get_action().values()) == list(range(15, 29))
    msg.kinematic_modes[3] = SimpleNamespace(name="MS")
    teleop._extract_lowcmd(msg)
    try:
        teleop.get_action()
    except ValueError:
        pass
    else:
        raise AssertionError("MS action accepted alongside PJS state")


if __name__ == "__main__":
    test_upper_contract()
    print("IGRIS full/upper contracts passed")
