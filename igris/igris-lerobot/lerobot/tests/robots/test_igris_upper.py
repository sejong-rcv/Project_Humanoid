"""Run without hardware: uv run --no-sync python tests/robots/test_igris_upper.py."""
from types import SimpleNamespace

import numpy as np

from lerobot.robots.igris_c import IgrisCConfig, IgrisCUpperConfig
from lerobot.robots.utils import make_robot_from_config
from lerobot.teleoperators.igris_c import IgrisCTeleopConfig, IgrisCUpperTeleopConfig
from lerobot.teleoperators.utils import make_teleoperator_from_config
from lerobot.utils.feature_utils import build_dataset_frame, dataset_to_policy_features, hw_to_dataset_features


def test_upper_contract():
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
        assert list(obs.values()) == list(action.values()) == list(indices)
        for prefix, features, values, key in (
            ("observation", robot.observation_features, obs, "observation.state"),
            ("action", robot.action_features, action, "action"),
        ):
            schema = hw_to_dataset_features(features, prefix)
            frame = build_dataset_frame(schema, values, prefix)
            assert schema[key]["shape"] == (len(indices),)
            assert dataset_to_policy_features(schema)[key].shape == (len(indices),)
            np.testing.assert_array_equal(frame[key], list(indices))
        assert robot.send_action(action) == action
        if rc is IgrisCUpperConfig:
            for invalid in ({}, {**action, "waist_0.pos": 0}, {**action, "left_arm_0.pos": float("nan")}):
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

    robot = make_robot_from_config(IgrisCUpperConfig())
    assert robot.observation_features["tactile_left_raw"] == (384,)
    assert robot.observation_features["tactile_right_heatmap"] == (120, 320, 3)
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
