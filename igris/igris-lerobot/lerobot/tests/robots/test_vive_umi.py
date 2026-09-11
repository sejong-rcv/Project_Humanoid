"""uv run --no-sync python tests/robots/test_vive_umi.py (no robot required)."""
import copy
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import zmq

from lerobot.robots.igris_c.umi import IgrisCUmi, IgrisCUmiConfig
from lerobot.teleoperators.vive import ViveTeleop, ViveTeleopConfig
from lerobot.robots.igris_c.vive import ViveSubscriber, parse_poses
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


def check_sensor_only_dds():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import igris_io

    topics = []
    with patch.object(igris_io, "DomainParticipant"), patch.object(igris_io, "Subscriber"), \
         patch.object(igris_io, "DataReader"), patch.object(igris_io.threading, "Thread"), \
         patch.object(igris_io, "Topic", side_effect=lambda dp, name, *a, **kw: topics.append(name)):
        rx = igris_io.IgrisReceiver(want_lowstate=False)
        rx.start(wait=0)
        rx.stop()
    assert topics and all("/sensor/" in topic for topic in topics), topics
    print("Sensor-only DDS creates no lowstate/lowcmd readers")


def check_future_actions():
    from lerobot.configs.default import DatasetConfig
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.configuration_act import ACTConfig

    config = DatasetConfig(repo_id="local/umi_shift", action_offset_frames=1)
    features = {"observation.left_ee": {"dtype": "float32", "shape": (7,)},
                "observation.right_ee": {"dtype": "float32", "shape": (7,)},
                "action": {"dtype": "float32", "shape": (14,)}}
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "dataset"
        writer = LeRobotDataset.create(config.repo_id, fps=30, features=features,
                                       root=root, robot_type="igris_c_umi", use_videos=False)
        for episode in range(2):
            for t in range(5):
                writer.add_frame({k: np.full(ft["shape"], episode * 100 + t, dtype=np.float32)
                                  for k, ft in features.items()} | {"task": "shift check"})
            writer.save_episode()
        writer.finalize()
        policy = ACTConfig(chunk_size=3, n_action_steps=3, device="cpu")
        deltas = resolve_delta_timestamps(policy, writer.meta,
                                         action_offset_frames=config.action_offset_frames)
        assert deltas["action"] == [1 / 30, 2 / 30, 3 / 30]
        assert resolve_delta_timestamps(policy, writer.meta)["action"] == [0, 1 / 30, 2 / 30]
        reader = LeRobotDataset(config.repo_id, root=root, delta_timestamps=deltas)
        np.testing.assert_array_equal(reader[0]["action"][:, 0], [1, 2, 3])
        np.testing.assert_array_equal(reader[0]["observation.left_ee"], [0] * 7)
        np.testing.assert_array_equal(reader[3]["action"][:, 0], [4, 4, 4])
        np.testing.assert_array_equal(reader[3]["action_is_pad"], [False, True, True])
    print("Future action loading and episode boundary padding passed")


def message():
    return {"schema_version": 1, "stream_id": "test", "sequence": 1, "origin": "standing",
            "trackers": {role: {"role": role, "connected": True, "pose_valid": True,
                                "tracking_state": "OK", "position_m": [i, 2, 3],
                                "quaternion_xyzw": [0, 0, 0, 1]}
                         for i, role in enumerate(("left_ee", "right_ee"))}}


def check():
    msg = message()
    assert list(parse_poses(msg)) == ["left_ee", "right_ee"]
    # Current publisher names map to canonical dataset roles, independent of serial/order.
    aliased = copy.deepcopy(msg)
    aliased["trackers"]["left_ee"]["role"] = "LeftUMI"
    aliased["trackers"]["right_ee"]["role"] = "RightUMI"
    mapped = parse_poses(aliased)
    for role in ("left_ee", "right_ee"):
        np.testing.assert_array_equal(mapped[role], parse_poses(msg)[role])
    duplicate = copy.deepcopy(aliased)
    duplicate["trackers"]["another_serial"] = msg["trackers"]["left_ee"]
    try:
        parse_poses(duplicate)
    except ValueError as exc:
        assert "Duplicate tracker role" in str(exc)
    else:
        raise AssertionError("Alias/canonical role collision accepted")
    msg = aliased
    for field, value in (("role", "Unassigned"), ("pose_valid", False),
                         ("connected", False), ("tracking_state", "CALIBRATING_OUT_OF_RANGE")):
        bad = copy.deepcopy(msg)
        bad["trackers"]["left_ee"][field] = value
        bad["trackers"]["left_ee"]["position_m"] = None
        bad["trackers"]["left_ee"]["quaternion_xyzw"] = None
        assert set(parse_poses(bad)) == {"right_ee"}
    for field, value in (("position_m", [float("nan"), 0, 0]),
                         ("quaternion_xyzw", [0, 0, 0, 0])):
        bad = copy.deepcopy(msg)
        bad["trackers"]["left_ee"][field] = value
        try:
            parse_poses(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid {field}")

    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    rx = ViveSubscriber(f"tcp://127.0.0.1:{port}", timeout_s=0.1)
    try:
        rx.connect()
        missing = copy.deepcopy(msg)
        missing["sequence"] = 0
        del missing["trackers"]["left_ee"]
        pub.send_json(missing)
        try:
            rx.get()
        except TimeoutError:
            pass  # No fabricated pose before both hands have valid samples.
        else:
            raise AssertionError("Recording started without an initial left pose")
        poses = None
        for _ in range(20):
            pub.send_json(msg)
            try:
                poses = rx.get()
                break
            except TimeoutError:
                pass
        assert poses is not None, "Local PUB/SUB did not connect"
        robot = IgrisCUmi(IgrisCUmiConfig(cam_channels=(), tactile_channels=()))
        robot.connect()  # Must work with no robot DDS or joint state.
        teleop = ViveTeleop(ViveTeleopConfig())
        teleop._rx = SimpleNamespace(get=lambda: poses, disconnect=lambda: None)
        obs = robot.get_observation()
        action = teleop.get_action()
        obs.update(teleop.observation_from_action(action))
        fs = hw_to_dataset_features(robot.observation_features, "observation")
        fs.update(hw_to_dataset_features(robot.action_features, "action"))
        frame = build_dataset_frame(fs, obs, "observation")
        frame.update(build_dataset_frame(fs, action, "action"))
        np.testing.assert_array_equal(frame["action"], np.concatenate([frame["observation.left_ee"], frame["observation.right_ee"]]))
        assert "observation.state" not in frame
        assert not any("arm" in key or "waist" in key for key in obs)
        assert robot.send_action(action) == action
        from lerobot.configs.dataset import DatasetRecordConfig
        from lerobot.scripts.lerobot_record import RecordConfig, make_default_processors, record_loop

        RecordConfig(robot=robot.config, teleop=teleop.config,
                     dataset=DatasetRecordConfig(repo_id="local/vive", single_task="check"))
        frames = []
        t, r, o = make_default_processors()
        record_loop(robot=robot, teleop=teleop, events={"exit_early": False}, fps=30,
                    teleop_action_processor=t, robot_action_processor=r, robot_observation_processor=o,
                    dataset=SimpleNamespace(fps=30, features=fs, add_frame=frames.append),
                    control_time_s=0.08, single_task="vive")
        assert frames
        for recorded in frames:
            np.testing.assert_array_equal(recorded["action"], np.concatenate(
                [recorded["observation.left_ee"], recorded["observation.right_ee"]]))
        # Lost left tracking holds only the left hand; the right hand keeps updating.
        msg["sequence"] += 1
        msg["trackers"]["left_ee"].update(pose_valid=False, position_m=None, quaternion_xyzw=None)
        msg["trackers"]["right_ee"]["position_m"][0] = 9
        pub.send_json(msg)
        assert rx.socket.poll(1000), "Tracking loss packet not delivered"
        held = rx.get()
        np.testing.assert_array_equal(held["left_ee"], poses["left_ee"])
        assert held["right_ee"][0] == 9
        assert rx._held == {"left_ee"}
        held["left_ee"][:] = -100  # Returned values must not mutate the cache.
        np.testing.assert_array_equal(rx.get()["left_ee"], poses["left_ee"])

        # Silence (or replay of the same sequence) holds both hands without stopping record_loop.
        time.sleep(0.12)
        pub.send_json(msg)
        assert rx.socket.poll(1000)
        held = rx.get()
        assert rx._held == {"left_ee", "right_ee"}
        teleop._rx = rx
        frames.clear()
        record_loop(robot=robot, teleop=teleop, events={"exit_early": False}, fps=30,
                    teleop_action_processor=t, robot_action_processor=r, robot_observation_processor=o,
                    dataset=SimpleNamespace(fps=30, features=fs, add_frame=frames.append),
                    control_time_s=0.12, single_task="vive dropout")
        assert len(frames) >= 3, "Recording stopped during tracking loss"
        for recorded in frames:
            np.testing.assert_array_equal(recorded["observation.left_ee"], held["left_ee"])
            np.testing.assert_array_equal(recorded["observation.right_ee"], held["right_ee"])
            np.testing.assert_array_equal(recorded["action"], np.concatenate(
                [recorded["observation.left_ee"], recorded["observation.right_ee"]]))

        # A fresh partial packet can omit a lost role entirely.
        partial = copy.deepcopy(msg)
        partial["sequence"] += 1
        del partial["trackers"]["right_ee"]
        pub.send_json(partial)
        assert rx.socket.poll(1000)
        for role, pose in rx.get().items():
            np.testing.assert_array_equal(pose, held[role])
        # Normal recovery in the same publisher stream resumes both live poses.
        msg = message()
        msg["sequence"] = partial["sequence"] + 1
        msg["trackers"]["left_ee"]["position_m"][0] = 4
        pub.send_json(msg)
        assert rx.socket.poll(1000)
        recovered = rx.get()
        assert recovered["left_ee"][0] == 4 and recovered["right_ee"][0] == 1
        assert not rx._held
        # Multipart topics and new stream sequence resets also work.
        import json
        msg = message()
        msg["stream_id"] = "restarted"
        msg["sequence"] = 0
        msg["trackers"]["left_ee"]["position_m"][0] = 5
        pub.send_multipart([b"vive", json.dumps(msg).encode()])
        assert rx.socket.poll(1000)
        recovered = rx.get()
        assert recovered["left_ee"][0] == 5 and recovered["right_ee"][0] == 1
        assert not rx._held
        robot.disconnect()
    finally:
        rx.disconnect()
        pub.close(0)
        ctx.term()
    assert not rx._poses and not rx._held, "Disconnect must clear held poses"
    print("Vive parsing, local ZMQ, observation/action, tracking loss/hold/recovery checks passed")


if __name__ == "__main__":
    check()
    check_sensor_only_dds()
    check_future_actions()
