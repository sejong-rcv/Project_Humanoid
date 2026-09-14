"""uv run --no-sync python tests/robots/test_vive_umi.py (no robot required)."""
import copy
import json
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
    robot = IgrisCUmi(IgrisCUmiConfig(record_hmd_yaw=True))
    features = hw_to_dataset_features(robot.observation_features, "observation")
    features.update(hw_to_dataset_features(robot.action_features, "action"))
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
        np.testing.assert_array_equal(reader[0]["observation.state"], [0] * 15)
        np.testing.assert_array_equal(reader[0]["action"][:, -1], [1, 2, 3])
        np.testing.assert_array_equal(reader[3]["action"][:, 0], [4, 4, 4])
        np.testing.assert_array_equal(reader[3]["action_is_pad"], [False, True, True])
    print("Future action loading and episode boundary padding passed")


def message():
    return {"schema_version": 1, "stream_id": "test", "sequence": 1, "origin": "standing",
            "trackers": {role: {"role": role, "connected": True, "pose_valid": True,
                                "tracking_state": "OK", "position_m": [i, 2, 3],
                                "quaternion_xyzw": [0, 0, 0, 1]}
                         for i, role in enumerate(("left_ee", "right_ee"))}}


def check_quest():
    # First frame from 20260913_011518_quest_ee.jsonl (seed joints are unused).
    msg = {"schema": "igris_ee_pose_v1", "seq": 9786, "t_capture": 1789229949.17853,
           "t_capture_monotonic_ns": 28565708514300, "ee_frame": "robot_base",
           "left": {"pos": [-3.211861, 2.740777, -0.012176],
                    "quat": [-0.6080749, -0.3464959, 0.706623, -0.1042568]},
           "right": {"pos": [-2.946758, 2.859207, -0.013637],
                     "quat": [-0.0646229, 0.5698925, 0.2464082, 0.7812358]},
           "head": {"pos": [-2.839061, 2.504747, 0.369279],
                    "quat": [0.1283628, -0.1273385, 0.8540015, 0.4878416]}}
    poses = parse_poses(msg)
    for role, key in (("left_ee", "left"), ("right_ee", "right"), ("head", "head")):
        np.testing.assert_allclose(poses[role], msg[key]["pos"] + msg[key]["quat"], atol=1e-7)
    for key, value in (("ee_frame", "world"), ("head", {"pos": [0, 0, 0], "quat": [0, 0, 0, 0]})):
        bad = {**msg, key: value}
        try:
            parse_poses(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid Quest {key}")
    # Exercise the actual recorder and Parquet writer, without robot hardware.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.lerobot_record import RecordConfig, make_default_processors, record_loop
    from lerobot.configs.dataset import DatasetRecordConfig
    import pyarrow.parquet as pq

    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    teleop = ViveTeleop(ViveTeleopConfig(endpoint=f"tcp://127.0.0.1:{port}", timeout_s=0.1))
    robot = IgrisCUmi(IgrisCUmiConfig(record_hmd_yaw=True))
    RecordConfig(robot=robot.config, teleop=teleop.config,
                 dataset=DatasetRecordConfig(repo_id="local/quest_yaw", single_task="Quest yaw"))
    expected_names = """left_ee.x left_ee.y left_ee.z left_ee.qx left_ee.qy left_ee.qz left_ee.qw
                        right_ee.x right_ee.y right_ee.z right_ee.qx right_ee.qy right_ee.qz right_ee.qw
                        head.yaw""".split()
    features = hw_to_dataset_features(robot.observation_features, "observation")
    features.update(hw_to_dataset_features(robot.action_features, "action"))
    assert features["observation.state"] == features["action"] == {
        "dtype": "float32", "shape": (15,), "names": expected_names}
    try:
        teleop._rx.connect()
        robot.connect()
        for _ in range(20):
            pub.send_json(msg)
            try:
                action = teleop.get_action()
                break
            except TimeoutError:
                pass
        else:
            raise AssertionError("Quest PUB/SUB did not connect")
        assert teleop.action_features == robot.action_features
        assert robot.send_action(action) == action
        for bad in ({k: v for k, v in action.items() if k != "head.yaw"},
                    {**action, "head.yaw": float("nan")}):
            try:
                robot.send_action(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Missing/non-finite yaw accepted as a complete UMI action")
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            writer = LeRobotDataset.create("local/quest_yaw", fps=30, features=features,
                                           root=root, robot_type=robot.name, use_videos=False)
            t, r, o = make_default_processors()
            record_loop(robot=robot, teleop=teleop, events={"exit_early": False}, fps=30,
                        teleop_action_processor=t, robot_action_processor=r, robot_observation_processor=o,
                        dataset=writer, control_time_s=0.08, single_task="Quest yaw")
            writer.save_episode()
            writer.finalize()
            info = json.loads((root / "meta/info.json").read_text())
            assert info["features"]["observation.state"]["names"] == expected_names
            assert info["features"]["action"]["names"] == expected_names
            rows = pq.read_table(next((root / "data").rglob("*.parquet"))).to_pylist()
            assert rows
            for row in rows:
                # Independently checked using scipy Rotation.as_euler('xyz')[2].
                np.testing.assert_allclose(row["observation.state"][-1], 2.121022906143698, atol=1e-6)
                np.testing.assert_allclose(row["action"], list(action.values()), atol=1e-7)
                np.testing.assert_array_equal(row["observation.state"], row["action"])
                assert len(row["action"]) == 15
            sample = LeRobotDataset("local/quest_yaw", root=root)[0]
            assert sample["observation.state"].shape == sample["action"].shape == (15,)
            from lerobot.utils.feature_utils import dataset_to_policy_features

            policy_features = dataset_to_policy_features(writer.features)
            assert policy_features["observation.state"].shape == policy_features["action"].shape == (15,)
        # Head loss holds its last valid yaw; new hand samples keep flowing.
        msg["seq"] += 1
        msg["head"]["quat"] = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]
        pub.send_json(msg)
        assert teleop._rx.socket.poll(1000)
        action = teleop.get_action()
        np.testing.assert_allclose(action["head.yaw"],
                                   [np.pi / 2], atol=1e-6)
        del msg["head"]
        msg["seq"] += 1
        msg["left"]["pos"][0] = 7
        pub.send_json(msg)
        assert teleop._rx.socket.poll(1000)
        action = teleop.get_action()
        obs = action
        assert obs["left_ee.x"] == 7
        np.testing.assert_allclose(obs["head.yaw"], [np.pi / 2], atol=1e-6)
        # Duplicate sequence cannot replace the cached sample, even with a new yaw.
        msg["head"] = {"pos": [0, 0, 0], "quat": [0, 0, -np.sqrt(0.5), np.sqrt(0.5)]}
        pub.send_json(msg)
        assert teleop._rx.socket.poll(1000)
        action = teleop.get_action()
        np.testing.assert_allclose(action["head.yaw"],
                                   [np.pi / 2], atol=1e-6)
        msg["seq"] = 0  # A Quest publisher restart must resume recording new poses.
        pub.send_json(msg)
        assert teleop._rx.socket.poll(1000)
        action = teleop.get_action()
        np.testing.assert_allclose(action["head.yaw"],
                                   [-np.pi / 2], atol=1e-6)
    finally:
        teleop.disconnect()
        robot.disconnect()
        pub.close(0)
        ctx.destroy(linger=0)
    print("Quest parsing, ZMQ, HMD yaw Parquet recording, loss and restart checks passed")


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
        obs.update(action)
        teleop.config.record_hmd_yaw = True
        try:
            teleop.get_action()
        except ValueError as exc:
            assert "head" in str(exc)
        else:
            raise AssertionError("Fabricated HMD yaw for a Vive packet without head")
        finally:
            teleop.config.record_hmd_yaw = False
        fs = hw_to_dataset_features(robot.observation_features, "observation")
        fs.update(hw_to_dataset_features(robot.action_features, "action"))
        frame = build_dataset_frame(fs, obs, "observation")
        frame.update(build_dataset_frame(fs, action, "action"))
        np.testing.assert_array_equal(frame["action"], frame["observation.state"])
        assert fs["action"]["names"] == fs["observation.state"]["names"]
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
            np.testing.assert_array_equal(recorded["action"], recorded["observation.state"])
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
            np.testing.assert_array_equal(recorded["observation.state"][:7], held["left_ee"])
            np.testing.assert_array_equal(recorded["observation.state"][7:14], held["right_ee"])
            np.testing.assert_array_equal(recorded["action"], recorded["observation.state"])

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
    check_quest()
    check()
    check_sensor_only_dds()
    check_future_actions()
