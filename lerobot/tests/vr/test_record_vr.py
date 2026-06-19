import numpy as np
import pytest

from lerobot.scripts.lerobot_record_vr import FrameShifter, vr_record_loop
from lerobot.vr.vr_messages import VR_STATE_NAMES, build_vr_features

pytest.importorskip("zmq")


FEATURES = build_vr_features(width=8, height=8, use_video=False)


def _pose(x: float) -> dict:
    # All 16 names present; left_ee.x carries the marker value `x`.
    values = dict.fromkeys(VR_STATE_NAMES, 0.0)
    values["left_ee.x"] = x
    return values


def _obs(x: float) -> dict:
    return {"head": np.zeros((8, 8, 3), dtype=np.uint8), **_pose(x)}


def test_frameshifter_pairs_observation_with_next_pose():
    shifter = FrameShifter(FEATURES, task="t", shift_action=True)
    # First push completes no pair.
    assert shifter.push(_obs(0.0), _pose(0.0)) is None
    # Second push emits frame for obs0 with action = pose1.
    frame1 = shifter.push(_obs(1.0), _pose(1.0))
    assert frame1 is not None
    assert frame1["observation.state"][0] == 0.0  # obs0 state
    assert frame1["action"][0] == 1.0  # next pose
    assert frame1["task"] == "t"
    frame2 = shifter.push(_obs(2.0), _pose(2.0))
    assert frame2["observation.state"][0] == 1.0
    assert frame2["action"][0] == 2.0


def test_frameshifter_no_shift_uses_same_tick():
    shifter = FrameShifter(FEATURES, task="t", shift_action=False)
    frame = shifter.push(_obs(5.0), _pose(5.0))
    assert frame is not None
    assert frame["observation.state"][0] == 5.0
    assert frame["action"][0] == 5.0


def test_frameshifter_reset_drops_pending():
    shifter = FrameShifter(FEATURES, task="t", shift_action=True)
    shifter.push(_obs(0.0), _pose(0.0))
    shifter.reset()
    # After reset the next push starts a fresh pair (returns None again).
    assert shifter.push(_obs(9.0), _pose(9.0)) is None


def test_frameshifter_attaches_vr_seq_to_observation():
    shifter = FrameShifter(FEATURES, task="t", shift_action=True)
    assert shifter.push(_obs(0.0), _pose(0.0), vr_seq=10) is None
    frame1 = shifter.push(_obs(1.0), _pose(1.0), vr_seq=11)
    # vr_seq belongs to the (pending) observation = obs0's seq (10), not the current pose's
    assert frame1["vr_seq"].tolist() == [10]
    assert frame1["vr_seq"].dtype == np.int64


def test_frameshifter_vr_seq_missing_fills_minus_one():
    shifter = FrameShifter(FEATURES, task="t", shift_action=False)
    frame = shifter.push(_obs(5.0), _pose(5.0))  # no vr_seq passed
    assert frame["vr_seq"].tolist() == [-1]


class _FakeReceiver:
    def __init__(self, poses):
        self._frames = [
            type(
                "F", (), {"image_rgb": np.zeros((8, 8, 3), dtype=np.uint8), "pose_values": _pose(x), "seq": i, "ep": None}
            )()
            for i, x in enumerate(poses)
        ]
        self._i = 0

    def get_latest(self, timeout_ms=None):
        frame = self._frames[min(self._i, len(self._frames) - 1)]
        self._i += 1
        return frame


class _FakeDataset:
    def __init__(self, features):
        self.features = features
        self.frames = []

    def add_frame(self, frame):
        self.frames.append(frame)


def test_vr_record_loop_writes_shifted_frames():
    receiver = _FakeReceiver(poses=[0.0, 1.0, 2.0, 3.0])
    dataset = _FakeDataset(FEATURES)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    # Short wall-clock window at high fps; assert the shift relationship on what was written.
    vr_record_loop(
        receiver, events, fps=200, control_time_s=0.05, task="t", dataset=dataset, shift_action=True
    )
    assert len(dataset.frames) >= 2
    for k in range(len(dataset.frames) - 1):
        assert dataset.frames[k]["action"][0] == dataset.frames[k + 1]["observation.state"][0]


def test_vr_record_loop_idle_mode_writes_nothing():
    receiver = _FakeReceiver(poses=[0.0, 1.0])
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    # dataset=None -> idle/reset phase: must not raise and must not require a dataset.
    vr_record_loop(receiver, events, fps=200, control_time_s=0.03, task="t", dataset=None)


def test_record_vr_end_to_end(tmp_path, vr_publisher):
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.lerobot_record_vr import RecordVRConfig, record_vr
    from lerobot.vr.vr_receiver import VRReceiverConfig

    vr_publisher(port=5563, width=64, height=48)

    cfg = RecordVRConfig(
        dataset=DatasetRecordConfig(
            repo_id="test/vr_dataset",
            single_task="vr test task",
            root=str(tmp_path / "vr_ds"),
            fps=10,
            episode_time_s=1.0,
            reset_time_s=0.0,
            num_episodes=1,
            video=False,  # avoid ffmpeg dependency in tests
            push_to_hub=False,
        ),
        vr=VRReceiverConfig(address="127.0.0.1", port=5563, warmup_s=3.0),
        shift_action=True,
        display_data=False,
        play_sounds=False,
    )

    dataset = record_vr(cfg)

    assert dataset.num_episodes == 1
    assert "action" in dataset.features
    assert dataset.features["observation.state"]["shape"] == (16,)
    assert dataset.features["observation.images.head"]["shape"] == (48, 64, 3)
    # vr_seq diagnostic column must exist as an int64 scalar and survive create/save/reload
    assert dataset.features["vr_seq"] == {"dtype": "int64", "shape": (1,), "names": None}

    # Reload and verify the 1-frame shift + gripper placeholder on stored frames.
    reloaded = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root)
    assert len(reloaded) >= 2
    s0 = reloaded[0]
    s1 = reloaded[1]
    assert "vr_seq" in s0  # diagnostic column present on reloaded frames
    # action[0] == state[1]  (action is the next observation's pose)
    assert float(s0["action"][0]) == pytest.approx(float(s1["observation.state"][0]))
    # gripper columns (indices 7 and 15) are always 0.0
    assert float(s0["observation.state"][7]) == 0.0
    assert float(s0["action"][15]) == 0.0
