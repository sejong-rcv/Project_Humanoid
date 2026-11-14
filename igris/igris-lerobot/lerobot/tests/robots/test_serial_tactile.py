"""uv run --no-sync python tests/robots/test_serial_tactile.py (no USB hardware)."""

import os
import pty
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lerobot.robots.igris_c import IgrisC, IgrisCConfig
from lerobot.robots.igris_c.tactile import SerialTactile, SerialTactileConfig, TactileProcessor, frame_iter
from lerobot.robots.igris_c.umi import IgrisCUmi, IgrisCUmiConfig
from lerobot.teleoperators.igris_c import IgrisCTeleop, IgrisCTeleopConfig


def packet(value=100, all_high=523, rows=8):
    data = np.full((rows, 33), value, dtype="<u2")
    data[:, -1] = all_high * 16
    return b"\xaa\x55" + data.tobytes()


def check_math_and_parser():
    cfg = SerialTactileConfig(port="test", init_frames=2)
    proc = TactileProcessor(cfg)
    raw = np.full((8, 32), 100.0)
    reference = np.full(8, 523.0)  # denominator=500, baseline g=0.2
    assert proc.update(raw, reference) is None
    assert proc.update(raw, reference) is None
    norm, visual = proc.update(raw + 300, reference)
    np.testing.assert_allclose(norm, (0.8 - 0.2 - 0.05) / 3, atol=1e-7)
    np.testing.assert_allclose(visual, norm * 0.2, atol=1e-7)
    # Denominator EMA: 0.3*400 + 0.7*500 = 470.
    norm, _ = proc.update(raw + 300, reference + 100)
    np.testing.assert_allclose(norm, (400 / 470 - 0.2 - 0.05) / 3, atol=1e-7)
    stop = threading.Event()
    # Split header/payload plus corrupt ADC values and another good frame.
    chunks = iter([b"garbage\xaa", packet()[1:80], packet()[80:], packet(2000), packet(200)])

    class Source:
        in_waiting = 0

        def read(self, n):
            try:
                return next(chunks)
            except StopIteration:
                stop.set()
                return b""

    decoded = list(frame_iter(Source(), stop))
    assert len(decoded) == 2
    np.testing.assert_array_equal(decoded[0][0], raw)
    np.testing.assert_array_equal(decoded[0][1], reference)
    assert decoded[1][0][0, 0] == 200
    for invalid in (
        lambda: list(frame_iter(None, threading.Event(), rows=12)),
        lambda: proc.update(np.zeros((12, 32)), np.zeros(12)),
    ):
        try:
            invalid()
        except ValueError:
            pass
        else:
            raise AssertionError("Non-8x32 serial input accepted")


def check_legacy_dds_tactile_shape():
    from igris_io import IgrisReceiver

    for rows in (8, 12):
        receiver = IgrisReceiver(want_cameras=False, want_lowstate=False)
        values = np.full((rows, 32), 0.5, np.float32)
        message = SimpleNamespace(height=rows, width=32, image_data=values.tobytes(),
                                  header=SimpleNamespace(sec=1, nanosec=0))

        def take(*, rx=receiver, frame=message, **_):
            rx._run = False
            return [frame]

        receiver._run = True
        with patch("igris_io.DomainParticipant", side_effect=AssertionError("No DDS I/O in this test")):
            try:
                receiver._tactile_loop("rcv_tactile_left", SimpleNamespace(take=take))
            except ValueError:
                assert rows != 8
            else:
                assert rows == 8
                np.testing.assert_array_equal(receiver._obs["tactile"]["rcv_tactile_left"], values)


def check_timing_report():
    import contextlib
    import io
    import runpy

    import pyarrow as pa
    import pyarrow.parquet as pq

    checker = runpy.run_path("examples/igris/check_sensor_timing.py")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        (root / "meta").mkdir()
        (root / "meta/info.json").write_text('{"fps": 30}')
        # The nominal dataset clock says 30 Hz; actual readiness is 20 Hz with one repeated sample.
        pq.write_table(
            pa.table(
                {
                    "episode_index": [0, 0, 0],
                    "frame_index": [0, 1, 2],
                    "timestamp": [0, 1 / 30, 2 / 30],
                    "observation.sensor_bundle_time_s": [[10.0], [10.05], [10.1]],
                    "observation.tactile_left_receive_time_s": [[9.99], [9.99], [10.09]],
                }
            ),
            root / "data/check.parquet",
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            checker["check_dataset"](root)
        assert "target=30 Hz; measured bundle rate=20.00 Hz" in output.getvalue()
        assert "recorded fresh samples=10.00 Hz; reused=1/2" in output.getvalue()


def check_serial_and_record(sensor_only=False, rows=8):
    master, slave = pty.openpty()
    stop = threading.Event()
    cfg = SerialTactileConfig(port=os.ttyname(slave), init_frames=3, timeout_s=0.2, rows=rows)
    sensor = SerialTactile(cfg)
    value = [100]

    def produce():
        while not stop.wait(0.01):
            os.write(master, packet(value[0], rows=rows))

    thread = threading.Thread(target=produce)
    thread.start()
    robot = None
    try:
        sensor.connect()
        assert sensor.get()[0].shape == (rows, 32)
        if sensor_only:
            raw, visual, stamp = sensor.get_with_timestamp()
            assert raw.shape == visual.shape == (rows, 32)
            assert 0 <= time.perf_counter() - stamp < cfg.timeout_s
        sensor.disconnect()
        from lerobot.cameras.opencv import OpenCVCameraConfig

        class Camera:
            height, width, is_connected = 24, 32, False

            def connect(self):
                self.is_connected = True

            def disconnect(self):
                self.is_connected = False

            def async_read(self):
                return np.full((24, 32, 3), 127, np.uint8)

            def async_read_with_timestamp(self):
                return self.async_read(), time.perf_counter()

        camera = Camera()
        config = IgrisCUmiConfig(
            record_vive=not sensor_only,
            record_timing=sensor_only,
            tactile={"tactile_left": cfg},
            cameras={"head_cam": OpenCVCameraConfig(index_or_path=0, height=24, width=32, fps=30)},
        )
        assert config.cam_channels == config.tactile_channels == ()
        with patch(
            "lerobot.robots.igris_c.igris_c.make_cameras_from_configs", return_value={"head_cam": camera}
        ):
            robot = IgrisCUmi(config)
        robot.connect()
        value[0] = 400
        time.sleep(0.06)
        assert robot._rx is None, "Local UMI must not connect DDS"
        obs = robot.get_observation()
        assert obs["tactile_left_raw"].shape == (rows * 32,)
        assert obs["tactile_left_raw"].max() > 0.1
        assert obs["tactile_left_heatmap"].shape == (rows * 10, 320, 3)
        assert obs["tactile_left_heatmap"].dtype == np.uint8
        from lerobot.scripts.lerobot_record import make_default_processors, record_loop
        from lerobot.teleoperators.vive import ViveTeleop, ViveTeleopConfig
        from lerobot.utils.feature_utils import hw_to_dataset_features

        teleop = ViveTeleop(ViveTeleopConfig())
        teleop._rx = SimpleNamespace(
            get=lambda: {
                role: np.array([0, 0, 0, 0, 0, 0, 1], np.float32) for role in ("left_ee", "right_ee")
            },
            disconnect=lambda: None,
        )
        from lerobot.configs.dataset import DatasetRecordConfig
        from lerobot.scripts.lerobot_record import RecordConfig

        dataset_config = DatasetRecordConfig(repo_id="local/check", single_task="check")
        RecordConfig(robot=config, dataset=dataset_config, teleop=None if sensor_only else teleop.config)
        try:
            RecordConfig(robot=config, dataset=dataset_config, teleop=teleop.config if sensor_only else None)
        except ValueError:
            pass
        else:
            raise AssertionError("Vive presence must agree with record_vive")
        if sensor_only:
            assert robot.action_features == {}
            try:
                robot.send_action({"left_ee.x": 1.0})
            except ValueError:
                pass
            else:
                raise AssertionError("Sensor-only recording must reject actions")
        features = hw_to_dataset_features(robot.observation_features, "observation", use_video=False)
        features.update(hw_to_dataset_features(robot.action_features, "action"))
        frames = []
        t, r, o = make_default_processors()
        record_loop(
            robot,
            {"exit_early": False},
            30,
            t,
            r,
            o,
            teleop=None if sensor_only else teleop,
            dataset=SimpleNamespace(fps=30, features=features, add_frame=frames.append),
            control_time_s=0.1,
            single_task="serial tactile test",
        )
        assert frames and "observation.tactile_left_raw" in frames[0]
        assert ("observation.state" in frames[0]) == (not sensor_only)
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            writer = LeRobotDataset.create(
                "local/serial_tactile",
                fps=30,
                features=features,
                root=root,
                robot_type="igris_c_umi",
                use_videos=False,
            )
            for frame in frames:
                writer.add_frame(dict(frame))
            writer.save_episode()
            writer.finalize()
            reader = LeRobotDataset("local/serial_tactile", root=root)
            sample = reader[0]
            np.testing.assert_array_equal(sample["observation.tactile_left_raw"],
                                          frames[0]["observation.tactile_left_raw"])
            assert sample["observation.images.tactile_left_heatmap"].shape == (3, rows * 10, 320)
            assert sample["observation.images.head_cam"].shape == (3, 24, 32)
            if sensor_only:
                assert not {"action", "observation.state"}.intersection(sample)
                bundle_time = sample["observation.sensor_bundle_time_s"].item()
                for name in ("head_cam", "tactile_left"):
                    stamp = sample[f"observation.{name}_receive_time_s"].item()
                    assert 0 <= stamp <= bundle_time
                import runpy

                checker = runpy.run_path("examples/igris/check_sensor_timing.py")
                checker["check_dataset"](root)
            else:
                assert sample["action"].shape == sample["observation.state"].shape == (14,)
                np.testing.assert_array_equal(sample["action"], sample["observation.state"])
        stop.set()
        thread.join()
        time.sleep(0.35)
        try:
            robot.get_observation()
        except TimeoutError:
            pass
        else:
            raise AssertionError("Disconnected/stale tactile silently recorded")
    finally:
        stop.set()
        thread.join()
        sensor.disconnect()
        if robot is not None:
            robot.disconnect()
        os.close(master)
        os.close(slave)


def check_dds_robot_with_local_tactile():
    """Catch dropping serial tactile when lowstate/lowcmd recording uses igris_c."""
    try:
        IgrisC(
            IgrisCConfig(
                tactile={"tactile_left": SerialTactileConfig(port="test")},
                tactile_channels=("rcv_tactile_left",),
            )
        )
    except ValueError as exc:
        assert "collision" in str(exc)
    else:
        raise AssertionError("Local tactile silently overwrote the matching DDS feature")

    master, slave = pty.openpty()
    stop = threading.Event()
    cfg = SerialTactileConfig(port=os.ttyname(slave), init_frames=3, timeout_s=0.2)

    def produce():
        while not stop.wait(0.01):
            os.write(master, packet(400))

    class Receiver:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            return self

        def get(self):
            return {"joint_pos": np.arange(31, dtype=np.float32), "images": {}, "tactile": {}}

        def stop(self):
            pass

    thread = threading.Thread(target=produce)
    thread.start()
    robot = None
    try:
        config = IgrisCConfig(
            cam_channels=(),
            tactile_channels=(),
            tactile={"tactile_left": cfg},
        )
        with patch("igris_io.IgrisReceiver", Receiver):
            robot = IgrisC(config)
            robot.connect()
        observation = robot.get_observation()
        assert observation["waist_yaw.pos"] == 0
        assert observation["neck_pitch.pos"] == 30
        assert observation["tactile_left_raw"].shape == (256,)
        assert observation["tactile_left_heatmap"].shape == (80, 320, 3)

        teleop = IgrisCTeleop(IgrisCTeleopConfig())
        assert set(robot.action_features) == set(teleop.action_features)
        from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

        features = hw_to_dataset_features(robot.observation_features, "observation", use_video=False)
        features.update(hw_to_dataset_features(teleop.action_features, "action"))
        frame = build_dataset_frame(features, observation, "observation")
        assert frame["observation.state"].shape == (31,)
        assert frame["observation.tactile_left_raw"].shape == (256,)
    finally:
        stop.set()
        thread.join()
        if robot is not None:
            robot.disconnect()
        os.close(master)
        os.close(slave)


if __name__ == "__main__":
    check_math_and_parser()
    check_legacy_dds_tactile_shape()
    check_timing_report()
    check_serial_and_record()
    check_serial_and_record(sensor_only=True)
    check_dds_robot_with_local_tactile()
    print("Tactile firmware framing, correction, serial recording and stale checks passed")
