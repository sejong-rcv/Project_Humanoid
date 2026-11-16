import io
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlparse

import cv2
import av
import numpy as np
import pytest
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import CompressedImage, Image
import yaml

import sensor_dds
import sensor_sources
from sensor_dds import (
    DEFAULT_CONFIG, compressed_message, domain_for, image_message, load_config, topic_for,
)
from sensor_sources import (
    CaptureWorker, GoProClient,
    VideoSource, gopro_ip,
)


def test_gopro_usb_address_and_exact_webcam_request():
    assert gopro_ip("C3531325798717") == "172.27.117.51"
    client = GoProClient({"serial": "C3531325798717", "resolution": 720})
    responses = [b"{}", b'{"status":2,"error":0}', b'{"status":0,"error":0}']
    client.opener = Mock()
    client.opener.open.side_effect = [io.BytesIO(body) for body in responses]
    client.start()
    assert client.stream_url.startswith("udp://0.0.0.0:8554?")
    client.close()
    urls = [urlparse(call.args[0]) for call in client.opener.open.call_args_list]
    assert [url.path for url in urls] == [
        "/gopro/camera/control/wired_usb", "/gopro/webcam/start", "/gopro/webcam/exit"]
    assert parse_qs(urls[0].query) == {"p": ["0"]}
    assert parse_qs(urls[1].query) == {
        "port": ["8554"], "protocol": ["TS"], "res": ["7"], "fov": ["0"]}
    assert all(call.kwargs["timeout"] == 3 for call in client.opener.open.call_args_list)


@pytest.mark.parametrize("body", [b'{"error":6}', b'{}', b'[]'])
def test_gopro_rejects_http_success_with_invalid_or_failed_camera_status(body):
    client = GoProClient({"serial": "717"})
    client.opener = Mock()
    client.opener.open.return_value = io.BytesIO(body)
    with pytest.raises(RuntimeError):
        client.request("webcam/start")


def test_gopro_exit_attempted_after_start_timeout():
    client = GoProClient({"serial": "717"})
    client.request = Mock(side_effect=[{}, TimeoutError("start timeout"), {"error": 0}])
    with pytest.raises(TimeoutError):
        client.start()
    client.close()
    assert client.request.call_args.args == ("webcam/exit",)


def test_video_capture_closed_after_open_failure(monkeypatch):
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock()
    capture = Mock(streams=SimpleNamespace(video=[]))
    monkeypatch.setattr(av, "open", Mock(return_value=capture))
    with pytest.raises(IndexError):
        source.open()
    source.close()
    capture.close.assert_called_once()
    source.gopro.close.assert_called_once()


def test_ros_cdr_round_trip_for_all_five_sensor_images_and_pressure():
    config = load_config(DEFAULT_CONFIG)
    topics = set()
    stamp = 1792064000123456789
    for sensor in config["sensors"]:
        topics.add(topic_for(config, sensor))
        shape = {"tactile": (12, 32, 3), "usb": (480, 640, 3),
                 "gopro": (720, 1280, 3)}[sensor["kind"]]
        frame = np.full(shape, (30, 100, 200), np.uint8)
        message = compressed_message(frame, stamp, sensor["name"])
        received = deserialize_message(serialize_message(message), CompressedImage)
        decoded = cv2.imdecode(np.asarray(received.data, np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == shape
        assert received.header.frame_id == sensor["name"]
        assert received.header.stamp.sec * 10**9 + received.header.stamp.nanosec == stamp
        assert received.format == "bgr8; jpeg compressed bgr8"
    assert len(topics) == 5
    # Noncontiguous, big-endian input must still produce packed little-endian floats.
    pressure = np.arange(384, dtype=">f4").reshape(12, 32)[:, ::-1] / 384
    message = image_message(pressure, stamp, "tactile_0", "32FC1")
    received = deserialize_message(serialize_message(message), Image)
    assert (received.height, received.width, received.step) == (12, 32, 128)
    assert received.encoding == "32FC1" and not received.is_bigendian
    np.testing.assert_array_equal(np.frombuffer(received.data, dtype="<f4").reshape(12, 32), pressure)


@pytest.mark.parametrize("change", [
    lambda c: c["sensors"].pop(),
    lambda c: c["sensors"][1].update(device=c["sensors"][0]["device"]),
    lambda c: c["sensors"][1].update(name=c["sensors"][0]["name"]),
    lambda c: c["sensors"][2].update(calibration_frames=0),
    lambda c: c["sensors"][2].update(firmware_rows=7),
    lambda c: c["sensors"][2].update(firmware_rows=True),
    lambda c: c["sensors"][2].update(firmware_rows=8.5),
    lambda c: c["sensors"][2].update(protocol="ascii"),
    lambda c: c["sensors"][2].update(threshold=21),
    lambda c: c["sensors"][2].update(denom_min=0),
    lambda c: c["sensors"][2].update(denom_alpha=1.1),
    lambda c: c["sensors"][2].update(heatmap_alpha=0),
    lambda c: c["sensors"][2].update(threshold_g=-1),
    lambda c: c["sensors"][2].update(threshold_g=float("nan")),
    lambda c: c["sensors"][2].update(g_scale=0),
    lambda c: c["sensors"][4].update(resolution=480),
    lambda c: c["sensors"][4].update(udp_port=80),
    lambda c: c["sensors"][4].update(serial="invalid"),
    lambda c: c["sensors"][0].update(publish_hz=float("nan")),
    lambda c: c.update(publish_raw="false"),
    lambda c: c.update(namespace="/invalid/name!"),
])
def test_invalid_config_fails_before_opening_hardware(tmp_path, change):
    config = load_config(DEFAULT_CONFIG)
    change(config)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_config(path)


def test_domain_precedence(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "41")
    assert domain_for({"domain_id": 1}) == 41
    assert domain_for({"domain_id": 1}, 42) == 42


def test_failing_worker_reconnects_while_other_sensor_keeps_delivering():
    stop = threading.Event()
    attempts, closed = [], []
    healthy_read = threading.Event()
    recovered = threading.Event()

    class Source:
        def __init__(self, config):
            self.recovering = config["name"] == "recovering"

        def open(self):
            if self.recovering:
                attempts.append(1)
                if len(attempts) == 1:
                    raise OSError("disconnected")

        def read(self):
            stop.wait(0.002)
            (recovered if self.recovering else healthy_read).set()
            return np.zeros((2, 2, 3), np.uint8), None

        def close(self):
            closed.append(self.recovering)

    workers = [CaptureWorker({"name": name, "kind": "usb", "retry_seconds": 0.01},
                             stop, Source) for name in ["recovering", "healthy"]]
    try:
        for worker in workers:
            worker.start()
        assert healthy_read.wait(1)
        assert recovered.wait(1)
    finally:
        stop.set()
        for worker in workers:
            worker.join(1)
    assert all(not worker.is_alive() for worker in workers)
    assert len(attempts) == 2
    assert len(closed) == 3
    for worker in workers:
        assert worker.take_latest() is not None
        assert worker.take_latest() is None  # never republish an old sample


def test_capture_diagnostics_separate_usb_reads_from_unconsumed_frame_overwrites():
    stop = threading.Event()

    class Source:
        def __init__(self, config):
            self.count = 0

        def open(self):
            pass

        def read(self):
            self.count += 1
            if self.count == 3:
                stop.set()
            return np.full((2, 2, 3), self.count, np.uint8), None

        def close(self):
            pass

    worker = CaptureWorker({"name": "camera", "kind": "usb"}, stop, Source)
    worker.run()
    report = worker.diagnostics(time.monotonic())
    assert report["frames"] == 3
    assert report["overwritten_before_publish"] == 2
    assert report["reconnects"] == 0 and report["read_max_ms"] is not None
    assert np.all(worker.take_latest()[1] == 3)
    assert worker.take_latest() is None


def test_node_routes_five_topics_and_drops_stale_samples(monkeypatch):
    # Substitute only ROS transport and capture. Message encoding uses real ROS types.
    import rclpy.node
    config = load_config(DEFAULT_CONFIG)
    config["publish_tactile_images"] = True  # Legacy mode remains supported.
    config["publish_raw"] = True
    sent = {}

    class FakeNode:
        def __init__(self, name):
            pass

        def create_publisher(self, message_type, topic, qos):
            sent[topic] = []
            return Mock(publish=sent[topic].append)

        def get_logger(self):
            return Mock()

        def create_timer(self, period, callback):
            pass

    monkeypatch.setattr(rclpy.node, "Node", FakeNode)
    monkeypatch.setattr(CaptureWorker, "start", lambda self: None)
    node = sensor_dds.make_node(config)
    for sensor, worker in zip(config["sensors"], node.workers):
        pressure = np.ones((12, 32), np.float32) if sensor["kind"] == "tactile" else None
        frame = np.zeros((12, 32, 3), np.uint8)
        worker.latest = (time.time_ns(), frame, pressure, time.monotonic())
    node.publish_latest()
    node.report()
    capture_status = sent.pop("/sensors/capture_status")
    assert len(capture_status) == 1
    assert len(sent) == 12  # 5 JPEG + 5 optional raw color + 2 pressure
    assert all(len(messages) == 1 for messages in sent.values())
    for sensor in config["sensors"]:
        jpeg = sent[topic_for(config, sensor)][0]
        raw = sent[topic_for(config, sensor, "image_raw")][0]
        assert jpeg.header == raw.header
        if sensor["kind"] == "tactile":
            assert sent[topic_for(config, sensor, "pressure")][0].header == jpeg.header
    node.last_publish = [0] * 5
    for gate in node.gates:
        gate.next_due = None
    node.publish_latest()
    assert all(len(messages) == 1 for messages in sent.values())
    node.workers[0].latest = (1, frame, None, time.monotonic() - 10)
    node.publish_latest()
    assert all(len(messages) == 1 for messages in sent.values())
    assert node.stale_drops[0] == 1


def test_slow_but_progressing_calibration_is_not_restarted_after_15_seconds(monkeypatch):
    now = [0.0]
    stop = threading.Event()
    opened = []
    monkeypatch.setattr(sensor_sources, "time", SimpleNamespace(
        monotonic=lambda: now[0], time_ns=lambda: int(now[0] * 10**9)))

    class SlowCalibration:
        def __init__(self, config):
            self.last_valid_frame_at = None
            self.count = 0

        def open(self):
            opened.append(1)
            if len(opened) > 1:
                stop.set()  # Prevent a regression from leaving the test in a retry loop.

        def read(self):
            now[0] += 2
            self.last_valid_frame_at = now[0]
            self.count += 1
            if self.count == 32:
                stop.set()
                return np.zeros((12, 32, 3), np.uint8), np.zeros((12, 32), np.float32)
            return None

        def waiting_status(self):
            return f"calibrating {self.count}/31"

        def close(self):
            pass

    worker = CaptureWorker({"name": "slow", "kind": "tactile", "frame_timeout": 15}, stop, SlowCalibration)
    worker.run()
    assert len(opened) == 1
    assert now[0] == 64
    assert worker.take_latest() is not None


def decoder_capture(read_result):
    stream = SimpleNamespace(codec_context=SimpleNamespace())
    capture = Mock(streams=SimpleNamespace(video=[stream]))
    ok, frame = read_result
    capture.decode.return_value = iter([Mock(to_ndarray=Mock(return_value=frame))] if ok else [])
    return capture


def test_gopro_reopens_stuck_decoder_without_restarting_camera(monkeypatch):
    frame = np.zeros((720, 1280, 3), np.uint8)
    bad = decoder_capture((False, None))
    good = decoder_capture((True, frame))
    monkeypatch.setattr(av, "open", Mock(side_effect=[bad, good]))
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock(stream_url="udp://0.0.0.0:8554")
    source.open()
    assert source.read() is None
    source.gopro.start.assert_called_once()
    source.gopro.close.assert_not_called()
    assert source.read()[0] is frame
    assert source.decoder_reopens == 0
    source.close()
    bad.close.assert_called_once()
    good.close.assert_called_once()
    source.gopro.close.assert_called_once()


def test_gopro_decoder_retries_are_bounded(monkeypatch):
    captures = [decoder_capture((False, None)) for _ in range(3)]
    monkeypatch.setattr(av, "open", Mock(side_effect=captures))
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock()
    source.open()
    assert source.read() is None
    assert source.read() is None
    with pytest.raises(OSError, match="frame read failed"):
        source.read()
    source.close()
    for capture in captures:
        capture.close.assert_called_once()


@pytest.mark.parametrize("fail", [False, True])
def test_pyav_probe_has_bounded_timeouts_and_does_not_mutate_opencv_environment(monkeypatch, fail):
    original = "probesize;524288|threads;2"
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", original)

    def open_capture(url, *, format, timeout, options):
        assert format == "mpegts"
        assert options == {"analyzeduration": "1000000", "probesize": "1048576"}
        assert timeout == (10, 3)
        if fail:
            raise RuntimeError("open failed")
        return decoder_capture((False, None))

    monkeypatch.setattr(av, "open", open_capture)
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock()
    if fail:
        with pytest.raises(RuntimeError):
            source.open()
    else:
        source.open()
    source.close()
    assert os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == original


def test_gopro_decoder_reads_real_h264_mpegts_with_new_probe_settings(tmp_path, monkeypatch):
    path = tmp_path / "webcam.ts"
    with av.open(str(path), "w", format="mpegts") as output:
        stream = output.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        for index in range(40):
            frame = av.VideoFrame.from_ndarray(
                np.full((96, 160, 3), (index * 3, 100, 200), np.uint8), format="bgr24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock(stream_url=str(path))
    try:
        source.open()
        images = [source.read()[0] for _ in range(10)]
        assert all(frame.shape == (96, 160, 3) for frame in images)
        assert images[-1].mean() > images[0].mean()
        np.testing.assert_allclose(images[0].mean(axis=(0, 1)), (0, 100, 200), atol=5)
    finally:
        source.close()
    assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ
