import io
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import CompressedImage, Image

from sensor_dds import DEFAULT_CONFIG, compressed_message, image_message, load_config, topic_for
from sensor_dds_web import MonitorStore, WebApplication, make_handler, make_node
from sensor_sources import VideoSource


@pytest.fixture(params=[8, 12])
def monitor(request):
    now = [0.0]
    config = load_config(DEFAULT_CONFIG)
    for sensor in config["sensors"]:
        if sensor["kind"] == "tactile":
            sensor["rows"] = request.param
    config["publish_tactile_images"] = True  # Legacy JPEG compatibility coverage.
    store = MonitorStore(config, 17, clock=lambda: now[0])
    store.set_receiver(True)
    return store, now


def message_for(sensor, stamp=1_700_000_000_000_000_000):
    shape = {"usb": (480, 640, 3), "tactile": (sensor.get("rows", 8), sensor.get("cols", 32), 3), "gopro": (720, 1280, 3)}[sensor["kind"]]
    return compressed_message(np.full(shape, (10, 50, 100), np.uint8), stamp, sensor["name"])


def feed_all(store, stamp=1_700_000_000_000_000_000):
    for sensor in store.config["sensors"]:
        message = message_for(sensor, stamp)
        # Real ROS CDR round-trip before the subscriber's callback.
        store.receive_image(sensor["name"], deserialize_message(serialize_message(message), CompressedImage))


def test_no_images_cannot_be_reported_as_healthy(monitor):
    store, now = monitor
    app = WebApplication(store)
    assert app.response("/api/health")[0] == 503
    data = json.loads(app.response("/api/status")[2])
    assert data["domain_id"] == 17
    assert data["live_count"] == 0 and not data["all_live"]
    assert all(sensor["state"] == "waiting" for sensor in data["sensors"])
    assert app.response("/api/frame/usb_camera_0.jpg")[0] == 503


def test_five_real_cdr_images_reach_http_as_original_jpegs_and_then_expire(monitor):
    store, now = monitor
    app = WebApplication(store)
    feed_all(store)
    assert app.response("/api/health")[0] == 200
    assert store.snapshot()["live_count"] == 5
    for sensor in store.config["sensors"]:
        url = f"/api/frame/{sensor['name']}.jpg"
        status, mime, jpeg, headers = app.response(url)
        assert status == 200 and mime == "image/jpeg"
        assert headers["X-Frame-Sequence"] == "1"
        assert jpeg == bytes(message_for(sensor).data)  # no second JPEG encode
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        assert app.response(url + "?after=1")[0] == 204
        assert app.response(url + "?after=100")[0] == 200  # client survives server restart
    now[0] = 2.0
    snapshot = store.snapshot()
    assert not snapshot["all_live"]
    assert all(sensor["state"] == "stale" and sensor["fps"] == 0 for sensor in snapshot["sensors"])
    assert app.response("/api/health")[0] == 503
    assert app.response("/api/frame/gopro.jpg?after=1")[0] == 503
    feed_all(store, 1_700_000_000_000_000_001)
    assert store.snapshot()["all_live"]


def test_duplicate_messages_cannot_keep_a_sensor_alive(monitor):
    store, now = monitor
    feed_all(store)
    now[0] = 1
    feed_all(store)
    now[0] = 2.1
    feed_all(store)
    for sensor in store.snapshot()["sensors"]:
        assert sensor["state"] == "stale"
        assert sensor["frames"] == 1
        assert sensor["duplicates"] == 2
        assert sensor["age_ms"] == 2100


@pytest.mark.parametrize("kind", ["size", "jpeg", "frame_id", "format", "timestamp"])
def test_corrupt_or_wrong_resolution_images_are_visible_and_can_recover(monitor, kind):
    store, now = monitor
    sensor = store.config["sensors"][0]
    message = message_for(sensor)
    if kind == "size":
        message = compressed_message(np.zeros((720, 1280, 3), np.uint8), 123, sensor["name"])
    elif kind == "jpeg":
        message.data = b"not a jpeg"
    elif kind == "frame_id":
        message.header.frame_id = "wrong_sensor"
    elif kind == "format":
        message.format = "png"
    else:
        message.header.stamp.sec = message.header.stamp.nanosec = 0
    store.receive_image(sensor["name"], message)
    state = store.snapshot()["sensors"][0]
    assert state["state"] == "invalid" and state["invalid"] == 1 and state["error"]
    assert store.frame(sensor["name"])[0] == 503
    store.receive_image(sensor["name"], message_for(sensor))
    state = store.snapshot()["sensors"][0]
    assert state["state"] == "live" and state["invalid"] == 1 and state["error"] is None


def test_fps_and_age_use_receiver_monotonic_time_not_sender_clock(monitor):
    store, now = monitor
    sensor = store.config["sensors"][0]
    for index in range(50):
        now[0] = index / 10
        store.receive_image(sensor["name"], message_for(sensor, 100 + index))
    now[0] = 5
    state = store.snapshot()["sensors"][0]
    assert state["fps"] == 10 and state["age_ms"] == 100
    # A publisher clock correction can recover without restarting the web server.
    store.receive_image(sensor["name"], message_for(sensor, 50))
    assert store.snapshot()["sensors"][0]["frames"] == 51


def test_pressure_is_independent_of_image_health_and_handles_cdr(monitor):
    store, now = monitor
    rows = store.config["sensors"][2]["rows"]
    values = np.arange(rows * 32, dtype=np.float32).reshape(rows, 32) / (rows * 32)
    message = image_message(values, 100, "tactile_0", "32FC1")
    store.receive_pressure("tactile_0", deserialize_message(serialize_message(message), Image))
    sensor = store.snapshot()["sensors"][2]
    assert sensor["state"] == "waiting"
    pressure = sensor["pressure"]
    assert pressure["state"] == "live"
    assert pressure["maximum"] == pytest.approx(values.max())
    assert pressure["mean"] == pytest.approx(values.mean())
    message.data = b"bad stride"
    store.receive_pressure("tactile_0", message)
    assert store.snapshot()["sensors"][2]["pressure"]["state"] == "invalid"


def test_pressure_handles_big_endian_padded_rows_and_rejects_nan(monitor):
    store, now = monitor
    rows = store.config["sensors"][3]["rows"]
    values = np.ones((rows, 33), dtype=">f4")
    values[:, -1] = 999  # row padding must not enter the statistics
    message = image_message(np.ones((rows, 32), np.float32), 100, "tactile_1", "32FC1")
    message.step = 33 * 4
    message.is_bigendian = True
    message.data = values.tobytes()
    store.receive_pressure("tactile_1", message)
    assert store.snapshot()["sensors"][3]["pressure"]["maximum"] == 1
    values[0, 0] = float("nan")
    message.data = values.tobytes()
    store.receive_pressure("tactile_1", message)
    assert store.snapshot()["sensors"][3]["pressure"]["invalid"] == 1
    json.dumps(store.snapshot(), allow_nan=False)


def test_receiver_shutdown_invalidates_health_even_with_recent_images(monitor):
    store, now = monitor
    feed_all(store)
    store.set_receiver(False, "DDS stopped")
    assert not store.snapshot()["all_live"]
    assert store.snapshot()["receiver_error"] == "DDS stopped"
    assert store.frame("gopro")[0] == 503


def test_sync_status_is_visible_and_expires_independently_of_camera_images(monitor):
    from std_msgs.msg import String
    store, now = monitor
    assert store.snapshot()["sync"] is None
    data = {"healthy": True, "options": {"target_hz": 15},
            "topics": {"/sensors/bundle": {"source_hz": 14.99, "frames": 300}},
            "matching": {"skew_p95_ms": 22.5, "skew_max_ms": 35.0, "unmatched_anchors": 2}}
    store.receive_sync_status(String(data=json.dumps(data)))
    summary = store.snapshot()["sync"]
    assert summary["healthy"] and summary["bundle_hz"] == 14.99
    now[0] = 8
    summary = store.snapshot()["sync"]
    assert summary["stale"] and not summary["healthy"]
    store.receive_sync_status(String(data='{"healthy":true}'))
    assert store.snapshot()["sync"]["stale"]  # Bad messages cannot keep status alive.


def test_node_subscribes_to_five_images_and_two_pressure_topics(monitor, monkeypatch):
    import rclpy.node
    store, now = monitor
    node = Mock()
    monkeypatch.setattr(rclpy.node, "Node", Mock(return_value=node))
    assert make_node(store) is node
    subscriptions = {call.args[1]: call.args[2] for call in node.create_subscription.call_args_list}
    assert len(subscriptions) == 8  # Five images, two pressures, sync status.
    for sensor in store.config["sensors"]:
        subscriptions[topic_for(store.config, sensor)](message_for(sensor))
        if sensor["kind"] == "tactile":
            subscriptions[topic_for(store.config, sensor, "pressure")](image_message(
                np.ones((sensor["rows"], sensor["cols"]), np.float32), 100, sensor["name"], "32FC1"))
    assert store.snapshot()["all_live"]
    assert all(s["pressure"]["state"] == "live" for s in store.snapshot()["sensors"] if "pressure" in s)
    node.create_publisher.assert_not_called()


@pytest.mark.parametrize("path,status", [
    ("/", 200), ("/app.js", 200), ("/style.css", 200),
    ("/../sensors.yaml", 404), ("/%2e%2e/sensors.yaml", 404),
    ("/api/frame/missing.jpg", 404), ("/api/frame/gopro.jpg?after=bad", 400),
    ("/api/frame/gopro.jpg?after=-1", 400),
])
def test_http_routes_are_bounded_and_read_only(monitor, path, status):
    store, now = monitor
    assert WebApplication(store).response(path)[0] == status


def test_real_http_handler_emits_jpeg_and_no_cache_headers_without_socket(monitor):
    store, now = monitor
    feed_all(store)

    class Connection:
        def __init__(self, request):
            self.input = io.BytesIO(request)
            self.output = bytearray()

        def makefile(self, *args):
            return self.input

        def sendall(self, data):
            self.output.extend(data)

        def settimeout(self, value):
            pass

    handler = make_handler(WebApplication(store))
    for method in ("GET", "HEAD"):
        connection = Connection(f"{method} /api/frame/usb_camera_0.jpg HTTP/1.0\r\n\r\n".encode())
        handler(connection, ("127.0.0.1", 1), Mock())
        headers, body = bytes(connection.output).split(b"\r\n\r\n", 1)
        assert b"200 OK" in headers and b"Content-Type: image/jpeg" in headers
        assert b"Cache-Control: no-store" in headers and b"X-Frame-Sequence: 1" in headers
        assert body == (store.frame("usb_camera_0")[1] if method == "GET" else b"")


def fake_camera(monkeypatch, width=640, height=480, frame_shape=(480, 640, 3), buffers=2):
    monkeypatch.setattr(Path, "exists", lambda self: True)
    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height,
        cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_BUFFERSIZE: buffers,
    }.get(prop, 0)
    frame = np.zeros(frame_shape, np.uint8)
    capture.read.return_value = True, frame
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    monkeypatch.setattr(subprocess, "run", Mock(return_value=subprocess.CompletedProcess(
        [], 0, stdout="exposure_dynamic_framerate: 0\n", stderr="")))
    return capture, frame


def test_usb_source_requests_native_640_480_and_publishes_without_resizing(monkeypatch):
    capture, frame = fake_camera(monkeypatch)
    resize = Mock(side_effect=AssertionError("Software resizing must not substitute for native capture"))
    monkeypatch.setattr(cv2, "resize", resize)
    for sensor in load_config(DEFAULT_CONFIG)["sensors"][:2]:
        assert (sensor["width"], sensor["height"]) == (640, 480)
        source = VideoSource(sensor)
        source.open()
        capture.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        assert source.read()[0] is frame
        source.close()
    resize.assert_not_called()


def test_usb_source_rejects_driver_ignoring_requested_resolution(monkeypatch):
    fake_camera(monkeypatch, width=1280, height=720)
    source = VideoSource({"name": "usb", "kind": "usb", "device": "/dev/test"})
    with pytest.raises(RuntimeError, match="negotiated"):
        source.open()
    source.close()


def test_usb_source_rejects_wrong_sized_frame_even_if_driver_claims_640_480(monkeypatch):
    fake_camera(monkeypatch, frame_shape=(720, 1280, 3))
    source = VideoSource({"name": "usb", "kind": "usb", "device": "/dev/test"})
    source.open()
    with pytest.raises(OSError, match="does not match"):
        source.read()
    source.close()


def test_usb_keeps_two_driver_buffers_and_locks_frame_rate_on_every_open(monkeypatch):
    capture, frame = fake_camera(monkeypatch)
    device = "/dev/v4l/by-path/camera with spaces"
    source = VideoSource({"name": "usb", "kind": "usb", "device": device})
    for _ in range(2):
        try:
            source.open()
            capture.set.assert_any_call(cv2.CAP_PROP_BUFFERSIZE, 2)
            subprocess.run.assert_called_with(
                ["v4l2-ctl", "--device", device,
                 "--set-ctrl=exposure_dynamic_framerate=0",
                 "--get-ctrl=exposure_dynamic_framerate"],
                check=True, capture_output=True, text=True, timeout=3,
            )
            assert source.read()[0] is frame
        finally:
            source.close()
    assert subprocess.run.call_count == 2
    # Exposure and gain remain controlled by the camera's existing auto mode.
    assert all(call.args[0] not in (cv2.CAP_PROP_AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE,
                                   cv2.CAP_PROP_GAIN) for call in capture.set.call_args_list)


@pytest.mark.parametrize("accepted,reported", [(False, 2), (True, 1)])
def test_usb_rejects_driver_that_cannot_supply_two_capture_buffers(monkeypatch, accepted, reported):
    capture, _ = fake_camera(monkeypatch, buffers=reported)
    capture.set.side_effect = lambda prop, value: accepted if prop == cv2.CAP_PROP_BUFFERSIZE else True
    source = VideoSource({"name": "usb", "kind": "usb", "device": "/dev/test"})
    try:
        with pytest.raises(RuntimeError, match="buffers"):
            source.open()
    finally:
        source.close()
    capture.release.assert_called_once()
    capture.read.assert_not_called()


@pytest.mark.parametrize("failure", [
    FileNotFoundError("v4l2-ctl missing"),
    subprocess.CalledProcessError(1, "v4l2-ctl", stderr="control rejected"),
    subprocess.TimeoutExpired("v4l2-ctl", 3),
])
def test_usb_rejects_failed_frame_rate_control_and_can_close(monkeypatch, failure):
    capture, _ = fake_camera(monkeypatch)
    subprocess.run.side_effect = failure
    source = VideoSource({"name": "usb", "kind": "usb", "device": "/dev/test"})
    try:
        with pytest.raises(type(failure)):
            source.open()
    finally:
        source.close()
    capture.release.assert_called_once()
    capture.read.assert_not_called()


def test_usb_rejects_frame_rate_control_that_did_not_take_effect(monkeypatch):
    capture, _ = fake_camera(monkeypatch)
    subprocess.run.return_value.stdout = "exposure_dynamic_framerate: 1\n"
    source = VideoSource({"name": "usb", "kind": "usb", "device": "/dev/test"})
    try:
        with pytest.raises(RuntimeError, match="dynamic frame rate"):
            source.open()
    finally:
        source.close()
    capture.release.assert_called_once()
