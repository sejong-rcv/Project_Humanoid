"""Hardware-free web checks: bash port_visualizer.sh --self-test."""

import argparse
import base64
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import port_visualizer as pv
from port_visualizer_web import WebMonitor, make_server


def check_usb_config():
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "sensors.yaml"
        config.write_text("""robot:
  cameras:
    wrist:
      type: opencv
      index_or_path: 7
      backend: AVFOUNDATION
      width: 320
      height: 240
      fps: 30
    head_cam:
      type: gopro
      ip_address: 172.28.170.51
  tactile:
    sensor_a:
      port: /dev/cu.sensor-a
      rows: 8
""")
        monitor = WebMonitor(pv.parse_args(["--transport", "usb", "--config", str(config)]))
        assert monitor.bundle is None
        sensors = [worker.make_sensor() for worker in monitor.workers]
        camera, gopro, tactile = sensors
        assert isinstance(camera, pv.OpenCVCamera)
        assert camera.config.index_or_path == 7 and camera.config.backend == cv2.CAP_AVFOUNDATION
        assert (camera.config.width, camera.config.height) == (320, 240)
        assert isinstance(gopro, pv.GoProCamera) and gopro.gopro_config.ip_address == "172.28.170.51"
        assert isinstance(tactile, pv.SerialTactile) and tactile.config.port == "/dev/cu.sensor-a"
        assert (tactile.config.rows, tactile.config.cols) == (8, 32)
        monitor.close()


def check_bundle(config=None):
    arguments = ["--transport", "ros2", "--host", "0.0.0.0"]
    monitor = WebMonitor(pv.parse_args(arguments + ([] if config is None else ["--config", str(config)])))
    assert monitor.args.host == "0.0.0.0"
    assert monitor.args.port == 8130
    assert monitor.bundle is not None and len(monitor.workers) == 1
    count = 5 if config is None else 6
    cameras = count - 2
    assert len(monitor.views) == count
    now = time.perf_counter()
    with monitor.bundle.lock:
        for index, view in enumerate(monitor.views):
            view.publish(np.full((8, 32, 3), [index * 20, 100, 200], dtype=np.uint8), now, 0.75)
        monitor.bundle.sequence = 42
        monitor.bundle.span_ns, monitor.bundle.aligned_span_ns = 90_000_000, 10_000_000
    with patch("port_visualizer_web.cv2.imencode", wraps=cv2.imencode) as encoder:
        data = monitor.snapshot(images=True)
        assert len(data["panels"]) == count and data["bundle"]["sequence"] == 42
        assert data["bundle"]["aligned_ms"] == 10 and data["bundle"]["raw_ms"] == 90
        assert all(panel["state"] == "LIVE" and panel["image"] for panel in data["panels"])
        monitor.snapshot(images=True)
        assert encoder.call_count == count, "Browsers must share encoded frames"
    tactile = base64.b64decode(data["panels"][cameras]["image"].split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(tactile, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (8, 32, 3)
    np.testing.assert_array_equal(decoded[0, 0], [200, 100, cameras * 20])
    with patch("port_visualizer_web.time.perf_counter", return_value=now + 2):
        stale = monitor.snapshot(images=True)
    assert all(p["state"] == "STALE" and p["image"] is None and p["fps"] == 0 for p in stale["panels"])
    monitor.bundle.state("RETRY", "test disconnected")
    assert all(
        p["image"] is None and p["error"] == "test disconnected" for p in monitor.snapshot(True)["panels"]
    )
    for view in monitor.views:
        view.publish(np.zeros((8, 32, 3), np.uint8), time.perf_counter(), 0)
    assert all(p["state"] == "LIVE" for p in monitor.snapshot()["panels"])
    monitor.close()


def check_six_sensor_receiver():
    config = Path(__file__).with_name("record_robot_local.yaml")
    args = pv.parse_args(["--transport", "ros2", "--config", str(config)])
    assert args.bundle_topic == "/sensors/bundle6"
    monitor = WebMonitor(args)
    assert [v.source.name for v in monitor.views] == [
        "left_cam", "right_cam", "head_cam", "realsense", "tactile_right", "tactile_left"
    ]
    stream = monitor.bundle
    now = time.perf_counter()
    data = {
        "images": [np.full((8, 32, 3), i, np.uint8) for i in range(4)],
        "pressures": [(np.full((8, 32), v), np.full((8, 32), v)) for v in (0.2, 0.8)],
        "sequence": 43, "span_ns": 90_000_000, "aligned_span_ns": 20_000_000,
    }

    snapshots = []

    def receive(*_args, **_kwargs):
        if stream.sequence == 43:
            snapshots.extend(v.snapshot() for v in stream.views)
            stream.stop.set()
            raise TimeoutError("test complete")
        return data, now

    with patch.object(stream.sensor, "connect"), patch.object(stream.sensor, "disconnect"), \
            patch.object(stream.sensor.subscription, "get", side_effect=receive):
        stream.run()
    assert stream.sequence == 43
    assert all(v.count == 1 and v.stamp == now for v in stream.views)
    np.testing.assert_array_equal(snapshots[3][0], data["images"][3])
    assert [v[4] for v in snapshots[4:]] == [0.2, 0.8]
    monitor.close()
    check_bundle(config)


def check_http():
    with ExitStack() as stack:
        for target in (
            "port_visualizer.discover",
            "port_visualizer.Stream.make_sensor",
            "port_visualizer.BundleStream",
            "cv2.VideoCapture",
            "serial.Serial",
        ):
            stack.enter_context(patch(target, side_effect=AssertionError("Hardware accessed by demo")))
        monitor = WebMonitor(pv.parse_args(["--demo"]))
        server = make_server(monitor, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        monitor.start()
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"

        def get(path):
            with urlopen(url + path, timeout=3) as response:
                assert response.headers["Cache-Control"] == "no-store"
                assert response.headers["X-Frame-Options"] == "DENY"
                return response.read()

        try:
            assert b"Sensor Visualizer" in get("/")
            deadline = time.monotonic() + 8
            while True:
                status = json.loads(get("/status"))
                if all(p["state"] == "LIVE" for p in status["panels"]):
                    break
                assert time.monotonic() < deadline, status
                time.sleep(0.05)
            assert status["demo"] and all("image" not in p for p in status["panels"])
            threads = [worker.thread for worker in monitor.workers]
            with ThreadPoolExecutor(max_workers=3) as clients:
                frames = list(clients.map(lambda _: json.loads(get("/frame")), range(3)))
            assert all(len(frame["panels"]) == 5 for frame in frames)
            assert all(p["image"].startswith("data:image/") for frame in frames for p in frame["panels"])
            assert [worker.thread for worker in monitor.workers] == threads
            for request, code in ((url + "/missing", 404), (Request(url + "/command", data=b"start"), 501)):
                try:
                    urlopen(request, timeout=3)
                except HTTPError as exc:
                    assert exc.code == code
                    exc.close()
                else:
                    raise AssertionError("Unexpected writable or unknown endpoint")
        finally:
            server.shutdown()
            thread.join(timeout=3)
            server.server_close()
            monitor.close()
        assert not thread.is_alive() and all(not worker.thread.is_alive() for worker in monitor.workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    check_usb_config()
    check_bundle()
    check_six_sensor_receiver()
    check_http()
    report = {
        "hardware_executed": False,
        "usb_config": "pass",
        "bundle_snapshot": "pass",
        "six_sensor_receive_and_snapshot": "pass",
        "shared_encoding": "pass",
        "tactile_png": "pass",
        "stale_recovery": "pass",
        "http_multi_client": "pass",
        "readonly": "pass",
        "cleanup": "pass",
    }
    if args.artifacts:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        (args.artifacts / "web_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
