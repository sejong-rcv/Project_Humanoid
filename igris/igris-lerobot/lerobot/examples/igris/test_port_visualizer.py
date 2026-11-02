"""Hardware-free integration check: xvfb-run -a ... python test_port_visualizer.py."""

import argparse
import errno
import json
import os
import pty
import threading
import time
import tkinter as tk
from contextlib import ExitStack, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import port_visualizer as pv
from PIL import ImageGrab
from serial import SerialException


def wait_for(predicate, timeout=8, root=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if root:
            root.update()
        if predicate():
            return
        time.sleep(0.015)
    raise AssertionError("Condition did not become true before timeout")


def check_discovery(root):
    sys, dev = root / "sys", root / "dev"
    for name in ("class/video4linux", "class/tty", "class/net"):
        (sys / name).mkdir(parents=True)
    for name in ("v4l/by-path", "serial/by-path"):
        (dev / name).mkdir(parents=True)
    for index, (kind, node) in enumerate(
        [
            ("video4linux", "video0"),
            ("video4linux", "video2"),
            ("net", "usb0"),
            ("tty", "ttyUSB0"),
            ("tty", "ttyUSB1"),
        ]
    ):
        physical = sys / "devices" / f"1-7.{index + 1}"
        physical.mkdir(parents=True)
        for field, value in {
            "idVendor": "test",
            "product": "GoPro HERO13" if kind == "net" else node,
            "manufacturer": "GoPro" if kind == "net" else "Test",
            "serial": "SAME_SERIAL" if kind == "tty" else "C0000170",
        }.items():
            (physical / field).write_text(value)
        child = physical / node
        child.mkdir()
        (sys / "class" / kind / node).symlink_to(child)
        (dev / node).touch()
        if kind == "video4linux":
            (child / "index").write_text("0")
            (dev / "v4l/by-path" / f"usb-{index + 1}-video-index0").symlink_to(dev / node)
            metadata = physical / f"video{int(node[5:]) + 1}"
            metadata.mkdir()
            (metadata / "index").write_text("1")
            (sys / "class/video4linux" / metadata.name).symlink_to(metadata)
        if kind == "tty":
            (dev / "serial/by-path" / f"usb-{index + 1}").symlink_to(dev / node)

    def command(args):
        if args[0] == "ip":
            return json.dumps([{"addr_info": [{"family": "inet", "local": "172.21.170.52"}]}])
        return (
            "ID_V4L_CAPABILITIES=:capture:\n"
            if args[-1].endswith(("video0", "video2"))
            else "ID_V4L_CAPABILITIES=:metadata:\n"
        )

    with patch.object(pv, "command_output", side_effect=command):
        found = pv.discover(sys, dev)
        assert len(found) == 5, found
        tactile = [s for s in found if s.kind == "tactile"]
        assert tactile[0].serial == tactile[1].serial
        assert tactile[0].address != tactile[1].address and tactile[0].usb != tactile[1].usb
        gopro = next(s for s in found if s.kind == "gopro")
        assert gopro.address == "172.21.170.51" and gopro.usb == "1-7.3"
        (sys / "class/tty/ttyUSB1").unlink()
        assert len(pv.discover(sys, dev)) == 4
    return {"inputs": len(found), "duplicate_serials_distinguished": True, "metadata_nodes_filtered": True}


def check_replug():
    old = pv.demo_sources()
    moved = [replace(source, address=f"demo://moved-{i}") for i, source in enumerate(old)]

    class Panel:
        def __init__(self, index):
            self.index = index
            self.source = old[index]
            self.auto_assign = True
            self.alive = True
            self.stopped = False
            self.started = False
            self.stream = SimpleNamespace(thread=SimpleNamespace(is_alive=lambda: self.alive))

        def accepts(self, source):
            return source.kind == old[self.index].kind

        def available(self, sources):
            pass

        def assign(self, source):
            self.source = source

        def stop(self):
            self.stopped = True
            self.alive = False

        def clear(self):
            self.source = self.stream = None

        def start(self):
            self.started = True

    app = pv.App.__new__(pv.App)
    app.panels = [Panel(i) for i in range(5)]
    app.args = SimpleNamespace(gopro_ip=None)
    app.autostart = True
    app.apply_sources(moved)
    assert all(p.stopped for p in app.panels), "Readers must stop when their USB path disappears"
    app.apply_sources(moved)
    assert all(p.source == moved[i] and p.started for i, p in enumerate(app.panels))
    return {"moved_paths_rebound": True}


def check_gui(artifacts):
    with ExitStack() as stack:
        # Any real scan, serial open, camera open or GoPro HTTP operation fails this test.
        for target in (
            "port_visualizer.discover",
            "cv2.VideoCapture",
            "lerobot.cameras.gopro.camera_gopro.av.open",
            "serial.Serial",
            "lerobot.cameras.gopro.camera_gopro.GoProCamera._command",
        ):
            stack.enter_context(patch(target, side_effect=AssertionError("Hardware accessed by demo")))
        root = tk.Tk()
        errors = []
        root.report_callback_exception = lambda *args: errors.append(str(args))
        sources = pv.demo_sources()
        inventory = stack.enter_context(patch.object(pv, "demo_sources", return_value=[]))
        app = pv.App(root, pv.parse_args(["--demo"]))
        try:
            wait_for(lambda: app.footer.cget("text").startswith("0 inputs"), root=root)
            assert all(p.source is None for p in app.panels)
            inventory.return_value = sources
            app.scan()
            wait_for(lambda: all(p.stream and p.stream.snapshot()[2] >= 50 for p in app.panels), root=root)
            wait_for(lambda: app.summary.cget("text") == "5 / 5 LIVE", root=root)
            snapshots = [p.stream.snapshot() for p in app.panels]
            assert all(s[0].dtype == np.uint8 and s[0].ndim == 3 for s in snapshots)
            assert all(p.photo is not None for p in app.panels)
            assert all(s[4] > 0.5 and s[0].shape == (8, 32, 3) for s in snapshots[3:])
            assert len({p.source.address for p in app.panels}) == 5
            if artifacts:
                root.update()
                ImageGrab.grab(
                    bbox=(
                        root.winfo_rootx(),
                        root.winfo_rooty(),
                        root.winfo_rootx() + root.winfo_width(),
                        root.winfo_rooty() + root.winfo_height(),
                    )
                ).save(artifacts / "demo.png")
            report = [
                {
                    "title": pv.TITLES[i],
                    "frames": s[2],
                    "observed_hz": round(s[3], 1),
                    "peak": round(s[4], 3),
                    "usb": app.panels[i].source.usb,
                }
                for i, s in enumerate(snapshots)
            ]
            app.stop_all()
            wait_for(lambda: all(not p.stream.thread.is_alive() for p in app.panels), root=root)
            assert not any(p.refresh() for p in app.panels)
            # Unassign allows swapping ports; repeated discovery must not undo that decision.
            first, second = app.panels[:2]
            old_first = first.source
            first.select.set("(unassigned)")
            first.choose()
            app.apply_sources(pv.demo_sources())
            assert first.source is None
            assert not app.autostart
            second.select.set(old_first.label)
            second.choose()
            assert second.source == old_first
            second.copy_port()
            assert old_first.address in root.clipboard_get()
            # Empty selection is not started by Start all.
            app.start_all()
            wait_for(lambda: second.stream and second.stream.snapshot()[2] >= 3, root=root)
            assert first.stream is None
            root.geometry("1080x760")
            root.update()
            assert all(p.canvas.winfo_width() > 200 and p.canvas.winfo_height() > 40 for p in app.panels)
            assert app.footer.winfo_y() + app.footer.winfo_height() <= root.winfo_height()
            assert not errors, errors
            return report
        finally:
            app.close()
            deadline = time.monotonic() + 4
            while (
                any(p.stream and p.stream.thread.is_alive() for p in app.panels)
                and time.monotonic() < deadline
            ):
                root.update()
                time.sleep(0.02)
            with suppress(tk.TclError):
                root.update()
            assert not any(p.stream and p.stream.thread.is_alive() for p in app.panels)


def check_serial(rows=8):
    args = pv.parse_args(["--transport", "usb", "--tactile-rows", str(rows)])
    pairs = [pty.openpty(), pty.openpty()]
    stop = threading.Event()
    paused = [False, False]
    values = [100, 100]
    streams = [
        pv.Stream(pv.Source("tactile", os.ttyname(slave), f"PTY tactile {i}"), args, i + 3)
        for i, (_, slave) in enumerate(pairs)
    ]

    def produce():
        while not stop.wait(0.01):
            for i, (master, _) in enumerate(pairs):
                if paused[i]:
                    continue
                packet = np.full((rows, 33), values[i], dtype="<u2")
                packet[:, -1] = 800 * 16
                wire = b"noise\xaa\x55" + packet.tobytes()
                # Real OS serial I/O with a split header/payload, plus junk to resynchronize.
                os.write(master, wire[:6])
                os.write(master, wire[6:])

    producer = threading.Thread(target=produce)
    producer.start()
    try:
        for stream in streams:
            stream.thread.start()
        wait_for(lambda: all(s.snapshot()[5] == "LIVE" for s in streams))
        assert all(s.snapshot()[0].shape == (rows, 32, 3) for s in streams)
        values[:] = [650, 430]
        wait_for(lambda: streams[0].snapshot()[4] > 0.7 and streams[1].snapshot()[4] > 0.4)
        old_count = streams[0].snapshot()[2]
        paused[0] = True
        wait_for(lambda: streams[0].snapshot()[5] == "RETRY")
        assert streams[0].snapshot()[0] is None, "Stale heatmap must not look live"
        assert streams[1].snapshot()[5] == "LIVE", "Other sensor must survive one failure"
        values[0] = 100
        paused[0] = False
        wait_for(lambda: streams[0].snapshot()[5] == "LIVE", timeout=8)
        values[0] = 650
        wait_for(lambda: streams[0].snapshot()[4] > 0.7)
        assert streams[0].snapshot()[2] > old_count
        return {
            "pty_sensors": 2,
            "fragmented_frames": True,
            "baseline_and_contact": True,
            "stale_cleared": True,
            "reconnected": True,
            "other_sensor_survived": True,
        }
    finally:
        for stream in streams:
            stream.stop.set()
        for stream in streams:
            stream.thread.join(timeout=4)
            assert not stream.thread.is_alive()
        stop.set()
        producer.join(timeout=2)
        for master, slave in pairs:
            os.close(master)
            os.close(slave)


def check_camera_recovery():
    failed = threading.Event()
    factories = []

    class Camera:
        def __init__(self):
            self.closed = False
            self.frames = 0

        def connect(self):
            pass

        def async_read_with_timestamp(self, timeout_ms):
            time.sleep(0.02)
            self.frames += 1
            if len(factories) == 1 and self.frames == 5:
                failed.set()
                raise TimeoutError("virtual camera disconnected")
            return np.zeros((48, 64, 3), np.uint8), time.perf_counter()

        def disconnect(self):
            self.closed = True

    def factory():
        sensor = Camera()
        factories.append(sensor)
        return sensor

    stream = pv.Stream(pv.Source("camera", "/virtual/video0", "virtual camera"), pv.parse_args(["--transport", "usb"]), 0)
    with patch.object(stream, "make_sensor", side_effect=factory):
        stream.thread.start()
        try:
            wait_for(lambda: failed.is_set() and stream.snapshot()[5] == "RETRY")
            assert stream.snapshot()[0] is None and factories[0].closed
            wait_for(lambda: len(factories) == 2 and stream.snapshot()[5] == "LIVE")
            return {"camera_timeout_cleared": True, "camera_reconnected": True}
        finally:
            stream.stop.set()
            stream.thread.join(timeout=3)
            assert not stream.thread.is_alive()
            assert all(camera.closed for camera in factories)


def check_serial_permission():
    stream = pv.Stream(pv.Source("tactile", "/virtual/ttyUSB0", "virtual denied port"), pv.parse_args(["--transport", "usb"]), 3)
    with patch(
        "lerobot.robots.igris_c.tactile.serial.Serial",
        side_effect=SerialException(errno.EACCES, "Permission denied"),
    ):
        stream.thread.start()
        try:
            wait_for(lambda: stream.snapshot()[5] == "PERMISSION")
            assert stream.snapshot()[0] is None
            assert "dialout / ACL" in stream.snapshot()[6]
            return {"permission_status": True, "remediation_visible": True}
        finally:
            stream.stop.set()
            stream.thread.join(timeout=2)
            assert not stream.thread.is_alive()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    if args.artifacts:
        args.artifacts.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        report = {
            "hardware_executed": False,
            "discovery": check_discovery(Path(tmp)),
            "replug": check_replug(),
            "gui": check_gui(args.artifacts),
            "serial": check_serial(),
            "camera": check_camera_recovery(),
            "serial_permission": check_serial_permission(),
        }
    if args.artifacts:
        (args.artifacts / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("PASS: five-panel GUI, USB mapping, PTY tactile, stale/reconnect, cleanup; no physical sensors")


if __name__ == "__main__":
    main()
