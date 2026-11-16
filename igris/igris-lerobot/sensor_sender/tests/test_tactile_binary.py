"""RCV binary protocol, reference parity, and two real PTY serial receivers."""

import importlib.util
import os
from pathlib import Path
import pty
import sys
import threading
import time
from types import ModuleType
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import CompressedImage, Image

from sensor_dds import DEFAULT_CONFIG, compressed_message, image_message, load_config
from sensor_dds_web import MonitorStore, WebApplication
from sensor_sources import MatrixParser, TactileProcessor, TactileSource


def packet(value=100, all_high_sum=523 * 16, rows=12):
    data = np.full((rows, 33), value, dtype="<u2")
    data[:, -1] = all_high_sum
    return b"\xaa\x55" + data.tobytes()


@pytest.mark.parametrize("rows", [8, 12])
@pytest.mark.parametrize("chunk_size", [1, 79, 530, 16384])
def test_binary_parser_handles_fragmentation_corruption_and_recovers(rows, chunk_size):
    parser = MatrixParser(rows)
    partial = packet(rows=rows)[80:]
    payload = (partial + packet(rows=rows) + packet(2000, rows=rows)
               + packet(all_high_sum=16369, rows=rows) + packet(300, rows=rows)
               + b"\xaa\x55")
    frames = []
    for start in range(0, len(payload), chunk_size):
        frames.extend(parser.feed(payload[start:start + chunk_size]))
        frames.extend(parser.feed(b""))  # Serial timeout is not a frame boundary.
    assert len(frames) == parser.valid_frames == 2
    assert parser.rejected_frames == 2
    np.testing.assert_array_equal(frames[0][0], np.full((rows, 32), 100))
    np.testing.assert_array_equal(frames[0][1], np.full(rows, 523))
    np.testing.assert_array_equal(frames[1][0], 300)


@pytest.mark.parametrize("configured,actual", [(8, 12), (12, 8)])
def test_row_mismatch_cannot_publish_a_cropped_or_mixed_matrix(configured, actual):
    parser = MatrixParser(configured)
    assert parser.feed(packet(rows=actual) * 3 + b"\xaa\x55") == []
    assert parser.valid_frames == 0
    assert parser.rejected_frames == 3
    assert parser.last_frame_rows == actual
    assert "check firmware rows/cols" in parser.last_error
    # Recover without joining leftover rows from the mismatched firmware.
    decoded = parser.feed(packet(300, rows=configured)[2:] + b"\xaa\x55")
    assert len(decoded) == 1
    np.testing.assert_array_equal(decoded[0][0], 300)


def test_missing_header_bounds_memory_and_recovers_after_dropped_byte():
    parser = MatrixParser()
    assert parser.feed(b"\xaa\x55" + b"x" * 100000) == []
    assert len(parser.pending) <= 1
    assert parser.feed(packet()[:-1] + packet(300) + b"\xaa\x55")[0][0][0, 0] == 300
    assert parser.rejected_frames == 2


def test_binary_ranges_allow_exact_adc_limits_and_fractional_all_high_average():
    parser = MatrixParser()
    frames = parser.feed(packet(1023, 16368) + packet(0, 1) + b"\xaa\x55")
    assert len(frames) == 2
    np.testing.assert_array_equal(frames[0][1], 1023)
    np.testing.assert_array_equal(frames[1][1], 1 / 16)


def test_fixed_scale_contact_formula_denom_ema_and_display_only_smoothing():
    processor = TactileProcessor(calibration_frames=3)
    raw_all = np.full(8, 523.0)
    for value in [100, 500, 100]:
        assert processor.process(np.full((8, 32), value), raw_all) is None
    raw = np.full((8, 32), 100.0)
    raw[2, 3] = 400
    pressure, visual = processor.process(raw, raw_all)
    assert pressure[2, 3] == pytest.approx((0.8 - 0.2 - 0.05) / 3)
    assert pressure[0, 0] == 0
    np.testing.assert_allclose(visual, pressure * 0.2, atol=1e-8)
    pressure, _ = processor.process(raw, raw_all + 100)
    assert pressure[2, 3] == pytest.approx((400 / 470 - 0.2 - 0.05) / 3)


@pytest.fixture
def rcv_reference(monkeypatch):
    # Load the actual supplied file. Only replace its optional-dependency helper,
    # so this test needs neither a complete LeRobot tree nor its robot services.
    helper = ModuleType("lerobot.utils.import_utils")
    helper._serial_available = True
    helper.require_package = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    path = (Path(__file__).resolve().parents[1] / "from_rcv_tactile_20261015_212221"
            / "lerobot/src/lerobot/robots/igris_c/tactile.py")
    spec = importlib.util.spec_from_file_location("rcv_tactile_reference", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("rows", [8, 12])
@pytest.mark.parametrize("options", [{}, {
    "denom_min": 3.5, "denom_alpha": 0.7, "threshold_g": 0,
    "g_scale": 2.5, "heatmap_alpha": 1,
}])
def test_numeric_results_match_supplied_rcv_code_exactly(rcv_reference, rows, options):
    original = rcv_reference.TactileProcessor(rcv_reference.SerialTactileConfig(
        port="test", rows=rows, init_frames=7, **options))
    current = TactileProcessor(calibration_frames=7, **options)
    rng = np.random.default_rng(717)
    for _ in range(100):
        raw = rng.integers(0, 1024, (rows, 32)).astype(np.float64)
        raw_all = rng.integers(0, 16369, rows).astype(np.float64) / 16
        expected = original.update(raw, raw_all)
        actual = current.process(raw, raw_all)
        if expected is None:
            assert actual is None
        else:
            for result, reference in zip(actual, expected):
                assert result.dtype == np.float32
                np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("rows", [8, 12])
def test_decoded_binary_values_match_supplied_rcv_parser(rcv_reference, rows):
    rng = np.random.default_rng(8)
    packets = []
    for _ in range(40):
        values = rng.integers(0, 1024, (rows, 33), dtype="<u2")
        values[:, -1] = rng.integers(0, 16369, rows)
        packets.append(b"\xaa\x55" + values.tobytes())
    data = b"garbage" + b"".join(packets) + b"\xaa\x55"
    chunks = [data[i:i + 77] for i in range(0, len(data), 77)]
    stop = threading.Event()
    pending = iter(chunks)

    def read(size):
        try:
            return next(pending)
        except StopIteration:
            stop.set()
            return b""

    original = list(rcv_reference.frame_iter(Mock(in_waiting=77, read=read), stop, rows=rows))
    parser = MatrixParser(rows)
    current = [frame for chunk in chunks for frame in parser.feed(chunk)]
    assert len(current) == len(original) == 40
    for actual, expected in zip(current, original):
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)


def test_bulk_read_calibrates_and_keeps_latest_frame_without_per_byte_reads():
    source = TactileSource({"name": "test"})
    payload = packet() * 30 + packet(400) * 10 + b"\xaa\x55"
    chunks = [payload[start:start + 16384] for start in range(0, len(payload), 16384)]
    source.device = Mock(in_waiting=65536)
    source.device.read.side_effect = chunks
    results = [result for _ in chunks if (result := source.read()) is not None]
    assert source.parser.valid_frames == 40
    assert source.bytes_received == len(payload)
    assert source.last_valid_frame_at is not None
    np.testing.assert_allclose(results[-1][1], (0.8 - 0.2 - 0.05) / 3)
    assert results[-1][0].shape == (12, 32, 3)
    assert all(call.args == (16384,) for call in source.device.read.call_args_list)
    source.device.read_until.assert_not_called()


def test_diagnostics_distinguish_no_bytes_and_wrong_firmware_shape():
    source = TactileSource({"name": "test", "rows": 8})
    assert "rx_bytes=0" in source.waiting_status()
    source.device = Mock(in_waiting=1024)
    source.device.read.return_value = packet(rows=12) + b"\xaa\x55"
    assert source.read() is None
    status = source.waiting_status()
    assert "calibrating 0/30" in status
    assert "last_rows=12/8" in status
    assert "payload=792 bytes, expected=528" in status


@pytest.mark.parametrize("firmware_rows", [8, 12])
def test_publish_eight_bottom_rows_after_full_frame_calibration(firmware_rows):
    source = TactileSource({"name": "test", "rows": 8, "firmware_rows": firmware_rows,
                            "calibration_frames": 2})
    contact = np.full((firmware_rows, 33), 523 * 16, dtype="<u2")
    contact[:, :32] = np.arange(firmware_rows)[:, None] * 20 + 200
    payload = packet(rows=firmware_rows) * 2 + b"\xaa\x55" + contact.tobytes() + b"\xaa\x55"
    source.device = Mock(in_waiting=len(payload))
    source.device.read.return_value = payload
    image, pressure = source.read()
    expected = ((contact[-8:, :32] / 500 - .2 - .05) / 3).astype(np.float32)
    np.testing.assert_allclose(pressure, expected)
    assert image.shape == (8, 32, 3)
    assert source.processor.baseline.shape == (firmware_rows, 32)
    assert source.parser.valid_frames == 3
    # Even rows omitted from the output must pass the original ADC checks.
    contact[0, 0] = 2000
    source.device.read.return_value = contact.tobytes() + b"\xaa\x55"
    assert source.read() is None
    assert source.parser.rejected_frames == 1


@pytest.mark.parametrize("rows", [8, 12])
def test_two_real_serial_ptys_through_calibration_ros_cdr_and_web_response(rows):
    """Exercise actual pyserial at 2 Mbaud; DDS network transport is not used."""
    config = load_config(DEFAULT_CONFIG)
    for sensor in config["sensors"]:
        if sensor["kind"] == "tactile":
            sensor["rows"] = rows
            sensor["firmware_rows"] = rows
    store = MonitorStore(config, 0)
    store.set_receiver(True)
    app = WebApplication(store)
    stop = threading.Event()
    fds, sources, threads = [], [], []
    results = {}

    def firmware(master):
        index = 0
        while not stop.is_set():
            data = packet(100 if index < 35 else 400, rows=rows)
            for fragment in (data[:1], data[1:79], data[79:]):
                os.write(master, fragment)
            index += 1
            stop.wait(0.005)

    try:
        for sensor in config["sensors"]:
            if sensor["kind"] != "tactile":
                continue
            master, slave = pty.openpty()
            fds.extend((master, slave))
            source = TactileSource(dict(sensor, device=os.ttyname(slave)))
            sources.append(source)
            source.open()
            thread = threading.Thread(target=firmware, args=(master,), daemon=True)
            threads.append(thread)
            thread.start()
        deadline = time.monotonic() + 3
        while len(results) < 2 and time.monotonic() < deadline:
            for source in sources:
                result = source.read()
                if result is not None and result[1].max() > 0:
                    results[source.config["name"]] = result
        assert set(results) == {"tactile_0", "tactile_1"}
        for name, (image, pressure) in results.items():
            np.testing.assert_allclose(pressure, (0.8 - 0.2 - 0.05) / 3)
            stamp = time.time_ns()
            store.receive_image(name, deserialize_message(serialize_message(
                compressed_message(image, stamp, name)), CompressedImage))
            store.receive_pressure(name, deserialize_message(serialize_message(
                image_message(pressure, stamp, name, "32FC1")), Image))
            status, mime, body, _ = app.response(f"/api/frame/{name}.jpg")
            assert status == 200 and mime == "image/jpeg"
            assert cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR).shape == (rows, 32, 3)
        states = {s["name"]: s for s in store.snapshot()["sensors"]}
        for name in results:
            assert states[name]["state"] == states[name]["pressure"]["state"] == "live"
            assert states[name]["pressure"]["maximum"] == pytest.approx((0.8 - 0.2 - 0.05) / 3)
    finally:
        stop.set()
        for thread in threads:
            thread.join(1)
        for source in sources:
            source.close()
        for fd in fds:
            os.close(fd)


def test_reference_visualizer_can_accept_12_row_firmware_while_silently_cropping_to_8(rcv_reference):
    # Reproduce why the supplied visualizer can appear healthy with rows=8:
    # its parser consumes only 528 payload bytes, then skips to the next header.
    data = np.full((12, 33), 100, dtype="<u2")
    data[8:, :32] = 400  # Distinct bottom rows must survive our DDS pipeline.
    data[:, -1] = 523 * 16
    payload = (b"\xaa\x55" + data.tobytes()) * 3 + b"\xaa\x55"
    stop = threading.Event()
    chunks = iter([payload])

    def read(size):
        try:
            return next(chunks)
        except StopIteration:
            stop.set()
            return b""

    cropped = list(rcv_reference.frame_iter(Mock(in_waiting=4096, read=read), stop, rows=8))
    assert len(cropped) == 3
    assert all(raw.shape == (8, 32) for raw, _ in cropped)
    np.testing.assert_array_equal(cropped[-1][0], 100)
    complete = MatrixParser(rows=12).feed(payload)
    assert len(complete) == 3
    assert complete[-1][0].shape == (12, 32)
    np.testing.assert_array_equal(complete[-1][0][8:], 400)
