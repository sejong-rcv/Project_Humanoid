from types import SimpleNamespace

import pytest

from ros2_sensor_probe import ReceiveProbe, inferred_type


def message(stamp, sequence=None):
    result = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
        sec=stamp // 10**9, nanosec=stamp % 10**9)))
    if sequence is not None:
        result.sequence = sequence
    return result


def test_receiver_measures_arrivals_independently_of_peer_clock_and_camera_jitter():
    probe = ReceiveProbe()
    for i in range(150):
        stamp = 10**18 + round(i / 15 * 10**9) + (10**7 if i % 2 else 0)
        probe.receive(message(stamp, i + 1), i / 15, stamp + 5 * 10**9)
    data = probe.snapshot(149 / 15)
    assert data["arrival_hz"] == pytest.approx(15)
    assert data["arrival_gap_max_ms"] == pytest.approx(1000 / 15)
    assert data["header_gap_max_ms"] > data["arrival_gap_max_ms"]
    assert data["apparent_header_age_p95_ms"] == 5000
    assert data["sequence_gaps"] == 0


def test_probe_distinguishes_no_callbacks_sequence_loss_repeats_and_restart():
    probe = ReceiveProbe()
    assert probe.snapshot(0)["last_callback_age_ms"] is None
    for stamp, seq in [(1, 10), (2, 13), (2, 13), (3, 1)]:
        probe.receive(message(stamp * 10**9, seq), stamp, stamp * 10**9)
    data = probe.snapshot(3)
    assert data["callbacks"] == 4
    assert data["sequence_gaps"] == 2
    assert data["sequence_repeats"] == data["header_repeats"] == data["sender_restarts"] == 1
    stalled = probe.snapshot(20)
    assert stalled["arrival_hz"] == 0 and stalled["last_callback_age_ms"] == 17000
    # A rolling ten-second report must not erase evidence of an earlier gap.
    assert stalled["arrival_gap_max_ms"] is None
    assert stalled["arrival_gap_max_ms_total"] == 1000


def test_probe_accepts_standard_image_without_sequence_or_payload_access():
    probe = ReceiveProbe()
    probe.receive(message(10**9), 0, 10**9)
    probe.receive(message(2 * 10**9), 1, 2 * 10**9)
    assert probe.snapshot(1)["arrival_hz"] == 1
    assert inferred_type('/sensors/bundle') == 'five_sensor_msgs/msg/CameraTactileBundle'
    assert inferred_type('/sensors/camera/image_raw/compressed') == 'sensor_msgs/msg/CompressedImage'
    assert inferred_type('/sensors/tactile_0/pressure') == 'sensor_msgs/msg/Image'


def test_one_stopped_sensor_is_stale_independently_of_other_arrivals():
    camera, gopro = ReceiveProbe(max_age_s=.5), ReceiveProbe(max_age_s=.5)
    for probe in (camera, gopro):
        probe.receive(message(10**9), 1, 10**9)
    for i in range(1, 21):
        camera.receive(message(10**9 + i * 40_000_000), 1 + i / 25, 10**9 + i * 40_000_000)
    assert camera.snapshot(1.8)['callback_state'] == 'live'
    assert gopro.snapshot(1.8)['callback_state'] == 'stale'
    assert gopro.snapshot(1.8)['last_callback_age_ms'] == pytest.approx(800)
    # Recovery is visible on the first callback, even if the rolling Hz is still low.
    gopro.receive(message(2 * 10**9), 2, 2 * 10**9)
    assert gopro.snapshot(2)['callback_state'] == 'live'


def test_all_sensor_cli_binds_each_callback_and_records_a_single_sensor_stall(monkeypatch, tmp_path):
    """Actual ROS message classes; fake executor/clock because sockets are unavailable."""
    import json
    import ros2_sensor_probe as module
    rclpy = pytest.importorskip('rclpy')
    from rclpy import node as node_module
    clock, active, destroyed = [0.0], [True], []
    subscriptions = {}

    class Node:
        def __init__(self, name):
            pass

        def create_subscription(self, kind, topic, callback, qos):
            subscriptions[topic] = kind, callback

        def get_publishers_info_by_topic(self, topic):
            return []

        def destroy_node(self):
            destroyed.append(True)

    def spin_once(node, timeout_sec):
        clock[0] += .1
        for topic, (kind, callback) in subscriptions.items():
            if topic.endswith('_status'):
                continue
            if '/gopro/' in topic and clock[0] > .15:
                continue
            msg = kind()
            stamp = round(clock[0] * 10**9)
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
            callback(msg)

    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(rclpy, 'init', lambda **kwargs: None)
    monkeypatch.setattr(rclpy, 'ok', lambda: active[0])
    monkeypatch.setattr(rclpy, 'shutdown', lambda: active.__setitem__(0, False))
    monkeypatch.setattr(rclpy, 'spin_once', spin_once)
    monkeypatch.setattr(node_module, 'Node', Node)
    report, history = tmp_path / 'report.json', tmp_path / 'history.jsonl'
    assert module.main(['--all-sensors', '--include-tactile-images', '--duration', '2.2', '--report', str(report),
                        '--jsonl', str(history)]) == 0  # Not a health assertion.
    data = json.loads(report.read_text())['topics']
    assert len(data) == 7
    for topic, stats in data.items():
        if '/gopro/' in topic:
            assert stats['callbacks'] == 1 and stats['callback_state'] == 'stale'
        else:
            assert stats['callbacks'] >= 22 and stats['callback_state'] == 'live'
    assert len(history.read_text().splitlines()) >= 2
    assert destroyed and not active[0]
