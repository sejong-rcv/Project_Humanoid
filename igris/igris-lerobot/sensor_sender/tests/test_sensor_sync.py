import copy
import random

import numpy as np
import pytest
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import CompressedImage, Image
from five_sensor_msgs.msg import SensorBundle

from sensor_bag import BagWriter
from sensor_bundle_check import BundleAudit, audit_bag
from sensor_dds import DEFAULT_CONFIG, compressed_message, has_image, image_message, load_config, set_header
from sensor_sync import SyncReceiver, topics_for
from sensor_sync_core import PeriodicGate, TimingStats, stamp_ns, sync_options
from sensor_message_filters import MessageFilterMatcher
from message_filters import ApproximateTimeSynchronizer, TimeSynchronizer

BASE = 1792068800_000000000


def legacy_config():
    config = load_config(DEFAULT_CONFIG)
    config["publish_tactile_images"] = True
    config['sync'].update(startup_buffer_ms=80., ready_queue_size=2, max_bundle_age_ms=200.,
                          max_skew_ms=40., time_offsets_ms={})
    return config


def fixture_messages(config):
    result = {}
    for sensor in config["sensors"]:
        rows, cols = sensor.get("rows", 8), sensor.get("cols", 32)
        shape = {"usb": (480, 640, 3), "tactile": (rows, cols, 3), "gopro": (720, 1280, 3)}[sensor["kind"]]
        image = compressed_message(np.full(shape, 100, np.uint8), BASE, sensor["name"])
        pressure = image_message(np.full((rows, cols), 0.25, np.float32), BASE, sensor["name"], "32FC1")
        result[sensor["name"]] = image, pressure
    return result


def simulate(config, duration=4.0, recorder=None, missing=None, rates=None, arrival_jitter=.004,
             drop_every=None, missing_interval=(1, 1.5)):
    """Five measured native rates with phases and deterministic arrival jitter."""
    rates = rates or [15.6, 24.2, 49.6, 47.1, 28.0]
    fixtures = fixture_messages(config)
    events = []
    rng = random.Random(717)
    for sensor, rate, phase in zip(config["sensors"], rates, [0, .006, .011, .004, .017]):
        for index in range(int(duration * rate)):
            if drop_every and sensor["name"] in drop_every and index and index % drop_every[sensor["name"]] == 0:
                continue
            captured = phase + index / rate
            if captured > duration:
                break
            if missing and sensor["name"] == missing and missing_interval[0] < captured < missing_interval[1]:
                continue
            stamp = BASE + round(captured * 1e9)
            for pressure in ([True] if not has_image(config, sensor) else [False, True] if sensor["kind"] == "tactile" else [False]):
                events.append((captured + rng.uniform(0, arrival_jitter), sensor["name"], stamp, pressure))
    events.sort()
    now = [0.0]
    bundles = []
    emitted_at = []
    def publish(message):
        bundles.append(deserialize_message(serialize_message(message), type(message)))
        emitted_at.append(now[0])
    receiver = SyncReceiver(config, publish, recorder, clock=lambda: now[0],
                            wall_clock=lambda: BASE + round(now[0] * 1e9))
    receiver.emitted_at = emitted_at
    cursor = 0
    for tick in range(int((duration + .2) * 200)):
        now[0] = tick / 200
        while cursor < len(events) and events[cursor][0] <= now[0]:
            _, name, stamp, pressure = events[cursor]
            message = copy.deepcopy(fixtures[name][int(pressure)])
            set_header(message, stamp, name)
            kind = Image if pressure else CompressedImage
            receiver.receive(name, deserialize_message(serialize_message(message), kind), pressure)
            cursor += 1
        receiver.tick()
    return receiver, bundles, now[0]


def test_actual_ros_message_filters_perform_both_stages():
    receiver, _, _ = simulate(legacy_config(), duration=.5)
    assert type(receiver.matcher.sync) is ApproximateTimeSynchronizer
    assert len(receiver.matcher.exact) == 2
    assert all(type(f) is TimeSynchronizer for f in receiver.matcher.exact.values())


def test_native_rates_produce_15hz_bundles_without_reuse_with_original_stamps():
    config = legacy_config()
    receiver, bundles, now = simulate(config)
    assert 56 <= len(bundles) <= 61
    audit = BundleAudit(config)
    for bundle, arrived in zip(bundles, receiver.emitted_at):
        audit.receive(bundle, arrived)
    report = audit.snapshot(now, check_age=False)
    assert report["passed"], report
    assert report["skew_max_ms"] <= 40
    assert report["timing"]["source_hz"] == pytest.approx(15, abs=.5)
    assert receiver.matcher.thinned > 0
    assert np.max(np.diff(receiver.emitted_at)) <= .075
    for name in receiver.names:
        stamps = [stamp_ns(next(m for m in b.images if m.header.frame_id == name)) for b in bundles]
        assert all(a < b for a, b in zip(stamps, stamps[1:]))
    assert any(len({stamp_ns(m) for m in b.images}) > 1 for b in bundles)


def test_sensor_dropout_stops_complete_bundles_and_recovers_without_reuse():
    config = legacy_config()
    receiver, bundles, now = simulate(config, missing="tactile_1")
    assert receiver.matcher.empty_ticks > 0
    assert len(bundles) < 55
    audit = BundleAudit(config)
    for bundle in bundles:
        audit.receive(bundle, (stamp_ns(bundle) - BASE) / 1e9)
    result = audit.snapshot(now, check_age=False)
    assert not result["passed"] and not result["no_long_bundle_gaps"]
    assert result["invalid"] == 0  # A missing sensor never generates a partial/reused bundle.
    assert stamp_ns(bundles[-1]) > BASE + 3_000_000_000


def test_strict_skew_rejects_unmatchable_inputs_and_memory_is_bounded():
    config = legacy_config()
    config["sync"]["max_skew_ms"] = .01
    receiver, bundles, _ = simulate(config, duration=1)
    assert not bundles and receiver.matcher.unmatched > 0
    matcher = MessageFilterMatcher(config["sensors"], sync_options(config),
                                   clock=lambda: 0, wall_clock=lambda: BASE)
    image = fixture_messages(config)[receiver.names[0]][0]
    for i in range(1000):
        frame = copy.deepcopy(image)
        set_header(frame, BASE + i, receiver.names[0])
        matcher.add(receiver.names[0], frame, 0)
    assert matcher.overflow == 1000 - config["sync"]["queue_size"]
    assert matcher.poll(100) == []
    assert all(not b for b in matcher.sync.queues)


def test_tactile_image_pressure_requires_exact_stamp_and_duplicate_is_rejected():
    config = legacy_config()
    receiver = SyncReceiver(config, lambda m: None, clock=lambda: 0, wall_clock=lambda: BASE)
    image, pressure = fixture_messages(config)["tactile_0"]
    receiver.receive("tactile_0", image)
    set_header(pressure, BASE + 1, "tactile_0")
    receiver.receive("tactile_0", pressure, True)
    tactile_queue = receiver.matcher.sync.queues[receiver.names.index("tactile_0")]
    assert not tactile_queue
    set_header(image, BASE + 1, "tactile_0")
    receiver.receive("tactile_0", image)
    receiver.receive("tactile_0", image)
    assert len(tactile_queue) == 1
    assert receiver.stats["/sensors/tactile_0/image_raw/compressed"].duplicates == 1


@pytest.mark.parametrize("change", [
    {"target_hz": 0}, {"reference": "missing"}, {"max_skew_ms": float("nan")},
    {"max_bundle_age_ms": 20}, {"queue_size": 1}, {"stale_ms": 50}, {"unknown": 3},
])
def test_sync_configuration_rejects_invalid_or_unbounded_values(change):
    config = legacy_config()
    config["sync"].update(change)
    with pytest.raises(ValueError):
        sync_options(config)


def test_real_mcap_records_all_raw_topics_and_bundles_then_replays_and_audits(tmp_path):
    import rosbag2_py
    config = legacy_config()
    path = tmp_path / "recording"
    writer = BagWriter(path, topics_for(config))
    try:
        _, bundles, _ = simulate(config, recorder=writer)
    finally:
        writer.close()
    assert (path / "metadata.yaml").exists()
    assert len(list(path.glob("*.mcap"))) == 1
    assert writer.written > len(bundles) * 8
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    counts = {}
    while reader.has_next():
        topic, _, _ = reader.read_next()
        counts[topic] = counts.get(topic, 0) + 1
    reader.close()
    assert counts["/sensors/bundle"] == len(bundles)
    assert len(counts) == 8  # Seven raw topics plus bundles; report timer not used here.
    result = audit_bag(path, config)
    assert result["passed"], result
    assert result["timing"]["frames"] == len(bundles)
    with pytest.raises(FileExistsError):
        BagWriter(path, topics_for(config))


def test_bag_queue_limit_is_explicit_failure_not_silent_drop(tmp_path):
    writer = BagWriter(tmp_path / "limited", {"/test": "std_msgs/msg/String"}, max_bytes=4)
    try:
        with pytest.raises(BufferError):
            writer.submit("/test", b"more than four bytes", BASE)
    finally:
        writer.close()


def test_receiver_audit_rejects_reused_frames_and_wrong_skew_metadata():
    config = legacy_config()
    _, bundles, _ = simulate(config, duration=.5)
    audit = BundleAudit(config)
    audit.receive(bundles[0], 0)
    reused = copy.deepcopy(bundles[0])
    reused.sequence += 1
    audit.receive(reused, .1)
    assert audit.invalid == 1 and "Reused" in audit.errors[-1]
    broken = copy.deepcopy(bundles[1])
    broken.span_ns += 1
    audit.receive(broken, .2)
    assert audit.invalid == 2 and "span metadata" in audit.errors[-1]


def test_audit_detects_network_arrival_stall_even_with_perfect_source_stamps():
    config = legacy_config()
    _, bundles, _ = simulate(config)
    audit = BundleAudit(config)
    for index, bundle in enumerate(bundles):
        arrival = (stamp_ns(bundle) - BASE) / 1e9 + (0 if index < 30 else .5)
        audit.receive(bundle, arrival)
    report = audit.snapshot(arrival)
    assert report["rate_within_10_percent"]
    assert not report["no_long_arrival_gaps"] and not report["passed"]
