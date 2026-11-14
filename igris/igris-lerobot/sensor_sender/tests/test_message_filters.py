"""Exercise the installed ROS filters, original headers and real CDR/MCAP payloads."""

import copy
import json

import numpy as np
import pytest
from std_msgs.msg import String

from sensor_bag import BagWriter
from sensor_bundle_check import BundleAudit, audit_bag
from sensor_dds import DEFAULT_CONFIG, load_config, set_header
from sensor_sync import SyncReceiver, topics_for
from sensor_sync_core import PeriodicGate, TimingStats, stamp_ns
from test_sensor_sync import BASE, fixture_messages, legacy_config, simulate


def receiver_fixture():
    config = legacy_config()
    now, sent = [0.0], []
    receiver = SyncReceiver(config, sent.append, clock=lambda: now[0],
                            wall_clock=lambda: BASE + round(now[0] * 1e9))
    return config, now, sent, receiver


def deliver_set(config, receiver, at):
    for sensor in config["sensors"]:
        image, pressure = fixture_messages(config)[sensor["name"]]
        set_header(image, BASE + round(at * 1e9), sensor["name"])
        receiver.receive(sensor["name"], image)
        if sensor["kind"] == "tactile":
            set_header(pressure, stamp_ns(image), sensor["name"])
            receiver.receive(sensor["name"], pressure, True)


@pytest.mark.parametrize("rates", [[15.6, 24.2, 49.6, 47.1, 28], [24.5, 24, 49.4, 47.2, 28]])
def test_jittered_fresh_inputs_are_paced_with_no_bursts_or_reuse(rates):
    config = legacy_config()
    receiver, bundles, now = simulate(config, duration=5, rates=rates, arrival_jitter=.02)
    gaps = np.diff(receiver.emitted_at)
    assert 70 <= len(bundles) <= 77
    assert gaps.min() >= .060
    assert gaps.max() <= .075
    assert receiver.matcher.snapshot()["oldest_sample_age_max_ms"] <= 200
    audit = BundleAudit(config)
    for bundle, arrived in zip(bundles, receiver.emitted_at):
        audit.receive(bundle, arrived)
    assert audit.snapshot(now, check_age=False)["passed"]


def test_camera_input_gaps_around_80ms_are_absorbed_without_replaying_old_frames():
    config = legacy_config()
    receiver, bundles, now = simulate(config, duration=5, rates=[24.5, 24, 49.4, 47.2, 28],
                                      arrival_jitter=.02, drop_every={"usb_camera_0": 11, "usb_camera_1": 7})
    assert receiver.stats["/sensors/usb_camera_1/image_raw/compressed"].snapshot(now)["period_max_ms"] >= 80
    assert len(bundles) >= 70
    assert np.max(np.diff(receiver.emitted_at)) <= .075
    audit = BundleAudit(config)
    for bundle, arrived in zip(bundles, receiver.emitted_at):
        audit.receive(bundle, arrived)
    assert audit.snapshot(now, check_age=False)["passed"]


def test_late_transport_and_future_clock_data_do_not_become_fresh_on_arrival():
    config, now, sent, receiver = receiver_fixture()
    now[0] = 1
    deliver_set(config, receiver, .5)
    deliver_set(config, receiver, 2)
    receiver.tick()
    assert not sent and receiver.matcher.matched == 0
    assert all(n > 0 for n in receiver.stale_source.values())
    deliver_set(config, receiver, 1)
    # The previously received future timestamps are rejected before the input
    # monotonicity tracker, so recovery requires no process restart.
    now[0] = 1.1
    receiver.tick()
    assert len(sent) == 1


def test_completed_queue_expires_and_timer_stall_does_not_catch_up_in_burst():
    config, now, sent, receiver = receiver_fixture()
    deliver_set(config, receiver, 0)
    now[0] = .25
    receiver.tick()
    assert not sent
    deliver_set(config, receiver, .25)
    now[0] = .30
    receiver.tick()
    receiver.tick()
    assert len(sent) == 1
    assert stamp_ns(sent[0]) == BASE + 250_000_000
    assert receiver.matcher.timer_skips > 0
    now[0] = .4
    receiver.tick()
    assert len(sent) == 1  # No repeat-last frame policy.


def test_pressure_only_dropout_prevents_sets_and_expired_exact_pairs_are_removed():
    config, now, sent, receiver = receiver_fixture()
    for sensor in config["sensors"]:
        image, _ = fixture_messages(config)[sensor["name"]]
        receiver.receive(sensor["name"], image)
    now[0] = .3
    receiver.tick()
    assert not sent and receiver.matcher.unpaired_evicted == 2
    assert all(not q for exact in receiver.matcher.exact.values() for q in exact.queues)
    deliver_set(config, receiver, .3)
    now[0] = .39
    receiver.tick()
    assert len(sent) == 1


def test_periodic_gate_preserves_30hz_phase_despite_5ms_executor_quantization():
    gate = PeriodicGate(30)
    legacy_last = -1
    new_count = legacy_count = 0
    for tick in range(2000):
        now = tick / 200
        if gate.due(now):
            gate.advance(now)
            new_count += 1
        if now - legacy_last >= 1 / 30:
            legacy_last = now
            legacy_count += 1
    assert new_count == 300
    assert legacy_count <= 286
    assert gate.advance(20) > 200
    assert not gate.due(20)  # Missed slots are never replayed.


def test_current_rate_and_health_do_not_hide_a_stall_behind_lifetime_average():
    stats = TimingStats()
    for i in range(1500):
        stats.add(BASE + round(i / 15 * 1e9), i / 15)
    report = stats.snapshot(120)
    assert report["received_hz"] == report["source_hz"] == 0
    assert report["lifetime_received_hz"] == pytest.approx(15)
    config, now, sent, receiver = receiver_fixture()
    deliver_set(config, receiver, 0)
    now[0] = 12
    data = receiver.snapshot()
    assert not data["healthy"] and len(data["missing_fresh_sources"]) == 5


def test_default_bundle_only_mcap_round_trip_without_duplicate_raw_storage(tmp_path):
    import rosbag2_py
    config = legacy_config()
    path = tmp_path / "bundle_only"
    writer = BagWriter(path, topics_for(config, bundle_only=True))
    try:
        receiver, bundles, _ = simulate(config, duration=3, recorder=writer)
        receiver.receive_capture_status(String(data=json.dumps({"sensors": {}})))
    finally:
        writer.close()
    assert writer.written == len(bundles) + 1
    assert audit_bag(path, config)["passed"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    names = {t.name for t in reader.get_all_topics_and_types()}
    reader.close()
    assert names == {"/sensors/bundle", "/sensors/capture_status", "/sensors/sync_status"}


def test_metadata_rate_audit_checks_reuse_even_when_jpeg_decode_is_disabled(monkeypatch):
    config = legacy_config()
    receiver, bundles, now = simulate(config)
    monkeypatch.setattr("sensor_bundle_check.cv2.imdecode", lambda *args: pytest.fail("Unexpected JPEG decode"))
    audit = BundleAudit(config, decode_images=False)
    for bundle, arrived in zip(bundles, receiver.emitted_at):
        audit.receive(bundle, arrived)
    assert audit.snapshot(now, check_age=False)["passed"]
    reused = copy.deepcopy(bundles[-1]); reused.sequence += 1
    audit.receive(reused, now)
    assert audit.invalid == 1
