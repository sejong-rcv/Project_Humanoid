"""Exercise the deployed profile through real matching and CDR, without devices."""
import copy

from rclpy.serialization import deserialize_message, serialize_message

from sensor_dds import DEFAULT_CONFIG, load_config, set_header
from sensor_sync import SyncReceiver
from sensor_sync_core import stamp_ns
from test_sensor_sync import BASE, fixture_messages


def receiver_fixture():
    config = load_config(DEFAULT_CONFIG)
    fixtures = fixture_messages(config)
    now, sent = [0.1], []
    receiver = SyncReceiver(
        config,
        lambda message: sent.append(deserialize_message(serialize_message(message), type(message))),
        clock=lambda: now[0],
        wall_clock=lambda: BASE + round(now[0] * 1e9),
    )

    def deliver(at, missing=None):
        now[0] = at
        for sensor in config["sensors"]:
            name = sensor["name"]
            if name == missing:
                continue
            pressure = sensor["kind"] == "tactile"
            message = copy.deepcopy(fixtures[name][int(pressure)])
            # Measured USB 1 read completion precedes the matching GoPro by 90 ms.
            stamp = BASE + round(at * 1e9) - (90_000_000 if name == "usb_camera_1" else 0)
            set_header(message, stamp, name)
            receiver.receive(name, message, pressure)

    return now, sent, receiver, deliver


def test_first_complete_bundle_does_not_wait_for_a_startup_backlog():
    now, sent, receiver, deliver = receiver_fixture()
    deliver(0.1)
    now[0] = 0.102
    receiver.tick()
    assert len(sent) == 1
    assert stamp_ns(sent[0]) == BASE + 100_000_000


def test_burst_emits_only_latest_complete_bundle_with_original_headers():
    now, sent, receiver, deliver = receiver_fixture()
    deliver(0.1)
    now[0] = 0.301
    receiver.tick()
    assert len(sent) == 1
    for at in (0.31, 0.33, 0.35, 0.36):
        deliver(at)
    now[0] = 0.37
    receiver.tick()
    assert len(sent) == 2
    latest = sent[-1]
    assert stamp_ns(latest) == BASE + 360_000_000
    assert stamp_ns(latest.images[1]) == BASE + 270_000_000
    assert latest.span_ns == 90_000_000
    assert receiver.matcher.snapshot()["skew_max_ms"] == 0
    assert latest.sequence == 2
    # Empty ticks cannot replay any of the discarded or already published sets.
    now[0] = 0.44
    receiver.tick()
    assert len(sent) == 2


def test_stall_drops_expired_bundle_and_requires_all_five_sources_to_recover():
    now, sent, receiver, deliver = receiver_fixture()
    deliver(0.1)
    now[0] = 0.6
    receiver.tick()
    assert not sent
    deliver(0.61, missing="gopro")
    now[0] = 0.7
    receiver.tick()
    assert not sent
    deliver(0.8)
    now[0] = 0.81
    receiver.tick()
    assert len(sent) == 1
    assert stamp_ns(sent[0]) == BASE + 800_000_000
    now[0] = 0.9
    receiver.tick()
    assert len(sent) == 1
