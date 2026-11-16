import copy
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from message_filters import ApproximateTimeSynchronizer
from five_sensor_msgs.msg import CameraTactileBundle

import sensor_dds
from sensor_bag import BagWriter
from sensor_bundle_check import BundleAudit, audit_bag
from sensor_dds import DEFAULT_CONFIG, image_message, load_config, set_header
from sensor_dds_web import MonitorStore, make_node
from sensor_sources import CaptureWorker, TactileSource
from sensor_sync import topics_for
from sensor_sync_core import stamp_ns
from test_sensor_sync import simulate


def test_compact_bundle_uses_five_original_timestamps_and_no_tactile_jpeg():
    config = load_config(DEFAULT_CONFIG)
    assert config['publish_tactile_images'] is False
    receiver, bundles, now = simulate(config)
    assert type(receiver.matcher.sync) is ApproximateTimeSynchronizer
    assert not receiver.matcher.exact  # Each tactile source is already one numeric message.
    assert 56 <= len(bundles) <= 61
    audit = BundleAudit(config)
    for bundle, arrival in zip(bundles, receiver.emitted_at):
        assert isinstance(bundle, CameraTactileBundle)
        assert [i.header.frame_id for i in bundle.images] == ['usb_camera_0', 'usb_camera_1', 'gopro']
        assert [i.header.frame_id for i in bundle.pressures] == ['tactile_0', 'tactile_1']
        messages = [*bundle.images, *bundle.pressures]
        stamps = [stamp_ns(m) for m in messages]
        assert bundle.span_ns == max(stamps)-min(stamps)
        aligned = [stamp_ns(m) + round(config["sync"].get("time_offsets_ms", {}).get(m.header.frame_id, 0)*1e6)
                   for m in messages]
        assert max(aligned)-min(aligned) <= round(config["sync"]["max_skew_ms"]*1e6)
        audit.receive(bundle, arrival)
    assert audit.snapshot(now, check_age=False)['passed']
    assert not any('tactile' in topic and 'compressed' in topic for topic in topics_for(config))
    # Reusing a tactile array must fail even when all JPEGs and sequence are new.
    corrupt = copy.deepcopy(bundles[-1])
    corrupt.pressures[0] = copy.deepcopy(bundles[-2].pressures[0])
    checker = BundleAudit(config)
    checker.receive(bundles[-2], now-1)
    checker.receive(corrupt, now)
    assert checker.invalid == 1


def test_missing_pressure_stops_compact_sets_and_recovers():
    config = load_config(DEFAULT_CONFIG)
    receiver, bundles, now = simulate(config, missing='tactile_1')
    assert receiver.matcher.empty_ticks > 0 and len(bundles) < 60
    audit = BundleAudit(config)
    for bundle, at in zip(bundles, receiver.emitted_at):
        audit.receive(bundle, at)
    assert audit.invalid == 0
    assert not audit.snapshot(now, check_age=False)['passed']


def test_buffer_absorbs_measured_300ms_gopro_outage_with_bounded_age():
    config = load_config(DEFAULT_CONFIG)
    # Legacy buffered profile remains supported; the live profile favors latency.
    config['sync'].update(startup_buffer_ms=200., ready_queue_size=5, max_bundle_age_ms=400.,
                          max_skew_ms=40.)
    receiver, bundles, now = simulate(config, duration=5, missing='gopro',
                                      missing_interval=(1,1.3), rates=[25,25,49,47,30])
    # Fresh frames only: the same audit rejects any reused stamp in any of five sources.
    audit = BundleAudit(config)
    for bundle, at in zip(bundles,receiver.emitted_at):
        audit.receive(bundle, at)
    report = audit.snapshot(now,check_age=False)
    assert report['invalid'] == 0 and report['sequence_gaps'] == 0
    assert report['receive_rate_within_10_percent'] and report['no_long_arrival_gaps']
    # Original acquisition gaps remain visible; pacing must not manufacture timestamps.
    assert not report['no_long_bundle_gaps']
    assert np.max(np.diff(receiver.emitted_at)) <= .075
    assert receiver.matcher.snapshot()['oldest_sample_age_max_ms'] <= 400


def test_optional_short_buffer_drops_outage_instead_of_replaying_old_frames():
    config = load_config(DEFAULT_CONFIG)
    config['sync'].update(startup_buffer_ms=40., ready_queue_size=2, max_bundle_age_ms=160.,
                          max_skew_ms=30.)
    receiver, bundles, now = simulate(config, duration=5, missing='gopro',
                                      missing_interval=(1, 1.3), rates=[25, 25, 49, 47, 30])
    audit = BundleAudit(config)
    for bundle, at in zip(bundles, receiver.emitted_at):
        assert bundle.reference_sensor == 'gopro'
        assert stamp_ns(bundle) == stamp_ns(bundle.images[2])
        audit.receive(bundle, at)
    report = audit.snapshot(now, check_age=False)
    assert report['invalid'] == 0 and report['sequence_gaps'] == 0
    assert not report['no_long_arrival_gaps']
    assert receiver.matcher.snapshot()['oldest_sample_age_max_ms'] <= 160
    assert report['skew_max_ms'] <= 30


def test_compact_mcap_is_real_cdr_and_auditable(tmp_path):
    config = load_config(DEFAULT_CONFIG)
    writer = BagWriter(tmp_path/'bag', topics_for(config))
    try:
        _, bundles, _ = simulate(config, recorder=writer)
    finally:
        writer.close()
    result = audit_bag(tmp_path/'bag', config)
    assert result['passed'] and result['timing']['frames'] == len(bundles)


def test_capture_publishes_only_three_jpegs_and_two_numeric_arrays(monkeypatch):
    import rclpy.node
    sent = {}

    class Node:
        def __init__(self, name): pass
        def create_publisher(self, kind, topic, qos):
            sent[topic] = []
            return Mock(publish=sent[topic].append)
        def get_logger(self): return Mock()
        def create_timer(self, *args): pass

    monkeypatch.setattr(rclpy.node, 'Node', Node)
    monkeypatch.setattr(CaptureWorker, 'start', lambda s: None)
    config = load_config(DEFAULT_CONFIG)
    config['publish_raw'] = True
    node = sensor_dds.make_node(config)
    for sensor, worker in zip(config['sensors'], node.workers):
        tactile = sensor['kind'] == 'tactile'
        frame = None if tactile else np.zeros((480,640,3),np.uint8)
        pressure = np.full((sensor['rows'],sensor['cols']),.25,np.float32) if tactile else None
        worker.latest = time.time_ns(),frame,pressure,time.monotonic()
        if tactile:
            assert worker.config['render_heatmap'] is False
    node.publish_latest()
    assert len(sent) == 9  # 3 JPEG + 3 optional raw camera + 2 pressure + status.
    assert all(not ('tactile' in name and 'image_raw' in name) for name in sent)
    assert len(sent['/sensors/tactile_0/pressure']) == 1
    assert not any(node.publish_errors)


def test_numeric_tactile_source_never_renders_a_colormap(monkeypatch):
    source = TactileSource({'name':'tactile_0','render_heatmap':False})
    source.device = Mock(in_waiting=1, read=Mock(return_value=b'x'))
    source.parser.feed = Mock(return_value=[(np.ones((12,32)),np.ones(12))])
    pressure = np.full((12,32),.2,np.float32)
    source.processor.baseline = np.zeros((12,32))
    source.processor.process = Mock(return_value=(pressure, pressure))
    monkeypatch.setattr(cv2,'applyColorMap',lambda *a: pytest.fail('Sender rendered a tactile image'))
    frame,values = source.read()
    assert frame is None and np.shares_memory(values, pressure)
    np.testing.assert_array_equal(values, pressure)


def test_web_renders_numeric_pressure_once_per_fresh_stamp_and_expires():
    config = load_config(DEFAULT_CONFIG)
    now = [0.]
    store = MonitorStore(config,0,stale_after=.5,clock=lambda:now[0])
    store.set_receiver(True)
    shape = (config['sensors'][2]['rows'], config['sensors'][2]['cols'])
    pressure = image_message(np.full(shape,.5,np.float32),100,'tactile_0','32FC1')
    store.receive_pressure('tactile_0',pressure)
    stream = store.streams['tactile_0']
    np.testing.assert_allclose(stream['visual'], .1)
    before = stream['jpeg']
    store.receive_pressure('tactile_0',pressure)
    assert stream['jpeg'] == before and stream['stats'].frames == 1
    set_header(pressure,101,'tactile_0')
    store.receive_pressure('tactile_0',pressure)
    np.testing.assert_allclose(stream['visual'], .18)
    assert cv2.imdecode(np.frombuffer(stream['jpeg'],np.uint8),cv2.IMREAD_COLOR).shape == (*shape,3)
    assert store.frame('tactile_0')[0] == 200
    now[0] = 1
    assert store.frame('tactile_0')[0] == 503


def test_compact_web_has_no_tactile_jpeg_subscription(monkeypatch):
    import rclpy.node
    topics = []
    node = Mock()
    node.create_subscription.side_effect = lambda kind,topic,*a:topics.append(topic)
    monkeypatch.setattr(rclpy.node,'Node',lambda _:node)
    make_node(MonitorStore(load_config(DEFAULT_CONFIG),0))
    assert len(topics) == 6
    assert '/sensors/tactile_0/pressure' in topics
    assert not any('tactile' in t and 'compressed' in t for t in topics)


def test_compact_sync_periodic_status_handles_numeric_only_tactile(monkeypatch, tmp_path):
    import rclpy.node
    import message_filters
    from sensor_sync import make_node as sync_node
    timers = []
    node = Mock()
    node.create_timer.side_effect = lambda period, callback:timers.append((period,callback))
    monkeypatch.setattr(rclpy.node, 'Node', lambda _:node)
    monkeypatch.setattr(message_filters, 'Subscriber', lambda *a,**kw:Mock())
    report = tmp_path/'timing.json'
    sync_node(load_config(DEFAULT_CONFIG),report_path=report)
    # Execute the real five-second callback, including console status formatting.
    for period,callback in timers:
        if period == 5:
            callback()
    assert report.is_file()
