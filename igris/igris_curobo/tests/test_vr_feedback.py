"""Feedback is output-angle FK in robot coordinates; guide follows a free base."""
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from igris_ik.assets import load_default_pose
from igris_ik.gui.vr_feedback import FeedbackGeometry, VrFeedback, pose_matrix, simulator_guide


def test_feedback_rejects_occupied_port_before_accepting_frames():
    import zmq
    occupied = zmq.Context.instance().socket(zmq.PUB)
    port = occupied.bind_to_random_port('tcp://127.0.0.1')
    endpoint = f'tcp://127.0.0.1:{port}'
    feedback = None
    try:
        with pytest.raises(RuntimeError, match=f'VR feedback.*{port}'):
            feedback = VrFeedback(endpoint)
    finally:
        if feedback is not None:
            feedback.close()
        occupied.close(0)
    # A refused startup must leave no socket or worker blocking a later restart.
    feedback = VrFeedback(endpoint)
    feedback.close()


def test_feedback_fk_offsets_and_moving_base_guide(tmp_path):
    geometry = FeedbackGeometry()
    q = load_default_pose().q_sdk
    offsets = np.zeros(31); offsets[15] = .02
    state = SimpleNamespace(q=q, joint_offsets=offsets, t_wall=123., joint_offsets_t_wall=123.)
    packet = geometry.packet(state, q, q, dict(mode='ARMED', last_trip='clutch'), None, None, {})
    actual = geometry.fk(q + offsets)
    motor = geometry.fk(q)
    assert packet['actual'] == actual
    assert np.linalg.norm(np.array(actual['left']['position']) - motor['left']['position']) > .001
    assert packet['requested'] == {} and packet['version'] == 1
    assert np.isfinite(packet['clearance']['margin_m'])
    json.dumps(packet, allow_nan=False)
    path = tmp_path / 'physics.bin'
    qpos = [1, 2, 0, 1, 0, 0, 0, 1.4, 2.2, .9, 1, 0, 0, 0]
    row = np.r_[123., 5., qpos, np.zeros(7)]
    path.write_bytes(struct.pack('ii', 14, 0) + row.tobytes() + b'partial')
    spec = dict(physics_path=str(path), nq_nv=[14, 0], base_qposadr=0, box_qposadr=7,
                size=[.15] * 3, poses_in_box={'left': dict(position=[0, .1, 0], wxyz=[1, 0, 0, 0])})
    guide = simulator_guide(spec)
    np.testing.assert_allclose(guide['box']['position'], [.4, .2, .9])
    np.testing.assert_allclose(guide['poses']['left']['position'], [.4, .3, .9])
    np.testing.assert_allclose(pose_matrix(guide['box'])[:3, :3], np.eye(3))


def test_latest_feedback_worker_publishes_and_records_without_control(tmp_path):
    import socket
    import time
    import zmq
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        endpoint = f'tcp://127.0.0.1:{probe.getsockname()[1]}'
    sub = zmq.Context.instance().socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b'')
    sub.connect(endpoint)
    q = load_default_pose().q_sdk
    state = SimpleNamespace(q=q, joint_offsets=None, t_wall=time.time(), joint_offsets_t_wall=None)
    monitor = SimpleNamespace(visual_feedback_state=lambda: (state, q, q, dict(mode='ARMED', last_trip='clutch')))
    path = tmp_path / 'feedback.jsonl'
    feedback = VrFeedback(endpoint, log_path=path)
    try:
        for _ in range(20):
            feedback.submit(monitor, None, None, dict(state='WAITING_FOR_CLUTCH', reasons=[]))
            if sub.poll(100):
                break
        else:
            raise AssertionError('No visualization packet received')
        packet = sub.recv_json()
        assert packet['mode'] == 'ARMED' and packet['requested'] == {}
    finally:
        feedback.close()
        sub.close(0)
    assert json.loads(path.read_text().splitlines()[0])['joints'] == packet['joints']
