import math
import numpy as np
import pytest

from igris_pyroki.geometry import Pose
from tests.test_box_skills import setup


def api():
    from igris_pyroki import right_hand_teleop
    return right_hand_teleop


def test_lock_relative_translation_and_rotation_about_box_center():
    m = api()
    hand = Pose([2, 3, 4], [1, 0, 0, 0])
    box = Pose([.4, 0, .5], [1, 0, 0, 0])
    mapping = m.RightHandObjectMapping(hand, box, translation_scale=.5)
    same = mapping.target(hand)
    np.testing.assert_allclose(same.position, [.4, 0, .5])
    goal = mapping.target(Pose([2.2, 3, 4], [math.sqrt(.5), 0, math.sqrt(.5), 0]))
    np.testing.assert_allclose(goal.position, [.5, 0, .5])
    np.testing.assert_allclose(goal.wxyz, [math.sqrt(.5), 0, math.sqrt(.5), 0])


def test_axis_alignment_rotates_translation_and_rotation_in_same_frame():
    m = api()
    origin = Pose([0, 0, 0], [1, 0, 0, 0])
    mapping = m.RightHandObjectMapping(origin, origin, translation_scale=1,
                                      axes_wxyz=[math.sqrt(.5), 0, 0, math.sqrt(.5)])
    target = mapping.target(Pose([.1, 0, 0], [math.sqrt(.5), math.sqrt(.5), 0, 0]))
    np.testing.assert_allclose(target.position, [0, .1, 0], atol=1e-9)
    np.testing.assert_allclose(target.wxyz, [math.sqrt(.5), 0, math.sqrt(.5), 0], atol=1e-9)


def test_mailbox_keeps_only_latest_and_rejects_reordered_packets():
    m = api()
    mailbox = m.LatestHandInput()
    p = Pose([0, 0, 0], [1, 0, 0, 0])
    for i in range(100):
        assert mailbox.put(m.HandInput('test', i, 1., pose=p))
    assert mailbox.latest().sequence == 99
    assert not mailbox.put(m.HandInput('test', 20, 1., pose=p))
    assert mailbox.latest().sequence == 99


def make_preview(setup, clock):
    m = api()
    ik, q, session = setup
    session.capture_grasp(q, operator_confirmed=True)
    return m.RightHandPreview(session, clock=clock), session, ik


def test_nearby_target_is_checked_and_waist_legs_remain_fixed(setup):
    m = api()
    preview, session, ik = make_preview(setup, lambda: 1.)
    q0 = session.configuration.q_sdk.copy()
    hand = Pose([0, 0, 0], [1, 0, 0, 0])
    preview.capture(m.HandInput('test', 0, 1., pose=hand))
    result = preview.step(m.HandInput('test', 1, 1., pose=hand.translated([.01, 0, 0])))
    assert result.accepted, result.reasons
    assert 0 < session.object_pose.position[0] - .4 <= .0051
    np.testing.assert_array_equal(session.configuration.q_sdk[:15], q0[:15])
    ik.collide = True
    before = session.configuration.q_sdk.copy()
    result = preview.step(m.HandInput('test', 2, 1., pose=hand.translated([.02, 0, 0])))
    assert not result.accepted
    assert 'self_collision_path' in result.reasons
    np.testing.assert_array_equal(session.configuration.q_sdk, before)


def test_late_result_and_unlock_during_solve_never_advance_preview(setup):
    m = api()
    now = [1.]
    preview, session, ik = make_preview(setup, lambda: now[0])
    hand = Pose([0, 0, 0], [1, 0, 0, 0])
    sample = m.HandInput('test', 0, 1., pose=hand)
    preview.capture(sample)
    before = session.configuration.q_sdk.copy()
    solve = ik.solve
    def late(*args):
        now[0] += .11
        return solve(*args)
    ik.solve = late
    result = preview.step(m.HandInput('test', 1, 1., pose=hand.translated([.01, 0, 0])))
    assert not result.accepted
    assert 'solve_deadline' in result.reasons
    np.testing.assert_array_equal(session.configuration.q_sdk, before)
    preview.capture(m.HandInput('test', 2, now[0], pose=hand))
    def unlock(*args):
        preview.release()
        return solve(*args)
    ik.solve = unlock
    result = preview.step(m.HandInput('test', 3, now[0], pose=hand.translated([.01, 0, 0])))
    assert not result.accepted
    np.testing.assert_array_equal(session.configuration.q_sdk, before)


def test_timeout_and_source_change_require_explicit_recapture(setup):
    m = api()
    now = [1.]
    preview, session, ik = make_preview(setup, lambda: now[0])
    hand = Pose([0, 0, 0], [1, 0, 0, 0])
    preview.capture(m.HandInput('test', 0, 1., pose=hand))
    now[0] = 1.3
    assert 'input_stale' in preview.step(m.HandInput('test', 1, 1., pose=hand)).reasons
    assert not preview.step(m.HandInput('test', 2, 1.3, pose=hand)).accepted
    preview.capture(m.HandInput('test', 3, 1.3, pose=hand))
    assert 'source_changed' in preview.step(m.HandInput('other', 0, 1.3, pose=hand)).reasons


def test_decode_requires_only_right_arm_and_uses_local_monotonic_timestamp():
    m = api()
    import json
    raw = dict(version=1, source='tow3:test', sequence=10, sent_at=1., right_q=[0.]*7)
    sample = m.decode_hand_packet(json.dumps(raw), received_at=1.01)
    assert sample.right_q == (0.,)*7
    assert sample.sent_at == 1.
    raw['right_q'][0] = float('nan')
    with pytest.raises(ValueError):
        m.decode_hand_packet(json.dumps(raw), received_at=1.01)
