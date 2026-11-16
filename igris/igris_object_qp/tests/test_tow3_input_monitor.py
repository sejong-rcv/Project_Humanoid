import numpy as np

from igris_object_qp.tow3_input_monitor import tow3_input_view


def test_raw_waist_and_bilateral_arm_values_are_shown_in_rad_and_degrees():
    q = np.zeros(31)
    q[0:3] = [.1, -.2, .3]
    q[15:29] = np.linspace(-.7, .6, 14)
    view = tow3_input_view(q, 1_000_000_000, [.4, 0, 0, 0, 0, 0],
                           now_ns=1_020_000_000, sequence=42)

    assert view['status'] == 'LIVE · 수신 20 ms 전 | seq=42 · 원본 DDS joint_state'
    assert '| waist_yaw | +0.1000 | +5.7 |' in view['waist']
    assert '| waist_roll | -0.2000 | -11.5 |' in view['waist']
    assert '| waist_pitch | +0.3000 | +17.2 |' in view['waist']
    assert '| l_shoulder_pitch | -0.7000 | -40.1 |' in view['left']
    assert '| r_wrist_pitch | +0.6000 | +34.4 |' in view['right']
    assert 'axis[0] = +0.400' in view['yaw_stick']


def test_stale_sample_is_explicit_but_retains_last_known_values():
    q = np.zeros(31)
    q[1] = .12
    view = tow3_input_view(q, 1_000_000_000, now_ns=1_700_000_000)
    assert view['status'].startswith('STALE')
    assert '| waist_roll | +0.1200 | +6.9 |' in view['waist']


def test_missing_or_invalid_sample_shows_no_fabricated_joint_values():
    view = tow3_input_view([0.] * 30, 1_000_000_000, now_ns=1_010_000_000)
    assert '유효하지 않은 샘플' in view['status']
    assert '| waist_roll | N/A | N/A |' in view['waist']
    assert '| l_shoulder_pitch | N/A | N/A |' in view['left']
