from copy import deepcopy
import math

import numpy as np
import pytest

from igris_object_qp.motor_load_plot import (
    CHART_SPECS, MotorLoadHistory, MotorLoadPlots, chart_options,
)


def packet(at=10., count=1, *, age=.02, ipc_age=.01, snapshot_age=0., torque=None):
    return dict(
        kind='READ_ONLY', at=at, ipc_age_s=ipc_age,
        lowstate=dict(
            ages_s={'lowstate': age},
            snapshot_ages_s={'lowstate': snapshot_age},
            receive_stats={'received_count': count},
            motor_tau_est=[0.] * 31 if torque is None else torque,
        ),
    )


def test_physical_motor_mapping_excludes_joint_space_wrist_aliases():
    assert CHART_SPECS == (
        ('Shoulder', (
            ('L Pitch', 15), ('L Roll', 16), ('L Yaw', 17),
            ('R Pitch', 22), ('R Roll', 23), ('R Yaw', 24),
        )),
        ('Elbow', (('L Pitch', 18), ('R Pitch', 25))),
        ('Wrist', (
            ('L Yaw', 19), ('L Front', 20), ('L Back', 21),
            ('R Yaw', 26), ('R Front', 27), ('R Back', 28),
        )),
    )


def test_absolute_torque_percent_uses_60_and_8_nm_and_keeps_125_percent():
    torque = [0.] * 31
    torque[15] = -75.       # shoulder: |-75| / 60
    torque[18] = 30.        # elbow: 30 / 60
    torque[19:22] = [-10., 4., 8.]  # wrist: each physical motor / 8
    history = MotorLoadHistory()
    history.update(packet(torque=torque), now=10.)
    shoulder = history.chart_data('Shoulder', now=10.)
    elbow = history.chart_data('Elbow', now=10.)
    wrist = history.chart_data('Wrist', now=10.)
    assert shoulder[1][0] == 125.
    assert elbow[1][0] == 50.
    assert [values[0] for values in wrist[1:4]] == [125., 50., 100.]
    assert chart_options('Shoulder')['scales']['load']['range'] == (0., None)


def test_received_count_deduplicates_new_ipc_snapshots_and_then_marks_gap():
    history = MotorLoadHistory()
    assert history.update(packet(at=10., count=7), now=10.)
    assert not history.update(packet(at=10.1, count=7), now=10.1)
    assert len(history.points) == 1
    assert history.update(packet(at=10.31, count=7), now=10.31)
    assert len(history.points) == 2
    assert all(math.isnan(value) for value in history.points[-1][1])
    assert not history.update(packet(at=10.4, count=7), now=10.4)


def test_snapshot_age_moves_plotted_sample_from_ipc_time_to_dds_receive_time():
    history = MotorLoadHistory()
    history.update(packet(at=10., age=.27, snapshot_age=.25), now=10.1)
    assert history.points[0][0] == pytest.approx(9.75)
    assert history.chart_data('Elbow', now=10.1)[0][0] == pytest.approx(-.35)


def test_duplicate_count_with_advancing_snapshot_age_keeps_source_time_and_marks_delay_gap():
    history = MotorLoadHistory()
    history.update(packet(at=10., count=7, age=.06, snapshot_age=.05), now=10.)
    assert history.points[0][0] == pytest.approx(9.95)
    assert not history.update(
        packet(at=10.2, count=7, age=.26, snapshot_age=.25), now=10.2)
    assert len(history.points) == 1
    assert history.update(
        packet(at=10.31, count=7, age=.37, snapshot_age=.36), now=10.31)
    assert history.points[-1][0] == pytest.approx(10.25)
    assert all(math.isnan(value) for value in history.points[-1][1])


@pytest.mark.parametrize('bad_age', [None, float('nan'), float('inf'), -1., True, 'bad'])
def test_present_invalid_snapshot_age_is_unavailable_not_ipc_timed_load(bad_age):
    history = MotorLoadHistory()
    history.update(packet(snapshot_age=bad_age), now=10.)
    assert len(history.points) == 1
    assert history.points[0][0] == 10.
    assert all(math.isnan(value) for value in history.points[0][1])


def test_legacy_packet_without_snapshot_age_falls_back_to_ipc_snapshot_time():
    p = packet()
    del p['lowstate']['snapshot_ages_s']
    history = MotorLoadHistory()
    history.update(p, now=10.)
    assert history.points[0][0] == 10.
    assert not any(math.isnan(value) for value in history.points[0][1])


def test_missing_stale_and_per_motor_nonfinite_samples_break_without_zero_fill():
    history = MotorLoadHistory()
    history.update(packet(at=10., count=1), now=10.)
    history.update(None, now=10.1)
    assert all(math.isnan(value) for value in history.points[-1][1])

    history = MotorLoadHistory()
    history.update(packet(at=10., count=1), now=10.)
    history.update(packet(at=10.1, count=2, age=1.01), now=10.1)
    assert all(math.isnan(value) for value in history.points[-1][1])

    torque = [1.] * 31
    torque[15] = float('nan')
    torque[16] = float('inf')
    torque[17] = True
    history = MotorLoadHistory()
    history.update(packet(torque=torque), now=10.)
    shoulder = history.chart_data('Shoulder', now=10.)
    assert all(np.isnan(values[0]) for values in shoulder[1:4])
    assert shoulder[4][0] > 0


def test_long_gap_and_recovery_do_not_connect_lines():
    history = MotorLoadHistory()
    history.update(packet(at=10., count=1), now=10.)
    history.update(packet(at=10.4, count=2), now=10.4)
    data = history.chart_data('Elbow', now=10.4)
    assert data[0].tolist() == pytest.approx([-.4, -.2, 0.])
    assert math.isnan(data[1][1])
    assert data[1][0] == data[1][2] == 0.


def test_snapshot_adjusted_source_times_also_define_long_gap_interval():
    history = MotorLoadHistory()
    history.update(packet(at=10., count=1, age=.21, snapshot_age=.2), now=10.)
    history.update(packet(at=10.4, count=2, age=.11, snapshot_age=.1), now=10.4)
    data = history.chart_data('Elbow', now=10.4)
    assert data[0].tolist() == pytest.approx([-.6, -.35, -.1])
    assert math.isnan(data[1][1])


def test_received_count_or_timestamp_regression_clears_old_connection_history():
    history = MotorLoadHistory()
    history.update(packet(at=10., count=10), now=10.)
    history.update(packet(at=10.1, count=11), now=10.1)
    history.update(packet(at=10.2, count=1), now=10.2)
    assert history.reset_count == 1
    assert [point[0] for point in history.points] == [10.2]
    history.update(packet(at=9.9, count=2), now=10.3)
    assert history.reset_count == 2
    assert [point[0] for point in history.points] == [9.9]


def test_history_prunes_on_idle_and_stays_near_300_display_samples():
    history = MotorLoadHistory()
    for index in range(401):
        stamp = index / 10
        history.update(packet(at=stamp, count=index), now=stamp)
    assert len(history.points) <= 301
    assert min(point[0] for point in history.points) >= 10.
    history.update(None, now=71.)
    assert len(history.points) == 1
    assert history.points[0][0] == 71.


def test_ingest_does_not_mutate_monitor_packet():
    original = packet()
    before = deepcopy(original)
    MotorLoadHistory().update(original, now=10.)
    assert original == before


def test_missing_timestamp_is_gap_not_a_fabricated_load_sample():
    p = packet()
    del p['at']
    history = MotorLoadHistory()
    history.update(p, now=10.)
    assert len(history.points) == 1
    assert all(math.isnan(value) for value in history.points[0][1])


def test_inert_construction_creates_three_native_charts_with_expected_layout():
    class Gui:
        def __init__(self):
            self.calls = []

        def add_uplot(self, data, series, **options):
            handle = type('Handle', (), {})()
            handle.data = data
            self.calls.append((data, series, options, handle))
            return handle

    gui = Gui()
    plots = MotorLoadPlots(gui)
    assert len(gui.calls) == 3
    assert [call[2]['title'] for call in gui.calls] == [
        'Shoulder motor load (%)', 'Elbow motor load (%)', 'Wrist motor load (%)'
    ]
    assert [len(call[1]) - 2 for call in gui.calls] == [6, 2, 6]
    assert all(call[2]['scales']['x']['range'] == (-30., 0.) for call in gui.calls)
    assert all(call[2]['scales']['load']['range'][0] == 0. for call in gui.calls)
    assert all(call[1][-1]['dash'] == (6., 6.) for call in gui.calls)
    for _, series, _, _ in gui.calls:
        for motor_trace in series[1:-1]:
            assert motor_trace['width'] == 0.
            assert motor_trace['points']['show'] is True
            assert motor_trace['points']['size'] == 3.
        assert series[-1]['width'] == 1. and series[-1]['dash'] == (6., 6.)
    assert gui.calls[1][1][1]['stroke'] == '#2563eb'
    assert gui.calls[1][1][2]['stroke'] == '#dc2626'
    for _, series, _, _ in gui.calls:
        for motor in series[1:-1]:
            assert motor['points']['width'] > 0.  # uPlot uses point stroke for dot-only legend.
            assert motor['points']['stroke'] == motor['points']['fill'] == motor['stroke']
    assert plots.update(packet(), now=10.)
    assert not plots.update(packet(at=10.01, count=2), now=10.01)
    assert plots.update(packet(at=10.1, count=3), now=10.1)
