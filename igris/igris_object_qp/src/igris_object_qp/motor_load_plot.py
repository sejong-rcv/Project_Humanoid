"""Read-only, display-rate motor-load history for the Viser monitor panel."""
from collections import deque
import math
import time

import numpy as np

from .motor_torque_reference import motor_load_ratio


CHART_SPECS = (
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

_SIDE_COLORS = {
    'L': ('#2563eb', '#0891b2', '#7c3aed'),
    'R': ('#dc2626', '#ea580c', '#db2777'),
}
_MOTOR_IDS = tuple(dict.fromkeys(
    motor_id for _, traces in CHART_SPECS for _, motor_id in traces
))


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _at(values, index):
    if not isinstance(values, (list, tuple)) or index >= len(values):
        return None
    value = values[index]
    return value if _finite(value) else None


def _fresh(packet):
    if not isinstance(packet, dict) or not isinstance(packet.get('lowstate'), dict):
        return False
    lowstate = packet['lowstate']
    age = lowstate.get('ages_s', {}).get('lowstate')
    ipc_age = packet.get('ipc_age_s')
    return all(_finite(value) and 0 <= value <= 1 for value in (age, ipc_age))


def _received_count(packet):
    if not isinstance(packet, dict) or not isinstance(packet.get('lowstate'), dict):
        return None
    stats = packet['lowstate'].get('receive_stats')
    if not isinstance(stats, dict):
        return None
    value = stats.get('received_count')
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


_MISSING = object()


def _sample_stamp(packet):
    """Estimate DDS receipt time; legacy snapshots without age use IPC time."""
    if not isinstance(packet, dict) or not isinstance(packet.get('lowstate'), dict):
        return None
    ipc_stamp = packet.get('at')
    if not _finite(ipc_stamp) or ipc_stamp < 0:
        return None
    snapshot_ages = packet['lowstate'].get('snapshot_ages_s', _MISSING)
    if snapshot_ages is _MISSING:
        return float(ipc_stamp)  # Legacy monitor packets did not expose snapshot age.
    if not isinstance(snapshot_ages, dict):
        return None
    snapshot_age = snapshot_ages.get('lowstate', _MISSING)
    if snapshot_age is _MISSING:
        return float(ipc_stamp)  # Legacy field set without a LowState age.
    if not _finite(snapshot_age) or snapshot_age < 0:
        return None
    stamp = ipc_stamp - snapshot_age
    return float(stamp) if stamp >= 0 else None


class MotorLoadHistory:
    """Thirty seconds of actual monitor samples plus bounded NaN gap markers."""

    def __init__(self, *, horizon_s=30., gap_s=.3, max_points=320):
        self.horizon_s = float(horizon_s)
        self.gap_s = float(gap_s)
        self.max_points = int(max_points)
        self.points = deque()
        self._last_count = None
        self._last_stamp = None
        self._last_sample_stamp = None
        self._gap_active = False
        self.reset_count = 0

    def _clear_for_regression(self):
        self.points.clear()
        self._last_stamp = None
        self._last_sample_stamp = None
        self._gap_active = False
        self.reset_count += 1

    def _append_gap(self, stamp):
        if self._gap_active or not _finite(stamp):
            return False
        if self.points and stamp <= self.points[-1][0]:
            return False
        self.points.append((float(stamp), (math.nan,) * len(_MOTOR_IDS)))
        self._gap_active = True
        return True

    def _prune(self, now):
        changed = False
        cutoff = now - self.horizon_s
        while self.points and self.points[0][0] < cutoff:
            self.points.popleft()
            changed = True
        while len(self.points) > self.max_points:
            self.points.popleft()
            changed = True
        return changed

    def update(self, packet, *, now=None):
        """Ingest at most one monitor snapshot; return whether stored data changed."""
        now = time.monotonic() if now is None else float(now)
        if not _finite(now):
            raise ValueError('now must be finite')
        changed = self._prune(now)

        if not isinstance(packet, dict):
            changed |= self._append_gap(now)
            self._prune(now)
            return changed

        ipc_stamp = packet.get('at')
        stamp = _sample_stamp(packet)
        count = _received_count(packet)
        if count is not None and self._last_count is not None and count < self._last_count:
            self._clear_for_regression()
            changed = True

        if count is not None:
            duplicate = count == self._last_count
            self._last_count = count
        else:
            duplicate = _finite(stamp) and stamp == self._last_stamp

        if duplicate:
            if self._last_sample_stamp is not None and now - self._last_sample_stamp > self.gap_s:
                changed |= self._append_gap(self._last_sample_stamp + self.gap_s)
            self._prune(now)
            return changed

        if not _finite(stamp) or stamp > now:
            gap_stamp = ipc_stamp if _finite(ipc_stamp) and 0 <= ipc_stamp <= now else now
            changed |= self._append_gap(gap_stamp)
            self._prune(now)
            return changed

        if self._last_stamp is not None and stamp < self._last_stamp:
            self._clear_for_regression()
            changed = True
        self._last_stamp = float(stamp)

        if not _fresh(packet):
            changed |= self._append_gap(stamp)
            self._prune(now)
            return changed

        if (self._last_sample_stamp is not None
                and stamp - self._last_sample_stamp > self.gap_s):
            changed |= self._append_gap((self._last_sample_stamp + stamp) / 2.)

        torque = packet['lowstate'].get('motor_tau_est')
        loads = tuple(
            math.nan if (ratio := motor_load_ratio(motor_id, _at(torque, motor_id))) is None
            else 100. * ratio
            for motor_id in _MOTOR_IDS
        )
        if not self.points or stamp > self.points[-1][0]:
            self.points.append((float(stamp), loads))
            changed = True
        self._last_sample_stamp = float(stamp)
        self._gap_active = all(math.isnan(value) for value in loads)
        changed |= self._prune(now)
        return changed

    def chart_data(self, chart_name, *, now=None):
        """Return native uPlot arrays with x expressed as recent seconds (-30..0)."""
        now = time.monotonic() if now is None else float(now)
        self._prune(now)
        traces = dict(CHART_SPECS)[chart_name]
        positions = [_MOTOR_IDS.index(motor_id) for _, motor_id in traces]
        x = np.asarray([stamp - now for stamp, _ in self.points], dtype=np.float64)
        ys = tuple(np.asarray([loads[position] for _, loads in self.points], dtype=np.float64)
                   for position in positions)
        reference = np.full(x.shape, 100., dtype=np.float64)
        return (x, *ys, reference)


def chart_options(chart_name):
    """Viser/uPlot configuration with fixed recent-time and zero-based load axes."""
    traces = dict(CHART_SPECS)[chart_name]
    series = [{'label': '최근 시간 [s]'}]
    side_counts = {'L': 0, 'R': 0}
    for label, _ in traces:
        side = label[0]
        color = _SIDE_COLORS[side][side_counts[side]]
        side_counts[side] += 1
        # Viser 1.1.1 serializes data as Float64Array: NaN cannot become the JS
        # null that uPlot needs to break a line, so dots keep missing samples empty.
        series.append(dict(label=label, scale='load', stroke=color,
                           width=0., spanGaps=False,
                           points={'show': True, 'size': 3., 'width': 1.,
                                   'stroke': color, 'fill': color}))
    series.append(dict(label='100% 참고선', scale='load', stroke='#64748b',
                       width=1., dash=(6., 6.), spanGaps=True, points={'show': False}))
    return dict(
        series=tuple(series),
        scales={'x': {'time': False, 'range': (-30., 0.)},
                'load': {'range': (0., None)}},
        axes=({'scale': 'x', 'label': '최근 시간 [s]'},
              {'scale': 'load', 'label': '모터 부하 [%]'}),
        legend={'show': True},
        height=220,
    )


class MotorLoadPlots:
    """Three native Viser uPlot handles fed at the panel's display cadence."""

    def __init__(self, gui):
        self.history = MotorLoadHistory()
        self.handles = {}
        self._last_update = -math.inf
        for chart_name, _ in CHART_SPECS:
            options = chart_options(chart_name)
            self.handles[chart_name] = gui.add_uplot(
                data=self.history.chart_data(chart_name, now=0.),
                title=f'{chart_name} motor load (%)',
                **options,
            )

    def update(self, packet, *, now=None):
        now = time.monotonic() if now is None else float(now)
        if now - self._last_update < .095:
            return False
        self.history.update(packet, now=now)
        for chart_name, handle in self.handles.items():
            handle.data = self.history.chart_data(chart_name, now=now)
        self._last_update = now
        return True
