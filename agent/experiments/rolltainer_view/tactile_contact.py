"""Conservative contact evidence, not object identity or physical task success."""
from collections import deque
import numpy as np


def features(x, calibration):
    usable = np.asarray(calibration['usable_channels'], bool)
    excess = np.maximum(x - np.asarray(calibration['baseline']), 0)[usable]
    threshold = np.asarray(calibration['channel_threshold'])[usable]
    return dict(active_fraction=float(np.mean(excess > threshold)),
                clipped_energy=float(np.minimum(excess, .25).mean()))


def calibrate(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[0] < 30 or x.shape[1] != 384 or not np.isfinite(x).all():
        raise ValueError('Need >=30 valid no-contact frames of 384 channels')
    baseline = np.median(x, axis=0)
    mad = 1.4826 * np.median(abs(x - baseline), axis=0)
    usable = (np.mean(x >= .98, axis=0) < .5) & (mad < .15)
    if usable.sum() < 192:
        raise ValueError('Too few usable channels in calibration')
    calibration = dict(baseline=baseline.tolist(), channel_threshold=np.maximum(.10, 6 * mad).tolist(),
                       usable_channels=usable.tolist(), median_window=3, on_dwell_s=.15,
                       off_dwell_s=.25, max_gap_s=.10)
    values = [features(row, calibration) for row in x]
    for metric, low_floor, high_floor in [('active_fraction', .10, .20), ('clipped_energy', .0125, .025)]:
        v = np.asarray([r[metric] for r in values])
        noise = float(np.quantile(v, .99))
        calibration[metric + '_off'] = max(low_floor, noise * 1.25)
        calibration[metric + '_on'] = max(high_floor, noise * 2)
    return calibration


class ContactObserver:
    def __init__(self, calibration):
        self.calibration = calibration
        self.history = deque(maxlen=calibration['median_window'])
        self.previous_time = None
        self.pending = self.pending_since = None
        self.last_confirmed = None

    def step(self, x, time_s):
        x = np.asarray(x, float)
        result = dict(state='UNKNOWN', event=None, active_fraction=None, clipped_energy=None,
                      candidate_since_s=None, confirmed_at_s=None)
        gap = self.previous_time is not None and (time_s <= self.previous_time or
                     time_s - self.previous_time > self.calibration['max_gap_s'])
        self.previous_time = time_s
        if gap or x.shape != (384,) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            self.history.clear()
            self.pending = self.pending_since = None
            return result
        self.history.append(x.copy())
        if len(self.history) < self.history.maxlen:
            return result
        evidence = features(np.median(np.stack(self.history), axis=0), self.calibration)
        result.update(evidence)
        high = all(evidence[k] >= self.calibration[k + '_on'] for k in evidence)
        low = all(evidence[k] <= self.calibration[k + '_off'] for k in evidence)
        candidate = 'ON' if high else 'OFF' if low else None
        if candidate is None:
            self.pending = self.pending_since = None
            result['state'] = 'UNCERTAIN'
            return result
        if self.pending != candidate:
            self.pending, self.pending_since = candidate, time_s
        result['candidate_since_s'] = self.pending_since
        duration = self.calibration['on_dwell_s' if candidate == 'ON' else 'off_dwell_s']
        if time_s - self.pending_since + 1e-8 < duration:
            result['state'] = 'PENDING_' + candidate
            return result
        result['state'] = candidate
        if self.last_confirmed != candidate:
            result['event'] = 'CONTACT_' + candidate
            result['confirmed_at_s'] = time_s
            self.last_confirmed = candidate
        return result


class BilateralObserver:
    def __init__(self):
        self.armed = False

    def step(self, left, right):
        event = None
        if left == right == 'ON':
            state = 'BILATERAL_CONTACT'
            if not self.armed:
                event = 'BILATERAL_CONTACT_CANDIDATE'
                self.armed = True
        elif left == right == 'OFF':
            state = 'BOTH_LOW'
            if self.armed:
                event = 'BILATERAL_RELEASE_CANDIDATE'
                self.armed = False
        elif self.armed and {left, right} == {'ON', 'OFF'}:
            state = 'PARTIAL_SEPARATION'
        elif 'UNKNOWN' in (left, right):
            state = 'UNKNOWN'
        else:
            state = 'UNCERTAIN'
        return dict(state=state, event=event, cycle_armed=self.armed)
