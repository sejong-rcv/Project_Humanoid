"""Command-free TOW3 demonstration capture; timestamps are host ingress time."""
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from igris_pyroki.constants import SDK_JOINT_NAMES


def validate(data):
    if data.get('schema') not in ('tow3-skill-v1', 'igris-ready-workflow-v1') or data.get('joint_names') != list(SDK_JOINT_NAMES):
        raise ValueError('Unsupported schema or joint order')
    rows = data['samples']
    if not rows:
        raise ValueError('Empty recording')
    ts = np.asarray([r['t_s'] for r in rows], float)
    q = np.asarray([r['q31'] for r in rows], float)
    if q.shape != (len(rows), 31) or not np.isfinite(q).all():
        raise ValueError('Invalid joint positions')
    if not np.isfinite(ts).all() or ts[0] != 0 or np.any(np.diff(ts) <= 0):
        raise ValueError('Invalid sample times')
    return data


def save_recording(directory, name, data):
    validate(data)
    if not re.fullmatch(r'[\w-]{1,80}', name):
        raise ValueError('Name: 1–80 letters, numbers, underscore or hyphen')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + '.json')
    # Exclusive creation: never overwrite another demonstration.
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    return path


def load_recording(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema') == 'igris-ready-bimanual-sequence-v1':
        return adapt_aligned_ready(data)
    return validate(data)


def adapt_aligned_ready(data):
    """Normalize q14 for the existing workflow, without calling it TOW3 data."""
    from .ready_alignment import AlignedPlayback
    player = AlignedPlayback(data)
    rows = []
    discontinuous = False
    for i, row in enumerate(data['samples']):
        q = player.reference.copy()
        q[15:29] = player.q[i]
        rows.append(dict(t_s=row['t_s'], q31=q.tolist()))
        if i+1 < len(player.times):
            for side, interpolate in enumerate(player.masks[i]):
                arm = slice(side*7, (side+1)*7)
                if not interpolate and not np.array_equal(player.q[i, arm], player.q[i+1, arm]):
                    discontinuous = True
    result = dict(data, schema='igris-ready-workflow-v1',
        source_schema=data['schema'], source_joint_names=data['joint_names'],
        joint_names=list(SDK_JOINT_NAMES), joint_indices=list(range(31)),
        controlled_joint_indices=list(range(15, 29)), samples=rows,
        source='Aligned measured LowState arms; non-arm coordinates are display context only',
        interpolation='linear', trajectory_validated=False)
    if discontinuous:
        result['ready_execution_error'] = (
            'READY contains a discontinuous receive gap; trim/re-record the gap. '
            'Use replay_ready_sequence.py to inspect it without bridging missing data.')
    return validate(result)


def lock_waist(q, home_q):
    result = np.asarray(q, float).copy()
    result[:3] = np.asarray(home_q, float)[:3]
    return result


def prepend_home(data, home_q, duration_s, rate_hz=100):
    """Prefix a synthetic rest-to-rest transition; keep raw demonstration intact."""
    validate(data)
    home = np.asarray(home_q, float)
    if home.shape != (31,) or not np.isfinite(home).all():
        raise ValueError('Home requires 31 finite joint positions')
    if not np.isfinite(duration_s) or duration_s <= 0 or not 1 <= rate_hz <= 1000:
        raise ValueError('Invalid transition duration/rate')
    target = np.asarray(data['samples'][0]['q31'], float)
    count = max(1, int(np.ceil(duration_s * rate_hz)))
    prefix = []
    for i in range(count):
        u = i/count
        blend = 10*u**3 - 15*u**4 + 6*u**5
        prefix.append(dict(t_s=float(u*duration_s), q31=(home+blend*(target-home)).tolist(),
                           segment='home_transition', received_ns=None, sequence=None,
                           axes=None, buttons=None))
    raw = [dict(row, t_s=row['t_s']+duration_s, segment='tow3') for row in data['samples']]
    result = dict(data, samples=prefix+raw, raw_samples=data['samples'],
                  home_transition=dict(q31=home.tolist(), duration_s=duration_s,
                       interpolation='quintic rest-to-rest', home_verified=False),
                  source='Synthetic Home transition + raw TOW3 (not robot feedback)')
    return validate(result)


class Capture:
    def __init__(self, gap_s=0.5, max_s=600):
        self.lock = threading.RLock()
        self.latest = None
        self.active = False
        self.rows = []
        self.reason = 'Idle'
        self.gap_s, self.max_s = gap_s, max_s
        self.created = ''
        self.home_q = None
        self.transition_s = 3.
        self.waist_home = None

    def put(self, sample):
        with self.lock:
            if self.active:
                if self.rows and sample.received_ns <= self.rows[-1]['received_ns']:
                    self.stop('Non-monotonic input')
                elif self.rows and (sample.received_ns-self.rows[-1]['received_ns'])/1e9 > self.gap_s:
                    self.stop('Input gap')
                else:
                    first = self.rows[0]['received_ns'] if self.rows else sample.received_ns
                    self.rows.append(dict(t_s=(sample.received_ns-first)/1e9,
                        received_ns=int(sample.received_ns), sequence=int(sample.sequence),
                        q31=np.asarray(sample.q31).tolist(), axes=np.asarray(sample.axes).tolist(),
                        buttons=list(sample.buttons)))
                    if self.rows[-1]['t_s'] >= self.max_s:
                        self.stop('Duration limit')
            self.latest = sample

    def start(self, *, home_q=None, transition_s=3., waist_home=None):
        with self.lock:
            if self.active:
                raise ValueError('Already recording')
            if self.rows:
                raise ValueError('Save or discard previous recording first')
            if self.latest is None or (time.monotonic_ns()-self.latest.received_ns)/1e9 > self.gap_s:
                raise ValueError('Fresh TOW3 input required')
            if home_q is not None:
                home_q = np.asarray(home_q, float)
                if home_q.shape != (31,) or not np.isfinite(home_q).all():
                    raise ValueError('Invalid Home joint configuration')
                if not np.isfinite(transition_s) or not 0.1 <= transition_s <= 30:
                    raise ValueError('Transition duration must be 0.1–30 s')
            self.home_q = None if home_q is None else home_q.copy()
            self.waist_home = None if waist_home is None else np.asarray(waist_home, float).copy()
            self.transition_s = float(transition_s)
            self.active = True
            self.created = datetime.now(timezone.utc).isoformat()
            self.reason = 'Recording'

    def stop(self, reason='Stopped'):
        with self.lock:
            self.active = False
            self.reason = reason

    def check_stale(self):
        with self.lock:
            if self.active and (time.monotonic_ns()-self.latest.received_ns)/1e9 > self.gap_s:
                self.stop('Input lost; stopped')

    def export(self):
        with self.lock:
            if self.active:
                raise ValueError('Stop before saving')
            data = validate(dict(schema='tow3-skill-v1', source='TOW3 MasterArmState (not robot feedback)',
                time_basis='host monotonic ingress; relative seconds', created_utc=self.created,
                joint_names=list(SDK_JOINT_NAMES), units='rad', stop_reason=self.reason,
                collision_validated=False, samples=list(self.rows)))
            if self.waist_home is not None:
                data['samples'] = [dict(row, q31=lock_waist(row['q31'],self.waist_home).tolist()) for row in self.rows]
                data['waist_lock'] = dict(indices=[0,1,2], q_rad=self.waist_home[:3].tolist())
            result = data if self.home_q is None else prepend_home(data, self.home_q, self.transition_s)
            result['raw_samples'] = list(self.rows)
            return result

    def discard(self):
        with self.lock:
            if self.active:
                raise ValueError('Stop before clearing')
            self.rows = []
            self.reason = 'Idle'
