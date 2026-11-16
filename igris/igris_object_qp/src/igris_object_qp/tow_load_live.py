"""Opt-in, observation-only TOW3 load logging. Never returns a control target."""

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

from .tow_load_shadow import COUPLED_INDICES, ExploratoryBand, assess_increment, finite


SCHEMA = 'igris-tow-load-live'
ASSESSED_AXES = (17, 24)


def _at(values, index):
    return values[index] if isinstance(values, (list, tuple)) and len(values) > index else None


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _normal(record):
    context = record.get('context') or {}
    return (context.get('source') == 'send_handover_target'
            and context.get('source_mode') == 'TOW3'
            and context.get('normal_tow3') is True
            and context.get('input_fresh') is True and context.get('status') == 'TRACKING'
            and record.get('active_mode') == record.get('robot_mode')
            and record.get('active_mode') in ('LOW', 'WALK_LOW'))


def assess_record(record, previous, band, max_state_age_s):
    """Pure per-published-interval review; previous is actual, never proposed.

    All arm axes are labelled, but only shoulder yaw 17/24 can be assessed.
    Missing statuses exclude an interval; no guessed PJS effort transform.
    """
    command = record['command']
    raw = record.get('raw_state') or {}
    joints = {s['index']: s for s in raw.get('joint_states', [])}
    motors = {s['index']: s for s in raw.get('motor_states', [])}
    results = {}
    for axis in range(15, 29):
        reason = None
        joint, motor = joints.get(axis, {}), motors.get(axis, {})
        if axis in COUPLED_INDICES:
            reason = 'coupled_pjs_unassessed'
        elif axis not in ASSESSED_AXES:
            reason = 'outside_initial_shoulder_yaw_scope'
        elif not record.get('publication', {}).get('success'):
            reason = 'publication_failed'
        elif not _normal(record):
            reason = 'non_normal_tow3_or_unknown_source'
        elif axis not in record.get('owned_axes', []):
            reason = 'ownership_unknown_or_unowned'
        elif record.get('active_mode') == 'LOW' and record.get('other_writer') is not False:
            reason = 'ownership_unknown_or_other_writer'
        elif previous is None:
            reason = 'no_previous_published_reference'
        elif record['sequence'] != previous['sequence'] + 1:
            reason = 'observation_gap'
        elif not previous.get('publication', {}).get('success') or not _normal(previous):
            reason = 'source_transition_or_failed_previous_publication'
        elif axis not in previous.get('owned_axes', []):
            reason = 'ownership_transition'
        elif previous.get('active_mode') == 'LOW' and previous.get('other_writer') is not False:
            reason = 'previous_ownership_unknown_or_other_writer'
        elif record.get('active_mode') != previous.get('active_mode'):
            reason = 'source_transition'
        elif any(_at(command.get(k), axis) != _at(previous['command'].get(k), axis)
                 for k in ('kp', 'kd', 'dq', 'tau')):
            reason = 'command_terms_changed'
        elif command.get('kinematic_modes') != previous['command'].get('kinematic_modes'):
            reason = 'kinematic_modes_changed'
        elif (not isinstance(command.get('kinematic_modes'), list)
              or len(command['kinematic_modes']) != 5
              or any(type(v) is not int or v not in (0, 1) for v in command['kinematic_modes'])):
            reason = 'kinematic_modes_missing'
        elif not all(finite(_at(command.get(k), axis)) for k in ('q', 'kp', 'kd', 'dq', 'tau')):
            reason = 'missing_command_terms'
        elif raw.get('source') != 'raw_dds_lowstate' or raw.get('capture_error'):
            reason = 'raw_state_missing_or_capture_error'
        elif joint.get('status_bits') != 0 or motor.get('status_bits') != 0:
            reason = 'status_unknown_or_nonzero'
        prior = None if previous is None else _at(previous['command'].get('q'), axis)
        result = assess_increment(
            prior, _at(command.get('q'), axis), joint.get('q'), joint.get('tau_est'),
            _at(command.get('kp'), axis), band=band,
            state_age_s=raw.get('age_at_prepublication_s'), max_state_age_s=max_state_age_s,
            axis_index=axis, coupling='serial_provisional', mode='tow3', invalid_reason=reason)
        results[str(axis)] = asdict(result)
    return results


class LiveLoadObserver:
    """Single-publisher bounded try-lock queue; only the worker touches disk.

    Enqueue never waits for queue space or its lock. Contention/full/closed losses
    are explicit. This is best-effort Python instrumentation, not hard real time.
    """

    def __init__(self, path, *, capacity=256, band=None, max_state_age_s=None):
        if type(capacity) is not int or not 1 <= capacity <= 65536:
            raise ValueError('capacity must be in 1..65536')
        if band is not None and (not isinstance(band, ExploratoryBand)
                or not finite(max_state_age_s) or max_state_age_s <= 0):
            raise ValueError('assessment needs an explicit band and positive freshness cutoff')
        self.path = Path(path)
        self.capacity, self.band, self.max_state_age_s = capacity, band, max_state_age_s
        self._queue, self._lock = deque(), threading.Lock()
        self._closing = False
        self.health = dict(enqueued=0, written=0, dropped_full=0, dropped_contention=0,
                           dropped_closed=0, assessment_errors=0, io_errors=0,
                           core_observer_errors=0, closed=False, worker_done=False,
                           last_error=None)
        self._thread = threading.Thread(target=self._run, name='tow-load-shadow', daemon=True)
        self._thread.start()

    def __call__(self, record):
        if self._closing:
            self.health['dropped_closed'] += 1
            return False
        if not self._lock.acquire(blocking=False):
            self.health['dropped_contention'] += 1
            return False
        try:
            if len(self._queue) >= self.capacity:
                self.health['dropped_full'] += 1
                return False
            self._queue.append(record)
            self.health['enqueued'] += 1
            return True
        finally:
            self._lock.release()

    def close(self, *, timeout=0., core_errors=0):
        self.health['core_observer_errors'] = core_errors
        self._closing = True
        if timeout:
            self._thread.join(timeout)
        return dict(self.health, pending=len(self._queue), worker_alive=self._thread.is_alive())

    def _write(self, output, kind, **data):
        output.write(json.dumps(_clean(dict(schema=SCHEMA, schema_version=1,
            record_type=kind, **data)), allow_nan=False) + '\n')

    def _run(self):
        previous = None
        try:
            # Exclusive creation; never overwrite a researcher recording.
            with self.path.open('x') as output:
                pure_path = Path(__file__).with_name('tow_load_shadow.py')
                self._write(output, 'metadata', units=dict(q='rad', dq='rad/s', tau='Nm'),
                    pure_shadow_sha256=hashlib.sha256(pure_path.read_bytes()).hexdigest(),
                    assessed_axes=list(ASSESSED_AXES), queue_capacity=self.capacity,
                    exploratory_band=None if self.band is None else asdict(self.band),
                    max_state_age_s=self.max_state_age_s,
                    command_semantics='exact final Motion command supplied to backend.publish; before DDS float32 serialization',
                    assessment_semantics='exploratory scalar proxy; no safe torque threshold or command authority')
                while True:
                    with self._lock:
                        record = self._queue.popleft() if self._queue else None
                    if record is None:
                        if self._closing:
                            break
                        time.sleep(.01)
                        continue
                    if self.band is not None:
                        try:
                            record['assessment'] = assess_record(record, previous, self.band, self.max_state_age_s)
                        except Exception as exc:
                            self.health['assessment_errors'] += 1
                            self.health['last_error'] = type(exc).__name__ + ': ' + str(exc)
                            record['assessment_error'] = self.health['last_error']
                    previous = record
                    self._write(output, 'publication', **record)
                    self.health['written'] += 1
                    self._write(output, 'health', health=dict(self.health, pending=len(self._queue)))
                    output.flush()
                self.health['closed'] = True
                self._write(output, 'health', health=dict(self.health, pending=0))
        except Exception as exc:
            self.health['io_errors'] += 1
            self.health['closed'] = False
            self.health['last_error'] = type(exc).__name__ + ': ' + str(exc)
            # Worker-only diagnostic when the output itself cannot record errors.
            print('TOW3 load observer: ' + self.health['last_error'], file=sys.stderr)
        finally:
            self.health['worker_done'] = True


@contextmanager
def observe_from_environment(motion):
    """Default OFF. Configure only a future operator start; never hot-load."""
    path = os.environ.get('IGRIS_TOW_LOAD_LOG')
    sink = None
    if path:
        try:
            onset, full = os.environ.get('IGRIS_TOW_LOAD_ONSET_NM'), os.environ.get('IGRIS_TOW_LOAD_FULL_NM')
            age = os.environ.get('IGRIS_TOW_LOAD_MAX_AGE_S')
            band = None
            if any(value is not None for value in (onset, full, age)):
                if any(value is None for value in (onset, full, age)):
                    raise ValueError('assessment requires ONSET_NM, FULL_NM and MAX_AGE_S together')
                band = ExploratoryBand(float(onset), float(full))
            if not callable(getattr(motion, 'set_load_observer', None)):
                raise RuntimeError('core does not support load observation')
            if getattr(motion, '_load_observer', None) is not None:
                raise RuntimeError('a load observer is already attached')
            sink = LiveLoadObserver(path, capacity=int(os.environ.get('IGRIS_TOW_LOAD_QUEUE', '256')),
                band=band, max_state_age_s=None if age is None else float(age))
            motion.load_observation_health = sink.health
            motion.set_load_observer(sink)
        except Exception as exc:
            motion.load_observation_setup_error = type(exc).__name__ + ': ' + str(exc)
            print('TOW3 load observer disabled: ' + motion.load_observation_setup_error, file=sys.stderr)
    try:
        yield sink
    finally:
        if sink is not None:
            try:
                motion.set_load_observer(None)
                motion._load_observation_context = None
                sink.close(core_errors=motion.load_observation_errors)
            except Exception:
                sink.health['core_observer_errors'] += 1
