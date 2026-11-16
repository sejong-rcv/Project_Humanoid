"""Measured single-arm READY sequences. No robot command transport."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid

from .ready_pose_capture import ARM_INDICES, PoseReader

SCHEMA = 'igris-ready-arm-sequence-v1'


def validate(data):
    from igris_core import URDF_JOINT_NAMES
    side = data.get('side')
    if data.get('schema') != SCHEMA or side not in ARM_INDICES:
        raise ValueError('Expected a measured READY sequence, not a single pose snapshot')
    indices = list(ARM_INDICES[side])
    if data.get('joint_indices') != indices or data.get('joint_names') != [URDF_JOINT_NAMES[i] for i in indices]:
        raise ValueError('Invalid joint order')
    if data.get('coordinate_space') != 'joint' or data.get('position_unit') != 'rad':
        raise ValueError('Expected joint-space radians')
    gap = data.get('max_gap_s')
    if not isinstance(gap, (int, float)) or not math.isfinite(gap) or gap <= 0:
        raise ValueError('Invalid gap threshold')
    def finite_vector(v, n):
        return isinstance(v, list) and len(v) == n and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)
    if not finite_vector(data.get('reference_q31'), 31):
        raise ValueError('Invalid visualization reference')
    rows = data.get('samples', [])
    if len(rows) < 2:
        raise ValueError('At least two samples required')
    previous = -1.
    for k, row in enumerate(rows):
        t = row.get('t_s')
        if not isinstance(t, (int, float)) or not math.isfinite(t) or t <= previous or (k == 0 and t != 0):
            raise ValueError('Sample times must start at zero and strictly increase')
        if not finite_vector(row.get('q'), 7) or not finite_vector(row.get('dq'), 7):
            raise ValueError('Invalid measured arm sample')
        previous = t
    return data


class Recorder:
    def __init__(self, side, rate_hz=100., max_gap_s=.25, max_duration_s=600.):
        if side not in ARM_INDICES:
            raise ValueError('Select left or right')
        if not math.isfinite(rate_hz) or not 1 <= rate_hz <= 500:
            raise ValueError('rate_hz must be 1..500')
        if not math.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError('max_gap_s must be positive')
        if not math.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError('max_duration_s must be positive')
        self.side, self.period = side, 1./rate_hz
        self.max_gap_s, self.max_duration_s = max_gap_s, max_duration_s
        self.lock = threading.RLock()
        self.active = False
        self.data = None
        self.first = self.last_rx = self.last_saved = None

    def start(self, state, *, namespace, domain):
        from igris_core import URDF_JOINT_NAMES
        if state is None or not 0 <= state.get('ages_s', {}).get('lowstate', math.inf) <= self.max_gap_s:
            raise ValueError('Fresh LowState required before recording')
        with self.lock:
            if self.active or self.data is not None:
                raise ValueError('Save the previous recording first')
            self._valid_state(state)
            indices = list(ARM_INDICES[self.side])
            self.first = self.last_rx = self.last_saved = None
            self.data = dict(schema=SCHEMA, side=self.side,
                created_utc=datetime.now(timezone.utc).isoformat(),
                source=dict(topic=f'{namespace}/rt/lowstate', domain=domain),
                coordinate_space='joint', position_unit='rad', velocity_unit='rad/s',
                time_basis='host LowState receipt monotonic time',
                requested_rate_hz=1./self.period, max_gap_s=self.max_gap_s,
                joint_indices=indices, joint_names=[URDF_JOINT_NAMES[i] for i in indices],
                reference_q31=list(state['joint_q']), samples=[], gaps=[], invalid_samples=0,
                trajectory_validated=False,
                note='Raw measured single-arm sequence. Other joints are frozen at the first '
                     'sample for visualization only. No synthetic HOME prefix, filtering, '
                     'collision validation, or robot replay authorization.')
            self.active = True
            self.feed(state)

    @staticmethod
    def _valid_state(state):
        stamp = state.get('received_monotonic_s')
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            raise ValueError('Invalid receipt timestamp')
        for key in ('joint_q', 'joint_dq'):
            v = state.get(key, [])
            if len(v) != 31 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
                raise ValueError(f'Invalid {key}')

    def feed(self, state):
        with self.lock:
            if not self.active:
                return
            try:
                self._valid_state(state)
            except (ValueError, TypeError):
                self.data['invalid_samples'] += 1
                return
            stamp = state['received_monotonic_s']
            if self.last_rx is not None and stamp <= self.last_rx:
                return  # No duplicate samples or synthetic replay of stale data.
            if self.first is None:
                self.first = stamp
            if self.last_rx is not None and stamp-self.last_rx > self.max_gap_s:
                self.data['gaps'].append(dict(start_s=self.last_rx-self.first,
                                             end_s=stamp-self.first))
            self.last_rx = stamp
            if stamp-self.first > self.max_duration_s:
                self.active = False
                self.data['stop_reason'] = 'maximum duration reached'
                return
            if self.last_saved is not None and stamp-self.last_saved < self.period-1e-9:
                return
            indices = ARM_INDICES[self.side]
            self.data['samples'].append(dict(t_s=stamp-self.first,
                received_monotonic_s=stamp, source_header=state.get('source_header'),
                q=[state['joint_q'][i] for i in indices],
                dq=[state['joint_dq'][i] for i in indices]))
            self.last_saved = stamp

    def save(self, output, reason='operator stopped', *, now=None):
        with self.lock:
            self.active = False
            if self.data is None:
                raise ValueError('No recording')
            self.data.setdefault('stop_reason', reason)
            data = validate(self.data)
            data['duration_s'] = data['samples'][-1]['t_s']
            data['sample_count'] = len(data['samples'])
            # Do not pad a stale tail with copies of the last received sample.
            now = time.monotonic() if now is None else now
            data['last_receive_age_at_stop_s'] = max(0., now-self.last_rx)
            data['quality'] = 'gaps_or_invalid_samples' if (
                data['gaps'] or data['invalid_samples'] or
                data['last_receive_age_at_stop_s'] > self.max_gap_s) else 'recorded'
            directory = Path(output)/self.side
            directory.mkdir(parents=True, exist_ok=True)
            path = directory/f"ready_{self.side}_sequence_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.json"
            with path.open('x') as f:
                json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            self.data = None
            return path


class SequenceReader(PoseReader):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def put(self, message):
        super().put(message)
        self.recorder.feed(self.snapshot())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', required=True, choices=tuple(ARM_INDICES))
    parser.add_argument('--dds-xml', type=Path, default=Path('config/preview_tow3_ig17.xml'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/ready_sequences'))
    parser.add_argument('--domain', type=int, default=0)
    parser.add_argument('--namespace', default='igris_c_IG17')
    parser.add_argument('--rate-hz', type=float, default=100.)
    parser.add_argument('--once', action='store_true', help='Exit after saving one recording (pipeline)')
    args = parser.parse_args(argv)
    recorder = Recorder(args.side, args.rate_hz)
    reader = SequenceReader(recorder)
    with tempfile.TemporaryDirectory(prefix='ready-sequence-dds-') as tmp:
        xml = Path(tmp)/'dds.xml'
        shutil.copyfile(args.dds_xml.resolve(strict=True), xml)
        os.environ['CYCLONEDDS_URI'] = 'file://'+str(xml)
        try:
            reader.start(args.domain, args.namespace)
            print(f'READ ONLY | {args.side} | 연속 녹화 최대 {args.rate_hz:g} Hz | 최대 600초')
            print('Enter: 시작 → 손으로 조작 → Enter: 종료 및 저장. q/Ctrl+C: 저장 후 종료.')
            print('Torque·모드·로봇 명령은 전송하지 않습니다. 시작 자세부터 먼저 맞춰주세요.')
            while True:
                cmd = input('Enter=시작/저장, q=종료 > ').strip().lower()
                if cmd == 'q': break
                if cmd: continue
                if reader.error: raise RuntimeError(reader.error)
                try:
                    if recorder.data is None:
                        recorder.start(reader.snapshot(), namespace=args.namespace, domain=args.domain)
                        print('RECORDING — 움직임을 연속 저장 중입니다.', flush=True)
                    else:
                        print(f'SAVED {recorder.save(args.output)}', flush=True)
                        if args.once: break
                except ValueError as exc:
                    print(f'NOT SAVED/STARTED: {exc}', flush=True)
        except (KeyboardInterrupt, EOFError):
            print('\nStopping recorder.', flush=True)
        finally:
            reader.close()
            if recorder.data is not None:
                try: print(f'SAVED (종료 시 보존) {recorder.save(args.output, "recorder exited")}', flush=True)
                except ValueError as exc: print(f'NOT SAVED: {exc}', flush=True)


if __name__ == '__main__':
    main()
