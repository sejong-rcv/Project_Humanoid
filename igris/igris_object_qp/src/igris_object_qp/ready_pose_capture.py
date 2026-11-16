"""Read-only, independent left/right READY pose snapshots from robot LowState.

No Robot service client, LowCmd writer, torque changes, or pose execution.
These files are single poses, not obstacle-checked READY trajectories.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid

from .imu_preview import LowStatePreview

ARM_INDICES = {'left': tuple(range(15, 22)), 'right': tuple(range(22, 29))}


class PoseReader(LowStatePreview):
    def put(self, message):
        stamp = time.monotonic()
        value = dict(
            source_header=dict(sequence=int(message.header.seq),
                               sec=int(message.header.sec), nanosec=int(message.header.nanosec)),
            received_monotonic_s=stamp,
            joint_q=[float(j.q) for j in message.joint_state],
            joint_dq=[float(j.dq) for j in message.joint_state],
        )
        with self._lock:
            self._value, self._received_at = value, stamp
            self.received += 1
            if self._first_received_at is None:
                self._first_received_at = stamp
            self._receive_times.append(stamp)
            self._trim_receive_times(stamp)


def save_pose(output, side, state, *, namespace, domain, max_age_s=.25):
    """Save seven measured joint-space values without overwriting prior captures."""
    from igris_core import URDF_JOINT_NAMES
    if side not in ARM_INDICES:
        raise ValueError('side must be left or right')
    if not math.isfinite(max_age_s) or max_age_s <= 0:
        raise ValueError('max_age_s must be positive and finite')
    if state is None:
        raise ValueError('LowState 미수신: 저장하지 않았습니다')
    age = state.get('ages_s', {}).get('lowstate')
    if not isinstance(age, (int, float)) or not math.isfinite(age) or not 0 <= age <= max_age_s:
        raise ValueError(f'LowState 수신 지연 ({age} s): 저장하지 않았습니다')
    for key in ('joint_q', 'joint_dq'):
        values = state.get(key, [])
        if len(values) != 31 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f'{key}: 31개의 유효한 관절값 필요')
    indices = ARM_INDICES[side]
    data = dict(
        schema='igris-ready-arm-pose-v1', side=side,
        captured_utc=datetime.now(timezone.utc).isoformat(),
        source=dict(topic=f'{namespace}/rt/lowstate', domain=domain,
                    header=state.get('source_header'),
                    received_monotonic_s=state.get('received_monotonic_s'),
                    age_s=age),
        coordinate_space='joint', position_unit='rad', velocity_unit='rad/s',
        joint_indices=list(indices), joint_names=[URDF_JOINT_NAMES[i] for i in indices],
        q=[state['joint_q'][i] for i in indices],
        dq_at_capture=[state['joint_dq'][i] for i in indices],
        trajectory_validated=False,
        note='Single measured arm pose only. No TOW calibration or QP applied. '
             'No motion, collision clearance, or safe transition certified.',
    )
    encoded = json.dumps(data, indent=2, allow_nan=False)+'\n'
    directory = Path(output)/side
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f"ready_{side}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.json"
    with path.open('x') as f:
        f.write(encoded)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', required=True, choices=tuple(ARM_INDICES))
    parser.add_argument('--dds-xml', type=Path, default=Path('config/preview_tow3_ig17.xml'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/ready_poses'))
    parser.add_argument('--domain', type=int, default=0)
    parser.add_argument('--namespace', default='igris_c_IG17')
    parser.add_argument('--max-age-s', type=float, default=.25)
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        parser.error('--max-age-s must be positive and finite')
    source_xml = args.dds_xml.resolve(strict=True)
    reader = PoseReader()
    # CycloneDDS can reject file URIs containing escaped spaces.
    with tempfile.TemporaryDirectory(prefix='ready-pose-dds-') as tmp:
        xml = Path(tmp)/'dds.xml'
        shutil.copyfile(source_xml, xml)
        os.environ['CYCLONEDDS_URI'] = 'file://'+str(xml)
        try:
            reader.start(args.domain, args.namespace)
            print(f'READ ONLY | {args.side} arm | Output: {args.output.resolve()/args.side}', flush=True)
            print('자세를 맞춘 후 Enter: 현재 자세 저장 / q: 종료. Torque·모드·움직임은 변경하지 않습니다.', flush=True)
            while True:
                command = input('Enter=저장, q=종료 > ').strip().lower()
                if command == 'q': break
                if command:
                    print('Enter 또는 q를 입력하세요.'); continue
                if reader.error:
                    raise RuntimeError(reader.error)
                # Freeze the snapshot at the user's save request.
                state = reader.snapshot()
                try:
                    path = save_pose(args.output, args.side, state,
                                     namespace=args.namespace, domain=args.domain,
                                     max_age_s=args.max_age_s)
                    print(f'SAVED {path}', flush=True)
                except ValueError as exc:
                    print(f'NOT SAVED: {exc}', flush=True)
        except (KeyboardInterrupt, EOFError):
            print('\nRecorder stopped. Saved files retained.', flush=True)
        finally:
            reader.close()


if __name__ == '__main__':
    main()
