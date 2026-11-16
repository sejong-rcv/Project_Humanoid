"""Read-only grasp snapshots: right C saves measured LowState, Ctrl+C exits.

No GUI, Robot client, service calls, torque changes or LowCmd publisher.
One JSON per press; waits indefinitely (no recording-start/stop toggle).
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue, Empty
import shutil
import tempfile
import time
import uuid

from igris_object_qp.imu_preview import LowStatePreview


class RightC:
    """50 ms press, 100 ms release; reconnect/initial held C must release first."""
    def __init__(self):
        self.last = None
        self.changed = 0
        self.pressed = False
        self.armed = False

    def update(self, pressed, stamp):
        if self.last is not None and stamp <= self.last:
            return False
        if self.last is None or stamp - self.last >= 500_000_000:
            self.pressed, self.changed, self.armed = pressed, stamp, False
        self.last = stamp
        if pressed != self.pressed:
            self.pressed, self.changed = pressed, stamp
        if not pressed and stamp - self.changed >= 100_000_000:
            self.armed = True
        if pressed and self.armed and stamp - self.changed >= 50_000_000:
            self.armed = False
            return True
        return False


class Reader(LowStatePreview):
    def put(self, message):
        stamp = time.monotonic()
        value = dict(
            received_monotonic_s=stamp,
            sequence=int(message.header.seq),
            header_sec=int(message.header.sec), header_nanosec=int(message.header.nanosec),
            imu_quaternion=list(message.imu_state.quaternion),
            joint_q=[float(j.q) for j in message.joint_state],
            joint_dq=[float(j.dq) for j in message.joint_state],
            joint_tau_est=[float(j.tau_est) for j in message.joint_state],
            motor_q=[float(j.q) for j in message.motor_state],
            motor_tau_est=[float(j.tau_est) for j in message.motor_state],
        )
        with self._lock:
            self._value, self._received_at = value, stamp
            self.received += 1


def save_capture(directory, state, *, trigger_ns, max_age_s, namespace, joint_names):
    if state is None:
        raise ValueError('LowState not received; nothing saved')
    age = state['ages_s']['lowstate']
    if not math.isfinite(age) or not 0 <= age <= max_age_s:
        raise ValueError(f'LowState too old ({age:.3f}s); nothing saved')
    for key in ('joint_q', 'joint_dq', 'joint_tau_est', 'motor_q', 'motor_tau_est'):
        if len(state[key]) != 31 or not all(math.isfinite(v) for v in state[key]):
            raise ValueError(f'{key}: expected 31 finite values; nothing saved')
    data = dict(schema='robot-grasp-snapshot-v1',
                created_utc=datetime.now(timezone.utc).isoformat(),
                source=f'{namespace}/rt/lowstate', trigger='TOW3 right C (index 4)',
                trigger_monotonic_ns=trigger_ns, joint_names=list(joint_names),
                units=dict(position='rad', velocity='rad/s', estimated_torque='Nm'),
                sample=state, calibration_applied=False, qp_settings_modified=False,
                note='Measured robot snapshot; estimated torque is not measured grip force.')
    encoded = json.dumps(data, indent=2, allow_nan=False) + '\n'
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8] + '.json')
    with path.open('x') as stream:
        stream.write(encoded)
    return path


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dds-xml', type=Path, default=root/'config/preview_tow3_ig17.xml')
    parser.add_argument('--output', type=Path, default=root/'artifacts/grasp_snapshots')
    parser.add_argument('--domain', type=int, default=0)
    parser.add_argument('--robot-namespace', default='igris_c_IG17')
    parser.add_argument('--tow-namespace', default='igris_c_IG18')
    parser.add_argument('--max-age-s', type=float, default=.25)
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        parser.error('--max-age-s must be positive and finite')
    source_xml = args.dds_xml.resolve(strict=True)
    # CycloneDDS file-URI parsing can reject percent-escaped spaces in this repo path.
    temporary = tempfile.TemporaryDirectory(prefix='grasp-capture-dds-')
    xml = Path(temporary.name) / 'dds.xml'
    shutil.copyfile(source_xml, xml)
    os.environ['CYCLONEDDS_URI'] = 'file://' + str(xml)
    from igris_core import URDF_JOINT_NAMES
    from igris_object_qp.skill_preview import PersistentSubscriber
    reader, gate, events = Reader(), RightC(), SimpleQueue()

    def buttons(sample):
        if gate.update(bool(sample.buttons[4]), sample.received_ns):
            # Freeze state at the debounced trigger, not at a later disk write.
            events.put((sample.received_ns, reader.snapshot()))

    tow = PersistentSubscriber(buttons, dds_xml=xml, domain=args.domain,
                               namespace=args.tow_namespace,
                               on_error=lambda error: print(f'TOW3 ERROR: {error}', flush=True))
    try:
        reader.start(args.domain, args.robot_namespace)
        tow.start()
        print(f'READ ONLY | Right C: save one pose | Ctrl+C: exit\nOutput: {args.output.resolve()}', flush=True)
        print('Release C first. Waiting indefinitely; no motion commands.', flush=True)
        while True:
            if reader.error:
                raise RuntimeError(reader.error)
            try:
                stamp, state = events.get(timeout=.2)
            except Empty:
                continue
            try:
                path = save_capture(args.output, state, trigger_ns=stamp,
                                    max_age_s=args.max_age_s, namespace=args.robot_namespace,
                                    joint_names=URDF_JOINT_NAMES)
                print(f'SAVED {path}', flush=True)
            except ValueError as exc:
                print(f'NOT SAVED: {exc}', flush=True)
    except KeyboardInterrupt:
        print('Recorder stopped. Saved files retained.', flush=True)
    finally:
        try:
            tow.close()
        finally:
            reader.close()
            temporary.cleanup()


if __name__ == '__main__':
    main()
