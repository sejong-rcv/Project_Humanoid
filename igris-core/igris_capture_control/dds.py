"""Manufacturer SDK over CycloneDDS; read-only unless explicitly enabled.

No ChannelFactory.Init() or native SDK import occurs at module import.
Joint index correspondence is from igris_pyroki/constants.py and SDK examples.
"""
import importlib
import json
from pathlib import Path
import threading
import time

from .startup import Feedback


URDF_NAMES = (
    'waist_yaw', 'waist_roll', 'waist_pitch',
    'l_hip_pitch', 'l_hip_roll', 'l_hip_yaw', 'l_knee_pitch', 'l_ankle_pitch', 'l_ankle_roll',
    'r_hip_pitch', 'r_hip_roll', 'r_hip_yaw', 'r_knee_pitch', 'r_ankle_pitch', 'r_ankle_roll',
    'l_shoulder_pitch', 'l_shoulder_roll', 'l_shoulder_yaw', 'l_elbow_pitch',
    'l_wrist_yaw', 'l_wrist_roll', 'l_wrist_pitch',
    'r_shoulder_pitch', 'r_shoulder_roll', 'r_shoulder_yaw', 'r_elbow_pitch',
    'r_wrist_yaw', 'r_wrist_roll', 'r_wrist_pitch', 'neck_yaw', 'neck_pitch',
)


def source_header(msg):
    h = msg.header()
    return dict(seq=int(h.seq()), sec=int(h.sec()), nanosec=int(h.nanosec()))


class DdsTransport:
    def __init__(self, domain_id, namespace, *, cyclone_xml_path=None,
                 execute_services=False, sdk_module=None, service_timeout_ms=5000):
        if type(domain_id) is not int or not 0 <= domain_id <= 232:
            raise ValueError('Supply the current DDS domain_id (integer 0..232)')
        if not isinstance(namespace, str):
            raise ValueError('Supply the current namespace; explicit empty string is allowed')
        if type(execute_services) is not bool:
            raise ValueError('execute_services must be bool')
        if type(service_timeout_ms) is not int or service_timeout_ms <= 0:
            raise ValueError('service_timeout_ms must be a positive integer')
        self.domain_id, self.namespace = domain_id, namespace
        self.xml_path = cyclone_xml_path
        self.execute_services, self.sdk = execute_services, sdk_module
        self.timeout_ms = service_timeout_ms
        self.channel = self.client = None
        self.subscribers = []
        self.connected = False
        self._owns_channel = False
        self._lock = threading.Lock()
        self._low = self._robot = None
        self._last_active = None
        self._error = None

    def connect(self):
        if self.connected:
            raise RuntimeError('Transport already connected')
        xml = '' if self.xml_path is None else Path(self.xml_path).read_text()
        if self.sdk is None:
            self.sdk = importlib.import_module('igris_c_sdk')
        self.channel = self.sdk.ChannelFactory.Instance()
        if self.channel.IsInitialized():
            raise RuntimeError('DDS participant already exists; do not share transport ownership')
        try:
            self._owns_channel = True
            self.channel.Init(self.domain_id, self.namespace, xml)
            if not self.channel.IsInitialized():
                raise RuntimeError('DDS initialization failed')
            low = self.sdk.LowStateSubscriber('rt/lowstate', self.sdk.QosProfile.SensorData())
            robot = self.sdk.RobotStateSubscriber('rt/robotstate')
            self.subscribers = [low, robot]
            if not low.init(self._on_low) or not robot.init(self._on_robot):
                raise RuntimeError('DDS subscriber initialization failed')
            self.connected = True
        except Exception:
            self.close()
            raise
        return self

    def _on_low(self, msg):
        received_mono, received_unix = time.monotonic(), time.time()
        try:
            joints = msg.joint_state()  # Not motor_state: parallel joints differ.
            q, dq = tuple(j.q() for j in joints), tuple(j.dq() for j in joints)
            record = dict(received_monotonic_s=received_mono, received_unix_s=received_unix,
                          source_header=source_header(msg),
                          time_basis='host_receive_unix', measurement_clock_verified=False,
                          joints_rad=dict(zip(URDF_NAMES, q, strict=True)),
                          joint_velocities_rad_s=dict(zip(URDF_NAMES, dq, strict=True)),
                          joint_tau_est=[j.tau_est() for j in joints],
                          motor_status_bits=[int(m.status_bits()) for m in msg.motor_state()])
            with self._lock:
                self._low = (received_mono, q, dq, record)
        except Exception as exc:
            with self._lock:
                self._error = f'LowState decode failed: {exc}'

    def _on_robot(self, msg):
        received = time.monotonic()
        try:
            mode, environment = msg.state().name, msg.environment().name
            with self._lock:
                if mode == 'ROBOT_STATE_HIGH_MOTION_ACTIVE':
                    self._last_active = received
                self._robot = (received, mode, environment, source_header(msg))
        except Exception as exc:
            with self._lock:
                self._error = f'RobotState decode failed: {exc}'

    def snapshot(self):
        with self._lock:
            if self._error:
                raise RuntimeError(self._error)
            if self._low is None or self._robot is None:
                return None
            low_s, q, dq, _ = self._low
            robot_s, mode, env, _ = self._robot
            return Feedback(low_s, robot_s, q, dq, mode, env, self._last_active)

    def telemetry_record(self):
        with self._lock:
            if self._error:
                raise RuntimeError(self._error)
            if self._low is None:
                return None
            record = dict(self._low[3])
            if self._robot is not None:
                stamp, mode, env, header = self._robot
                record.update(robot_state=mode, robot_environment=env,
                              robot_state_received_monotonic_s=stamp, robot_state_header=header)
            return record

    def call(self, action):
        if not self.execute_services:
            raise RuntimeError('Read-only transport: service execution is disabled')
        if action not in ('TORQUE_ON', 'HIGH_LEVEL', 'HOME', 'LOW_LEVEL'):
            raise ValueError('Unknown startup action: ' + str(action))
        if not self.connected:
            raise RuntimeError('DDS is not connected')
        if self.client is None:
            self.client = self.sdk.IgrisC_Client()
            self.client.Init()
            self.client.SetTimeout(self.timeout_ms / 1000.)
        if action == 'TORQUE_ON':
            response = self.client.SetTorque(self.sdk.TorqueType.TORQUE_ON, self.timeout_ms)
        else:
            enum = self.sdk.ControlModeCommandType
            command = {
                'HOME': enum.CONTROL_MODE_CMD_MOTION_PRESET,
                'HIGH_LEVEL': enum.CONTROL_MODE_CMD_HIGH_LEVEL_JOINT_CONTROL,
                'LOW_LEVEL': enum.CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL,
            }[action]
            response = self.client.SendControlModeCommand(
                command, 'HOME' if action == 'HOME' else '', False, self.timeout_ms)
        if not response.success():
            raise RuntimeError(f'{action} failed: {response.error_code()} {response.message()}')
        return dict(success=True, error_code=response.error_code(), message=response.message())

    def close(self):
        for sub in self.subscribers:
            sub.stop()
        self.subscribers.clear()
        self.client = None
        if self._owns_channel and self.channel is not None and self.channel.IsInitialized():
            self.channel.Release()
        self._owns_channel = False
        self.connected = False


def main():
    """Read-only telemetry logger. No startup service or LowCmd CLI yet."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--domain-id', required=True, type=int)
    parser.add_argument('--namespace', required=True)
    parser.add_argument('--cyclone-xml', required=True, type=Path)
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600:
        parser.error('--seconds must be in (0, 3600]')
    transport = DdsTransport(args.domain_id, args.namespace, cyclone_xml_path=args.cyclone_xml)
    count, last = 0, None
    # Exclusive output creation prevents overwriting an earlier experiment.
    with args.output.open('x') as stream:
        try:
            transport.connect()
            deadline = time.monotonic() + args.seconds
            while time.monotonic() < deadline:
                record = transport.telemetry_record()
                if record is not None and record['received_monotonic_s'] != last:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
                    last = record['received_monotonic_s']
                    count += 1
                time.sleep(.005)
        finally:
            transport.close()
    print(json.dumps(dict(kind='READ_ONLY_DDS_LOG', samples=count, commands_sent=0,
                          output=str(args.output.resolve()))))
    if not count:
        raise SystemExit('No LowState received; this is not a successful telemetry validation')


if __name__ == '__main__':
    main()
