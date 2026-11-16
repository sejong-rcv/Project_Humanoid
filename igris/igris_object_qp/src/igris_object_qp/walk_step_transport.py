"""Lazy, cmd_vel-only DDS transport. Construction is explicit; imports are inert.

Wire layout matches the manufacturer's CycloneDDS Vector3/Twist/WalkTwist,
not geometry_msgs/Twist. No LowCmd, torque, preset or mode service is exposed.
"""
from functools import lru_cache
import math
import os
from pathlib import Path
import time


@lru_cache(maxsize=1)
def walk_types():
    from cyclonedds.idl import make_idl_struct
    from cyclonedds.idl.types import float64
    from igris_core.transport.cyclone.types import Header
    vector = make_idl_struct('Vector3', 'igris_c::msg::dds::Vector3',
                             dict(x=float64, y=float64, z=float64))
    twist = make_idl_struct('Twist', 'igris_c::msg::dds::Twist',
                            dict(linear=vector, angular=vector))
    walk = make_idl_struct('WalkTwist', 'igris_c::msg::dds::WalkTwist',
                           dict(header=Header, twist=twist))
    return Header, vector, twist, walk


def walk_message(command, sequence, stamp_ns):
    if len(command) != 3 or not all(math.isfinite(v) for v in command):
        raise ValueError('three finite cmd_vel components required')
    header, vector, twist, walk = walk_types()
    return walk(header(sequence % 2**32, stamp_ns // 10**9, stamp_ns % 10**9,
                       ['\x00'] * 256),
                twist(vector(float(command[0]), float(command[1]), 0.),
                      vector(0., 0., float(command[2]))))


class WalkDdsTransport:
    """Polling subscribers and a single WalkTwist writer, owned by one child."""
    def __init__(self, domain_id, namespace, xml_path):
        # Called only in the isolated sender process, before any DDS import.
        xml = Path(xml_path).expanduser().resolve()
        if not xml.read_bytes().strip():
            raise ValueError(f'CycloneDDS XML is empty: {xml}')
        # Match igris-core: this Cyclone build opens file paths literally and
        # does not decode the %20 emitted by as_uri() for "Robot Agent".
        os.environ['CYCLONEDDS_URI'] = f'file://{xml}'
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.topic import Topic
        from cyclonedds.sub import DataReader
        from cyclonedds.pub import DataWriter
        from cyclonedds.qos import Qos, Policy
        from cyclonedds.util import duration
        from igris_core.transport.cyclone.types import LowState, RobotState
        self.participant = DomainParticipant(domain_id)
        namespace = namespace.strip('/')
        self.low_topic = Topic(self.participant, f'{namespace}/rt/lowstate', LowState)
        self.mode_topic = Topic(self.participant, f'{namespace}/rt/robotstate', RobotState)
        self.command_topic = Topic(self.participant, f'{namespace}/rt/cmd_vel', walk_types()[3])
        sensor_qos = Qos(Policy.Reliability.BestEffort, Policy.Durability.Volatile,
                         Policy.History.KeepLast(1))
        self.low_reader = DataReader(self.participant, self.low_topic, qos=sensor_qos)
        self.mode_reader = DataReader(self.participant, self.mode_topic, qos=sensor_qos)
        self.writer = DataWriter(self.participant, self.command_topic, qos=Qos(
            Policy.Reliability.Reliable(max_blocking_time=duration(milliseconds=20)),
            Policy.Durability.Volatile, Policy.History.KeepLast(1)))
        self.low = None
        self.mode = None
        self.low_key = self.mode_key = None
        self.sequence = 0

    @staticmethod
    def _key(message):
        h = message.header
        return int(h.seq), int(h.sec), int(h.nanosec)

    @staticmethod
    def _newer(previous, current):
        if previous is None:
            return True
        # Reject queued/replayed/out-of-order source samples instead of
        # restamping them as fresh contact evidence. Allow uint32 wrap.
        if current[1:] != (0,0) and previous[1:] != (0,0):
            return current[1:] > previous[1:]
        delta = (current[0]-previous[0]) % 2**32
        return 0 < delta < 2**31

    def read(self, now):
        for message in self.low_reader.take(N=1):
            if not getattr(getattr(message, 'sample_info', None), 'valid_data', True):
                continue
            key = self._key(message)
            if self._newer(self.low_key, key):
                self.low_key = key
                self.low = dict(at=now, sequence=key[0], source_stamp=key[1:],
                    joint_q=[float(j.q) for j in message.joint_state],
                    joint_dq=[float(j.dq) for j in message.joint_state],
                    joint_tau_est=[float(j.tau_est) for j in message.joint_state],
                    imu_wxyz=list(message.imu_state.quaternion))
        for message in self.mode_reader.take(N=1):
            if not getattr(getattr(message, 'sample_info', None), 'valid_data', True):
                continue
            key = self._key(message)
            if self._newer(self.mode_key, key):
                self.mode_key = key
                self.mode = dict(at=now, walk_low=message.state.value == 6,
                                 real=message.environment.value == 0)
        return self.low, self.mode

    def write(self, command):
        self.writer.write(walk_message(command, self.sequence, time.time_ns()))
        self.sequence += 1

    def close(self):
        # No callback thread is running. Release dependents before participant.
        self.writer = self.low_reader = self.mode_reader = None
        self.command_topic = self.low_topic = self.mode_topic = None
        self.participant = None
