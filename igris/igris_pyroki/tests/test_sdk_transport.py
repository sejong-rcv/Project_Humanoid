from __future__ import annotations

import importlib
import math
import unittest
import weakref
from unittest import mock

import numpy as np

from igris_pyroki.robot import CommandFrame


def multiply_wxyz(left, right):
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def axis_angle_wxyz(axis, angle):
    half = angle / 2.0
    scale = math.sin(half)
    return (math.cos(half), *(scale * value for value in axis))


class ScalarField:
    def __init__(self, value) -> None:
        self.value = value

    def __call__(self, *args):
        if args:
            self.value = args[0]
        return self.value


class FakeHeader:
    def __init__(self, sequence: int) -> None:
        self._seq = sequence

    def seq(self) -> int:
        return self._seq


class FakeMotor:
    def __init__(self, index: int) -> None:
        self._q = float(index)
        self._dq = float(index + 100)
        self._tau = float(index + 200)
        self._kp = float(index + 300)
        self._kd = float(index + 400)

    def q(self) -> float:
        return self._q

    def dq(self) -> float:
        return self._dq

    def tau(self) -> float:
        return self._tau

    def kp(self) -> float:
        return self._kp

    def kd(self) -> float:
        return self._kd


class FakeLowCmd:
    def __init__(self, sequence: int = 9) -> None:
        self._header = FakeHeader(sequence)
        self._motors = [FakeMotor(index) for index in range(31)]

    def header(self) -> FakeHeader:
        return self._header

    def motors(self):
        return self._motors

    def kinematic_modes(self):
        return [1, 1, 1, 1, 1]


class FakeJoint:
    def __init__(self, index: int) -> None:
        self._q = index / 10.0

    def q(self) -> float:
        return self._q


class FakeImu:
    def __init__(
        self,
        quaternion=(0.9, 0.1, 0.2, 0.3),
        rpy=(0.1, -0.2, 0.7),
    ) -> None:
        self._quaternion = quaternion
        self._rpy = rpy

    def quaternion(self):
        return self._quaternion

    def rpy(self):
        return self._rpy


class FakeLowState:
    def joint_state(self):
        return [FakeJoint(index) for index in range(31)]

    def imu_state(self):
        pelvis_to_torso = multiply_wxyz(
            multiply_wxyz(
                axis_angle_wxyz((0.0, -1.0, 0.0), 0.2),
                axis_angle_wxyz((-1.0, 0.0, 0.0), 0.1),
            ),
            axis_angle_wxyz((0.0, 0.0, -1.0), 0.0),
        )
        half_sqrt = math.sqrt(0.5)
        return FakeImu(
            quaternion=multiply_wxyz(
                pelvis_to_torso,
                (half_sqrt, 0.0, half_sqrt, 0.0),
            ),
            rpy=(9.0, 9.0, 9.0),
        )


class FakeSubscriber:
    def __init__(self, topic: str, qos) -> None:
        self.topic = topic
        self.qos = qos
        self.callback = None
        self.stop_count = 0

    def init(self, callback) -> bool:
        self.callback = callback
        return True

    def emit(self, message) -> None:
        self.callback(message)

    def stop(self) -> None:
        self.stop_count += 1


class FakeStreamer:
    def __init__(self, topic: str, qos, rate_hz: float) -> None:
        self.topic = topic
        self.qos = qos
        self.rate_hz = rate_hz
        self.init_calls: list[tuple] = []
        self.prepare_calls: list[tuple] = []
        self.start_count = 0
        self.targets: list[tuple] = []
        self.timeout: float | None = None
        self.stop_count = 0
        self.publish_count = 17
        self.deadline_miss_count = 2

    def init(self, q, kp, kd) -> bool:
        self.init_calls.append((tuple(q), tuple(kp), tuple(kd)))
        return True

    def prepare(self, q, kp, kd) -> bool:
        self.prepare_calls.append((tuple(q), tuple(kp), tuple(kd)))
        return True

    def start(self) -> bool:
        self.start_count += 1
        return True

    def set_command_timeout(self, seconds: float) -> None:
        self.timeout = seconds

    def set_target(self, q, dq, tau, kp, kd, smoothing_seconds: float) -> None:
        self.targets.append(
            (tuple(q), tuple(dq), tuple(tau), tuple(kp), tuple(kd), smoothing_seconds)
        )

    def stop(self) -> None:
        self.stop_count += 1


class FakeChannel:
    def __init__(self) -> None:
        self.init_calls: list[tuple[int, str]] = []
        self.release_count = 0
        self.initialized = False

    def Init(self, domain_id: int, namespace: str) -> None:
        self.init_calls.append((domain_id, namespace))
        self.initialized = True

    def IsInitialized(self) -> bool:
        return self.initialized

    def Release(self) -> None:
        self.release_count += 1
        self.initialized = False


class FakeSdkModule:
    class QosProfile:
        @staticmethod
        def SensorData():
            return "sensor-data"

    def __init__(self) -> None:
        self.channel = FakeChannel()
        self.lowcmd_subscribers: list[FakeSubscriber] = []
        self.lowstate_subscribers: list[FakeSubscriber] = []
        self.imu_subscribers: list[FakeSubscriber] = []
        self.streamers: list[FakeStreamer] = []

        owner = self

        class ChannelFactory:
            @staticmethod
            def Instance():
                return owner.channel

        class LowCmdSubscriber(FakeSubscriber):
            def __init__(self, topic, qos):
                super().__init__(topic, qos)
                owner.lowcmd_subscribers.append(self)

        class LowStateSubscriber(FakeSubscriber):
            def __init__(self, topic, qos):
                super().__init__(topic, qos)
                owner.lowstate_subscribers.append(self)

        class IMUStateSubscriber(FakeSubscriber):
            def __init__(self, topic, qos):
                super().__init__(topic, qos)
                owner.imu_subscribers.append(self)

        class MitCommandStreamer(FakeStreamer):
            def __init__(self, topic, qos, rate_hz):
                super().__init__(topic, qos, rate_hz)
                owner.streamers.append(self)

        self.ChannelFactory = ChannelFactory
        self.LowCmdSubscriber = LowCmdSubscriber
        self.LowStateSubscriber = LowStateSubscriber
        self.IMUStateSubscriber = IMUStateSubscriber
        self.MitCommandStreamer = MitCommandStreamer


def frame(offset: float = 0.0) -> CommandFrame:
    return CommandFrame(
        np.arange(31) + offset,
        np.arange(31) + 100.0 + offset,
        np.arange(31) + 200.0 + offset,
        np.arange(31) + 300.0 + offset,
        np.arange(31) + 400.0 + offset,
    )


class SdkTransportTest(unittest.TestCase):
    def test_converts_complete_messages_and_uses_native_streamer(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        sdk = FakeSdkModule()
        commands, states = [], []
        transport = IgrisSdkTransport(
            5,
            "igris_c_IG17",
            lowcmd_topic="rt/custom_cmd",
            lowstate_topic="rt/custom_state",
            rate_hz=250.0,
            sdk_module=sdk,
            clock=lambda: 12.5,
        )
        transport.start(commands.append, states.append)
        self.assertEqual(sdk.streamers, [])
        sdk.lowcmd_subscribers[0].emit(FakeLowCmd(sequence=9))
        sdk.lowstate_subscribers[0].emit(FakeLowState())

        self.assertEqual(sdk.channel.init_calls, [(5, "igris_c_IG17")])
        self.assertEqual(commands[0].sequence, 9)
        self.assertEqual(commands[0].received_at_s, 12.5)
        np.testing.assert_array_equal(commands[0].q, np.arange(31))
        np.testing.assert_array_equal(commands[0].kd, np.arange(31) + 400.0)
        np.testing.assert_allclose(states[0].q_joint, np.arange(31) / 10.0)
        np.testing.assert_allclose(
            states[0].imu_wxyz, [1.0, 0.0, 0.0, 0.0], atol=1.0e-12
        )
        np.testing.assert_allclose(
            states[0].imu_rpy, [0.0, 0.0, 0.0], atol=1.0e-12
        )
        self.assertEqual(sdk.imu_subscribers, [])

        transport.prepare_stream(frame(), command_timeout_s=0.25)
        streamer = sdk.streamers[0]
        self.assertEqual(streamer.start_count, 0)
        transport.start_stream(frame(), command_timeout_s=0.25)
        transport.update_stream(frame(1.0), smoothing_seconds=0.0)
        self.assertEqual((streamer.topic, streamer.rate_hz), ("rt/custom_cmd", 250.0))
        self.assertEqual(streamer.prepare_calls[0][0], tuple(np.arange(31)))
        self.assertEqual(streamer.start_count, 1)
        self.assertEqual(streamer.timeout, 0.25)
        self.assertEqual(streamer.targets[0][-1], 0.0)
        self.assertEqual(streamer.targets[-1][-1], 0.0)
        self.assertEqual(transport.stream_counts(), (17, 2))

    def test_native_smoothing_is_rejected_to_preserve_frozen_axis_dq(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        sdk = FakeSdkModule()
        transport = IgrisSdkTransport(0, "igris_c_IG17", sdk_module=sdk)
        transport.start(lambda value: None, lambda value: None)
        transport.start_stream(frame(), command_timeout_s=0.25)

        with self.assertRaisesRegex(ValueError, "overwrites frozen-axis dq"):
            transport.update_stream(frame(2.0), smoothing_seconds=0.12)

        self.assertEqual(sdk.streamers[0].targets[-1][-1], 0.0)

    def test_import_is_lazy_and_error_names_python312_sdk_runtime(self) -> None:
        module = importlib.import_module("igris_pyroki.robot.sdk_transport")
        with mock.patch(
            "igris_pyroki.robot.sdk_transport.importlib.import_module",
            side_effect=ImportError("missing native module"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Python 3.12"):
                module.IgrisSdkTransport(0, "igris_c_IG17")

    def test_close_destroys_entities_before_releasing_participant(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        sdk = FakeSdkModule()
        transport = IgrisSdkTransport(0, "igris_c_IG17", sdk_module=sdk)
        transport.start(lambda value: None, lambda value: None)
        transport.start_stream(frame(), command_timeout_s=0.25)
        refs = [weakref.ref(value) for value in (
            *sdk.lowcmd_subscribers, *sdk.lowstate_subscribers, *sdk.streamers)]
        sdk.lowcmd_subscribers.clear()
        sdk.lowstate_subscribers.clear()
        sdk.streamers.clear()
        release = sdk.channel.Release

        def release_after_entities():
            self.assertTrue(all(ref() is None for ref in refs),
                            "DDS entities still owned when participant released")
            release()

        sdk.channel.Release = release_after_entities
        transport.close()

    def test_stop_capture_and_close_are_idempotent(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        sdk = FakeSdkModule()
        transport = IgrisSdkTransport(0, "igris_c_IG17", sdk_module=sdk)
        transport.start(lambda value: None, lambda value: None)
        transport.start_stream(frame(), command_timeout_s=0.25)

        transport.stop_command_capture()
        transport.stop_command_capture()
        transport.close()
        transport.close()

        self.assertEqual(sdk.lowcmd_subscribers[0].stop_count, 1)
        self.assertEqual(sdk.lowstate_subscribers[0].stop_count, 1)
        self.assertEqual(sdk.streamers[0].stop_count, 1)
        self.assertEqual(sdk.channel.release_count, 1)

    def test_invalid_embedded_imu_does_not_drop_lowstate_joint_sample(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        class InvalidImuLowState(FakeLowState):
            def imu_state(self):
                return FakeImu(quaternion=(0.0, 0.0, 0.0, 0.0))

        sdk = FakeSdkModule()
        states = []
        transport = IgrisSdkTransport(
            0,
            "igris_c_IG17",
            sdk_module=sdk,
        )
        transport.start(lambda _command: None, states.append)

        sdk.lowstate_subscribers[0].emit(InvalidImuLowState())

        self.assertEqual(len(states), 1)
        np.testing.assert_allclose(states[0].q_joint, np.arange(31) / 10.0)
        self.assertIsNone(states[0].imu_wxyz)
        self.assertIsNone(states[0].imu_rpy)
        transport.close()

    def test_torso_imu_mount_is_removed_for_level_pelvis(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        class LevelMountedImuLowState(FakeLowState):
            def joint_state(self):
                return [FakeJoint(0) for _ in range(31)]

            def imu_state(self):
                half_sqrt = math.sqrt(0.5)
                return FakeImu(quaternion=(half_sqrt, 0.0, half_sqrt, 0.0))

        sdk = FakeSdkModule()
        states = []
        transport = IgrisSdkTransport(0, "igris_c_IG17", sdk_module=sdk)
        transport.start(lambda _command: None, states.append)

        sdk.lowstate_subscribers[0].emit(LevelMountedImuLowState())

        np.testing.assert_allclose(states[0].imu_wxyz, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(states[0].imu_rpy, [0.0, 0.0, 0.0])
        transport.close()

    def test_recovers_pelvis_orientation_after_removing_waist_and_mount(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        pelvis = multiply_wxyz(
            axis_angle_wxyz((0.0, 0.0, 1.0), 0.4),
            axis_angle_wxyz((0.0, 1.0, 0.0), -0.2),
        )
        waist_yaw, waist_roll, waist_pitch = 0.3, -0.1, 0.2
        pelvis_to_torso = multiply_wxyz(
            multiply_wxyz(
                axis_angle_wxyz((0.0, -1.0, 0.0), waist_pitch),
                axis_angle_wxyz((-1.0, 0.0, 0.0), waist_roll),
            ),
            axis_angle_wxyz((0.0, 0.0, -1.0), waist_yaw),
        )
        half_sqrt = math.sqrt(0.5)
        raw_imu = multiply_wxyz(
            multiply_wxyz(pelvis, pelvis_to_torso),
            (half_sqrt, 0.0, half_sqrt, 0.0),
        )

        class PelvisPoseLowState(FakeLowState):
            def joint_state(self):
                joints = [FakeJoint(0) for _ in range(31)]
                joints[0]._q = waist_yaw
                joints[1]._q = waist_roll
                joints[2]._q = waist_pitch
                return joints

            def imu_state(self):
                return FakeImu(quaternion=raw_imu)

        sdk = FakeSdkModule()
        states = []
        transport = IgrisSdkTransport(0, "igris_c_IG17", sdk_module=sdk)
        transport.start(lambda _command: None, states.append)

        sdk.lowstate_subscribers[0].emit(PelvisPoseLowState())

        np.testing.assert_allclose(states[0].imu_wxyz, pelvis, atol=1.0e-12)
        np.testing.assert_allclose(states[0].imu_rpy, [0.0, -0.2, 0.4], atol=1.0e-12)
        transport.close()

    def test_stop_stream_releases_only_writer_and_keeps_subscribers(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        sdk = FakeSdkModule()
        transport = IgrisSdkTransport(0, "igris_c_IG17", sdk_module=sdk)
        transport.start(lambda value: None, lambda value: None)
        transport.start_stream(frame(), command_timeout_s=0.25)

        transport.stop_stream()
        transport.stop_stream()

        self.assertEqual(sdk.streamers[0].stop_count, 1)
        self.assertEqual(sdk.lowcmd_subscribers[0].stop_count, 0)
        self.assertEqual(sdk.lowstate_subscribers[0].stop_count, 0)
        self.assertEqual(transport.stream_counts(), (0, 0))

    def test_rejects_invalid_configuration_and_failed_native_init(self) -> None:
        from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

        sdk = FakeSdkModule()
        for kwargs in (
            {"domain_id": -1},
            {"namespace": ""},
            {"rate_hz": 0.0},
        ):
            values = {"domain_id": 0, "namespace": "igris_c_IG17", "sdk_module": sdk}
            values.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                IgrisSdkTransport(**values)

        transport = IgrisSdkTransport(0, "igris_c_IG17", sdk_module=sdk)
        transport.start(lambda value: None, lambda value: None)
        original = sdk.MitCommandStreamer

        class FailedStreamer(original):
            def prepare(self, q, kp, kd) -> bool:
                super().prepare(q, kp, kd)
                return False

        sdk.MitCommandStreamer = FailedStreamer
        with self.assertRaisesRegex(RuntimeError, "streamer"):
            transport.start_stream(frame(), 0.25)


if __name__ == "__main__":
    unittest.main()
