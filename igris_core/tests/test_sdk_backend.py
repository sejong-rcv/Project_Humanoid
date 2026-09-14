import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from igris_core import (
    BackendCapabilities,
    ExecutionProfile,
    Robot,
    SdkBackend,
)


class Header:
    def __init__(self):
        self.values = {}

    def seq(self, value=None):
        if value is not None:
            self.values["seq"] = value
        return self.values.get("seq", 0)

    def sec(self, value=None):
        if value is not None:
            self.values["sec"] = value
        return self.values.get("sec", 0)

    def nanosec(self, value=None):
        if value is not None:
            self.values["nanosec"] = value
        return self.values.get("nanosec", 0)

    def frame_id(self, value=None):
        if value is not None:
            self.values["frame_id"] = value
        return self.values.get("frame_id", "")


class Motor:
    def __init__(self):
        self.values = {}

    def _field(name):
        def accessor(self, value=None):
            if value is not None:
                self.values[name] = value
            return self.values.get(name, 0)
        return accessor

    id = _field("id")
    q = _field("q")
    dq = _field("dq")
    tau = _field("tau")
    kp = _field("kp")
    kd = _field("kd")


class LowCmd:
    def __init__(self):
        self._header = Header()
        self._modes = None
        self._motors = None

    def header(self): return self._header
    def kinematic_modes(self, value=None):
        if value is not None:
            self._modes = list(value)
        return self._modes or []
    def motors(self, value=None):
        if value is not None:
            self._motors = list(value)
        return self._motors or []


class Publisher:
    def __init__(self):
        self.messages = []
        self.stopped = False

    def init(self): return True
    def write(self, message):
        self.messages.append(message)
        return True
    def stop(self): self.stopped = True


class QosProfile:
    @staticmethod
    def SensorData(): return object()


class KinematicMode:
    def __new__(cls, value): return int(value)


class FakeSdk:
    LowCmd = LowCmd
    MotorCmd = Motor
    LowCmdPublisher = Publisher
    QosProfile = QosProfile
    KinematicMode = KinematicMode


class SdkBackendTests(unittest.TestCase):
    def test_backend_declares_real_capabilities_without_loading_sdk(self):
        backend = SdkBackend()

        self.assertIs(backend.capabilities.profile, ExecutionProfile.REAL)
        self.assertFalse(backend.capabilities.services_emulated)
        self.assertNotIn("igris_c_sdk", sys.modules)

    def test_importing_core_does_not_import_vendor_sdk(self):
        # The test process may already have a vendor import from another test;
        # this assertion documents the lazy boundary for a fresh interpreter.
        self.assertNotIn("rclpy", sys.modules)
        self.assertNotIn("igris_c_sdk", sys.modules)
        self.assertIsNotNone(Robot)

    def test_constructor_is_io_free_and_uses_vendor_backend_by_default(self):
        backend = SdkBackend(sdk=FakeSdk)
        robot = Robot(namespace="igris_c_TEST", backend=backend)
        self.assertIs(robot._backend, backend)
        self.assertFalse(backend._connected)
        self.assertIsNone(backend._pub)

    def test_robot_selects_sdk_backend_for_default_real_profile_lazily(self):
        robot = Robot(namespace="igris_c_TEST")

        self.assertIsInstance(robot._backend, SdkBackend)
        self.assertIs(
            robot._backend.capabilities.profile,
            ExecutionProfile.REAL,
        )
        self.assertFalse(robot._backend._connected)
        self.assertIsNone(robot._backend._pub)
        self.assertNotIn("igris_c_sdk", sys.modules)

    def test_robot_selects_sim_backend_only_for_validated_sim_profile(self):
        captured = {}

        class FakeSimBackend:
            capabilities = BackendCapabilities(
                ExecutionProfile.SIM,
                services_emulated=True,
            )

            def __init__(self, **kwargs):
                captured.update(kwargs)

            def snapshot(self):
                return {"environment": "SIM", "real": False}

        config = {
            "execution": {
                "profile": "sim",
                "backend": "manufacturer_sim",
            },
            "simulator": {
                "transport": "dds",
                "namespace": "igris_c_IG17_SIM",
                "domain_id": 0,
                "cyclonedds_xml": "vendor/cyclonedds-sim.xml",
                "lowcmd_topic": "rt/lowcmd",
                "lowstate_topic": "rt/lowstate",
                "robotstate_topic": "rt/robotstate",
                "fixed_timestep_s": 0.001,
                "seed": 0,
            },
        }
        sim_module = SimpleNamespace(ManufacturerSimBackend=FakeSimBackend)

        with patch.dict(sys.modules, {"igris_core.sim_backend": sim_module}):
            robot = Robot(config=config)

        self.assertIsInstance(robot._backend, FakeSimBackend)
        self.assertEqual(captured["config"], config["simulator"])
        self.assertEqual(robot.namespace, "igris_c_IG17_SIM")
        self.assertEqual(robot.domain_id, 0)
        self.assertEqual(robot.status()["profile"], "sim")

    def test_lowcmd_encoding_preserves_all_fields_and_frame(self):
        backend = SdkBackend(sdk=FakeSdk)
        backend._seq = 7
        backend._pub = Publisher()
        command = {
            "q": [float(i) for i in range(31)],
            "dq": [0.1] * 31,
            "tau": [0.2] * 31,
            "kp": [10.0] * 31,
            "kd": [0.5] * 31,
            "kinematic_modes": [0, 0, 0, 1, 0],
        }
        backend.publish(command)
        message = backend._pub.messages[0]
        self.assertEqual(message.kinematic_modes(), [0, 0, 0, 1, 0])
        self.assertEqual(len(message.motors()), 31)
        self.assertEqual(message.header().seq(), 7)
        self.assertEqual(message.header().frame_id(), backend._frame)
        for index, motor in enumerate(message.motors()):
            self.assertEqual(motor.id(), index)
            self.assertEqual(motor.q(), float(index))
            self.assertEqual(motor.dq(), 0.1)
            self.assertEqual(motor.tau(), 0.2)
            self.assertEqual(motor.kp(), 10.0)
            self.assertEqual(motor.kd(), 0.5)

    def test_lowcmd_rejects_nonfinite_or_nonpositive_control_fields(self):
        backend = SdkBackend(sdk=FakeSdk)
        backend._pub = Publisher()
        base = {
            "q": [0.0] * 31,
            "dq": [0.0] * 31,
            "tau": [0.0] * 31,
            "kp": [10.0] * 31,
            "kd": [0.5] * 31,
            "kinematic_modes": [0, 0, 0, 0, 0],
        }
        bad = dict(base, q=[float("nan")] + base["q"][1:])
        with self.assertRaises(ValueError):
            backend.publish(bad)
        bad = dict(base, kp=[0.0] + base["kp"][1:])
        with self.assertRaises(ValueError):
            backend.publish(bad)

    def test_service_response_is_exposed_without_requiring_ros(self):
        class Response:
            def success(self): return True
            def request_id(self): return "request-1"
            def error_code(self): return 0
            def message(self): return "accepted"

        class Client:
            def __init__(self): self.calls = []
            def SendControlModeCommand(self, *args):
                self.calls.append(args)
                return Response()

        class Mode:
            CONTROL_MODE_CMD_MOTION_PRESET = "HOME_MODE"
            CONTROL_MODE_CMD_JOINT_POSITION_HOLD = "HOLD_MODE"

        class SDK(FakeSdk):
            ControlModeCommandType = Mode

        backend = SdkBackend(sdk=SDK)
        backend.client = Client()
        backend.command("home")
        self.assertEqual(backend.last_response["request_id"], "request-1")
        self.assertEqual(backend.client.calls[0][0], "HOME_MODE")
        self.assertEqual(backend.client.calls[0][1], "HOME")

    def test_snapshot_keeps_controller_fields_separate_from_sdk_state(self):
        class Enum:
            def __init__(self, name): self.name = name

        class MotorState:
            def __init__(self, q, dq): self._q, self._dq = q, dq
            def q(self): return self._q
            def dq(self): return self._dq

        class LowState:
            def motor_state(self):
                return [MotorState(i / 100, 0.0) for i in range(31)]
            def header(self): return Header()

        class RobotState:
            def state(self): return Enum("ROBOT_STATE_LOW")
            def environment(self): return Enum("ROBOT_ENV_REAL")
            def header(self): return Header()

        backend = SdkBackend(sdk=FakeSdk, status_url="ws://status")
        now = time.monotonic()
        backend._low = LowState()
        backend._robot = RobotState()
        backend._low_at = backend._robot_at = backend._web_at = now
        backend._low_since = now - 2.1
        backend._web = {
            "type": "telemetry",
            "source": "real",
            "status": {"statusLive": True, "initialized": True,
                       "torqueOn": True, "estop": False},
            "robot": {"shmAllOk": True, "inputHz": {"lowcmd": 0},
                      "motionProgress": 1, "needToGoHome": False},
            "command": {"position": [0.2] * 31,
                        "kp": [50.0] * 31, "kd": [0.5] * 31},
        }
        report = backend.snapshot()
        self.assertEqual(report["profile"], "real")
        self.assertTrue(report["fresh"])
        self.assertTrue(report["real"])
        self.assertTrue(report["low_ready"])
        self.assertTrue(report["initialized"])
        self.assertTrue(report["torque_on"])
        self.assertIs(report["estop"], False)
        self.assertEqual(report["mode"], "LOW")
        self.assertEqual(report["motor_q"][15], 0.15)
        self.assertEqual(report["command_q"], [0.2] * 31)
        self.assertEqual(report["input_lowcmd_hz"], 0)


if __name__ == "__main__":
    unittest.main()
