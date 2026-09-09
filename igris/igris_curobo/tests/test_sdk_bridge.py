import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sdk_zmq_bridge as bridge


def command():
    return dict(seq=1, t_wall=1., q=[0.] * 31, dq=[0.] * 31,
                kp=[0.] * 15 + [10.] * 14 + [0.] * 2,
                kd=[0.] * 15 + [.05] * 14 + [0.] * 2, kinematic_modes=[1] * 5)


class BridgeContractTest(unittest.TestCase):
    def test_nonarm_gains_and_ms_flags_are_rejected(self):
        for field, index, value in [("kp", 0, 10), ("kd", 7, .1),
                                    ("kinematic_modes", 3, 0), ("kinematic_modes", 4, 1.2)]:
            cmd = command()
            cmd[field][index] = value
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                bridge.validate_arm_command(cmd)

    def test_mode_loss_discards_hold_and_reentry_needs_near_measured_command(self):
        gate = bridge.CommandGate()
        state = {"mode": bridge.WALK_MODE, "q": [0.] * 31}
        gate.observe(state, now=1.)
        gate.accept(command(), now=1.)
        self.assertIsNotNone(gate.command(now=1.2))
        gate.observe(dict(state, mode="ROBOT_STATE_LOW"), now=1.21)
        self.assertIsNone(gate.command(now=1.21))
        state["q"][15] = 1.
        gate.observe(state, now=1.22)
        with self.assertRaises(ValueError):
            gate.accept(command(), now=1.22)
        self.assertIsNone(gate.command(now=1.22))
        cmd = command()
        cmd["q"][15] = 1.
        gate.accept(cmd, now=1.23)
        self.assertIsNotNone(gate.command(now=1.23))
        self.assertIsNone(gate.command(now=2.))


@unittest.skipUnless(importlib.util.find_spec("igris_c_sdk"), "native SDK requires Python 3.12 / Ubuntu 24")
class NativeMessageTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("zmq"), "pyzmq required for process smoke")
    def test_bridge_process_roundtrip_and_mode_exit(self):
        import socket
        import subprocess
        import threading
        import time
        import igris_c_sdk as sdk
        import zmq

        ports = []
        for _ in range(2):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                ports.append(sock.getsockname()[1])
        factory = sdk.ChannelFactory.Instance()
        factory.Init(202, "vr_process_test")
        received = []
        low_pub = sdk.LowStatePublisher("rt/lowstate", sdk.QosProfile.SensorData())
        mode_pub = sdk.RobotStatePublisher("rt/robotstate")
        cmd_sub = sdk.LowCmdSubscriber("rt/lowcmd", sdk.QosProfile.SensorData())
        context = zmq.Context()
        cmd_pub, state_sub = context.socket(zmq.PUB), context.socket(zmq.SUB)
        cmd_pub.connect(f"tcp://127.0.0.1:{ports[1]}")
        state_sub.setsockopt(zmq.SUBSCRIBE, b"")
        state_sub.connect(f"tcp://127.0.0.1:{ports[0]}")
        process = subprocess.Popen([sys.executable, str(Path(bridge.__file__)),
                                    "--namespace", "vr_process_test", "--domain-id", "202",
                                    "--state-port", str(ports[0]), "--cmd-port", str(ports[1])],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            self.assertTrue(low_pub.init())
            self.assertTrue(mode_pub.init())
            self.assertTrue(cmd_sub.init(lambda msg: received.append(msg.motors()[20].q())))
            low, mode = sdk.LowState(), sdk.RobotState()
            mode.state(sdk.RobotControlState.ROBOT_STATE_WALK_LOW)
            cmd = command()
            cmd["q"][20] = .07
            deadline = time.monotonic() + 8
            frame = None
            while time.monotonic() < deadline and (not received or frame is None):
                low_pub.write(low)
                mode_pub.write(mode)
                cmd_pub.send_json(cmd)
                if state_sub.poll(30):
                    frame = state_sub.recv_json()
                time.sleep(.02)
            self.assertIsNone(process.poll())
            self.assertTrue(received, "no LowCmd through SDK -> ZMQ -> SDK bridge")
            self.assertAlmostEqual(received[-1], .07, places=6)
            self.assertEqual(frame["mode"], bridge.WALK_MODE)
            mode.state(sdk.RobotControlState.ROBOT_STATE_LOW)
            for _ in range(20):
                low_pub.write(low)
                mode_pub.write(mode)
                time.sleep(.02)
            count = len(received)
            time.sleep(.15)
            self.assertEqual(len(received), count, "mode exit must stop native command publication")
        finally:
            process.terminate()
            output, _ = process.communicate(timeout=5)
            print(output)
            cmd_sub.stop()
            low_pub.stop()
            mode_pub.stop()
            factory.Release()
            cmd_pub.close(0)
            state_sub.close(0)
            context.term()

    def test_native_dds_roundtrip_on_isolated_domain(self):
        import threading
        import time
        import igris_c_sdk as sdk
        factory = sdk.ChannelFactory.Instance()
        factory.Init(201, "vr_contract_test")
        received, event = [], threading.Event()

        def callback(msg):
            received.append(msg.motors()[20].q())
            event.set()

        pub = sdk.LowCmdPublisher("rt/lowcmd", sdk.QosProfile.SensorData())
        sub = sdk.LowCmdSubscriber("rt/lowcmd", sdk.QosProfile.SensorData())
        try:
            self.assertTrue(pub.init())
            self.assertTrue(sub.init(callback))
            cmd = command()
            cmd["q"][20] = .17
            msg = bridge.to_lowcmd(cmd, sdk)
            deadline = time.monotonic() + 4
            while not event.is_set() and time.monotonic() < deadline:
                pub.write(msg)
                event.wait(.05)
            self.assertTrue(event.is_set(), "official SDK publisher/subscriber did not match")
            self.assertAlmostEqual(received[-1], .17, places=6)
        finally:
            sub.stop()
            pub.stop()
            factory.Release()

    def test_native_command_and_joint_state_roundtrip(self):
        import igris_c_sdk as sdk
        cmd = command()
        cmd["q"][20:22] = [.12, -.23]
        msg = bridge.to_lowcmd(cmd, sdk)
        self.assertEqual(msg.kinematic_modes(), [sdk.KinematicMode.PJS] * 5)
        self.assertAlmostEqual(msg.motors()[20].q(), .12, places=6)
        self.assertAlmostEqual(msg.motors()[21].q(), -.23, places=6)
        self.assertEqual(msg.motors()[3].kp(), 0.)
        self.assertEqual(msg.motors()[15].tau(), 0.)
        state = sdk.LowState()
        state.joint_state()[20].q(.12)
        state.motor_state()[20].q(.8)
        frame = bridge.from_lowstate(state, "test", 1., bridge.WALK_MODE)
        self.assertAlmostEqual(frame["q"][20], .12, places=6)
        self.assertEqual(frame["mode"], bridge.WALK_MODE)
