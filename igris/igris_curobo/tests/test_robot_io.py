from __future__ import annotations

import json, socket, time, unittest

import numpy as np

from igris_ik.realtime.gravity import pelvis_tilt_deg
from igris_ik.realtime.robot_io import (FakeRobot, RobotCommand, RobotCommandPublisher, RobotState, RobotStateSubscriber, imu_quaternion)

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

def _cmd(q, kp=100.0, kd=5.0, seq=1) -> RobotCommand:
    return RobotCommand(seq=seq, t_wall=time.time(), q=np.asarray(q, float), dq=np.zeros(31), kp=np.full(31, kp), kd=np.full(31, kd), kinematic_modes=np.ones(5, int))

class ContractTest(unittest.TestCase):
    def test_state_round_trip_and_validation(self) -> None:
        s = RobotState(seq=3, t_wall=1.5, t_robot=None, ns="igris_c_001", q=np.arange(31.0), dq=np.zeros(31), tau=np.zeros(31), mode=None)
        back = RobotState.from_json(s.to_json())
        np.testing.assert_array_equal(back.q, s.q); self.assertEqual(back.seq, 3); self.assertIsNone(back.mode)
        bad = json.loads(s.to_json()); bad["q"] = bad["q"][:30]
        with self.assertRaises(ValueError): RobotState.from_json(json.dumps(bad))
        bad = json.loads(s.to_json()); bad["q"][0] = "nan"
        with self.assertRaises(ValueError): RobotState.from_json(json.dumps(bad))

    def test_imu_block_is_optional_and_round_trips(self) -> None:
        kwargs = dict(seq=1, t_wall=0.0, t_robot=None, ns="n", q=np.zeros(31), dq=np.zeros(31), tau=np.zeros(31))
        plain = RobotState(**kwargs)                       # an older bridge sends no IMU
        self.assertIsNone(plain.imu_quat); self.assertIsNone(plain.imu_gyro); self.assertIsNone(plain.imu_acc)
        self.assertIsNone(RobotState.from_json(plain.to_json()).imu_quat)
        s = RobotState(**kwargs, imu_quat=[0.7071068, 0.0, 0.7071068, 0.0], imu_gyro=np.zeros(3), imu_acc=[-9.8, 0.0, 0.0])
        back = RobotState.from_json(s.to_json())
        self.assertEqual(back.imu_quat, (0.7071068, 0.0, 0.7071068, 0.0))
        self.assertEqual(back.imu_acc, (-9.8, 0.0, 0.0))
        with self.assertRaises(ValueError): RobotState(**kwargs, imu_quat=[1.0, 0.0, 0.0])
        with self.assertRaises(ValueError): RobotState(**kwargs, imu_gyro=[float("nan")] * 3)

    def test_command_round_trip_and_validation(self) -> None:
        c = _cmd(np.zeros(31)); back = RobotCommand.from_json(c.to_json())
        np.testing.assert_array_equal(back.kp, c.kp); self.assertEqual(list(back.kinematic_modes), [1]*5)
        bad = json.loads(c.to_json()); bad["kp"][2] = -1.0
        with self.assertRaises(ValueError): RobotCommand.from_json(json.dumps(bad))
        bad = json.loads(c.to_json()); bad["kinematic_modes"] = [1, 1, 1, 1, 2]
        with self.assertRaises(ValueError): RobotCommand.from_json(json.dumps(bad))

class FakeRobotTest(unittest.TestCase):
    def test_fake_robot_follows_commands_and_streams_state(self) -> None:
        sp, cp = _free_port(), _free_port()
        robot = FakeRobot(state_bind=f"tcp://127.0.0.1:{sp}", cmd_bind=f"tcp://127.0.0.1:{cp}", hz=200.0, tau_s=0.05)
        robot.start()
        sub = RobotStateSubscriber(f"tcp://127.0.0.1:{sp}", recv_timeout_ms=500)
        pub = RobotCommandPublisher(f"tcp://127.0.0.1:{cp}")
        try:
            first = None
            for _ in range(20):
                first = sub.receive()
                if first is not None: break
            self.assertIsNotNone(first); self.assertEqual(first.mode, "FAKE")
            target = first.q.copy(); target[15] += 0.5; target[29] += 0.5   # arm joint and neck
            kp = np.full(31, 100.0); kp[29] = 0.0                            # neck kp 0 -> must not move
            t0 = time.time(); last = first
            while time.time() - t0 < 1.0:
                pub.send(RobotCommand(seq=int(time.time()*1e3), t_wall=time.time(), q=target, dq=np.zeros(31), kp=kp, kd=np.full(31, 5.0), kinematic_modes=np.ones(5, int)))
                st = sub.receive()
                if st is not None: last = st
                time.sleep(0.01)
            self.assertLess(abs(last.q[15] - target[15]), 0.02)
            self.assertLess(abs(last.q[29] - first.q[29]), 1e-6)
            self.assertGreater(last.seq, first.seq); self.assertLess(sub.age_s(), 0.5)
            self.assertEqual(last.imu_quat, imu_quaternion((0.0, 0.0, 0.0)))   # upright by default
        finally:
            sub.close(); pub.close(); robot.stop()

    def test_a_tilted_fake_robot_publishes_the_tilt(self) -> None:
        robot = FakeRobot(state_bind=f"tcp://127.0.0.1:{_free_port()}", cmd_bind=f"tcp://127.0.0.1:{_free_port()}", base_tilt_rpy_deg=(1.5, 5.0, 0.0))
        try:
            pitch, roll = pelvis_tilt_deg(robot.snapshot().imu_quat)
            # delta, not places: with both angles on, projected-gravity pitch and the rpy
            # pitch differ by the roll (5.0017 deg here)
            self.assertAlmostEqual(pitch, 5.0, delta=0.01); self.assertAlmostEqual(roll, 1.5, delta=0.01)
        finally:
            robot.stop()

if __name__ == "__main__":
    unittest.main()
