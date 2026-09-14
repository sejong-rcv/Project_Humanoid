"""Pure-logic tests for the DDS<->ZMQ bridge script (no DDS, no ZMQ, no GPU).

The bridge is a standalone script that must run inside the sim container / the robot venv,
where ``igris_ik`` is not installed -- so it is loaded by path here, and the round-trip test
is what keeps its hand-written JSON in step with :mod:`igris_ik.realtime.robot_io`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import enum
import importlib.util
import json
from pathlib import Path
import time
import unittest

from igris_ik.realtime.gravity import gravity_in_base
from igris_ik.realtime.robot_control import VENDOR_HOLD_KD, VENDOR_HOLD_KP
from igris_ik.realtime.robot_io import RobotCommand, RobotState

BRIDGE = Path(__file__).resolve().parents[1] / "tools" / "dds_zmq_bridge.py"


def _load():
    spec = importlib.util.spec_from_file_location("dds_zmq_bridge", BRIDGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge = _load()


def _module_level_imports(node):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            yield child
        else:
            yield from _module_level_imports(child)


@dataclass
class _Header:
    seq: int
    sec: int
    nanosec: int
    frame_id: list = field(default_factory=list)


@dataclass
class _JointState:
    q: float
    dq: float
    tau_est: float


@dataclass
class _IMUState:
    quaternion: list
    gyroscope: list
    accelerometer: list
    rpy: list


@dataclass
class _LowState:
    header: _Header
    joint_state: list
    imu_state: _IMUState


@dataclass
class _MotorCmd:
    id: int
    q: float
    dq: float
    tau: float
    kp: float
    kd: float


@dataclass
class _LowCmd:
    header: _Header
    kinematic_modes: list
    motors: list


class _KinematicMode(enum.IntEnum):
    MS = 0
    PJS = 1


def _sample(seq: int = 7, sec: int = 12, nanosec: int = 500_000_000) -> _LowState:
    joints = [_JointState(q=0.01 * i, dq=0.1 * i, tau_est=-1.0 * i) for i in range(31)]
    # an upright base: the IMU site is base_link turned +90 deg about y
    imu = _IMUState(
        quaternion=[0.7071068, 0.0, 0.7071068, 0.0],
        gyroscope=[0.01, -0.02, 0.03],
        accelerometer=[-9.8, 0.1, -0.2],
        rpy=[7.0, 7.0, 7.0],  # garbage in sim; the bridge must not forward it
    )
    return _LowState(header=_Header(seq, sec, nanosec), joint_state=joints, imu_state=imu)


def _command(seq: int = 3) -> dict:
    # vendor hold gains: anything flat like [100.0] * 31 is now above the wrist/neck ceiling
    return {
        "seq": seq,
        "t_wall": time.time(),
        "q": [0.01 * i for i in range(31)],
        "dq": [0.0] * 31,
        "kp": VENDOR_HOLD_KP.tolist(),
        "kd": VENDOR_HOLD_KD.tolist(),
        "kinematic_modes": [1] * 5,
    }


class ImportTest(unittest.TestCase):
    def test_no_dds_or_zmq_import_at_module_level(self) -> None:
        # the tests (and --help) must run in the cuRobo venv, which has neither binding
        offenders = [
            node
            for node in _module_level_imports(ast.parse(BRIDGE.read_text()))
            for name in ast.dump(node).split("'")
            if name.startswith(("cyclonedds", "zmq"))
        ]
        self.assertEqual(offenders, [])


class DecimateTest(unittest.TestCase):
    def _run(self, dt: float, steps: int, hz: float) -> int:
        last, fired, now = None, 0, 0.0
        for _ in range(steps):
            mark = bridge.decimate(last, now, hz)
            if mark is not None:
                last = mark
                fired += 1
            now += dt
        return fired

    def test_first_call_publishes(self) -> None:
        self.assertIsNotNone(bridge.decimate(None, 0.0, 100.0))  # returns the phase mark 0.0

    def test_100_hz_out_of_a_400_hz_source(self) -> None:
        self.assertAlmostEqual(self._run(1.0 / 400.0, 400, 100.0), 100, delta=2)

    def test_phase_does_not_drift_on_a_1_ms_loop(self) -> None:
        # = now would restart the period a millisecond late every cycle: 100 Hz -> ~91 Hz
        self.assertAlmostEqual(self._run(0.001, 1000, 100.0), 100, delta=2)
        self.assertAlmostEqual(self._run(0.001, 1000, 50.0), 50, delta=1)

    def test_a_stall_resyncs_instead_of_bursting(self) -> None:
        self.assertEqual(bridge.decimate(0.0, 1.0, 100.0), 1.0)


class WatchdogTest(unittest.TestCase):
    def test_no_command_yet_publishes_nothing(self) -> None:
        self.assertIsNone(bridge.WatchdogPolicy(0.2).next_cmd(1.0, None, 0.0))

    def test_fresh_command_passes_through(self) -> None:
        policy, command = bridge.WatchdogPolicy(0.2), _command()
        self.assertIs(policy.next_cmd(1.0, command, 0.95), command)
        self.assertFalse(policy.stale)

    def test_stale_command_is_still_republished(self) -> None:
        policy, command = bridge.WatchdogPolicy(0.2), _command()
        self.assertIs(policy.next_cmd(5.0, command, 1.0), command)
        self.assertTrue(policy.stale)

    def test_gate_reference_lives_only_as_long_as_the_stream(self) -> None:
        policy, command = bridge.WatchdogPolicy(0.2), _command()
        self.assertIs(policy.gate_reference(1.0, command, 0.95), command)  # fresh
        self.assertIsNone(policy.gate_reference(1.3, command, 1.0))  # silent past the window
        self.assertIsNone(policy.gate_reference(1.0, None, 0.0))  # nothing ever arrived


class LowStateTest(unittest.TestCase):
    def test_round_trip_through_the_igris_ik_contract(self) -> None:
        payload = bridge.lowstate_to_dict(_sample(), "igris_c_001", 1788330000.5, mode="ROBOT_STATE_IDLE")
        state = RobotState.from_json(json.dumps(payload))
        self.assertEqual(state.seq, 7)
        self.assertEqual(state.ns, "igris_c_001")
        self.assertEqual(state.mode, "ROBOT_STATE_IDLE")
        self.assertAlmostEqual(state.t_wall, 1788330000.5)
        self.assertAlmostEqual(state.t_robot, 12.5)
        self.assertAlmostEqual(state.q[30], 0.30)
        self.assertAlmostEqual(state.dq[30], 3.0)
        self.assertAlmostEqual(state.tau[30], -30.0)
        self.assertEqual(state.imu_quat, (0.7071068, 0.0, 0.7071068, 0.0))
        self.assertEqual(state.imu_gyro, (0.01, -0.02, 0.03))
        self.assertEqual(state.imu_acc, (-9.8, 0.1, -0.2))
        self.assertNotIn("rpy", payload)
        # and it reads back as a level pelvis
        self.assertAlmostEqual(gravity_in_base(state.imu_quat)[2], -1.0, places=6)

    def test_missing_robot_clock_and_mode_are_null(self) -> None:
        payload = bridge.lowstate_to_dict(_sample(sec=0, nanosec=0), "igris_c_001", 1.0)
        self.assertIsNone(payload["t_robot"])
        self.assertIsNone(payload["mode"])
        self.assertIsNone(RobotState.from_json(json.dumps(payload)).mode)


class LowCmdTest(unittest.TestCase):
    def _convert(self, command, seq=11):
        return bridge.dict_to_lowcmd(command, _LowCmd, _MotorCmd, _Header, _KinematicMode, seq)

    def test_fills_31_motors_and_5_modes(self) -> None:
        command = _command()
        low = self._convert(command)
        self.assertEqual(low.header.seq, 11)
        self.assertEqual(len(low.header.frame_id), 256)
        self.assertEqual(low.kinematic_modes, [_KinematicMode.PJS] * 5)
        self.assertEqual(len(low.motors), 31)
        for i, motor in enumerate(low.motors):
            self.assertEqual(motor.id, i)
            self.assertAlmostEqual(motor.q, command["q"][i], places=5)
            self.assertEqual(motor.dq, 0.0)
            self.assertEqual(motor.tau, 0.0)
            self.assertAlmostEqual(motor.kp, command["kp"][i])
            self.assertAlmostEqual(motor.kd, command["kd"][i])

    def test_mode_flag_zero_is_ms(self) -> None:
        command = _command()
        command["kinematic_modes"] = [0, 1, 1, 1, 1]
        self.assertEqual(self._convert(command).kinematic_modes[0], _KinematicMode.MS)

    def test_malformed_command_raises(self) -> None:
        for key, value in (("q", [0.0] * 30), ("kinematic_modes", [1] * 4)):
            command = _command()
            command[key] = value
            with self.assertRaises(ValueError):
                self._convert(command)
        with self.assertRaises(ValueError):
            self._convert({"seq": 1})


class ValidationTest(unittest.TestCase):
    """The command socket binds 0.0.0.0 -- this is the last gate before the robot's PD loop."""

    def test_accepts_a_well_formed_command(self) -> None:
        command = _command()
        self.assertIs(bridge.validate_command(command), command)

    def test_rejects_dangerous_values(self) -> None:
        cases = {
            "nan q": ("q", [float("nan")] + [0.0] * 30),
            "inf dq": ("dq", [float("inf")] + [0.0] * 30),
            "negative kp": ("kp", [-1.0] + [100.0] * 30),
            "negative kd": ("kd", [5.0] * 30 + [-0.1]),
            "unknown mode": ("kinematic_modes", [1, 1, 1, 1, 2]),
        }
        for label, (key, value) in cases.items():
            command = _command()
            command[key] = value
            with self.subTest(label), self.assertRaises(ValueError):
                bridge.validate_command(command)
            with self.subTest(label + " via dict_to_lowcmd"), self.assertRaises(ValueError):
                bridge.dict_to_lowcmd(command, _LowCmd, _MotorCmd, _Header, _KinematicMode, 1)

    def test_accepts_a_frame_built_by_the_igris_ik_contract(self) -> None:
        # command-direction contract sync: what RobotCommand serialises must pass the gate
        command = RobotCommand(
            seq=5,
            t_wall=time.time(),
            q=[0.01 * i for i in range(31)],
            dq=[0.0] * 31,
            kp=VENDOR_HOLD_KP,
            kd=VENDOR_HOLD_KD,
            kinematic_modes=[1] * 5,
        )
        payload = json.loads(command.to_json())
        self.assertIs(bridge.validate_command(payload), payload)

    def test_the_vendor_gain_copy_matches_the_package(self) -> None:
        self.assertEqual(bridge._VENDOR_KP, VENDOR_HOLD_KP.tolist())
        self.assertEqual(bridge._VENDOR_KD, VENDOR_HOLD_KD.tolist())

    def test_rejects_a_gain_above_the_ceiling(self) -> None:
        for name, ceiling in (("kp", bridge.GAIN_CEIL_KP), ("kd", bridge.GAIN_CEIL_KD)):
            for index in (0, 19, 29):  # waist, wrist, neck (vendor 0 -> wrist ceiling)
                command = _command()
                command[name] = list(command[name])
                command[name][index] = ceiling[index] * 1.01 + 1e-6
                with self.subTest(f"{name}[{index}]"), self.assertRaises(ValueError):
                    bridge.validate_command(command)
            # the monitor's own slider maximum is the ceiling itself and must still pass
            command = _command()
            command[name] = list(ceiling)
            self.assertIs(bridge.validate_command(command), command)

    def test_jump_gate_measures_against_the_last_accepted_command(self) -> None:
        first = _command()
        self.assertIs(bridge.validate_command(first, None), first)  # first frame is exempt
        small = _command()
        small["q"] = [value + 0.29 for value in first["q"]]
        self.assertIs(bridge.validate_command(small, first), small)
        jump = _command()
        jump["q"] = list(first["q"])
        jump["q"][17] += 0.31
        with self.assertRaises(ValueError):
            bridge.validate_command(jump, first)
        # ... and a rejected frame does not become the reference, the way the loop drains
        latest = None
        for candidate in (first, jump, small):
            try:
                latest = bridge.validate_command(candidate, latest)
            except ValueError:
                pass
        self.assertIs(latest, small)

    def test_max_step_rad_is_configurable(self) -> None:
        first = _command()
        step = _command()
        step["q"] = [value + 0.4 for value in first["q"]]
        with self.assertRaises(ValueError):
            bridge.validate_command(step, first)
        self.assertIs(bridge.validate_command(step, first, 0.5), step)


class ReArmTest(unittest.TestCase):
    """Disarm -> operator ``mode home`` -> Arm: the monitor's re-Arm frame is one whole step.

    ``ArmController.arm()`` seeds its 31-axis hold from the measured pose without slewing, so
    the first frame after the operator homed the robot differs from the last pre-home command
    by the whole home-vs-arm distance. Against a stale baseline that frame is rejected -- and
    a rejected frame never becomes the reference, so every later frame is rejected too, while
    the watchdog republishes the pre-home pose at 50 Hz.
    """

    def _drain(self, watchdog, frames):
        """The receive loop's accept/reject bookkeeping, exactly as ``main`` runs it."""
        latest_cmd, latest_cmd_t, rejected = None, 0.0, 0
        for now, frame in frames:
            try:
                latest_cmd = bridge.validate_command(
                    frame, watchdog.gate_reference(now, latest_cmd, latest_cmd_t), 0.3
                )
                latest_cmd_t = now
            except (ValueError, TypeError):
                rejected += 1
        return latest_cmd, rejected

    def test_a_re_arm_after_a_silence_longer_than_the_watchdog_is_accepted(self) -> None:
        watchdog = bridge.WatchdogPolicy(0.2)
        armed = _command()
        re_armed = _command()
        re_armed["q"] = [value + 0.9 for value in armed["q"]]

        # inside the live window the same 0.9 rad frame is a jump, twice over: a rejected frame
        # does not become the reference, so a second try is rejected against `armed` again
        latest, rejected = self._drain(watchdog, [(0.0, armed), (0.02, re_armed), (0.04, re_armed)])
        self.assertIs(latest, armed)
        self.assertEqual(rejected, 2)

        # after Disarm -> mode home -> Arm the stream has been silent past the watchdog window
        latest, rejected = self._drain(watchdog, [(0.0, armed), (0.21, re_armed)])
        self.assertIs(latest, re_armed)
        self.assertEqual(rejected, 0)


class ArgumentTest(unittest.TestCase):
    def test_bind_host_and_step_defaults(self) -> None:
        args = bridge._parse_args([])
        self.assertEqual(args.bind_host, "*")
        self.assertEqual(args.max_step_rad, 0.3)
        self.assertEqual(bridge._parse_args(["--bind-host", "127.0.0.1"]).bind_host, "127.0.0.1")


if __name__ == "__main__":
    unittest.main()


def test_sim_wrist_experiment_keeps_other_ceilings_and_default_gate():
    module = _load()
    command = _command()
    wrists = (19, 20, 21, 26, 27, 28)
    for i in wrists:
        command['kp'][i] = 60.
    with unittest.TestCase().assertRaises(ValueError):
        module.validate_command(command)
    original = module.GAIN_CEIL_KP.copy()
    module._configure_sim_gains(module._parse_args(['--sim-wrist-kp60']))
    assert module.validate_command(command) is command
    assert all(module.GAIN_CEIL_KP[i] == original[i] for i in range(31) if i not in wrists)
    command['kd'][19] = module.GAIN_CEIL_KD[19] + .01
    with unittest.TestCase().assertRaises(ValueError):
        module.validate_command(command)
    with unittest.TestCase().assertRaises(ValueError):
        module._configure_sim_gains(module._parse_args(['--sim-wrist-kp60', '--ns', 'igris_c_IG17']))


def test_sim_arm400_is_bounded_and_leaves_waist_legs_unchanged():
    module = _load()
    command = _command()
    original_kp, original_kd = module.GAIN_CEIL_KP.copy(), module.GAIN_CEIL_KD.copy()
    for i in range(15, 29):
        command['kp'][i], command['kd'][i] = 400., 5.
    with unittest.TestCase().assertRaises(ValueError):
        module.validate_command(command)
    with unittest.TestCase().assertRaises(ValueError):
        module._configure_sim_gains(module._parse_args(['--sim-arm-kp400', '--ns', 'igris_c_IG17']))
    assert module.GAIN_CEIL_KP == original_kp
    module._configure_sim_gains(module._parse_args(['--sim-arm-kp400']))
    assert module.validate_command(command) is command
    for i in (*range(15), 29, 30):
        assert (module.GAIN_CEIL_KP[i], module.GAIN_CEIL_KD[i]) == (original_kp[i], original_kd[i])
    for key in ('kp', 'kd'):
        command[key][19] += .01
        with unittest.TestCase().assertRaises(ValueError):
            module.validate_command(command)
        command[key][19] -= .01


def test_sim_offsets_require_fresh_complete_finite_record(tmp_path):
    import struct
    path = tmp_path / 'offsets'
    now = time.time()
    offsets = [i * .001 for i in range(31)]
    row = struct.pack('=32d', now, *offsets)
    path.write_bytes(row + b'partial')
    frame = bridge.read_joint_offsets(path, now + .05)
    assert frame['joint_offsets'] == offsets
    assert bridge.read_joint_offsets(path, now + .16) is None
    assert bridge.read_joint_offsets(path, now - .01) is None
    state = bridge.lowstate_to_dict(_sample(), 'igris_c_001', now, 'ROBOT_STATE_WALK_LOW')
    state.update(frame)
    parsed = RobotState.from_json(json.dumps(state))
    assert list(parsed.joint_offsets) == offsets
    assert RobotState.from_json(parsed.to_json()).joint_offsets_t_wall == now
    path.write_bytes(struct.pack('=32d', now, float('nan'), *offsets[1:]))
    assert bridge.read_joint_offsets(path, now + .05) is None
