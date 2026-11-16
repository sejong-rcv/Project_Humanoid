import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from igris_core import (
    BackendCapabilities,
    ExecutionProfile,
    JOINT_POSITION_MAX,
    MANUFACTURER_KD,
    MANUFACTURER_KP,
    MOTOR_POSITION_MAX,
    MANUFACTURER_LIMIT_PROFILE,
    ManufacturerSafeSet,
    NoSafetyLayer,
    PyRokiSafetyLayer,
    Robot,
    SafetyReport,
    SafetyViolation,
    STABLE_ARM_GAINS,
    STABLE_DEFAULT_GAINS,
    STABLE_NECK_GAINS,
    URDF_JOINT_NAMES,
)


def state(**changes):
    value = {
        "fresh": True,
        "real": True,
        "environment": "ROBOT_ENV_REAL",
        "initialized": True,
        "torque_on": True,
        "estop": False,
        "mode": "LOW",
        "other_writer": False,
        "input_lowcmd_hz": 0,
        "motor_q": [0.0] * 31,
        "motor_dq": [0.0] * 31,
        "joint_q": [0.0] * 31,
        "joint_dq": [0.0] * 31,
        "command_q": [0.0] * 31,
        "kp": [10.0 + i for i in range(31)],
        "kd": [0.5 + i / 100 for i in range(31)],
    }
    value.update(changes)
    return value


class FakeBackend:
    def __init__(self, initial=None):
        self.current = state() if initial is None else initial
        self.events = []
        self.published = []
        self.now = 100.0
        self.holds = 0
        self.overlay_releases = 0
        self.stale_after = None
        self.fail_low_wait = False
        self.after_quiet = None
        self.after_acquire = None
        self.command_drift_after = None
        self.motor_drift_after = None
        self.gain_rounding_after = None
        self.fail_after_state = set()

    def connect(self): self.events.append("connect")
    def close(self): self.events.append("close")
    def clock(self): return self.now
    def sleep_until(self, deadline): self.now = deadline

    def snapshot(self):
        if self.stale_after is not None and len(self.published) >= self.stale_after:
            return {**self.current, "fresh": False}
        if self.command_drift_after is not None and len(self.published) >= self.command_drift_after:
            value = {**self.current, "command_q": list(self.current["command_q"])}
            value["command_q"][0] += 0.001
            return {key: list(item) if isinstance(item, list) else item
                    for key, item in value.items()}
        if self.motor_drift_after is not None and len(self.published) >= self.motor_drift_after:
            value = {**self.current, "motor_q": list(self.current["motor_q"])}
            value["motor_q"][0] += 0.1
            return {key: list(item) if isinstance(item, list) else item
                    for key, item in value.items()}
        if self.gain_rounding_after is not None and len(self.published) >= self.gain_rounding_after:
            value = {key: list(item) if isinstance(item, list) else item
                     for key, item in self.current.items()}
            value["kd"] = list(value["kd"])
            for index in (19, 20, 21, 26, 27, 28, 29, 30):
                value["kd"][index] = struct.unpack(
                    "f", struct.pack("f", value["kd"][index])
                )[0]
            return value
        return {key: list(value) if isinstance(value, list) else value
                for key, value in self.current.items()}

    def require_quiet(self, seconds):
        self.events.append(("quiet", seconds))
        if self.after_quiet:
            self.current.update(self.after_quiet)

    def command(self, name):
        self.events.append(name)
        if name in ("init", "init_bms", "init_motors"):
            self.current["initialized"] = True
        elif name == "torque_on":
            self.current["torque_on"] = True
            if self.current["mode"] == "NOT_READY":
                self.current["mode"] = "IDLE"
        elif name == "torque_off":
            self.current["torque_on"] = False
        if name in self.fail_after_state:
            raise RuntimeError(f"{name} already handled")
        return self.now

    def wait_home(self, after):
        self.events.append(("wait_home", after))
        self.current["mode"] = "HIGH_MOTION_STANDBY"
        self.current["home_progress"] = 1
        self.current["need_to_go_home"] = False

    def wait_low(self, settle_s):
        self.events.append(("wait_low", settle_s))
        if self.fail_low_wait:
            raise RuntimeError("LOW timeout")
        self.current["mode"] = "LOW"

    def wait_walk_standby(self, *, after):
        self.events.append(("wait_walk_standby", after))
        self.current["mode"] = "WALK_HIGH_MOTION_STANDBY"

    def wait_walk_low(self, settle_s):
        self.events.append(("wait_walk_low", settle_s))
        if self.fail_low_wait:
            raise RuntimeError("WALK_LOW timeout")
        self.current["mode"] = "WALK_LOW"

    def acquire(self, *, allow_other_writer=False):
        self.events.append("acquire")
        if self.after_acquire:
            self.current.update(self.after_acquire)

    def publish(self, command):
        copied = {key: list(value) if isinstance(value, list) else value
                  for key, value in command.items()}
        self.published.append(copied)
        self.current["motor_q"] = list(command["q"])
        self.current["command_q"] = list(command["q"])

    def hold(self):
        self.holds += 1
        self.events.append("hold")
        self.current["mode"] = "STOP"

    def release_overlay(self):
        self.overlay_releases += 1
        self.events.append("release_overlay")


class SimulatorCapableFakeBackend(FakeBackend):
    capabilities = BackendCapabilities(
        ExecutionProfile.SIM,
        services_emulated=True,
    )

    def __init__(self, initial=None):
        if initial is None:
            initial = state(real=False, environment="SIM")
        super().__init__(initial)


class RobotTests(unittest.TestCase):
    def test_hardware_profile_rejects_sim_state(self):
        backend = FakeBackend(state(real=False, environment="SIM"))

        with self.assertRaisesRegex(RuntimeError, "REAL robot telemetry"):
            with Robot(backend=backend) as robot:
                robot.initialize()

        self.assertEqual(backend.events, ["connect", "close"])

    def test_sim_profile_rejects_real_state(self):
        backend = SimulatorCapableFakeBackend(state())

        with self.assertRaisesRegex(RuntimeError, "SIM telemetry"):
            with Robot(backend=backend, execution_profile="sim") as robot:
                robot.initialize()

        self.assertEqual(backend.events, ["connect", "close"])

    def test_injected_backend_capabilities_must_match_requested_profile(self):
        backend = SimulatorCapableFakeBackend()

        with self.assertRaisesRegex(ValueError, "profile.*does not match"):
            Robot(backend=backend)

        self.assertEqual(backend.events, [])

    def test_status_reports_explicit_profile(self):
        backend = FakeBackend(state())

        with Robot(backend=backend) as robot:
            report = robot.status()

        self.assertEqual(report["profile"], "real")
        self.assertEqual(report["environment"], "ROBOT_ENV_REAL")
        self.assertFalse(report["services_emulated"])

    def test_status_reports_research_guard_configuration(self):
        backend = FakeBackend(state())

        with Robot(
            backend=backend,
            guard_mode="research",
            research_abort_multiplier=2.5,
            safe_set_coefficient=1.0,
        ) as robot:
            report = robot.status()

        self.assertEqual(report["guard_mode"], "research")
        self.assertEqual(report["research_abort_multiplier"], 2.5)
        self.assertEqual(report["safe_set_coefficient"], 1.0)
        self.assertEqual(report["tracking_error_abort_limit_rad"], 0.375)
        self.assertEqual(report["fixed_axis_drift_abort_limit_rad"], 0.125)
        self.assertEqual(report["last_motion_warnings"], [])

    def test_sim_status_reports_capabilities_without_real_telemetry(self):
        backend = SimulatorCapableFakeBackend()

        with Robot(backend=backend, execution_profile="sim") as robot:
            report = robot.status()

        self.assertEqual(report["profile"], "sim")
        self.assertEqual(report["environment"], "SIM")
        self.assertTrue(report["services_emulated"])

    def test_sim_profile_uses_the_same_prepare_and_motion_gates(self):
        backend = SimulatorCapableFakeBackend(state(
            real=False,
            environment="SIM",
            mode="STOP",
        ))

        with Robot(backend=backend, execution_profile="sim") as robot:
            robot.prepare(mode="low")
            with robot.motion(safety="none") as motion:
                motion.wait(0.01)

        self.assertTrue(backend.published)
        self.assertEqual(backend.events.count("acquire"), 1)
        self.assertEqual(backend.holds, 1)

    def test_initialize_is_idempotent_after_home_is_confirmed(self):
        backend = FakeBackend(state(
            mode="HIGH_MOTION_STANDBY",
            home_progress=1,
            need_to_go_home=False,
        ))

        with Robot(backend=backend) as robot:
            first = robot.initialize()
            second = robot.initialize()

        self.assertTrue(first["bootstrapped"])
        self.assertEqual(second["initialization_actions"], ["already_ready"])
        self.assertEqual(backend.events, ["connect", "close"])

    def test_initialize_is_idempotent_in_walk_standby(self):
        backend = FakeBackend(state(
            mode="WALK_HIGH_MOTION_STANDBY",
            home_progress=1,
            need_to_go_home=False,
        ))

        with Robot(backend=backend) as robot:
            report = robot.initialize()

        self.assertTrue(report["bootstrapped"])
        self.assertEqual(report["initialization_actions"], ["already_ready"])
        self.assertEqual(backend.events, ["connect", "close"])

    def test_initialize_skips_completed_init_and_torque(self):
        backend = FakeBackend(state(mode="STOP"))

        with Robot(backend=backend) as robot:
            report = robot.initialize()

        self.assertEqual(report["initialization_actions"], [
            "init:skipped", "torque_on:skipped", "home",
        ])
        self.assertEqual(backend.events[:4], [
            "connect", ("quiet", 3.0), "home", ("wait_home", 100.0),
        ])

    def test_initialize_does_not_trust_stale_home_when_torque_is_off(self):
        backend = FakeBackend(state(
            initialized=True,
            torque_on=False,
            mode="HIGH_MOTION_STANDBY",
            home_progress=1,
            need_to_go_home=False,
        ))

        with Robot(backend=backend) as robot:
            report = robot.initialize()

        self.assertEqual(report["initialization_actions"], [
            "init:skipped", "torque_on", "home:skipped",
        ])
        self.assertEqual(backend.events[:3], [
            "connect", ("quiet", 3.0), "torque_on",
        ])

    def test_initialize_accepts_a_negative_ack_when_telemetry_proves_completion(self):
        backend = FakeBackend(state(initialized=False, torque_on=False, mode="NOT_READY"))
        backend.fail_after_state = {"init", "torque_on"}

        with Robot(backend=backend) as robot:
            report = robot.initialize()

        self.assertEqual(report["initialization_actions"], [
            "init:already_done", "torque_on:already_done", "home",
        ])

    def test_initialize_rejects_an_active_controller_mode(self):
        backend = FakeBackend(state(mode="LOW"))

        with self.assertRaisesRegex(RuntimeError, "controller is active"):
            with Robot(backend=backend) as robot:
                robot.initialize()

        self.assertEqual(backend.events, ["connect", "close"])

    def test_initialize_runs_power_on_sequence_through_home(self):
        backend = FakeBackend(state(initialized=False, torque_on=False, mode="NOT_READY"))

        with Robot(backend=backend) as robot:
            report = robot.initialize()

        self.assertTrue(report["bootstrapped"])
        self.assertEqual(backend.events[:6], [
            "connect", ("quiet", 3.0), "init", "torque_on", "home",
            ("wait_home", 101.0),
        ])
        self.assertEqual(backend.published, [])
        self.assertEqual(backend.holds, 0)

    def test_initialize_requests_home_directly_from_settled_idle(self):
        backend = FakeBackend(state(mode="IDLE"))

        with Robot(backend=backend) as robot:
            report = robot.initialize()

        self.assertEqual(report["initialization_actions"], [
            "init:skipped", "torque_on:skipped", "home",
        ])
        self.assertEqual(backend.events[:4], [
            "connect", ("quiet", 3.0), "home", ("wait_home", 100.0),
        ])

    def test_initialize_rejects_unknown_estop_before_services(self):
        backend = FakeBackend(state(initialized=False, torque_on=False, estop=None,
                                    mode="NOT_READY"))

        with self.assertRaisesRegex(RuntimeError, "E-stop"):
            with Robot(backend=backend) as robot:
                robot.initialize()

        self.assertEqual(backend.events, ["connect", "close"])

    def test_status_context_is_observation_only(self):
        backend = FakeBackend()
        with Robot(backend=backend) as robot:
            report = robot.status()

        self.assertEqual(report["robot"], "IG17")
        self.assertEqual(report["mode"], "LOW")
        self.assertEqual(report["backend"], "FakeBackend")
        self.assertEqual(backend.events, ["connect", "close"])
        self.assertEqual(backend.published, [])
        self.assertEqual(backend.holds, 0)

    def test_prepare_move_wait_return_preserves_all_motor_targets_and_gains(self):
        command_q = [0.0] * 31
        command_q[0] = 0.02
        motor_q = [0.0] * 31
        motor_q[0] = 0.01
        backend = FakeBackend(state(
            mode="STOP", command_q=command_q, motor_q=motor_q,
        ))
        start = list(backend.current["command_q"])
        kp = list(backend.current["kp"])
        kd = list(backend.current["kd"])

        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.move_by({"left_shoulder_pitch": -5}, unit="deg", duration=3)
                moved = backend.published[-1]["q"][15]
                motion.wait(1)
                motion.return_to_start(duration=3)

        self.assertAlmostEqual(moved, start[15] - math.radians(5), places=7)
        self.assertEqual(backend.published[-1]["q"], start)
        for command in backend.published:
            self.assertEqual(command["kp"], kp)
            self.assertEqual(command["kd"], kd)
            self.assertEqual(command["kinematic_modes"], [0] * 5)
            self.assertEqual(command["dq"], [0.0] * 31)
            self.assertEqual(command["tau"], [0.0] * 31)
            for index in range(31):
                if index != 15:
                    self.assertEqual(command["q"][index], start[index])
        self.assertEqual(backend.events[:6], [
            "connect", ("quiet", 3), "home", ("wait_home", 100.0),
            "low", ("wait_low", 2)
        ])
        self.assertEqual(backend.events.count("acquire"), 1)
        self.assertEqual(backend.holds, 1)
        self.assertEqual(backend.events[-2:], ["hold", "close"])

    def test_prepare_skips_redundant_home_when_completion_is_fresh(self):
        backend = FakeBackend(state(
            mode="HIGH_MOTION_STANDBY",
            home_progress=1,
            need_to_go_home=False,
        ))

        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")

        self.assertNotIn("home", backend.events)
        self.assertFalse(any(
            isinstance(event, tuple) and event[0] == "wait_home"
            for event in backend.events
        ))
        self.assertIn("low", backend.events)

    def test_prepare_walk_low_runs_standby_then_walk_and_accepts_motion(self):
        backend = FakeBackend(state(mode="STOP"))

        with Robot(backend=backend) as robot:
            report = robot.prepare(mode="walk_low")
            self.assertEqual(report["mode"], "WALK_LOW")
            self.assertEqual(report["prepared_mode"], "walk_low")
            with robot.motion(safety="none") as motion:
                motion.wait(0.01)

        self.assertEqual(backend.events[:8], [
            "connect", ("quiet", 3.0), "home", ("wait_home", 100.0),
            "standby", ("wait_walk_standby", 100.0), "walk",
            ("wait_walk_low", 2),
        ])
        self.assertEqual(backend.events[8:10], ["acquire", "hold"])
        self.assertEqual(backend.published[-1]["q"], [0.0] * 31)
        self.assertEqual(backend.holds, 1)

    def test_prepare_walk_low_attaches_to_already_active_mode(self):
        backend = FakeBackend(state(mode="WALK_LOW"))

        with Robot(backend=backend) as robot:
            report = robot.prepare(mode="walk_low")
            self.assertEqual(report["mode"], "WALK_LOW")
            self.assertEqual(report["prepared_mode"], "walk_low")
            with robot.motion(safety="none") as motion:
                motion.wait(0.01)

        self.assertEqual(backend.events[:4], [
            "connect", "acquire", "hold", "close",
        ])
        self.assertNotIn("home", backend.events)
        self.assertNotIn("standby", backend.events)
        self.assertNotIn("walk", backend.events)
        self.assertEqual(backend.holds, 1)

    def test_walk_low_overlays_owned_arm_axes_on_external_policy_frame(self):
        base_q = [0.0] * 31
        # The lower-body policy owns this axis.  The overlay must not treat
        # its non-owned trajectory as a local arm target or drift fault.
        base_q[3] = 1.0
        base_q[15] = -0.1
        external = {
            "q": list(base_q),
            "dq": [0.3] * 31,
            "tau": [0.02] * 31,
            "kp": [11.0] * 31,
            "kd": [0.7] * 31,
            "kinematic_modes": [0, 0, 0, 0, 0],
        }
        backend = FakeBackend(state(
            mode="WALK_LOW",
            other_writer=True,
            input_lowcmd_hz=100,
            command_q=list(base_q),
            external_lowcmd=external,
        ))

        with Robot(
            backend=backend,
            walk_low_max_velocity_rad_s=2.0,
            walk_low_minimum_motion_duration_s=0.1,
        ) as robot:
            robot.prepare(mode="walk_low")
            with robot.motion() as motion:
                motion.move_by({"left_shoulder_pitch": 0.1}, duration=0.2)

        command = backend.published[-1]
        assert command["q"][3] == 1.0
        assert command["q"][15] == 0.0
        assert command["dq"][3] == 0.3
        assert command["tau"][3] == 0.02
        assert command["kp"][3] == 11.0
        assert command["kd"][3] == 0.7
        assert command["kinematic_modes"] == [0, 0, 0, 0, 0]

    def test_walk_low_overlay_release_keeps_policy_mode_running(self):
        external = {
            "q": [0.0] * 31,
            "dq": [0.1] * 31,
            "tau": [0.02] * 31,
            "kp": [11.0] * 31,
            "kd": [0.7] * 31,
            "kinematic_modes": [1, 1, 1, 1, 1],
        }
        backend = FakeBackend(state(
            mode="WALK_LOW",
            other_writer=True,
            input_lowcmd_hz=100,
            external_lowcmd=external,
            external_lowcmd_age_s=0.01,
            command_q=list(external["q"]),
        ))

        with Robot(
            backend=backend,
            walk_low_max_velocity_rad_s=2.0,
            walk_low_minimum_motion_duration_s=0.1,
        ) as robot:
            robot.prepare(mode="walk_low")
            with robot.motion(safety="none", exit_policy="release_overlay") as motion:
                motion.servo({"left_shoulder_pitch": 0.1}, duration=0.1)

        self.assertEqual(backend.holds, 0)
        self.assertEqual(backend.overlay_releases, 1)
        self.assertEqual(backend.current["mode"], "WALK_LOW")
        self.assertIn("release_overlay", backend.events)

    def test_project_policy_clamps_recoverable_manufacturer_limit(self):
        backend = FakeBackend(state(mode="STOP"))

        with Robot(
            backend=backend,
            safety="none",
            boundary_policy="project",
            max_velocity_rad_s=2.0,
            minimum_motion_duration_s=0.1,
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                result = motion.servo(
                    {"left_shoulder_pitch": 4.0}, duration=2.0
                )

        assert result["boundary_projected"] is True
        assert result["requested_target_q"][15] == 4.0
        assert result["applied_target_q"][15] <= 1.047001
        assert result["applied_target_q"][15] > 1.0

    def test_bilateral_shoulder_pitch_move_and_return(self):
        backend = FakeBackend(state(mode="STOP"))
        start = list(backend.current["command_q"])

        with Robot(
            backend=backend,
            gains={
                "left_shoulder_pitch": {"kp": 75, "kd": 0.5},
                "right_shoulder_pitch": {"kp": 75, "kd": 0.5},
            },
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.move_by(
                    {"left_shoulder_pitch": -10, "right_shoulder_pitch": -10},
                    unit="deg",
                    duration=3,
                )
                self.assertAlmostEqual(
                    backend.published[-1]["q"][15],
                    start[15] - math.radians(10),
                    places=7,
                )
                self.assertAlmostEqual(
                    backend.published[-1]["q"][22],
                    start[22] - math.radians(10),
                    places=7,
                )
                motion.return_to_start(duration=3)

        self.assertEqual(backend.published[-1]["q"], start)
        for command in backend.published:
            self.assertEqual(command["kp"][15], 75.0)
            self.assertEqual(command["kp"][22], 75.0)
            self.assertEqual(command["kd"][15], 0.5)
            self.assertEqual(command["kd"][22], 0.5)
            for index in range(31):
                if index not in (15, 22):
                    self.assertEqual(command["q"][index], start[index])

    def test_explicit_short_motion_duration_keeps_default_guard_opt_in(self):
        backend = FakeBackend(state(mode="STOP"))
        with Robot(
            backend=backend,
            minimum_motion_duration_s=0.8,
            max_velocity_rad_s=0.15,
            max_session_excursion_rad=math.radians(3),
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.move_by(
                    {"left_shoulder_roll": 3}, unit="deg", duration=0.8
                )
                motion.return_to_start(duration=0.8)

        self.assertAlmostEqual(
            max(command["q"][16] for command in backend.published),
            math.radians(3),
            places=7,
        )

    def test_configured_tracking_limit_faults_and_holds(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.current["motor_q"][15] = -0.06
        with self.assertRaisesRegex(RuntimeError, "tracking error exceeded 0.05"):
            with Robot(backend=backend, tracking_error_limit_rad=0.05) as robot:
                robot.prepare(mode="low")
                with robot.motion(safety="none") as motion:
                    motion.move_by(
                        {"left_shoulder_pitch": -0.01}, duration=3
                    )
        self.assertEqual(backend.holds, 1)

    def test_tracking_gate_can_be_explicitly_disabled(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.current["motor_q"][15] = -0.06
        with Robot(backend=backend, tracking_error_limit_rad=0.05) as robot:
            robot.prepare(mode="low")
            with robot.motion(safety="none", tracking_error_gate=False) as motion:
                motion.move_by({"left_shoulder_pitch": -0.01}, duration=3)
        self.assertGreater(len(backend.published), 1)
        self.assertEqual(backend.holds, 1)

    def test_research_guard_records_tracking_warning_and_continues(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.current["motor_q"][15] = 0.06

        with Robot(
            backend=backend,
            guard_mode="research",
            tracking_error_limit_rad=0.05,
            research_abort_multiplier=2.0,
            safety="none",
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.move_by(
                    {"left_shoulder_pitch": -0.01}, duration=3
                )
            report = robot.status()

        self.assertGreater(len(backend.published), 1)
        self.assertEqual(backend.holds, 1)
        self.assertEqual(len(motion.warning_events), 1)
        self.assertEqual(motion.warning_events[0]["kind"], "tracking_error")
        self.assertEqual(motion.warning_events[0]["joint"], "l_shoulder_pitch")
        self.assertEqual(report["guard_mode"], "research")
        self.assertEqual(report["last_motion_warnings"], motion.warning_events)

    def test_research_guard_keeps_absolute_tracking_ceiling(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.current["motor_q"][15] = 0.11

        with self.assertRaisesRegex(RuntimeError, "research absolute limit"):
            with Robot(
                backend=backend,
                guard_mode="research",
                tracking_error_limit_rad=0.05,
                research_abort_multiplier=2.0,
                safety="none",
            ) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.move_by(
                        {"left_shoulder_pitch": -0.01}, duration=3
                    )

        self.assertEqual(backend.published, [])
        self.assertEqual(backend.holds, 1)

    def test_research_guard_records_fixed_axis_drift_warning(self):
        class DriftBackend(FakeBackend):
            def snapshot(self):
                value = super().snapshot()
                if len(self.published) >= 2:
                    value["motor_q"] = list(value["motor_q"])
                    value["motor_q"][0] += 0.08
                return value

        backend = DriftBackend(state(mode="STOP"))
        with Robot(
            backend=backend,
            guard_mode="research",
            fixed_axis_drift_limit_rad=0.05,
            research_abort_multiplier=2.0,
            safety="none",
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.move_by(
                    {"left_shoulder_pitch": -0.01}, duration=3
                )

        self.assertGreater(len(backend.published), 2)
        self.assertEqual(backend.holds, 1)
        self.assertTrue(any(
            warning["kind"] == "fixed_axis_drift"
            and warning["joint"] == "waist_yaw"
            for warning in motion.warning_events
        ))
        self.assertTrue(any(
            sample["fixed_axis_drift_warning"] for sample in motion.trace
        ))

    def test_research_guard_keeps_absolute_fixed_axis_ceiling(self):
        class DriftBackend(FakeBackend):
            def snapshot(self):
                value = super().snapshot()
                if len(self.published) >= 2:
                    value["motor_q"] = list(value["motor_q"])
                    value["motor_q"][0] += 0.11
                return value

        backend = DriftBackend(state(mode="STOP"))
        with self.assertRaisesRegex(RuntimeError, "research absolute limit"):
            with Robot(
                backend=backend,
                guard_mode="research",
                fixed_axis_drift_limit_rad=0.05,
                research_abort_multiplier=2.0,
                safety="none",
            ) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.move_by(
                        {"left_shoulder_pitch": -0.01}, duration=3
                    )

        self.assertEqual(backend.holds, 1)

    def test_servo_can_rebase_commanded_axes_from_fresh_state(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.current["command_q"][15] = 0.0
        backend.current["motor_q"][15] = 0.2
        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")
            with robot.motion(safety="none", tracking_error_gate=False) as motion:
                motion.servo(
                    {"left_shoulder_pitch": 0.3},
                    duration=3,
                    rebase_from_state=True,
                )
        self.assertAlmostEqual(backend.published[0]["q"][15], 0.2)

    def test_walk_measured_start_captures_only_owned_axes_after_warmup(self):
        frame = dict(q=[0.0]*31, dq=[0.1]*31, tau=[0.2]*31,
                     kp=[20.0]*31, kd=[2.0]*31, kinematic_modes=[1]*5)
        frame["q"][29] = 0.1
        backend = FakeBackend(state(mode="WALK_LOW", other_writer=True,
            external_lowcmd=frame, external_lowcmd_age_s=0.01))
        backend.current["motor_q"][15] = -0.1
        backend.current["motor_q"][29] = 0.3
        backend.current["motor_q"][20] = 0.4
        backend.current["joint_q"][20] = 0.02
        class Warmup(NoSafetyLayer):
            def warmup(self, q):
                backend.current["motor_q"][15] = -0.2
                backend.current["joint_q"][20] = 0.04
                return super().warmup(q)
        with Robot(backend=backend, kinematic_modes=[1]*5,
                   walk_low_minimum_motion_duration_s=0.01) as robot:
            robot.prepare(mode="walk_low")
            with robot.motion(initial_position_source="measured", safety=Warmup()) as motion:
                self.assertEqual(motion._current_q[15], -0.2)
                self.assertEqual(motion._current_q[20], 0.04)
                motion.wait(0.02)
        for command in backend.published:
            self.assertEqual(command["q"][15], -0.2)
            self.assertEqual(command["q"][20], 0.04)
            for axis in (*range(15), 29, 30):
                for key in ("q", "dq", "tau", "kp", "kd"):
                    self.assertEqual(command[key][axis], frame[key][axis])

    def test_walk_measured_start_rejects_invalid_feedback_before_acquire(self):
        for fault in ("stale", "nonfinite", "out_of_range"):
            with self.subTest(fault=fault):
                backend = FakeBackend(state(mode="WALK_LOW"))
                with Robot(backend=backend) as robot:
                    robot.prepare(mode="walk_low")
                    if fault == "stale":
                        backend.current["fresh"] = False
                    else:
                        backend.current["motor_q"][15] = float("nan") if fault == "nonfinite" else 10.0
                    with self.assertRaises((RuntimeError, ValueError)):
                        with robot.motion(initial_position_source="measured"):
                            self.fail("invalid measured origin accepted")
                self.assertNotIn("acquire", backend.events)
                self.assertFalse(backend.published)

    def test_pjs_tracking_uses_joint_feedback_not_motor_feedback(self):
        backend = FakeBackend(state(mode="STOP"))
        # A parallel wrist motor coordinate is not directly comparable with
        # the PJS joint target.  The joint feedback is exactly on target while
        # the corresponding motor coordinate deliberately differs by 0.5 rad.
        backend.current["motor_q"][20] = 0.5
        backend.current["joint_q"][20] = 0.0

        with Robot(
            backend=backend,
            kinematic_modes=(0, 0, 0, 1, 0),
            tracking_error_limit_rad=0.05,
            safety="none",
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.servo({"left_wrist_roll": 0.01}, duration=3)

        self.assertTrue(backend.published)
        self.assertEqual(backend.holds, 1)

    def test_invalid_motion_is_rejected_before_first_publish(self):
        cases = [
            ({"not_a_joint": 1}, "deg", 3),
            ({"left_shoulder_pitch": 100}, "deg", 3),
            ({"left_shoulder_pitch": 1}, "turns", 3),
            ({"left_shoulder_pitch": 1}, "deg", 2.99),
        ]
        for delta, unit, duration in cases:
            with self.subTest(delta=delta, unit=unit, duration=duration):
                backend = FakeBackend(state(mode="STOP"))
                with self.assertRaises(ValueError):
                    with Robot(backend=backend) as robot:
                        robot.prepare(mode="low")
                        with robot.motion() as motion:
                            motion.move_by(delta, unit=unit, duration=duration)
                self.assertEqual(backend.published, [])
                self.assertEqual(backend.holds, 1)

    def test_manufacturer_limits_select_joint_or_motor_space(self):
        self.assertEqual(
            MANUFACTURER_LIMIT_PROFILE["joint_position_max"], JOINT_POSITION_MAX
        )
        self.assertEqual(
            MANUFACTURER_LIMIT_PROFILE["motor_position_max"], MOTOR_POSITION_MAX
        )

        # Waist roll has a deliberately different PJS/MS upper bound in the
        # deployed controller profile: 0.310 rad in joint space versus 0.870
        # rad in motor space.
        for modes, should_accept in (((0, 0, 0, 0, 0), True),
                                     ((1, 1, 1, 1, 1), False)):
            backend = FakeBackend(state(mode="STOP"))
            with Robot(backend=backend, kinematic_modes=modes) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    if should_accept:
                        motion.servo({"waist_roll": 0.5}, duration=3)
                    else:
                        with self.assertRaisesRegex(ValueError, "waist_roll"):
                            motion.servo({"waist_roll": 0.5}, duration=3)
            self.assertEqual(bool(backend.published), should_accept)

    def test_manufacturer_safe_set_profile_loads_all_ten_polygons(self):
        profile = ManufacturerSafeSet()
        self.assertEqual(len(profile.polygons), 10)
        self.assertEqual(profile.check([0.0] * 31, [0, 0, 0, 0, 0]), ())
        self.assertEqual(profile.check([0.0] * 31, [1, 1, 1, 1, 1]), ())

    def test_manufacturer_safe_set_hard_scale_preserves_polygon_center(self):
        profile = ManufacturerSafeSet()
        raw = profile.polygons[(3, "joint")]
        hard = raw.scaled(profile.coefficient)
        center = tuple(
            sum(vertex[index] for vertex in raw.vertices) / len(raw.vertices)
            for index in (0, 1)
        )
        hard_center = tuple(
            sum(vertex[index] for vertex in hard.vertices) / len(hard.vertices)
            for index in (0, 1)
        )
        for actual, expected_center in zip(hard_center, center):
            self.assertAlmostEqual(actual, expected_center, places=15)
        expected = tuple(
            center[index] + profile.coefficient * (raw.vertices[0][index] - center[index])
            for index in (0, 1)
        )
        for actual, expected_vertex in zip(hard.vertices[0], expected):
            self.assertAlmostEqual(actual, expected_vertex, places=15)
        self.assertTrue(hard.contains(center))
        self.assertFalse(hard.contains(hard.vertices[0]))

    def test_manufacturer_limit_is_checked_at_stream_sample(self):
        backend = FakeBackend(state(mode="STOP"))
        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.servo({"left_shoulder_pitch": 0.1}, duration=3)
        self.assertGreater(len(backend.published), 1)
        for command in backend.published:
            self.assertLessEqual(command["q"][15], JOINT_POSITION_MAX[15] + 1e-9)

    def test_manufacturer_safe_set_rejects_pairwise_target_before_publish(self):
        backend = FakeBackend(state(mode="STOP"))
        with Robot(backend=backend, kinematic_modes=(1, 1, 1, 1, 1)) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                # Both independent limits pass, but this roll/pitch pair is
                # outside the deployed left-wrist joint safe polygon.
                with self.assertRaisesRegex(ValueError, "wrist_L_joint"):
                    motion.servo(
                        {"left_wrist_roll": 0.8, "left_wrist_pitch": 0.3},
                        duration=3,
                    )
        self.assertEqual(backend.published, [])

    def test_stream_fault_stops_and_attempts_hold_once(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.stale_after = 2

        with self.assertRaisesRegex(RuntimeError, "fresh"):
            with Robot(backend=backend) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.move_by({"left_shoulder_pitch": -5}, unit="deg", duration=3)

        self.assertEqual(len(backend.published), 2)
        self.assertEqual(backend.holds, 1)
        self.assertEqual(backend.events.count("hold"), 1)

    def test_prepare_rejects_missing_torque_without_service_or_publish(self):
        backend = FakeBackend(state(torque_on=False, mode="STOP"))

        with self.assertRaisesRegex(RuntimeError, "torque"):
            with Robot(backend=backend) as robot:
                robot.prepare(mode="low")

        self.assertEqual(backend.events, ["connect", "close"])
        self.assertEqual(backend.published, [])
        self.assertEqual(backend.holds, 0)

    def test_prepare_failure_after_home_attempts_hold_once(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.fail_low_wait = True

        with self.assertRaisesRegex(RuntimeError, "LOW timeout"):
            with Robot(backend=backend) as robot:
                robot.prepare(mode="low")

        self.assertEqual(backend.holds, 1)
        self.assertEqual(backend.events.count("hold"), 1)

    def test_prepare_rechecks_mode_after_writer_quiet_window(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.after_quiet = {"mode": "LOW"}

        with self.assertRaisesRegex(RuntimeError, "STOP or HIGH"):
            with Robot(backend=backend) as robot:
                robot.prepare(mode="low")

        self.assertNotIn("home", backend.events)
        self.assertEqual(backend.holds, 0)

    def test_command_change_after_acquire_is_rejected_before_publish(self):
        backend = FakeBackend(state(mode="STOP"))
        changed = list(backend.current["command_q"])
        changed[0] += 0.001
        backend.after_acquire = {"command_q": changed}

        with self.assertRaisesRegex(RuntimeError, "changed before first publish"):
            with Robot(backend=backend) as robot:
                robot.prepare(mode="low")
                with robot.motion():
                    pass

        self.assertEqual(backend.published, [])
        self.assertEqual(backend.holds, 1)

    def test_uncommanded_motor_drift_faults_and_holds_once(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.motor_drift_after = 2

        with self.assertRaisesRegex(RuntimeError, "uncommanded motor drifted"):
            with Robot(backend=backend) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.move_by({"left_shoulder_pitch": -5}, unit="deg", duration=3)

        self.assertEqual(len(backend.published), 2)
        self.assertEqual(backend.holds, 1)

    def test_per_axis_fixed_drift_limit_allows_explicit_hoist_waist_drift(self):
        class HoistDriftBackend(FakeBackend):
            def snapshot(self):
                value = super().snapshot()
                if len(self.published) >= 2:
                    value["motor_q"] = list(value["motor_q"])
                    value["motor_q"][2] += 0.1
                return value

        backend = HoistDriftBackend(state(mode="STOP"))
        with Robot(
            backend=backend,
            fixed_axis_drift_limits={"waist_pitch": 0.15},
            safety="none",
        ) as robot:
            self.assertEqual(
                robot.status()["fixed_axis_drift_limits"], {"waist_pitch": 0.15}
            )
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.move_by({"left_shoulder_pitch": -0.01}, duration=3)

        self.assertGreater(len(backend.published), 2)
        self.assertTrue(motion.trace)
        drift_samples = [
            sample for sample in motion.trace
            if sample["fixed_axis_drift_axis"] == "waist_pitch"
        ]
        self.assertTrue(drift_samples)
        self.assertAlmostEqual(drift_samples[-1]["fixed_axis_drift_rad"], 0.1)
        self.assertAlmostEqual(drift_samples[-1]["fixed_axis_drift_limit_rad"], 0.15)

    def test_per_axis_fixed_drift_limit_still_faults_above_hoist_limit(self):
        class HoistDriftBackend(FakeBackend):
            def snapshot(self):
                value = super().snapshot()
                if len(self.published) >= 2:
                    value["motor_q"] = list(value["motor_q"])
                    value["motor_q"][2] += 0.16
                return value

        backend = HoistDriftBackend(state(mode="STOP"))
        with self.assertRaisesRegex(RuntimeError, r"waist_pitch.*limit=0.15"):
            with Robot(
                backend=backend,
                fixed_axis_drift_limits={"waist_pitch": 0.15},
                safety="none",
            ) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.move_by({"left_shoulder_pitch": -0.01}, duration=3)

        self.assertEqual(backend.holds, 1)

    def test_per_axis_override_does_not_mask_other_fixed_axis_violation(self):
        class MultiDriftBackend(FakeBackend):
            def snapshot(self):
                value = super().snapshot()
                if len(self.published) >= 2:
                    value["motor_q"] = list(value["motor_q"])
                    value["motor_q"][1] += 0.06
                    value["motor_q"][2] += 0.1
                return value

        backend = MultiDriftBackend(state(mode="STOP"))
        with self.assertRaisesRegex(RuntimeError, r"waist_roll.*limit=0.05"):
            with Robot(
                backend=backend,
                fixed_axis_drift_limits={"waist_pitch": 0.15},
                safety="none",
            ) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.move_by({"left_shoulder_pitch": -0.01}, duration=3)

        self.assertEqual(backend.holds, 1)

    def test_float32_gain_rounding_is_not_a_gain_change(self):
        backend = FakeBackend(state(mode="STOP"))
        backend.gain_rounding_after = 1

        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.wait(0.2)

        self.assertGreater(len(backend.published), 1)
        self.assertEqual(backend.holds, 1)

    def test_repeated_deltas_cannot_exceed_session_excursion(self):
        backend = FakeBackend(state(mode="STOP"))

        with self.assertRaisesRegex(ValueError, "session excursion"):
            with Robot(
                backend=backend,
                max_session_excursion_rad=math.radians(10),
            ) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.move_by({"left_shoulder_pitch": -6}, unit="deg", duration=3)
                    count = len(backend.published)
                    motion.move_by({"left_shoulder_pitch": -5}, unit="deg", duration=3)

        self.assertEqual(len(backend.published), count)
        self.assertEqual(backend.holds, 1)

    def test_code_gain_override_is_sent_only_on_supported_axis(self):
        backend = FakeBackend(state(mode="STOP"))

        with Robot(backend=backend,
                   gains={"left_shoulder_pitch": {"kp": 75, "kd": 0.5}}) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.servo({"left_shoulder_pitch": 5}, unit="deg", duration=3)

        for command in backend.published:
            self.assertEqual(command["kp"][15], 75.0)
            self.assertEqual(command["kd"][15], 0.5)
            self.assertEqual(command["kp"][:15], state()["kp"][:15])
            self.assertEqual(command["kp"][16:], state()["kp"][16:])

    def test_toml_config_and_duration_milliseconds(self):
        backend = FakeBackend(state(mode="STOP"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ig17.toml"
            xml = Path(directory) / "cyclonedds.xml"
            xml.write_text("<CycloneDDS/>\n")
            path.write_text(
                "[robot]\n"
                "namespace = 'igris_c_TEST'\n"
                "cyclonedds_xml = 'cyclonedds.xml'\n"
                "[motion]\n"
                "duration_unit = 'ms'\n"
                "[motion.gains.left_shoulder_pitch]\n"
                "kp = 70\n"
                "kd = 0.4\n"
            )
            with Robot(backend=backend, config=path) as robot:
                self.assertEqual(robot.namespace, "igris_c_TEST")
                self.assertEqual(robot.cyclonedds_xml, str(xml.resolve()))
                self.assertEqual(robot.status()["duration_unit"], "ms")
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.servo({"left_shoulder_pitch": 5}, unit="deg", duration=3000)

        self.assertAlmostEqual(backend.published[-1]["q"][15],
                               math.radians(5), places=7)
        self.assertEqual(backend.published[-1]["kp"][15], 70.0)
        self.assertEqual(backend.published[-1]["kd"][15], 0.4)

    def test_servo_uses_absolute_target_and_rejects_duration_unit(self):
        backend = FakeBackend(state(mode="STOP"))
        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                with self.assertRaises(ValueError):
                    motion.servo({"left_shoulder_pitch": 0.2}, duration=3000,
                                 duration_unit="minutes")
                motion.servo({"left_shoulder_pitch": 0.2}, duration=3000,
                             duration_unit="ms")

        self.assertAlmostEqual(backend.published[-1]["q"][15], 0.2, places=7)

    def test_all_31_joint_names_are_accepted(self):
        backend = FakeBackend(state(mode="STOP"))
        targets = {name: 0.0 for name in URDF_JOINT_NAMES}
        targets["l_elbow_pitch"] = -0.2
        targets["right_wrist_pitch"] = 0.2

        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.servo(targets, duration=3)

        self.assertAlmostEqual(backend.published[-1]["q"][18], -0.2, places=7)
        self.assertAlmostEqual(backend.published[-1]["q"][28], 0.2, places=7)

    def test_servo_accepts_an_ik_style_31_axis_vector(self):
        backend = FakeBackend(state(mode="STOP"))
        target = np.zeros(31, dtype=np.float64)
        target[15] = -0.2
        target[22] = -0.2

        with Robot(backend=backend) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.servo(target, duration=3)

        self.assertAlmostEqual(backend.published[-1]["q"][15], -0.2, places=7)
        self.assertAlmostEqual(backend.published[-1]["q"][22], -0.2, places=7)

    def test_manufacturer_gain_profile_is_sent_for_all_axes(self):
        backend = FakeBackend(
            state(
                mode="STOP",
                kp=list(MANUFACTURER_KP),
                kd=list(MANUFACTURER_KD),
            )
        )
        with Robot(backend=backend, gain_profile="manufacturer") as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.servo({"left_shoulder_pitch": -0.1}, duration=3)

        self.assertEqual(backend.published[-1]["kp"], list(MANUFACTURER_KP))
        self.assertEqual(backend.published[-1]["kd"], list(MANUFACTURER_KD))

    def test_stable_arm_preset_covers_both_arms_and_wrist_gains(self):
        expected_kp = {
            "l_shoulder_pitch": 200.0,
            "l_shoulder_roll": 150.0,
            "l_shoulder_yaw": 150.0,
            "l_elbow_pitch": 250.0,
            "l_wrist_yaw": 90.0,
            "l_wrist_roll": 90.0,
            "l_wrist_pitch": 400.0,
            "r_shoulder_pitch": 200.0,
            "r_shoulder_roll": 150.0,
            "r_shoulder_yaw": 150.0,
            "r_elbow_pitch": 250.0,
            "r_wrist_yaw": 90.0,
            "r_wrist_roll": 90.0,
            "r_wrist_pitch": 400.0,
        }
        self.assertEqual(set(STABLE_ARM_GAINS), set(expected_kp))
        self.assertEqual(
            {joint: pair["kp"] for joint, pair in STABLE_ARM_GAINS.items()},
            expected_kp,
        )
        expected_kd = {
            joint: (3.0 if "wrist" in joint else 5.0)
            for joint in STABLE_ARM_GAINS
        }
        self.assertEqual(
            {joint: pair["kd"] for joint, pair in STABLE_ARM_GAINS.items()},
            expected_kd,
        )

    def test_stable_arm_preset_is_sent_for_both_arms(self):
        backend = FakeBackend(state(mode="STOP"))
        with Robot(backend=backend, gains=STABLE_ARM_GAINS) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.wait(0.01)

        command = backend.published[-1]
        for joint, pair in STABLE_ARM_GAINS.items():
            axis = URDF_JOINT_NAMES.index(joint)
            self.assertEqual(command["kp"][axis], pair["kp"])
            self.assertEqual(command["kd"][axis], pair["kd"])

    def test_stable_default_preset_keeps_manufacturer_values_for_other_axes(self):
        backend = FakeBackend(state(
            mode="STOP",
            kp=list(MANUFACTURER_KP),
            kd=list(MANUFACTURER_KD),
        ))
        with Robot(backend=backend, gains=STABLE_DEFAULT_GAINS,
                   gain_profile="manufacturer", safety="none") as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.wait(0.01)

        command = backend.published[-1]
        stable_axes = {URDF_JOINT_NAMES.index(joint) for joint in STABLE_DEFAULT_GAINS}
        for axis in range(len(URDF_JOINT_NAMES)):
            if axis in stable_axes:
                continue
            self.assertEqual(command["kp"][axis], MANUFACTURER_KP[axis])
            self.assertEqual(command["kd"][axis], MANUFACTURER_KD[axis])
        for joint, pair in STABLE_NECK_GAINS.items():
            axis = URDF_JOINT_NAMES.index(joint)
            self.assertEqual(command["kp"][axis], 200.0)
            self.assertEqual(command["kd"][axis], 3.0)

    def test_default_toml_profiles_expose_stable_default_preset(self):
        expected = {joint: dict(pair) for joint, pair in STABLE_DEFAULT_GAINS.items()}
        config_dir = Path(__file__).resolve().parents[1] / "profiles"
        for name in ("ig17.toml", "ig17.hardware.toml"):
            with self.subTest(config=name):
                robot = Robot(backend=FakeBackend(state(mode="STOP")),
                              config=config_dir / name)
                self.assertEqual(robot.status()["gain_profile"], "manufacturer")
                self.assertEqual(robot.status()["gain_overrides"], expected)

    def test_compact_full_gain_arrays_are_accepted(self):
        backend = FakeBackend(state(mode="STOP"))
        gains = {
            "kp": [20.0] * 31,
            "kd": [0.2] * 31,
        }
        with Robot(backend=backend, gains=gains) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.wait(0.01)

        self.assertEqual(backend.published[-1]["kp"], [20.0] * 31)
        self.assertEqual(backend.published[-1]["kd"], [0.2] * 31)

    def test_custom_safety_layer_is_fail_closed_before_publish(self):
        class RejectingLayer:
            def warmup(self, q):
                return SafetyReport(False, ("test_reject",))

            def check(self, q):
                return SafetyReport(False, ("test_reject",))

            def validate(self, q):
                raise SafetyViolation("test_reject")

        backend = FakeBackend(state(mode="STOP"))
        with self.assertRaisesRegex(RuntimeError, "safety warmup"):
            with Robot(backend=backend, safety=RejectingLayer()) as robot:
                robot.prepare(mode="low")
                with robot.motion():
                    pass
        self.assertEqual(backend.published, [])
        self.assertEqual(backend.holds, 1)

    def test_none_safety_is_explicit_noop_but_manufacturer_preflight_remains(self):
        layer = NoSafetyLayer()
        self.assertTrue(layer.warmup([0.0] * 31).accepted)
        self.assertTrue(layer.check([0.0] * 31).accepted)
        self.assertTrue(layer.validate([0.0] * 31).accepted)

        configured = Robot(
            backend=FakeBackend(state(mode="STOP")),
            config={"motion": {"safety": "none"}},
        )
        self.assertEqual(configured.safety_name, "none")

        backend = FakeBackend(state(mode="STOP"))
        with Robot(
            backend=backend,
            safety="none",
            kinematic_modes=(1, 1, 1, 1, 1),
        ) as robot:
            self.assertEqual(robot.status()["safety"], "none")
            robot.prepare(mode="low")
            with robot.motion() as motion:
                motion.servo({"left_shoulder_pitch": 0.1}, duration=3)
        self.assertGreater(len(backend.published), 1)

        backend = FakeBackend(state(mode="STOP"))
        with Robot(
            backend=backend,
            safety="none",
            kinematic_modes=(1, 1, 1, 1, 1),
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                with self.assertRaisesRegex(ValueError, "wrist_L_joint"):
                    motion.servo(
                        {"left_wrist_roll": 0.8, "left_wrist_pitch": 0.3},
                        duration=3,
                    )
        self.assertEqual(backend.published, [])

    def test_pyroki_layer_uses_fk_collision_result(self):
        class Collision:
            def __init__(self):
                self.distance = np.asarray([0.02], dtype=np.float64)

            def compute_self_collision_distance(self, robot, q):
                self.last_q = np.asarray(q)
                return self.distance

        class Solver:
            sdk_limits = ([-1.0] * 31, [1.0] * 31)

            def __init__(self):
                self.robot = object()
                self.collision = Collision()

            def to_pyroki(self, q):
                return np.asarray(q, dtype=np.float64)

            class _Robot:
                @staticmethod
                def forward_kinematics(q):
                    return np.zeros((1, 7), dtype=np.float64)

        solver = Solver()
        solver.robot = Solver._Robot()
        layer = PyRokiSafetyLayer(solver=solver, collision_margin_m=0.01)
        report = layer.validate([0.0] * 31)
        self.assertTrue(report.accepted)
        self.assertFalse(report.boundary_recoverable)
        self.assertAlmostEqual(report.min_collision_distance_m, 0.02)
        solver.collision.distance = np.asarray([-0.001], dtype=np.float64)
        rejected = layer.check([0.0] * 31)
        self.assertTrue(rejected.boundary_recoverable)
        with self.assertRaisesRegex(SafetyViolation, "PyRoki safety"):
            layer.validate([0.0] * 31)

    def test_truncate_policy_publishes_last_safe_collision_boundary_then_holds(self):
        class CollisionLayer:
            def warmup(self, q):
                return self.check(q)

            def check(self, q):
                safe = q[15] >= -0.1
                return SafetyReport(
                    safe,
                    () if safe else ("test_collision_margin",),
                    0.01 if safe else -0.001,
                    boundary_recoverable=not safe,
                )

            def validate(self, q):
                report = self.check(q)
                if not report.accepted:
                    raise SafetyViolation("test collision")
                return report

        backend = FakeBackend(state(mode="STOP"))
        with Robot(
            backend=backend,
            safety=CollisionLayer(),
            boundary_policy="truncate",
        ) as robot:
            robot.prepare(mode="low")
            with robot.motion() as motion:
                result = motion.servo(
                    {"left_shoulder_pitch": -0.2}, duration=3
                )
                self.assertTrue(result["boundary_projected"])
                self.assertEqual(result["reason"], "test_collision_margin")
                self.assertAlmostEqual(result["min_collision_distance_m"], -0.001)
                self.assertGreater(result["projection_fraction"], 0.0)
                self.assertLess(result["projection_fraction"], 1.0)
                self.assertAlmostEqual(
                    result["applied_target_q"][15], -0.1, places=6
                )
                with self.assertRaisesRegex(RuntimeError, "prepare again"):
                    motion.wait(0.01)

            self.assertEqual(backend.holds, 1)
            self.assertEqual(backend.published[-1]["q"], result["applied_target_q"])
            self.assertTrue(motion.trace[-1]["boundary_projected"])
            self.assertEqual(
                robot.status()["last_motion_result"], result
            )

    def test_truncate_policy_still_rejects_nonrecoverable_safety_failure(self):
        class FailingLayer:
            def warmup(self, q):
                return SafetyReport(True)

            def check(self, q):
                return SafetyReport(False, ("fk_evaluation_failed",))

            def validate(self, q):
                raise SafetyViolation("fk_evaluation_failed")

        backend = FakeBackend(state(mode="STOP"))
        with self.assertRaisesRegex(SafetyViolation, "safety layer rejected"):
            with Robot(
                backend=backend,
                safety=FailingLayer(),
                boundary_policy="truncate",
            ) as robot:
                robot.prepare(mode="low")
                with robot.motion() as motion:
                    motion.servo({"left_shoulder_pitch": -0.1}, duration=3)
        self.assertEqual(backend.published, [])
        self.assertEqual(backend.holds, 1)


if __name__ == "__main__":
    unittest.main()
