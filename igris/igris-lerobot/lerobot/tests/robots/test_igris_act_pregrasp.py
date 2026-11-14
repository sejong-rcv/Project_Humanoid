"""Offline pre-grasp guards and runner integration; every IO boundary is mocked."""

import hashlib
import importlib.util
import io
import json
import tempfile
import threading
import unittest
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from lerobot.robots.igris_c.act_direct import InterpolatedTarget, polynomial_controls
from lerobot.robots.igris_c.act_pregrasp import ARMS, UPPER_BODY, PreGraspReset
from lerobot.robots.igris_c.core_safe_set import SafeSetPolygon

ROOT = Path(__file__).resolve().parents[2]
POSE = ROOT / "examples/igris/pre_grasp_pose.json"
INIT_POSE = ROOT / "examples/igris/init_pose_8125.json"
POSE_SHA = "d3ffe2517ac4e3eba0e6e1521450f49b9c5ee62e45b58e8c66c2fa0d85c5639e"
CONTRACT = SimpleNamespace(owned=(0, 1, 2, *range(15, 29)), fps=15, images={})
CFG = {
    "start_tolerance": 0.1,
    "max_action_step": 0.05,
    "max_tracking_error": 0.15,
    "tracking_error_gate": False,
    "interpolation_delay": 0.35,
    "max_velocity": 0.5,
    "max_acceleration": 3.0,
    "max_jerk": 100.0,
}


def target(initial=None, **cfg):
    return InterpolatedTarget(
        np.zeros(31) if initial is None else initial,
        CONTRACT,
        CONTRACT.owned,
        (np.full(31, -3.0), np.full(31, 3.0)),
        CFG | cfg,
    )


def reset_target(*, execute=False, initial=None, **cfg):
    return PreGraspReset(
        target(initial, **cfg), POSE, np.arange(31, dtype=float) + 10, np.ones(31), execute=execute
    )


def to_settling(reset):
    reset.key("p", 10.0, 10.0)
    reset.sample(10.0, reset.q)
    reset.sample(10.5, reset.q)
    end = reset.curve.start_s + reset.curve.duration_s
    reset.sample(end, reset.goal)
    return end


class PreGraspGuards(unittest.TestCase):
    def setUp(self):
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def test_exact_viser_pose_preserves_supplied_inference_gains(self):
        reset = reset_target()
        self.assertEqual(reset.pose_sha256, POSE_SHA)
        np.testing.assert_array_equal(reset.arm_q, json.loads(POSE.read_text())["positions"])
        reset.transition("ready_gains", 1.0)
        _, kp, kd = reset.sample(1.25, reset.q)
        np.testing.assert_array_equal(kp, np.arange(31, dtype=float) + 10)
        np.testing.assert_array_equal(kd, np.ones(31))

    def test_rejects_wrong_contract_nonfinite_and_partial_arm_ownership(self):
        original = json.loads(POSE.read_text())
        cases = (
            {"schema": "wrong"},
            {"coordinate_space": "motor"},
            {"unit": "deg"},
            {"joint_names": original["joint_names"][::-1]},
            {"positions": [0.0] * 13},
            {"positions": [float("nan")] * 14},
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pose.json"
            for changed in cases:
                with self.subTest(changed=changed):
                    path.write_text(json.dumps(original | changed))
                    with self.assertRaises(ValueError):
                        PreGraspReset(target(), path, np.ones(31), np.ones(31), execute=False)
        incomplete = target()
        incomplete.axes.remove(28)
        with self.assertRaisesRegex(ValueError, "both complete arms"):
            PreGraspReset(incomplete, POSE, np.ones(31), np.ones(31), execute=False)

    def test_exact_pose_is_rejected_instead_of_projected(self):
        limited = target(boundary_policy="project")
        limited.lower[18] = -1.0
        with self.assertRaisesRegex(ValueError, "joint limits"):
            PreGraspReset(limited, POSE, np.ones(31), np.ones(31), execute=False)

    def test_waist_and_arms_return_directly_with_one_bounded_segment(self):
        pose = json.loads(INIT_POSE.read_text())
        initial = np.zeros(31)
        initial[UPPER_BODY] = pose["positions"]
        initial[:3] = [0.25, -0.03, -0.05]
        initial[[15, 22]] += 0.1
        initial[3:15] = 0.12
        initial[29:] = [0.2, -0.2]
        reset = PreGraspReset(target(initial), INIT_POSE, np.ones(31), np.ones(31), execute=True)
        self.assertEqual(reset.pose_axes, UPPER_BODY)
        self.assertTrue(reset.key("p", 10.0, 10.0))
        reset.sample(10.0, initial)
        reset.sample(10.5, initial)
        self.assertEqual(reset.phase, "moving")
        duration = reset.curve.duration_s
        times = np.linspace(10.5, 10.5 + duration, 1001)
        poses = reset.curve.sample(times)
        expected = initial.copy()
        expected[UPPER_BODY] = pose["positions"]
        np.testing.assert_allclose(poses[0], initial, atol=1e-12)
        np.testing.assert_allclose(poses[-1], expected, atol=1e-12)
        # Every axis stays between the current pose and final target; no intermediate HOME waypoint.
        self.assertTrue(np.all(poses >= np.minimum(initial, expected) - 1e-10))
        self.assertTrue(np.all(poses <= np.maximum(initial, expected) + 1e-10))
        others = sorted(set(range(31)) - set(UPPER_BODY))
        np.testing.assert_array_equal(
            poses[:, others], np.broadcast_to(initial[others], (len(times), len(others)))
        )
        for coefficients in (reset.curve.coefficients, reset.curve.stop_coefficients):
            reset.target._positions(polynomial_controls(coefficients, duration))
            for order, limit in enumerate(reset.target.derivative_limits, 1):
                self.assertLessEqual(
                    np.max(abs(polynomial_controls(coefficients, duration, order))), limit + 1e-8
                )
        end = float(times[-1])
        reset.sample(end, expected)
        away = expected.copy()
        away[1] += 0.11
        reset.sample(end + 0.1, away)
        reset.sample(end + 0.4, away)
        self.assertEqual(reset.phase, "settling")
        reset.sample(end + 0.5, expected)
        reset.sample(end + 0.8, expected)
        self.assertEqual(reset.phase, "waiting")
        moving = [e for e in reset.events if e["phase"] == "moving"]
        self.assertEqual(len(moving), 1)
        np.testing.assert_array_equal(moving[0]["goal"], expected)

    def test_init_pose_rejects_missing_waist_ownership_invalid_values_and_unsafe_waist(self):
        original = json.loads(POSE.read_text())
        original.update(
            schema="igris-init-pose-v1",
            joint_names=["waist_yaw", "waist_roll", "waist_pitch", *original["joint_names"]],
            positions=[0.0, 0.0, 0.0, *original["positions"]],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "init.json"
            for positions in (
                original["positions"][1:],
                [float("nan"), *original["positions"][1:]],
                [4.0, *original["positions"][1:]],
                [0.0, 2.0, 2.0, *original["positions"][3:]],
            ):
                path.write_text(json.dumps(original | {"positions": positions}))
                with self.subTest(positions=positions), self.assertRaises(ValueError):
                    PreGraspReset(
                        target(boundary_policy="project"), path, np.ones(31), np.ones(31), execute=False
                    )
            path.write_text(json.dumps(original))
            for missing in range(3):
                source = target()
                source.axes.remove(missing)
                with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "ownership"):
                    PreGraspReset(source, path, np.ones(31), np.ones(31), execute=False)

    def test_finishes_validated_braking_tail_then_only_moves_arms(self):
        initial = np.zeros(31)
        initial[3:15] = np.linspace(0.01, 0.12, 12)
        initial[29:] = [0.2, -0.2]
        source = target(initial)
        goal, velocity = initial.copy(), np.zeros(31)
        goal[[0, 15]], velocity[[0, 15]] = 0.03, 0.02
        source.curve.retarget(10.0, goal, 1.0, velocity=velocity)
        # Validate this incoming segment/tail before handing it to manual control.
        for coefficients in (source.curve.coefficients, source.curve.stop_coefficients):
            source._positions(polynomial_controls(coefficients, 1.0))
            for order, limit in enumerate(source.derivative_limits, 1):
                self.assertLessEqual(np.max(abs(polynomial_controls(coefficients, 1.0, order))), limit)
        source.q = source.curve.sample(10.3)
        source.pending = (goal, velocity, 10.3)
        reset = PreGraspReset(source, POSE, np.ones(31), np.ones(31), execute=False)
        original_curve = source.curve
        self.assertTrue(reset.key("p", 10.3, 10.3))
        self.assertIsNone(source.pending)
        self.assertIs(reset.curve, original_curve)
        for now in np.linspace(10.3, 12.0, 60):
            q, kp, kd = reset.sample(float(now), reset.q)
            np.testing.assert_array_equal(q, original_curve.sample(now))
            np.testing.assert_array_equal(kp, reset.kp)
            np.testing.assert_array_equal(kd, reset.kd)
        self.assertEqual(reset.phase, "ready_gains")
        stopped = reset.q.copy()
        self.assertGreater(stopped[0], source.q[0])
        reset.sample(12.5, stopped)
        self.assertEqual(reset.phase, "moving")
        others = sorted(set(range(31)) - set(ARMS))
        for now in np.linspace(12.5, 12.5 + reset.curve.duration_s, 60):
            q, _, _ = reset.sample(float(now), reset.q)
            np.testing.assert_array_equal(q[others], stopped[others])
        np.testing.assert_array_equal(reset.q[ARMS], reset.arm_q)
        self.assertEqual(reset.phase, "settling")

    def test_whole_path_and_stop_tail_obey_position_polygon_and_derivative_bounds(self):
        reset = reset_target()
        reset.plan(1.0)
        duration = reset.curve.duration_s
        self.assertGreaterEqual(duration, 3.0)
        for coefficients in (reset.curve.coefficients, reset.curve.stop_coefficients):
            reset.target._positions(polynomial_controls(coefficients, duration))
            for order, limit in enumerate(reset.target.derivative_limits, 1):
                self.assertLessEqual(
                    np.max(abs(polynomial_controls(coefficients, duration, order))), limit + 1e-8
                )
        # Also evaluate the actual trajectory independently of its Bernstein bounds.
        times = np.linspace(1.0, 1.0 + 2 * duration, 2001)
        reset.target._positions(reset.curve.sample(times))
        for order, limit in enumerate(reset.target.derivative_limits, 1):
            self.assertLessEqual(np.max(abs(reset.curve.sample(times, order))), limit + 1e-8)
            np.testing.assert_allclose(reset.curve.sample([1.0, 1.0 + duration], order), 0, atol=1e-10)

    def test_plan_rechecks_coupled_safe_set(self):
        reset = reset_target(boundary_policy="project")
        reset.target.polygons = [
            SafeSetPolygon(
                "restricted wrist",
                "wrist_L",
                "joint",
                20,
                21,
                ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)),
                "test",
                0.0,
            )
        ]
        with self.assertRaisesRegex(ValueError, "coupled safe set"):
            reset.plan(1.0)
        self.assertEqual(reset.phase, "policy")

    def test_measured_arrival_needs_continuous_quarter_second_and_manual_space(self):
        reset = reset_target(execute=True)
        end = to_settling(reset)
        reset.key("space", end, end)
        self.assertEqual(reset.phase, "settling")
        reset.sample(end + 0.01, reset.q)
        reset.sample(end + 0.249, reset.q)
        self.assertEqual(reset.phase, "settling")
        away = reset.q.copy()
        away[0] += 0.11  # An owned waist mismatch also prevents measured arrival.
        reset.sample(end + 0.25, away)
        self.assertIsNone(reset.arrived_since)
        reset.sample(end + 0.3, reset.q)
        reset.sample(end + 0.56, reset.q)
        self.assertEqual(reset.phase, "waiting")
        entered = reset.entered_at
        reset.key("space", entered - 0.01, entered + 0.01)
        reset.sample(entered + 20, reset.q)
        self.assertEqual(reset.phase, "waiting")
        reset.key("space", entered + 20, entered + 20)
        self.assertEqual(reset.phase, "restore_gains")
        phases = [event["phase"] for event in reset.events]
        self.assertEqual(phases, ["braking", "ready_gains", "moving", "settling", "waiting", "restore_gains"])

    def test_wider_policy_start_preserves_pose_arrival_precision_and_wait(self):
        reset = reset_target(execute=True, start_tolerance=0.4)
        measured = np.zeros(31)
        measured[0] = 0.011253
        predicted = measured.copy()
        predicted[0] = -0.350658
        reset.target.check_start(predicted, measured)
        predicted[0] = measured[0] - 0.4001
        with self.assertRaisesRegex(ValueError, "start mismatch.*waist_yaw"):
            reset.target.check_start(predicted, measured)

        end = to_settling(reset)
        away = reset.q.copy()
        away[0] += 0.3
        reset.sample(end + 0.01, away)
        reset.sample(end + 0.3, away)
        self.assertEqual(reset.phase, "settling")
        self.assertIsNone(reset.arrived_since)
        near = reset.q.copy()
        near[0] += 0.19
        reset.sample(end + 0.4, near)
        reset.sample(end + 0.64, near)
        self.assertEqual(reset.phase, "settling")
        reset.sample(end + 0.66, near)
        self.assertEqual(reset.phase, "waiting")

    def test_measured_arrival_timeout_even_when_tracking_gate_is_relaxed(self):
        reset = reset_target(execute=True)
        end = to_settling(reset)
        away = reset.q.copy()
        away[18] += 0.11
        reset.sample(end + 5.0, away)
        with self.assertRaisesRegex(TimeoutError, "measured arrival failed"):
            reset.sample(end + 5.001, away)

    def test_contact_completion_keeps_finite_tracking_and_ownership_guards(self):
        source = target(tracking_error_gate=False)
        reset = PreGraspReset(source, POSE, np.ones(31), np.ones(31), execute=True, arrival_axes=())
        reset.plan(10.0)
        end = 10.0 + reset.curve.duration_s
        measured = reset.goal.copy()
        measured[17] += 0.26389
        reset.sample(end, measured)
        self.assertEqual(reset.phase, "waiting")
        self.assertEqual(reset.events[-1]["completion_criterion"], "trajectory_complete")
        self.assertAlmostEqual(source.tracking_error_rad, 0.26389)
        self.assertEqual(source.tracking_error_axis, 17)
        source.cfg["tracking_error_gate"] = True
        with self.assertRaisesRegex(ValueError, "tracking error"):
            reset.sample(end + 0.01, measured)
        with self.assertRaisesRegex(ValueError, "finite"):
            reset.sample(end + 0.02, np.full(31, np.nan))
        with self.assertRaisesRegex(ValueError, "owned joints"):
            PreGraspReset(source, POSE, np.ones(31), np.ones(31), execute=True, arrival_axes=(3,))

    def test_shadow_arrival_is_command_preview_but_preserves_tracking_and_finite_guards(self):
        reset = reset_target(execute=False)
        end = to_settling(reset)
        reset.sample(end + 0.01, np.zeros(31))
        reset.sample(end + 0.27, np.zeros(31))
        self.assertEqual(reset.phase, "waiting")
        self.assertGreater(reset.events[-1]["measured_error_rad"], 1.0)
        with self.assertRaises(ValueError):
            reset.sample(end + 0.28, np.full(31, np.nan))
        reset.target.cfg["tracking_error_gate"] = True
        with self.assertRaisesRegex(ValueError, "tracking error"):
            reset.sample(end + 0.29, np.zeros(31))

    def test_constant_inference_gains_and_resume_require_new_first_frame_start_check(self):
        reset = reset_target()
        reset.key("p", 10.0, 10.0)
        reset.sample(10.0, reset.q)
        _, kp, kd = reset.sample(10.25, reset.q)
        np.testing.assert_array_equal(kp, np.arange(31, dtype=float) + 10)
        np.testing.assert_array_equal(kd, np.ones(31))
        reset.sample(10.5, reset.q)
        end = reset.curve.start_s + reset.curve.duration_s
        reset.sample(end, reset.goal)
        reset.sample(end + 0.01, reset.q)
        reset.sample(end + 0.27, reset.q)
        start = end + 0.3
        reset.key("space", start, start)
        for elapsed in (0.0, 0.25, 0.499, 0.5):
            _, kp, kd = reset.sample(start + elapsed, reset.q)
            np.testing.assert_array_equal(kp, np.arange(31, dtype=float) + 10)
            np.testing.assert_array_equal(kd, np.ones(31))
            self.assertEqual(reset.phase, "resuming" if elapsed == 0.5 else "restore_gains")
        resumed = target(reset.q)
        mismatched = reset.q[list(CONTRACT.owned)].copy()
        mismatched[3] += 0.101
        with self.assertRaisesRegex(ValueError, "start mismatch.*left_shoulder_pitch"):
            resumed.submit(0, 100, 100, mismatched, reset.q, 100)
        self.assertEqual(resumed.seq, -1)
        resumed.submit(0, 100, 100, reset.q[list(CONTRACT.owned)], reset.q, 100)
        self.assertEqual(resumed.seq, 0)
        with self.assertRaisesRegex(TimeoutError, "fresh ACT result"):
            reset.sample(start + 10.501, reset.q)


class RunnerIntegration(unittest.TestCase):
    def test_web_stop_before_start_opens_no_robot_or_sensor_process(self):
        spec = importlib.util.spec_from_file_location(
            "idle_runner", ROOT / "examples/igris/run_act_direct.py"
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            output = Path(folder)
            (output / "model.safetensors").write_bytes(b"fake weights")
            cfg = runner.arguments(["--config_path", str(ROOT / "examples/igris/act_inference_1kg40.yaml")])
            cfg["checkpoint"] = folder
            stack.enter_context(
                patch.object(
                    runner, "load_contract", return_value=(CONTRACT, CONTRACT.owned, {}, (None, None))
                )
            )
            remote = stack.enter_context(patch("lerobot.robots.igris_c.act_server.RemoteActInference"))
            dds = stack.enter_context(patch.object(runner, "DirectDDS"))
            processes = stack.enter_context(patch.object(runner.mp, "get_context"))
            web = MagicMock()
            web.started.wait.return_value = False
            web.stopped.is_set.return_value = True
            with self.assertRaisesRegex(KeyboardInterrupt, "before start"):
                runner.run(cfg, {}, output, web=web)
            remote.return_value.close.assert_called_once()
            dds.assert_not_called()
            processes.assert_not_called()

    def test_reset_resume_uses_one_mock_writer_and_new_target_generation(self):
        for output_mode in ("shadow", "dds"):
            for web_enabled in (False, True):
                with self.subTest(output_mode=output_mode, web=web_enabled):
                    self.run_mock(output_mode, web_enabled)

    def test_web_waist_return_resumes_from_new_17_axis_origin(self):
        for output_mode in ("shadow", "dds"):
            with self.subTest(output_mode=output_mode):
                self.run_mock(output_mode, True, INIT_POSE)

    def test_start_reaches_init_pose_before_first_policy_then_keeps_manual_pause(self):
        for output_mode in ("shadow", "dds"):
            with self.subTest(output_mode=output_mode):
                self.run_mock(output_mode, True, INIT_POSE, start_at_pose=True)

    def test_failed_initial_arrival_never_starts_policy(self):
        self.run_mock("dds", True, INIT_POSE, start_at_pose=True, fail_arrival=True)

    def test_initial_sensor_failure_never_arms_writer(self):
        self.run_mock("dds", True, INIT_POSE, start_at_pose=True, fail_sensor=True)

    def run_mock(
        self,
        output_mode,
        web_enabled,
        pose_file=POSE,
        *,
        start_at_pose=False,
        fail_arrival=False,
        fail_sensor=False,
    ):
        spec = importlib.util.spec_from_file_location(
            "pregrasp_runner", ROOT / "examples/igris/run_act_direct.py"
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            output = Path(folder)
            (output / "model.safetensors").write_bytes(b"offline fake weights")
            cfg = runner.arguments(
                [
                    "--checkpoint",
                    folder,
                    "--dataset-info",
                    "/unused",
                    "--output-dir",
                    folder,
                    "--input-mode",
                    "live",
                    "--output-mode",
                    output_mode,
                    "--cyclonedds-xml",
                    "/unused",
                    "--pjs-provenance-confirmed",
                    "--pregrasp-pose",
                    str(pose_file),
                    *(["--init-pose-on-start"] if start_at_pose else []),
                    "--seconds",
                    "0.1",
                    "--stop-file",
                    str(output / "stop"),
                ]
            )
            if fail_arrival:
                cfg["tracking_error_gate"] = False
            clock = SimpleNamespace(now=100.0, listener=None, paused=False, resumed=False)
            measured = np.zeros(31)
            if pose_file != POSE:
                measured[:3] = [0.2, -0.02, -0.03]
            generations, submitted_targets, resets = [], [], []
            listener = MagicMock()
            writer = MagicMock()
            dds = MagicMock(frame="offline-test", writer=None)
            dds.arm.side_effect = lambda enabled: setattr(dds, "writer", writer if enabled else None)
            dds.snapshot.side_effect = lambda: {
                "joint_q": measured.copy(),
                "low_at": clock.now,
                "web": {"command": {"position": measured.copy(), "kp": [10.0] * 31, "kd": [1.0] * 31}},
            }
            context = MagicMock()
            shared = MagicMock()
            shared.get_lock.return_value = nullcontext()
            context.Array.return_value = shared
            generation = SimpleNamespace(value=int(start_at_pose))
            context.Value.return_value = generation
            context.Pipe.return_value = (MagicMock(), MagicMock())
            context.Pipe.return_value[0].recv.return_value = (
                ("error", "sensor unavailable") if fail_sensor else ("ready",)
            )
            worker = context.Process.return_value
            worker.pid = 123
            worker.is_alive.return_value = False
            web = None
            if web_enabled:
                from lerobot.robots.igris_c.act_web import ActWebControl

                # Exercise the real command/state queue without binding an HTTP server here.
                web = ActWebControl.__new__(ActWebControl)
                web.lock = threading.Lock()
                web.started, web.stopped = threading.Event(), threading.Event()
                web.shutdown_requested = threading.Event()
                web.policies = {}
                web.state, web.pending = {"phase": "idle"}, None
                web.command("start")
                remote = stack.enter_context(patch("lerobot.robots.igris_c.act_server.RemoteActInference"))
                remote.return_value.server_pid = 123

            class ObservedReset(PreGraspReset):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    resets.append(self)

            def listen(callback):
                clock.listener = callback
                return listener

            def sleep(seconds):
                clock.now += seconds
                ready = web.state["phase"] == "policy" if web else clock.listener is not None
                if ready and not clock.paused:
                    clock.paused = True
                    if web:
                        web.command("pause")
                        with self.assertRaises(RuntimeError):
                            web.command("resume")
                    else:
                        clock.listener("p")
                        clock.listener("space")  # Too early; must not cause automatic resume.
                elif (
                    resets
                    and resets[-1].phase == "waiting"
                    and (not web or web.state["phase"] == "waiting")
                    and not clock.resumed
                ):
                    clock.resumed = True
                    if web:
                        web.command("resume")
                    else:
                        clock.listener("space")
                if clock.now > 150:
                    raise AssertionError("mock runner did not terminate")

            def receive(pipe, process, current, q, durations, *, generation):
                generations.append(generation)
                if generation < 0 or (current.seq >= 0 and clock.now - current.observed < 1 / 15):
                    return False
                submitted_targets.append((generation, current))
                current.submit(current.seq + 1, clock.now, clock.now, q[list(CONTRACT.owned)], q, clock.now)
                durations.append(0.001)
                return True

            def message(types, q, kp, kd, tick, frame):
                np.testing.assert_array_equal(kp, np.full(31, 10.))
                np.testing.assert_array_equal(kd, np.ones(31))
                if not fail_arrival:
                    measured[:] = q  # Ideal feedback is entirely synthetic, including in "dds" mode.
                return MagicMock()

            factory = stack.enter_context(patch.object(runner, "DirectDDS", return_value=dds))
            stack.enter_context(
                patch.object(
                    runner,
                    "load_contract",
                    return_value=(CONTRACT, CONTRACT.owned, {}, (np.full(31, -3.0), np.full(31, 3.0))),
                )
            )
            stack.enter_context(patch.object(runner.mp, "get_context", return_value=context))
            stack.enter_context(patch.object(runner, "message_types", return_value=object()))
            stack.enter_context(patch.object(runner, "lowcmd", side_effect=message))
            stack.enter_context(patch.object(runner, "receive_latest", side_effect=receive))
            # Virtual ticks do not allow a real background IO thread to drain at wall-clock speed.
            records = []
            command_log = SimpleNamespace(
                write=records.append, check=lambda: None,
                close=lambda: {"submitted": len(records), "written": len(records), "error": None},
            )
            stack.enter_context(patch.object(runner, "AsyncCommandLog", return_value=command_log))
            timing_class = runner.SenderTiming
            stack.enter_context(patch.object(runner, "SenderTiming",
                                             side_effect=lambda: timing_class(clock=lambda: clock.now)))
            stack.enter_context(patch.object(runner.time, "monotonic", side_effect=lambda: clock.now))
            stack.enter_context(patch.object(runner.time, "sleep", side_effect=sleep))
            stack.enter_context(patch.object(runner.sys.stdin, "isatty", return_value=not web_enabled))
            stack.enter_context(patch("lerobot.utils.keyboard_input.TerminalKeyListener", side_effect=listen))
            stack.enter_context(patch("lerobot.robots.igris_c.act_pregrasp.PreGraspReset", ObservedReset))
            stack.enter_context(redirect_stdout(io.StringIO()))
            result = {"dds_write_attempts": 0, "dds_writes": 0}
            if fail_sensor:
                with self.assertRaisesRegex(RuntimeError, "sensor unavailable"):
                    runner.run(cfg, result, output, web=web)
                dds.arm.assert_not_called()
                writer.write.assert_not_called()
                dds.close.assert_called_once()
                self.assertFalse(submitted_targets)
                return
            if fail_arrival:
                with self.assertRaisesRegex(TimeoutError, "measured arrival failed"):
                    runner.run(cfg, result, output, web=web)
                self.assertEqual(generation.value, 1)
                self.assertFalse(submitted_targets)
                self.assertNotIn("policy", [event["phase"] for event in resets[-1].events])
                dds.close.assert_called_once()
                return
            runner.run(cfg, result, output, web=web)
            factory.assert_called_once()
            dds.connect.assert_called_once()
            dds.arm.assert_called_once_with(output_mode == "dds")
            dds.close.assert_called_once()
            if web:
                listener.start.assert_not_called()
                remote.assert_called_once_with(cfg)
                self.assertEqual(web.state["phase"], "policy")
            else:
                listener.start.assert_called_once()
                listener.stop.assert_called_once()
            context.Process.assert_called_once()
            self.assertIs(context.Process.call_args.kwargs["args"][-1], generation)
            first_generation = 2 if start_at_pose else 0
            last_generation = first_generation + 2
            context.Value.assert_called_once_with("i", int(start_at_pose))
            self.assertEqual(generation.value, last_generation)
            self.assertEqual(set(generations), {-1, first_generation, last_generation})
            first = next(t for g, t in submitted_targets if g == first_generation)
            fresh = next(t for g, t in submitted_targets if g == last_generation)
            if start_at_pose:
                np.testing.assert_allclose(first.initial[resets[-1].pose_axes], resets[-1].pose_q, atol=1e-12)
            self.assertIsNot(first, fresh)
            np.testing.assert_allclose(fresh.initial[ARMS], resets[-1].arm_q, atol=1e-12)
            np.testing.assert_allclose(fresh.initial[resets[-1].pose_axes], resets[-1].pose_q, atol=1e-12)
            phases = [event["phase"] for event in result["pregrasp"]["events"]]
            self.assertEqual(
                phases,
                (
                    ["ready_gains", "moving", "settling", "waiting", "restore_gains", "resuming", "policy"]
                    if start_at_pose
                    else []
                )
                + [
                    "braking",
                    "ready_gains",
                    "moving",
                    "settling",
                    "waiting",
                    "restore_gains",
                    "resuming",
                    "policy",
                ],
            )
            self.assertEqual(
                result["pregrasp"]["pose_sha256"], hashlib.sha256(pose_file.read_bytes()).hexdigest()
            )
            self.assertEqual(
                result["pregrasp"]["arrival_feedback"],
                "robot" if output_mode == "dds" else "command_preview",
            )
            self.assertGreater(result["command_count"], 300)
            np.testing.assert_allclose(result["intervals_ms"], 10, atol=1e-8)
            self.assertEqual(writer.write.call_count, result["command_count"] if output_mode == "dds" else 0)
            commands = records
            for row in commands:
                np.testing.assert_array_equal(row["kp"], np.full(31, 10.))
                np.testing.assert_array_equal(row["kd"], np.ones(31))
            resumed_at = result["pregrasp"]["events"][-1]["at"]
            final_policy = [
                row
                for row in commands
                if row["control_phase"] == "policy" and row["policy_generation"] == last_generation
            ]
            self.assertGreaterEqual(final_policy[-1]["at"] - resumed_at, cfg["seconds"] - 0.011)
            self.assertLessEqual(final_policy[-1]["at"] - resumed_at, cfg["seconds"] + 1e-9)
            self.assertTrue(all(row["policy_generation"] == last_generation for row in final_policy))
            if start_at_pose:
                approach = [row for row in commands if row["policy_generation"] == 1]
                self.assertTrue(approach)
                self.assertTrue(all(row["policy_seq"] == -1 for row in approach))
                self.assertTrue(all(row["control_phase"] != "policy" for row in approach))
            held = [row for row in commands if row["control_phase"] == "waiting"]
            self.assertTrue(held)
            for row in held:
                np.testing.assert_allclose(np.asarray(row["q"])[ARMS], resets[-1].arm_q, atol=1e-12)
                np.testing.assert_allclose(
                    np.asarray(row["q"])[resets[-1].pose_axes], resets[-1].pose_q, atol=1e-12
                )
                self.assertEqual(row["policy_generation"], last_generation - 1)


if __name__ == "__main__":
    unittest.main()
