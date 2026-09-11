from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.robot.motion import (
    BimanualMotionController,
    MotionState,
)
from igris_pyroki.robot.trajectory import ProfileSpec, TrajectoryLimits, generate_profile
from igris_pyroki.robot.trajectory_executor import ExecutorStatus
from igris_pyroki.robot.trajectory_planner import ArmJointTrajectory, PlannedArmTrajectory
from igris_pyroki.robot.types import (
    CommandFrame,
    ControlState,
    LowStateSnapshot,
    SessionStatus,
)


HANDS = HandPoses(
    Pose([0.4, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
    Pose([0.4, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
)
SPEC = ProfileSpec.symmetric_translation(
    axis="x", amplitude_m=0.02, duration_s=0.1, cycles=1
)
CHANGED_SPEC = ProfileSpec.symmetric_translation(
    axis="z", amplitude_m=0.02, duration_s=0.1, cycles=1
)
LIMITS = TrajectoryLimits(max_joint_velocity_rad_s=0.20)


def plan() -> PlannedArmTrajectory:
    poses = generate_profile(HANDS, SPEC)
    q = np.zeros((len(poses.samples), 31))
    command = ArmJointTrajectory(100.0, q, 0.1, 0.1, 0.2)
    return PlannedArmTrajectory(poses, command, 0.001, 0.01, 0.02, 1.0)


class FakeIK:
    def forward(self, capture: RobotConfiguration) -> HandPoses:
        return HANDS


class FakePlanner:
    def __init__(self) -> None:
        self.calls = 0
        self.release = threading.Event()
        self.release.set()

    def plan(self, capture, hands, spec, limits, *, rate_hz, progress):  # type: ignore[no-untyped-def]
        self.calls += 1
        progress(1, 2)
        self.release.wait(timeout=1.0)
        progress(2, 2)
        return plan()


class FakeSession:
    def __init__(self) -> None:
        self.state = ControlState.ACTIVE
        self.submission_count = 0
        self.freeze_count = 0
        self.release_count = 0
        self.deadline_misses = 0
        self.recent_misses = 0
        self.publish_rate_hz = 100.0
        self.command = np.zeros(31)

    def captured_configuration(self):  # type: ignore[no-untyped-def]
        return RobotConfiguration.from_sdk(np.zeros(31))

    def latest_command_frame(self):  # type: ignore[no-untyped-def]
        return CommandFrame(self.command, np.zeros(31), np.zeros(31), np.ones(31), np.ones(31))

    def latest_lowstate(self):  # type: ignore[no-untyped-def]
        return LowStateSnapshot(self.command, time.monotonic())

    def status(self):  # type: ignore[no-untyped-def]
        return SessionStatus(
            self.state,
            (),
            "fault" if self.state is ControlState.FAULT_LOCKED else None,
            0.01,
            0.01,
            100,
            self.deadline_misses,
            self.recent_misses,
            self.publish_rate_hz,
        )

    def submit_arm_configuration(self, configuration):  # type: ignore[no-untyped-def]
        if self.state is not ControlState.ACTIVE:
            return False
        self.submission_count += 1
        self.command = configuration.q_sdk.copy()
        return True

    def freeze_arms(self):  # type: ignore[no-untyped-def]
        self.freeze_count += 1

    def capture_arm_error_rad(self):  # type: ignore[no-untyped-def]
        return float(np.max(np.abs(self.command[15:29])))

    def release_control(self):  # type: ignore[no-untyped-def]
        self.release_count += 1
        self.state = ControlState.RELEASED


class FakeExecutor:
    def __init__(self) -> None:
        self.frozen = False
        self.started = False
        self._status = ExecutorStatus(False, False, False, 0, 0, 0.0, None, None)

    def start(self, command, submit):  # type: ignore[no-untyped-def]
        self.started = True
        self.submit = submit
        self.command = command
        self._status = ExecutorStatus(True, False, False, 0, 0, 0.0, 100.0, None)

    def freeze(self):  # type: ignore[no-untyped-def]
        self.frozen = True
        self._status = ExecutorStatus(False, False, True, 0, 0, 0.0, None, None)

    def join(self, timeout=None):  # type: ignore[no-untyped-def]
        return None

    def status(self):  # type: ignore[no-untyped-def]
        return self._status


class FakeRecorder:
    def __init__(self, *, fail_start: bool = False) -> None:
        self.fail_start = fail_start
        self.finished: str | None = None

    def start_run(self, profile, planned, *, metadata):  # type: ignore[no-untyped-def]
        if self.fail_start:
            raise OSError("log unavailable")

    def record_sample(self, *args):  # type: ignore[no-untyped-def]
        return None

    def record_event(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if not hasattr(self, 'events'):
            self.events = []
        self.events.append((args, kwargs))

    def finish(self, result):  # type: ignore[no-untyped-def]
        self.finished = result


def wait_for_state(controller: BimanualMotionController, state: MotionState) -> None:
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if controller.status().state is state:
            return
        time.sleep(0.001)
    raise AssertionError(f"motion did not reach {state.value}")


class RobotMotionTest(unittest.TestCase):
    def make_controller(self, **kwargs):  # type: ignore[no-untyped-def]
        session = kwargs.pop("session", FakeSession())
        planner = kwargs.pop("planner", FakePlanner())
        executors: list[FakeExecutor] = []

        def executor_factory():
            value = FakeExecutor()
            executors.append(value)
            return value

        controller = BimanualMotionController(
            session,
            FakeIK(),
            planner,
            recorder_factory=kwargs.pop("recorder_factory", FakeRecorder),
            executor_factory=kwargs.pop("executor_factory", executor_factory),
        )
        return controller, session, planner, executors

    def test_plan_does_not_submit_robot_commands(self) -> None:
        controller, session, _, _ = self.make_controller()
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)

        self.assertEqual(session.submission_count, 0)
        self.assertEqual(controller.status().progress, 1.0)
        controller.close()

    def test_submit_stage_timing_is_logged_with_trajectory_index(self) -> None:
        from unittest.mock import patch
        recorder = FakeRecorder()
        controller, _, _, executors = self.make_controller(recorder_factory=lambda: recorder)
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        controller.execute()
        with patch('igris_pyroki.robot.motion.time.perf_counter', side_effect=[1., 1.003, 1.007, 1.009]):
            self.assertTrue(executors[0].submit(np.zeros(31), 4))
        args, _ = recorder.events[-1]
        self.assertEqual(args[0], 'submit_stages')
        self.assertEqual(args[2]['target_index'], 4)
        self.assertAlmostEqual(args[2]['command_s'], .003)
        self.assertAlmostEqual(args[2]['state_s'], .004)
        self.assertAlmostEqual(args[2]['record_s'], .002)
        controller.close()

    def test_timing_rows_are_persisted_in_real_experiment_artifact(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from igris_pyroki.robot.experiment_log import ExperimentRecorder
        from igris_pyroki.robot.trajectory_executor import TrajectoryExecutor
        with tempfile.TemporaryDirectory() as folder:
            controller = BimanualMotionController(FakeSession(), FakeIK(), FakePlanner(),
                recorder_factory=lambda: ExperimentRecorder(folder),
                executor_factory=TrajectoryExecutor)
            controller.set_spec(SPEC, LIMITS)
            controller.start_plan()
            wait_for_state(controller, MotionState.PREVIEW_READY)
            controller.execute()
            controller._executor.join(timeout=1.)
            controller.poll()
            data = json.loads(next(Path(folder).glob('*/metadata.json')).read_text())
            events = data['events']
            stages = [e['details'] for e in events if e['name'] == 'submit_stages']
            timings = next(e['details']['samples'] for e in events if e['name'] == 'executor_timing')
            self.assertEqual(len(stages), data['sample_count'])
            self.assertEqual([r['target_index'] for r in stages], [r['target_index'] for r in timings])
            self.assertEqual(timings[-1]['target_index'], 10)
            self.assertTrue(all(r['submit_finished_s'] >= r['submit_started_s'] for r in timings))
            controller.close()

    def test_saved_plan_validator_blocks_before_executor_starts(self) -> None:
        planner = FakePlanner()
        def reject(*args):
            raise RuntimeError("saved_start_changed")
        planner.validate_execution = reject
        controller, session, _, executors = self.make_controller(planner=planner)
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        with self.assertRaisesRegex(RuntimeError, "saved_start_changed"):
            controller.execute()
        self.assertEqual(session.submission_count, 0)
        self.assertEqual(executors, [])
        controller.close()

    def test_changed_spec_invalidates_preview(self) -> None:
        controller, _, _, _ = self.make_controller()
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        controller.set_spec(CHANGED_SPEC, LIMITS)

        self.assertEqual(controller.status().state, MotionState.HOLD)
        with self.assertRaisesRegex(RuntimeError, "preview"):
            controller.execute()
        controller.close()

    def test_control_fault_aborts_executor_and_holds_last_command(self) -> None:
        controller, session, _, executors = self.make_controller()
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        controller.execute()
        session.state = ControlState.FAULT_LOCKED
        controller.poll()

        self.assertEqual(controller.status().state, MotionState.ABORTED)
        self.assertTrue(executors[-1].frozen)
        controller.close()

    def test_execute_requires_active_clean_session_and_recorder(self) -> None:
        session = FakeSession()
        controller, _, _, _ = self.make_controller(session=session)
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        session.state = ControlState.READY
        with self.assertRaisesRegex(RuntimeError, "ACTIVE"):
            controller.execute()
        session.state = ControlState.ACTIVE
        session.recent_misses = 1
        with self.assertRaisesRegex(RuntimeError, "miss"):
            controller.execute()
        session.recent_misses = 0
        controller.close()

        controller, _, _, _ = self.make_controller(
            recorder_factory=lambda: FakeRecorder(fail_start=True)
        )
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        with self.assertRaisesRegex(OSError, "log"):
            controller.execute()
        self.assertEqual(controller.status().state, MotionState.PREVIEW_READY)
        controller.close()

    def test_return_from_aborted_then_release(self) -> None:
        controller, session, _, executors = self.make_controller()
        controller.set_spec(SPEC, LIMITS)
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        controller.execute()
        controller.freeze()
        self.assertEqual(controller.status().state, MotionState.ABORTED)
        with self.assertRaisesRegex(RuntimeError, "Return"):
            controller.release_control()

        controller.return_to_capture()
        self.assertEqual(controller.status().state, MotionState.RETURNING)
        returning = executors[-1]
        returning._status = ExecutorStatus(False, True, False, 2, 0, 0.0, 100.0, None)
        session.command[:] = 0.0
        controller.poll()
        controller.release_control()
        self.assertEqual(session.release_count, 1)
        controller.close()


if __name__ == "__main__":
    unittest.main()
