from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from igris_pyroki.robot.trajectory_executor import TrajectoryExecutor
from igris_pyroki.robot.trajectory_planner import ArmJointTrajectory


def plan(frames: int = 6, rate_hz: float = 100.0) -> ArmJointTrajectory:
    values = np.zeros((frames, 31))
    values[:, 15:29] = np.arange(frames)[:, None] * 0.001
    return ArmJointTrajectory(
        rate_hz=rate_hz,
        full_q=values,
        duration_s=(frames - 1) / rate_hz,
        max_joint_velocity_rad_s=0.1,
        max_joint_acceleration_rad_s2=0.0,
    )


class JumpClock:
    def __init__(self, first_jump_s: float) -> None:
        self.now = 0.0
        self.first_jump_s = first_jump_s
        self.wait_calls = 0
        self.lock = threading.Lock()

    def __call__(self) -> float:
        with self.lock:
            return self.now

    def wait(self, delay_s: float) -> None:
        with self.lock:
            self.wait_calls += 1
            if self.wait_calls == 1:
                self.now += self.first_jump_s
            else:
                self.now += delay_s


class TrajectoryExecutorTest(unittest.TestCase):
    def test_executor_uses_wall_clock_index_and_skips_stale_frames(self) -> None:
        clock = JumpClock(0.035)
        submitted: list[int] = []
        executor = TrajectoryExecutor(clock=clock, wait=clock.wait)

        executor.start(plan(), lambda q, index: submitted.append(index) or True)
        executor.join(timeout=1.0)

        self.assertEqual(submitted[0], 0)
        self.assertIn(3, submitted)
        self.assertNotIn(1, submitted)
        self.assertNotIn(2, submitted)
        self.assertEqual(submitted[-1], 5)
        self.assertEqual(executor.status().skipped_samples, 2)
        self.assertAlmostEqual(executor.status().max_lateness_s, 0.005)
        self.assertAlmostEqual(executor.status().max_original_lateness_s, 0.025)
        timing = executor.timing_samples()[1]
        self.assertEqual(timing.next_index, 1)
        self.assertEqual(timing.target_index, 3)
        self.assertAlmostEqual(timing.original_deadline_s, .01)
        self.assertAlmostEqual(timing.wake_s, .035)

    def test_submit_duration_includes_slow_rejected_callback(self) -> None:
        clock = JumpClock(.01)
        executor = TrajectoryExecutor(clock=clock, wait=clock.wait)
        def reject(q, index):
            clock.now += .027
            return False
        executor.start(plan(), reject)
        executor.join(timeout=1.)
        self.assertAlmostEqual(executor.status().max_submit_duration_s, .027)
        self.assertFalse(executor.timing_samples()[0].accepted)
        self.assertTrue(executor.status().aborted)

    def test_freeze_stops_without_submitting_future_samples(self) -> None:
        submitted: list[int] = []
        reached_second = threading.Event()
        executor = TrajectoryExecutor()

        def submit(q: np.ndarray, index: int) -> bool:
            del q
            submitted.append(index)
            if index == 1:
                reached_second.set()
            return True

        executor.start(plan(frames=100, rate_hz=100.0), submit)
        self.assertTrue(reached_second.wait(timeout=0.5))
        executor.freeze()
        executor.join(timeout=1.0)

        status = executor.status()
        self.assertTrue(status.aborted)
        self.assertFalse(status.completed)
        self.assertLess(submitted[-1], 99)

    def test_false_submit_and_callback_exception_abort(self) -> None:
        for callback, expected in (
            (lambda q, index: False, "submit_rejected"),
            (lambda q, index: (_ for _ in ()).throw(RuntimeError("boom")), "boom"),
        ):
            with self.subTest(expected=expected):
                executor = TrajectoryExecutor(wait=lambda delay: None)
                executor.start(plan(frames=2), callback)
                executor.join(timeout=1.0)
                status = executor.status()
                self.assertTrue(status.aborted)
                self.assertIn(expected, status.error or "")

    def test_lifecycle_guards_and_status_snapshot(self) -> None:
        blocker = threading.Event()
        entered = threading.Event()

        def blocking_wait(delay_s: float) -> None:
            del delay_s
            entered.set()
            blocker.wait(timeout=1.0)

        executor = TrajectoryExecutor(wait=blocking_wait)
        executor.freeze()  # safe before start
        executor.start(plan(frames=3), lambda q, index: True)
        self.assertTrue(entered.wait(timeout=0.5))
        with self.assertRaisesRegex(RuntimeError, "already"):
            executor.start(plan(frames=3), lambda q, index: True)
        with self.assertRaises(TimeoutError):
            executor.join(timeout=0.001)
        status = executor.status()
        self.assertTrue(status.running)
        blocker.set()
        executor.freeze()
        executor.freeze()
        executor.join(timeout=1.0)

    def test_normal_run_submits_final_frame_and_reports_rate(self) -> None:
        executor = TrajectoryExecutor()
        submitted: list[int] = []
        executor.start(
            plan(frames=4, rate_hz=200.0),
            lambda q, index: submitted.append(index) or True,
        )
        executor.join(timeout=1.0)

        status = executor.status()
        self.assertEqual(submitted, [0, 1, 2, 3])
        self.assertTrue(status.completed)
        self.assertFalse(status.running)
        self.assertIsNotNone(status.effective_update_rate_hz)
        self.assertGreater(status.effective_update_rate_hz or 0.0, 100.0)


if __name__ == "__main__":
    unittest.main()
