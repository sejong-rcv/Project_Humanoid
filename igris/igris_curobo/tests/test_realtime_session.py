from __future__ import annotations

from threading import Event
import unittest

import numpy as np

from igris_ik import Pose, RobotConfiguration, UpperBodyTargets
from igris_ik.realtime.types import TrackerSample
from igris_ik.result import IKDiagnostics, SolveResult
from tests.cuda import CUDA_AVAILABLE


def _sample(sequence: int, captured_at_s: float = 1.0) -> TrackerSample:
    pose = Pose([0.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0])
    return TrackerSample(
        sequence=sequence,
        captured_at_s=captured_at_s,
        motion_time_s=sequence / 90.0,
        targets=UpperBodyTargets(pose, pose, pose),
        reference=RobotConfiguration.from_sdk(np.zeros(31)),
    )


def _result(success: bool = True, solve_time_s: float = 0.010) -> SolveResult:
    diagnostics = IKDiagnostics(
        solve_time_s=solve_time_s,
        left_position_error_m=0.003,
        right_position_error_m=0.004,
        left_orientation_error_rad=0.005,
        right_orientation_error_rad=0.006,
        head_orientation_error_rad=0.002,
        used_global=False,
    )
    return SolveResult(
        configuration=RobotConfiguration.from_sdk(np.zeros(31)),
        success=success,
        collision_free=True,
        reasons=() if success else ("hand_position_residual",),
        diagnostics=diagnostics,
    )


class _FastSolver:
    @staticmethod
    def default_configuration() -> RobotConfiguration:
        return RobotConfiguration.from_sdk(np.zeros(31))

    def warmup(self, configuration: RobotConfiguration) -> None:
        self.warmed = configuration

    def solve(self, configuration, targets) -> SolveResult:
        return _result()


class _BlockingSolver(_FastSolver):
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()
        self.calls = 0

    def solve(self, configuration, targets) -> SolveResult:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            if not self.release.wait(timeout=2.0):
                raise TimeoutError("test did not release solver")
        return _result()


class _FailingSolver(_FastSolver):
    def solve(self, configuration, targets) -> SolveResult:
        return _result(success=False, solve_time_s=0.020)


class RealtimeSessionTest(unittest.TestCase):
    def test_metric_percentile_storage_is_bounded_to_latest_window(self) -> None:
        from igris_ik.realtime.metrics import RealtimeMetrics

        metrics = RealtimeMetrics(max_samples=2)
        for milliseconds in (1.0, 2.0, 3.0):
            metrics.record_result(
                _result(solve_time_s=milliseconds / 1000.0),
                solve_ms=milliseconds,
                sample_age_ms=milliseconds * 10.0,
                deadline_ms=100.0,
            )
        snapshot = metrics.snapshot(0)
        self.assertEqual(snapshot.solve_ms_p50, 2.5)
        self.assertEqual(snapshot.solve_ms_max, 3.0)
        self.assertEqual(snapshot.sample_age_ms_p50, 25.0)

    def test_slow_solver_drops_stale_samples_and_publishes_monotonic_sequence(self) -> None:
        from igris_ik.realtime.session import RealtimeIKSession

        solver = _BlockingSolver()
        published: list[int] = []
        session = RealtimeIKSession(
            solver,
            on_result=lambda sample, result: published.append(sample.sequence),
            clock_ns=lambda: 2_000_000_000,
        )
        session.start()
        session.publish(_sample(1))
        self.assertTrue(solver.started.wait(timeout=1.0))
        session.publish(_sample(2))
        session.publish(_sample(3))
        solver.release.set()
        session.close()
        session.join(timeout=2.0)

        self.assertEqual(published, [1, 3])
        snapshot = session.snapshot()
        self.assertEqual(snapshot.produced_samples, 3)
        self.assertEqual(snapshot.consumed_samples, 2)
        self.assertEqual(snapshot.published_results, 2)
        self.assertEqual(snapshot.dropped_samples, 1)
        self.assertEqual(snapshot.pending_samples, 0)

    def test_failed_result_is_counted_and_still_published(self) -> None:
        from igris_ik.realtime.session import RealtimeIKSession

        published = []
        processed = []
        session = RealtimeIKSession(
            _FailingSolver(),
            on_result=lambda sample, result: published.append(result),
            on_processed=lambda sample, result: processed.append(result),
            ik_deadline_ms=16.67,
            clock_ns=lambda: 2_000_000_000,
        )
        session.start()
        session.publish(_sample(1))
        session.close()
        session.join(timeout=1.0)

        snapshot = session.snapshot()
        # solve() always returns its best configuration, so the command still goes out.
        self.assertEqual(len(published), 1)
        self.assertFalse(published[0].success)
        self.assertEqual(len(processed), 1)
        self.assertFalse(processed[0].success)
        self.assertEqual(snapshot.published_results, 1)
        self.assertEqual(snapshot.failed_solves, 1)
        self.assertEqual(snapshot.deadline_misses, 1)
        self.assertEqual(snapshot.solve_ms_p50, 20.0)
        self.assertEqual(snapshot.max_hand_position_error_mm, 4.0)
        self.assertEqual(snapshot.max_head_orientation_error_rad, 0.002)

    def test_callback_exception_is_raised_by_join(self) -> None:
        from igris_ik.realtime.session import RealtimeIKSession

        def fail(sample, result) -> None:
            raise RuntimeError("callback failed")

        session = RealtimeIKSession(
            _FastSolver(), on_result=fail, clock_ns=lambda: 2_000_000_000
        )
        session.start()
        session.publish(_sample(1))
        session.close()
        with self.assertRaisesRegex(RuntimeError, "callback failed"):
            session.join(timeout=1.0)

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_real_upper_body_solver_processes_reachable_sample(self) -> None:
        from igris_ik.ik import UpperBodyIK
        from igris_ik.realtime.session import RealtimeIKSession

        ik = UpperBodyIK()
        configuration = ik.default_configuration()
        sample = TrackerSample(
            sequence=0,
            captured_at_s=1.0,
            motion_time_s=0.0,
            targets=ik.forward(configuration),
            reference=configuration,
        )
        published = []
        session = RealtimeIKSession(
            ik,
            on_result=lambda tracker_sample, result: published.append(result),
            clock_ns=lambda: 2_000_000_000,
        )
        session.start()
        session.publish(sample)
        session.close()
        session.join(timeout=10.0)

        self.assertEqual(len(published), 1)
        self.assertTrue(published[0].success)
        self.assertTrue(np.isfinite(session.snapshot().solve_ms_p50))


if __name__ == "__main__":
    unittest.main()
