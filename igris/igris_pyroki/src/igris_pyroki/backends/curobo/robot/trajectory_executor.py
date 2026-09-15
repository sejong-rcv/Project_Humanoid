"""Retain cuRobo's original-deadline stop gate for IGRIS trajectory records."""
from igris_ik.robot.trajectory_executor import TrajectoryExecutor as NativeExecutor
from igris_ik.robot.trajectory_planner import ArmJointTrajectory as NativeTrajectory
from igris_pyroki.robot.trajectory_planner import ArmJointTrajectory
from igris_pyroki.robot.trajectory_executor import ExecutorStatus
from .trajectory_planner import record


class TrajectoryExecutor(NativeExecutor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._max_submit_duration_s = 0.

    def start(self, plan, submit):
        if not isinstance(plan, ArmJointTrajectory):
            raise ValueError("plan must be an igris_pyroki ArmJointTrajectory")
        if not callable(submit):
            raise ValueError("submit must be callable")
        def measured_submit(frame, index):
            started = self._clock()
            try:
                return submit(frame, index)
            finally:
                duration = max(0., self._clock() - started)
                with self._lock:
                    self._max_submit_duration_s = max(self._max_submit_duration_s, duration)
        super().start(record(plan, NativeTrajectory), measured_submit)

    def status(self):
        from dataclasses import asdict
        with self._lock:
            raw = super().status()
            return ExecutorStatus(**asdict(raw), max_submit_duration_s=self._max_submit_duration_s)
