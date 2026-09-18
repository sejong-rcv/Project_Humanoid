"""Native GMR seed reconstruction with shared trajectories and solver results."""
from dataclasses import replace
import time

from igris_ik.gmr import GmrTrajectory as NativeTrajectory, GmrUpperBodyReplay as NativeReplay
from igris_pyroki import RobotConfiguration
from igris_pyroki.gmr import GmrTrajectory
from . import _types as convert
from .upper_body import UpperBodyIK

__all__ = ["GmrTrajectory", "GmrUpperBodyReplay"]


class GmrUpperBodyReplay:
    def __init__(self, ik, trajectory):
        if not isinstance(ik, UpperBodyIK) or not isinstance(trajectory, GmrTrajectory):
            raise ValueError("use a cuRobo UpperBodyIK and shared GmrTrajectory")
        self.ik, self.trajectory = ik, trajectory
        with ik._lock:
            self.native = NativeReplay(ik.native, NativeTrajectory(
                trajectory.fps, trajectory.root_pos, trajectory.root_rot, trajectory.dof_pos))

    def reset(self):
        with self.ik._lock:
            self.native.reset()

    def targets(self, frame):
        with self.ik._lock:
            return convert.public_upper(self.native.targets(frame))

    def seed(self, frame):
        with self.ik._lock:
            return RobotConfiguration(self.native.seed(frame).q_sdk)

    def solve_frame(self, frame):
        started = time.perf_counter()
        with self.ik._lock:
            # Use the adapter's solve gates, including realtime rejection/rollback
            # when a streaming solver was supplied for an offline replay.
            result = self.ik.solve(self.seed(frame), self.targets(frame))
            if result.success:
                self.native._last_configuration = convert.configuration(result.configuration)
            return replace(result, diagnostics=replace(result.diagnostics,
                solve_time_s=time.perf_counter()-started))

    def solve_all(self, progress=None):
        self.reset()
        results = []
        for frame in range(self.trajectory.frame_count):
            results.append(self.solve_frame(frame))
            if progress is not None:
                progress(frame + 1, self.trajectory.frame_count)
        return tuple(results)
