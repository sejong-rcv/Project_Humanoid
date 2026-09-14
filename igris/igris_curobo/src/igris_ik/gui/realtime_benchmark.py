"""Live Viser overlay for the realtime GMR tracker benchmark."""

from __future__ import annotations

import math
from collections.abc import Callable
from threading import Condition, Thread
import time
from typing import Generic, TypeVar

import numpy as np

from igris_ik.assets import load_visual_urdf, urdf_configuration
from igris_ik.gmr import GmrTrajectory
from igris_ik.gui._viser_compat import viser_urdf_with_rgba
from igris_ik.gui.gmr_replay import _port
from igris_ik.ik import UpperBodyIK
from igris_ik.realtime.source import slerp_wxyz
from igris_ik.realtime.types import TrackerSample
from igris_ik.result import SolveResult


_RenderValue = TypeVar("_RenderValue")


class _LatestRenderWorker(Generic[_RenderValue]):
    """Render at a bounded rate without queueing stale visualization state."""

    def __init__(self, render: Callable[[_RenderValue], None], *, max_hz: float) -> None:
        if not callable(render):
            raise ValueError("render must be callable")
        rate = float(max_hz)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("max_hz must be finite and positive")
        self._render = render
        self._period_s = 1.0 / rate
        self._condition = Condition()
        self._pending: _RenderValue | None = None
        self._closed = False
        self._exception: BaseException | None = None
        self._thread = Thread(
            target=self._run,
            name="igris-viser-render",
            # daemon: this only draws. A render wedged in viser used to make close()'s join
            # time out and then hang the *interpreter* in threading._shutdown -- a Ctrl-C
            # printed the teleop summary and the process still needed SIGKILL (2026-09-07).
            daemon=True,
        )
        self._thread.start()

    def submit(self, value: _RenderValue) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("render worker is closed")
            self._pending = value
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            if not self._closed:
                self._closed = True
                self._condition.notify()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            raise TimeoutError("render worker did not stop")
        if self._exception is not None:
            raise self._exception

    def _run(self) -> None:
        next_render_at = 0.0
        try:
            while True:
                with self._condition:
                    while self._pending is None and not self._closed:
                        self._condition.wait()
                    if self._pending is None:
                        return
                    value = self._pending
                    self._pending = None
                remaining = next_render_at - time.monotonic()
                if remaining > 0.0:
                    with self._condition:
                        while remaining > 0.0 and not self._closed:
                            self._condition.wait(timeout=remaining)
                            if self._pending is not None:
                                value = self._pending
                                self._pending = None
                            remaining = next_render_at - time.monotonic()
                self._render(value)
                next_render_at = time.monotonic() + self._period_s
                with self._condition:
                    if self._closed and self._pending is None:
                        return
        except BaseException as exc:
            self._exception = exc
            with self._condition:
                self._closed = True
                self._condition.notify_all()


class RealtimeBenchmarkViewer:
    """Display the latest-only IK ghost, targets, and timing, over an optional GMR reference.

    ``trajectory=None`` is the live-tracker case (no recorded motion to compare against): the
    reference ghost and the moving root frame are dropped and the robot stays at the origin.
    """

    def __init__(
        self,
        ik: UpperBodyIK,
        trajectory: GmrTrajectory | None,
        *,
        port: int = 8080,
        deadline_ms: float = 16.67,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, UpperBodyIK):
            raise ValueError("ik must be an UpperBodyIK")
        if trajectory is not None and not isinstance(trajectory, GmrTrajectory):
            raise ValueError("trajectory must be a GmrTrajectory or None")
        deadline = float(deadline_ms)
        if not math.isfinite(deadline) or deadline <= 0.0:
            raise ValueError("deadline_ms must be finite and positive")
        self.ik = ik
        self.trajectory = trajectory
        self.deadline_ms = deadline
        self.port = _port(port)
        self.url = f"http://localhost:{self.port}"
        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/world/ground", width=4.0, height=4.0)
        initial_position, initial_wxyz = self._root_at(0.0)
        self.root = self.server.scene.add_frame(
            "/world/igris",
            position=initial_position,
            wxyz=initial_wxyz,
            show_axes=False,
        )
        self.urdf = load_visual_urdf(load_meshes=True)
        self.reference = (
            None
            if trajectory is None
            else viser_urdf_with_rgba(
                ViserUrdf,
                self.server,
                self.urdf,
                root_node_name="/world/igris/gmr_reference",
                rgba=(210, 210, 210, 0.32),
            )
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/world/igris/realtime_ik",
            rgba=(60, 170, 255, 0.72),
        )
        self.target_frames = {
            name: self.server.scene.add_frame(
                f"/world/igris/targets/{name}",
                axes_length=0.08,
                axes_radius=0.004,
            )
            for name in ("head", "left", "right")
        }
        q0 = urdf_configuration(self.urdf, ik.default_configuration())
        if self.reference is not None:
            self.reference.update_cfg(q0)
        self.ghost.update_cfg(q0)
        self.status = self.server.gui.add_text("IK", "waiting", disabled=True)
        self.diagnostics = self.server.gui.add_text(
            "Diagnostics", "no result", disabled=True
        )
        self.stream = self.server.gui.add_text("Stream", "waiting", disabled=True)
        self._processed = 0
        self._failed = 0
        self._deadline_misses = 0
        self._observed_drops = 0
        self._last_sequence = -1
        self._renderer = _LatestRenderWorker(
            lambda value: self.update(*value),
            max_hz=30.0,
        )

    def submit(self, sample: TrackerSample, result: SolveResult) -> None:
        """Submit without blocking the IK worker; stale render states are replaced."""
        if not isinstance(sample, TrackerSample):
            raise ValueError("sample must be a TrackerSample")
        if not isinstance(result, SolveResult):
            raise ValueError("result must be a SolveResult")
        self._renderer.submit((sample, result))

    def _root_at(self, motion_time_s: float) -> tuple[np.ndarray, np.ndarray]:
        if self.trajectory is None:
            return np.zeros(3), np.asarray([1.0, 0.0, 0.0, 0.0])
        source_position = min(
            max(0.0, float(motion_time_s) * self.trajectory.fps),
            self.trajectory.frame_count - 1,
        )
        lower = int(math.floor(source_position))
        upper = min(lower + 1, self.trajectory.frame_count - 1)
        alpha = 0.0 if lower == upper else source_position - lower
        position = (
            (1.0 - alpha) * self.trajectory.root_pos[lower]
            + alpha * self.trajectory.root_pos[upper]
        )
        return position, slerp_wxyz(
            self.trajectory.root_rot[lower], self.trajectory.root_rot[upper], alpha
        )

    def update(self, sample: TrackerSample, result: SolveResult) -> None:
        """Apply one processed sample; safe to use as ``on_processed``."""
        if not isinstance(sample, TrackerSample):
            raise ValueError("sample must be a TrackerSample")
        if not isinstance(result, SolveResult):
            raise ValueError("result must be a SolveResult")
        position, wxyz = self._root_at(sample.motion_time_s)
        self.root.position = position
        self.root.wxyz = wxyz
        if self.reference is not None:
            self.reference.update_cfg(urdf_configuration(self.urdf, sample.reference))
        self.ghost.update_cfg(urdf_configuration(self.urdf, result.configuration))
        for name, pose in (
            ("head", sample.targets.head),
            ("left", sample.targets.left),
            ("right", sample.targets.right),
        ):
            self.target_frames[name].position = pose.position
            self.target_frames[name].wxyz = pose.wxyz

        diagnostics = result.diagnostics
        solve_ms = diagnostics.solve_time_s * 1000.0
        age_ms = max(0.0, (time.monotonic() - sample.captured_at_s) * 1000.0)
        self._processed += 1
        self._failed += int(not result.success)
        self._deadline_misses += int(solve_ms > self.deadline_ms)
        if self._last_sequence >= 0:
            self._observed_drops += max(0, sample.sequence - self._last_sequence - 1)
        else:
            self._observed_drops += sample.sequence
        self._last_sequence = sample.sequence
        self.status.value = "SOLVED" if result.success else "IK_BLOCKED"
        reasons = ",".join(result.reasons) if result.reasons else "none"
        self.diagnostics.value = (
            f"reasons={reasons}"
            f" | head={diagnostics.head_orientation_error_rad:.4f} rad"
            f" | hands={diagnostics.max_hand_position_error_m * 1000.0:.3f} mm"
            f" | solve={solve_ms:.1f} ms"
        )
        self.stream.value = (
            f"sequence={sample.sequence} | age={age_ms:.1f} ms"
            f" | processed={self._processed} | sequence_gaps={self._observed_drops}"
            f" | failures={self._failed} | misses={self._deadline_misses}"
        )

    def close(self) -> None:
        try:
            self._renderer.close()
        finally:
            self.server.stop()
