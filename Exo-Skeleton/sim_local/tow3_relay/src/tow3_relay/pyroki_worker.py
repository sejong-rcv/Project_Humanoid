from __future__ import annotations

import argparse
import logging
import math
from dataclasses import replace
from pathlib import Path
import signal
import socket
import stat
import threading
import time
from typing import Any, Callable

from .pyroki_protocol import (
    ControlMessage,
    PalmMode,
    ProtocolError,
    StateMessage,
    TargetMessage,
    parse_worker_request,
)
from .pyroki_state import LatestState, LatestStateMonitor


LOG = logging.getLogger(__name__)
ARM_SLICE = slice(15, 29)


class PalmSolverSession:
    def __init__(
        self,
        monitor: Any,
        ground_ik: Any,
        facing_ik: Any,
        approach_ik: Any,
        *,
        minimum_gap_m: float,
        state_timeout_s: float,
        solve_facing: Callable | None = None,
        solve_approach: Callable | None = None,
        solve_twist: Callable | None = None,
        palm_gap: Callable | None = None,
    ):
        if any(value is None for value in (
            solve_facing, solve_approach, solve_twist, palm_gap,
        )):
            from igris_pyroki.palm_approach import (
                palm_gap_m,
                solve_minimum_motion_palm_approach,
            )
            from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
            from igris_pyroki.palm_twist import solve_parallel_palm_twist

            solve_facing = solve_facing or solve_ground_aligned_facing_palms
            solve_approach = solve_approach or solve_minimum_motion_palm_approach
            solve_twist = solve_twist or solve_parallel_palm_twist
            palm_gap = palm_gap or palm_gap_m
        self.monitor = monitor
        self.ground_ik = ground_ik
        self.facing_ik = facing_ik
        self.approach_ik = approach_ik
        self.minimum_gap_m = float(minimum_gap_m)
        self.state_timeout_s = float(state_timeout_s)
        self.solve_facing = solve_facing
        self.solve_approach = solve_approach
        self.solve_twist = solve_twist
        self.palm_gap = palm_gap
        self._facing = None
        self._approach = None
        self._approach_max_m = self.minimum_gap_m
        self._last_arm_q = (0.0,) * 14
        self._twist_angle = 0.0
        self._twist_solution = None
        self._twist_step = math.radians(3.)
        self._twist_direction = 0
        self._held_target: TargetMessage | None = None

    def _target(
        self,
        control: ControlMessage,
        now: float,
        solution: Any | None,
        *,
        state: LatestState | None = None,
        reason: str = "",
    ) -> TargetMessage:
        if solution is None:
            arm_q = self._last_arm_q
            valid = False
        else:
            arm_q = tuple(float(value) for value in solution.q_sdk[ARM_SLICE])
            valid = bool(solution.success)
            if valid:
                self._last_arm_q = arm_q
            elif not reason:
                reasons = tuple(str(value) for value in solution.reasons)
                reason = ",".join(reasons) or "solver_failed"
        if not valid and not reason:
            reason = "solver_failed"
        return TargetMessage(
            version=2,
            sequence=control.sequence,
            sent_at=now,
            mode=control.mode,
            source_state_sequence=0 if state is None else state.sequence,
            source_state_at=(
                now if state is None else float(state.snapshot.received_at_s)
            ),
            arm_q=arm_q,
            approach_max_m=self._approach_max_m,
            valid=valid,
            reason=reason,
        )

    def _approach_for(self, gap_m: float) -> Any:
        span = self._approach_max_m - self.minimum_gap_m
        ratio = 0.0 if span <= 0.0 else (
            self._approach_max_m - float(gap_m)
        ) / span
        ratio = min(1.0, max(0.0, ratio))
        return self.solve_approach(
            self.approach_ik,
            self._facing,
            approach_ratio=ratio,
            minimum_gap_m=self.minimum_gap_m,
        )

    def _fresh_state(self, timestamp: float) -> tuple[LatestState | None, str]:
        latest = self.monitor.latest_state()
        if latest is None:
            return None, "lowstate_unavailable"
        age = timestamp - float(latest.snapshot.received_at_s)
        if age < 0.0 or age > self.state_timeout_s:
            return latest, "lowstate_stale"
        return latest, ""

    def _best_effort_twist(self, requested: float):
        """Bound work to two solves; advance only through valid nearby targets."""
        delta = requested - self._twist_angle
        direction = 1 if delta > 0 else -1 if delta < 0 else 0
        if direction == 0:
            return self._twist_solution, ""
        if direction != self._twist_direction:
            self._twist_step = math.radians(3.)
        self._twist_direction = direction
        step = min(abs(delta), self._twist_step)
        reason = ""
        for _ in range(2):
            angle = self._twist_angle + direction * step
            candidate = self.solve_twist(self.approach_ik, self._approach,
                                         twist_angle_rad=angle)
            if candidate.success:
                self._twist_angle = angle
                self._twist_solution = candidate
                self._twist_step = min(math.radians(3.), step * 1.5)
                return candidate, reason or ("step_limit" if abs(requested - angle) > 1e-8 else "")
            reason = ",".join(str(value) for value in candidate.reasons) or "solver_failed"
            step *= .5
            self._twist_step = max(math.radians(.05), step)
        return self._twist_solution, reason

    def handle(self, control: ControlMessage, *, now: float | None = None) -> TargetMessage:
        timestamp = time.monotonic() if now is None else float(now)
        if control.refresh_only:
            state, rejection = self._fresh_state(timestamp)
            held = self._held_target
            if rejection or held is None or held.mode is not control.mode:
                return self._target(control, timestamp, None, state=state,
                                    reason=rejection or "held_target_unavailable")
            # Liveness acknowledgement of an unchanged goal, NOT a new IK solve
            # or a claim that the robot has tracked the goal.
            return replace(held, sequence=control.sequence, sent_at=timestamp,
                           source_state_sequence=state.sequence,
                           source_state_at=float(state.snapshot.received_at_s))
        target = self._solve(control, now=timestamp)
        if control.mode is PalmMode.TOW3:
            self._held_target = None
        elif target.valid:
            self._held_target = target
        return target

    def _solve(self, control: ControlMessage, *, now: float | None = None) -> TargetMessage:
        timestamp = time.monotonic() if now is None else float(now)
        state: LatestState | None = None
        try:
            if control.mode is PalmMode.TOW3:
                return self._target(control, timestamp, None, reason="tow3_authority")
            state, rejection = self._fresh_state(timestamp)
            if rejection:
                return self._target(control, timestamp, None, state=state, reason=rejection)
            assert state is not None
            if control.mode is PalmMode.PALM_FACING:
                if state.snapshot.imu_wxyz is None:
                    return self._target(
                        control, timestamp, None, state=state, reason="imu_unavailable",
                    )
                facing = self.solve_facing(
                    self.ground_ik,
                    self.facing_ik,
                    state.snapshot.q_joint,
                    state.snapshot.imu_wxyz,
                    elbow_pitch_rad=None,
                )
                if facing.success:
                    self._facing = facing
                    self._approach = None
                    self._twist_solution = None
                    self._twist_angle = 0.0
                    self._approach_max_m = max(
                        self.minimum_gap_m,
                        float(self.palm_gap(facing.solved_hands)),
                    )
                return self._target(control, timestamp, facing, state=state)
            if self._facing is None:
                return self._target(
                    control, timestamp, None, state=state, reason="facing_required",
                )
            if control.mode is PalmMode.PALM_APPROACH:
                approach = self._approach_for(control.approach_gap_m)
                if approach.success:
                    self._approach = approach
                    self._twist_solution = approach
                    self._twist_angle = 0.0
                    self._twist_step = math.radians(3.)
                    self._twist_direction = 0
                return self._target(control, timestamp, approach, state=state)
            if control.mode is PalmMode.PALM_TWIST:
                if self._approach is None:
                    return self._target(
                        control, timestamp, None, state=state, reason="approach_required",
                    )
                twist, limitation = self._best_effort_twist(control.twist_angle_rad)
                return replace(self._target(control, timestamp, twist, state=state),
                               requested_twist_angle_rad=control.twist_angle_rad,
                               applied_twist_angle_rad=self._twist_angle,
                               limit_reason=limitation)
            return self._target(
                control, timestamp, None, state=state, reason="unsupported_mode",
            )
        except (ArithmeticError, RuntimeError, TypeError, ValueError) as exc:
            LOG.warning("PyRoki solve rejected: %s", exc)
            return self._target(
                control,
                timestamp,
                None,
                state=state,
                reason=f"solver_error:{type(exc).__name__}",
            )


def _remove_socket(socket_path: Path) -> None:
    try:
        mode = socket_path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise RuntimeError(f"refusing to replace non-socket path: {socket_path}")
    socket_path.unlink()


def _remove_ready_file(ready_file: Path | None) -> None:
    if ready_file is not None:
        ready_file.unlink(missing_ok=True)


def serve(
    socket_path: Path | str,
    session: PalmSolverSession,
    monitor: LatestStateMonitor,
    stop_event: threading.Event,
    ready_file: Path | str | None = None,
) -> None:
    socket_path = Path(socket_path)
    ready_path = Path(ready_file) if ready_file is not None else None
    _remove_ready_file(ready_path)
    _remove_socket(socket_path)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(socket_path))
            server.listen(1)
            if ready_path is not None:
                ready_path.write_text("ready\n", encoding="utf-8")
            server.settimeout(0.25)
            LOG.info("PyRoki palm worker listening on %s", socket_path)
            while not stop_event.is_set():
                try:
                    connection, _ = server.accept()
                except socket.timeout:
                    continue
                with connection:
                    connection.settimeout(0.25)
                    buffer = b""
                    while not stop_event.is_set():
                        try:
                            chunk = connection.recv(65536)
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                        if not chunk:
                            break
                        buffer += chunk
                        while b"\n" in buffer:
                            raw, buffer = buffer.split(b"\n", 1)
                            try:
                                message = parse_worker_request(raw.decode() + "\n")
                            except (ProtocolError, UnicodeDecodeError) as exc:
                                LOG.warning("ignored invalid relay request: %s", exc)
                                continue
                            if isinstance(message, StateMessage):
                                try:
                                    monitor.update(message)
                                except (TypeError, ValueError) as exc:
                                    LOG.warning("ignored invalid relay state: %s", exc)
                                continue
                            target = session.handle(message)
                            try:
                                connection.sendall(target.to_json_line().encode())
                            except OSError:
                                break
    finally:
        _remove_socket(socket_path)
        _remove_ready_file(ready_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Igris_pyroki palm target worker")
    parser.add_argument("--socket-path", default="/tmp/tow3-pyroki.sock")
    parser.add_argument("--minimum-palm-gap-m", type=float, default=0.10)
    parser.add_argument("--state-timeout-s", type=float, default=0.5)
    parser.add_argument("--ready-file")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    ready_file = Path(args.ready_file) if args.ready_file else None
    _remove_ready_file(ready_file)
    from igris_pyroki.solver import BimanualIK
    from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK

    ground_ik = WristAxisAlignmentIK()
    facing_ik = WristOrientationIK()
    approach_ik = BimanualIK()
    q0 = ground_ik.default_configuration()
    ground_ik.warmup(q0)
    facing_ik.warmup(q0)
    approach_ik.warmup(q0)
    monitor = LatestStateMonitor()
    session = PalmSolverSession(
        monitor,
        ground_ik,
        facing_ik,
        approach_ik,
        minimum_gap_m=args.minimum_palm_gap_m,
        state_timeout_s=args.state_timeout_s,
    )
    stop_event = threading.Event()

    def stop_handler(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    serve(args.socket_path, session, monitor, stop_event, ready_file)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
