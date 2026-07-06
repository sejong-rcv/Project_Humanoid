"""Shared diagnostics, replay, plotting, and math helpers for smcho teleop scripts."""
from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np


DEFAULT_SLOW_IK_WARN_MS = 50.0
DEFAULT_EE_PLOT_PREFIX = "ee_tracking"
DEFAULT_REPLAY_DROP_STALE_FRAMES = True
DEFAULT_PLOT_SINGULARITY = True
DEFAULT_SINGULARITY_FD_EPS = 1e-4


def rot_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to roll/pitch/yaw."""
    rot = np.asarray(rot, dtype=float)
    sy = float(np.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0]))
    if sy > 1e-6:
        return np.asarray(
            [
                np.arctan2(rot[2, 1], rot[2, 2]),
                np.arctan2(-rot[2, 0], sy),
                np.arctan2(rot[1, 0], rot[0, 0]),
            ],
            dtype=float,
        )
    return np.asarray(
        [
            np.arctan2(-rot[1, 2], rot[1, 1]),
            np.arctan2(-rot[2, 0], sy),
            0.0,
        ],
        dtype=float,
    )


def rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    """Convert roll/pitch/yaw to a rotation matrix."""
    roll, pitch, yaw = np.asarray(rpy, dtype=float)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


class RuntimeDiagnostics:
    """Collect source/IK/non-IK/apply timing so bottlenecks are visible by layer."""

    def __init__(self) -> None:
        self.started_at = time.perf_counter()
        self.frame_count = 0
        self.source_frame_count = 0
        self.ik_count = 0
        self.apply_count = 0
        self.replay_dropped_count = 0
        self.frame_ms: list[float] = []
        self.non_ik_ms: list[float] = []
        self.stage_ms: dict[str, list[float]] = {}
        self.seq_gaps: list[int] = []

    def record_frame(
        self,
        stage_ms: dict[str, float],
        frame_elapsed_ms: float,
        *,
        source_frames: int,
        seq_gap: int | None,
        did_ik: bool,
        did_apply: bool,
        replay_dropped: int = 0,
    ) -> None:
        self.frame_count += 1
        self.source_frame_count += int(source_frames)
        self.ik_count += int(did_ik)
        self.apply_count += int(did_apply)
        self.replay_dropped_count += int(replay_dropped)
        self.frame_ms.append(float(frame_elapsed_ms))
        self.non_ik_ms.append(float(frame_elapsed_ms) - float(stage_ms.get("ik", 0.0)))
        if seq_gap is not None:
            self.seq_gaps.append(int(seq_gap))
        for key, value in stage_ms.items():
            self.stage_ms.setdefault(key, []).append(float(value))

    def elapsed_s(self) -> float:
        return max(time.perf_counter() - self.started_at, 1e-9)

    @staticmethod
    def _summary(values: list[float], unit: str = "ms") -> str:
        if not values:
            return "n/a"
        arr = np.asarray(values, dtype=float)
        return (
            f"avg={float(np.mean(arr)):.2f}{unit} "
            f"min={float(np.min(arr)):.2f}{unit} "
            f"p95={float(np.percentile(arr, 95)):.2f}{unit} "
            f"max={float(np.max(arr)):.2f}{unit}"
        )

    @staticmethod
    def _hz(count: int, elapsed_s: float) -> float:
        return float(count) / max(float(elapsed_s), 1e-9)

    def print_summary(self, left_robot, right_robot) -> None:
        elapsed = self.elapsed_s()
        print("Runtime layer summary:")
        print(f"    elapsed={elapsed:.2f}s")
        print(
            "    source input: "
            f"frames_seen={self.source_frame_count} "
            f"approx_hz={self._hz(self.source_frame_count, elapsed):.2f}Hz "
            f"replay_dropped={self.replay_dropped_count}"
        )
        if self.seq_gaps:
            seq_arr = np.asarray(self.seq_gaps, dtype=float)
            print(
                "    source seq_gap: "
                f"avg={float(np.mean(seq_arr)):.2f} "
                f"p95={float(np.percentile(seq_arr, 95)):.2f} "
                f"max={int(np.max(seq_arr))}"
            )
        print(
            "    receiver loop: "
            f"processed={self.frame_count} "
            f"hz={self._hz(self.frame_count, elapsed):.2f}Hz "
            f"frame_time={self._summary(self.frame_ms)}"
        )
        print(
            "    IK solver: "
            f"solves={self.ik_count} "
            f"hz={self._hz(self.ik_count, elapsed):.2f}Hz "
            f"time={self._summary(self.stage_ms.get('ik', []))}"
        )
        print(f"    non-IK receiver time: {self._summary(self.non_ik_ms)}")
        for key in (
            "feedback",
            "target_extract",
            "fk_delta",
            "start_gate",
            "joint_delta",
            "ee_plot_sample",
            "apply",
            "drain",
            "json",
            "squeeze",
            "status_log",
        ):
            if key in self.stage_ms:
                print(f"        {key}: {self._summary(self.stage_ms[key])}")
        print(
            "    robot target handoff: "
            f"apply_calls={self.apply_count} "
            f"hz={self._hz(self.apply_count, elapsed):.2f}Hz "
            f"set_target_time={self._summary(self.stage_ms.get('apply', []))}"
        )
        print_robot_stream_summary(left_robot, right_robot)


def print_robot_stream_summary(left_robot, right_robot) -> None:
    """Print actual background MIT move_mit streaming statistics."""
    print("Robot MIT stream summary:")
    for name, robot in (("left", left_robot), ("right", right_robot)):
        stats = robot.stream_stats()
        print(
            f"    {name}: "
            f"target_hz={stats.get('target_hz', 0.0):.2f}Hz "
            f"actual_hz={stats.get('actual_hz', 0.0):.2f}Hz "
            f"sends={int(stats.get('send_count', 0.0))} "
            f"send_avg={stats.get('send_avg_ms', 0.0):.2f}ms "
            f"send_max={stats.get('send_max_ms', 0.0):.2f}ms "
            f"overruns={int(stats.get('overrun_count', 0.0))} "
            f"errors={int(stats.get('error_count', 0.0))}"
        )


class DebugLog:
    """Centralized human-readable diagnostics for IK and tracking."""

    @staticmethod
    def side_has_issue(side_info: dict) -> bool:
        limit_violation = side_info.get("limit_violation")
        return (
            side_info.get("valid") is False
            or side_info.get("returned_hold") is True
            or (limit_violation is not None and float(limit_violation) > 0.0)
        )

    @staticmethod
    def ik_has_issue(info: dict) -> bool:
        return DebugLog.side_has_issue(info.get("left_info", {})) or DebugLog.side_has_issue(
            info.get("right_info", {})
        )

    @staticmethod
    def cm_mm(value: object) -> str:
        if value is None:
            return "n/a"
        meters = float(value)
        return f"{100.0 * meters:.2f}cm ({1000.0 * meters:.1f}mm)"

    @staticmethod
    def ms(value: object) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.2f}ms"

    @staticmethod
    def limit_detail(side_info: dict) -> str:
        violation = side_info.get("limit_violation")
        if violation is not None and float(violation) <= 1e-9:
            return "none"
        joint = side_info.get("limit_joint")
        side = side_info.get("limit_side")
        value = side_info.get("limit_joint_value")
        lower = side_info.get("limit_lower")
        upper = side_info.get("limit_upper")
        if joint is None or side is None or value is None or lower is None or upper is None:
            return "n/a"
        return f"j{joint}:{side} value={float(value):.4f} bounds=({float(lower):.4f},{float(upper):.4f})"

    @staticmethod
    def slow_ik(received: int, ik_elapsed_ms: float, info: dict) -> None:
        bimanual_time = info.get("bimanual_solve_time_ms")
        if bimanual_time is not None:
            print(
                f"[{received}] slow IK; total={ik_elapsed_ms:.2f}ms > {DEFAULT_SLOW_IK_WARN_MS:.2f}ms "
                f"bimanual={DebugLog.ms(bimanual_time)}"
            )
            return
        left_info = info.get("left_info", {})
        right_info = info.get("right_info", {})
        print(
            f"[{received}] slow IK; total={ik_elapsed_ms:.2f}ms > {DEFAULT_SLOW_IK_WARN_MS:.2f}ms "
            f"left={DebugLog.ms(left_info.get('solve_time_ms'))} "
            f"right={DebugLog.ms(right_info.get('solve_time_ms'))}"
        )

    @staticmethod
    def ik_issues(received: int, info: dict) -> None:
        for side_name, side_info in (("left", info.get("left_info", {})), ("right", info.get("right_info", {}))):
            if not DebugLog.side_has_issue(side_info):
                continue
            print(
                f"[{received}] {side_name} IK issue; "
                f"valid={side_info.get('valid')} "
                f"hold={side_info.get('returned_hold')} "
                f"reason={side_info.get('valid_reason')} "
                f"hold_source={side_info.get('hold_source')} "
                f"returned_err={DebugLog.cm_mm(side_info.get('pos_err'))} "
                f"candidate_err={DebugLog.cm_mm(side_info.get('candidate_pos_err'))} "
                f"limit={side_info.get('limit_violation')} "
                f"limit_at={DebugLog.limit_detail(side_info)}"
            )

    @staticmethod
    def ik_timing_summary(samples: list[dict[str, float]]) -> None:
        if not samples:
            print("IK timing summary: no IK solve samples")
            return

        def summarize(key: str) -> str:
            values = np.asarray([sample[key] for sample in samples if key in sample], dtype=float)
            if values.size == 0:
                return "n/a"
            return (
                f"avg={float(np.mean(values)):.2f}ms "
                f"min={float(np.min(values)):.2f}ms "
                f"p95={float(np.percentile(values, 95)):.2f}ms "
                f"max={float(np.max(values)):.2f}ms"
            )

        total_values = np.asarray([sample["total"] for sample in samples], dtype=float)
        slow_count = int(np.sum(total_values > DEFAULT_SLOW_IK_WARN_MS))
        print("IK timing summary:")
        print(f"    samples={len(samples)}")
        print(f"    total: {summarize('total')}")
        if any("bimanual" in sample for sample in samples):
            print(f"    bimanual: {summarize('bimanual')}")
        else:
            print(f"    left : {summarize('left')}")
            print(f"    right: {summarize('right')}")
        print(f"    slow>{DEFAULT_SLOW_IK_WARN_MS:.1f}ms: {slow_count}/{len(samples)}")

    @staticmethod
    def error_summary_mm(values_m: list[float]) -> str:
        if not values_m:
            return "n/a"
        arr = 1000.0 * np.asarray(values_m, dtype=float)
        return (
            f"avg={float(np.mean(arr)):.1f}mm "
            f"p95={float(np.percentile(arr, 95)):.1f}mm "
            f"max={float(np.max(arr)):.1f}mm"
        )


def append_ik_timing_sample(samples: list[dict[str, float]], total_ms: float, info: dict) -> None:
    """Accumulate an IK timing sample for summary printing."""
    bimanual_time = info.get("bimanual_solve_time_ms")
    left_time = info.get("left_info", {}).get("solve_time_ms")
    right_time = info.get("right_info", {}).get("solve_time_ms")
    sample = {"total": float(total_ms)}
    if bimanual_time is not None:
        sample["bimanual"] = float(bimanual_time)
    if left_time is not None:
        sample["left"] = float(left_time)
    if right_time is not None:
        sample["right"] = float(right_time)
    samples.append(sample)


def count_ik_side_issue(side_info: dict, counters: dict[str, int], prefix: str) -> None:
    """Accumulate success/valid/limit issue counts from one IK side info dict."""
    if side_info.get("success") is False:
        counters[f"{prefix}_success_false"] += 1
    if side_info.get("valid") is False:
        counters[f"{prefix}_valid_false"] += 1
    if side_info.get("valid_reason") == "pos_err":
        counters[f"{prefix}_pos_err"] += 1
    limit_violation = side_info.get("limit_violation")
    if limit_violation is not None and float(limit_violation) > 0.0:
        counters[f"{prefix}_limit"] += 1


def default_ee_plot_path() -> Path:
    """Create the default EE plot output path."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return Path.cwd() / f"{DEFAULT_EE_PLOT_PREFIX}_{timestamp}.png"


def rotvec_from_rot(rot: np.ndarray) -> np.ndarray:
    """Convert a small rotation matrix to a rotation vector."""
    rot = np.asarray(rot, dtype=float)
    cos_angle = np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    skew_vec = np.asarray(
        [
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        ],
        dtype=float,
    )
    if angle < 1e-8:
        return 0.5 * skew_vec
    return angle / (2.0 * np.sin(angle)) * skew_vec


def numerical_pose_jacobian(kin, q: np.ndarray, eps: float = DEFAULT_SINGULARITY_FD_EPS) -> np.ndarray:
    """Finite-difference 6x6 EE pose Jacobian [linear; angular] in robot base."""
    q = np.asarray(q, dtype=float)
    jac = np.zeros((6, 6), dtype=float)
    for joint_index in range(6):
        dq = np.zeros(6, dtype=float)
        dq[joint_index] = eps
        pose_plus = np.asarray(kin.pose(q + dq), dtype=float)
        pose_minus = np.asarray(kin.pose(q - dq), dtype=float)
        jac[:3, joint_index] = (pose_plus[:3] - pose_minus[:3]) / (2.0 * eps)
        rot_plus = rpy_to_rot(pose_plus[3:])
        rot_minus = rpy_to_rot(pose_minus[3:])
        jac[3:, joint_index] = rotvec_from_rot(rot_minus.T @ rot_plus) / (2.0 * eps)
    return jac


def singularity_metrics_for_q(kin, q: np.ndarray) -> dict[str, float]:
    """Return SVD-based near-singularity metrics for one arm q."""
    jac = numerical_pose_jacobian(kin, q)
    pose_s = np.linalg.svd(jac, compute_uv=False)
    pos_s = np.linalg.svd(jac[:3, :], compute_uv=False)
    pose_sigma_min = float(np.min(pose_s))
    pos_sigma_min = float(np.min(pos_s))
    eps = 1e-12
    return {
        "pose_sigma_min": pose_sigma_min,
        "pose_condition": float(np.max(pose_s) / max(pose_sigma_min, eps)),
        "pos_sigma_min": pos_sigma_min,
        "pos_condition": float(np.max(pos_s) / max(pos_sigma_min, eps)),
    }


def singularity_metrics_for_sample(solver, left_q: np.ndarray, right_q: np.ndarray) -> dict[str, dict[str, float]]:
    """Return left/right singularity metrics for plot recording."""
    return {
        "left": singularity_metrics_for_q(solver.left.kin, left_q),
        "right": singularity_metrics_for_q(solver.right.kin, right_q),
    }


def append_ee_plot_sample(
    samples: list[dict[str, object]],
    received: int,
    meta: dict,
    solver,
    left_target_pos: np.ndarray,
    right_target_pos: np.ndarray,
    left_q_target: np.ndarray,
    right_q_target: np.ndarray,
    left_current_ee_pos: np.ndarray,
    right_current_ee_pos: np.ndarray,
) -> None:
    """Record target EE, IK-result FK EE, and current-qpos FK EE positions for plotting."""
    left_ik_ee_pos = np.asarray(solver.left.kin.pose(left_q_target)[:3], dtype=float)
    right_ik_ee_pos = np.asarray(solver.right.kin.pose(right_q_target)[:3], dtype=float)
    sample = {
        "received": int(received),
        "seq": meta.get("seq"),
        "left_target": np.asarray(left_target_pos, dtype=float).copy(),
        "left_ik_fk": left_ik_ee_pos,
        "left_current": np.asarray(left_current_ee_pos, dtype=float).copy(),
        "right_target": np.asarray(right_target_pos, dtype=float).copy(),
        "right_ik_fk": right_ik_ee_pos,
        "right_current": np.asarray(right_current_ee_pos, dtype=float).copy(),
        "left_q_target": np.asarray(left_q_target, dtype=float).copy(),
        "right_q_target": np.asarray(right_q_target, dtype=float).copy(),
    }
    samples.append(sample)


def compute_singularity_plot_samples(samples: list[dict[str, object]], solver) -> None:
    """Compute singularity metrics after realtime processing has stopped."""
    if not DEFAULT_PLOT_SINGULARITY:
        return
    started_at = time.perf_counter()
    computed = 0
    for sample in samples:
        left_q = sample.get("left_q_target")
        right_q = sample.get("right_q_target")
        if left_q is None or right_q is None:
            continue
        try:
            sample["singularity"] = singularity_metrics_for_sample(solver, left_q, right_q)
            computed += 1
        except Exception as exc:
            sample["singularity_error"] = str(exc)
    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
    if computed:
        print(f"Computed singularity metrics for plot: {computed} samples in {elapsed_ms:.2f}ms")


def save_ee_plot(samples: list[dict[str, object]], path: Path, solver=None) -> None:
    """Save an EE tracking error plot from collected samples."""
    if not samples:
        print("EE plot skipped: no IK samples recorded")
        return
    if solver is not None:
        compute_singularity_plot_samples(samples, solver)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"EE plot skipped: matplotlib is not installed ({exc})", file=sys.stderr)
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray([sample["received"] for sample in samples], dtype=float)
    left_target = np.asarray([sample["left_target"] for sample in samples], dtype=float)
    left_ik_fk = np.asarray([sample["left_ik_fk"] for sample in samples], dtype=float)
    left_current = np.asarray([sample["left_current"] for sample in samples], dtype=float)
    right_target = np.asarray([sample["right_target"] for sample in samples], dtype=float)
    right_ik_fk = np.asarray([sample["right_ik_fk"] for sample in samples], dtype=float)
    right_current = np.asarray([sample["right_current"] for sample in samples], dtype=float)

    left_target_ik_mm = 1000.0 * np.linalg.norm(left_target - left_ik_fk, axis=1)
    right_target_ik_mm = 1000.0 * np.linalg.norm(right_target - right_ik_fk, axis=1)
    left_ik_current_mm = 1000.0 * np.linalg.norm(left_ik_fk - left_current, axis=1)
    right_ik_current_mm = 1000.0 * np.linalg.norm(right_ik_fk - right_current, axis=1)
    print("EE plot data summary:")
    print(
        "    target_vs_ik_fk left: "
        f"p95={float(np.percentile(left_target_ik_mm, 95)):.1f}mm "
        f"max={float(np.max(left_target_ik_mm)):.1f}mm "
        f"max_frame={int(x[int(np.argmax(left_target_ik_mm))])}"
    )
    print(
        "    target_vs_ik_fk right: "
        f"p95={float(np.percentile(right_target_ik_mm, 95)):.1f}mm "
        f"max={float(np.max(right_target_ik_mm)):.1f}mm "
        f"max_frame={int(x[int(np.argmax(right_target_ik_mm))])}"
    )
    print(
        "    ik_fk_vs_current left: "
        f"p95={float(np.percentile(left_ik_current_mm, 95)):.1f}mm "
        f"max={float(np.max(left_ik_current_mm)):.1f}mm"
    )
    print(
        "    ik_fk_vs_current right: "
        f"p95={float(np.percentile(right_ik_current_mm, 95)):.1f}mm "
        f"max={float(np.max(right_ik_current_mm)):.1f}mm"
    )
    left_pose_sigma_min = np.asarray(
        [
            float(sample.get("singularity", {}).get("left", {}).get("pose_sigma_min", np.nan))
            for sample in samples
        ],
        dtype=float,
    )
    right_pose_sigma_min = np.asarray(
        [
            float(sample.get("singularity", {}).get("right", {}).get("pose_sigma_min", np.nan))
            for sample in samples
        ],
        dtype=float,
    )
    has_singularity = bool(np.any(np.isfinite(left_pose_sigma_min)) or np.any(np.isfinite(right_pose_sigma_min)))

    rows = 3 if has_singularity else 2
    fig, axes = plt.subplots(rows, 1, figsize=(12, 10 if has_singularity else 8), sharex=True)
    axes[0].plot(x, left_target_ik_mm, label="left", color="tab:green", linewidth=1.5)
    axes[0].plot(x, right_target_ik_mm, label="right", color="tab:blue", linewidth=1.5)
    axes[0].set_title("Target EE vs IK-result FK EE")
    axes[0].set_ylabel("position error [mm]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(x, left_ik_current_mm, label="left", color="tab:green", linewidth=1.5)
    axes[1].plot(x, right_ik_current_mm, label="right", color="tab:blue", linewidth=1.5)
    axes[1].set_title("IK-result FK EE vs Current-qpos FK EE")
    axes[1].set_xlabel("received frame")
    axes[1].set_ylabel("position error [mm]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")
    if has_singularity:
        axes[2].plot(x, left_pose_sigma_min, label="left", color="tab:green", linewidth=1.5)
        axes[2].plot(x, right_pose_sigma_min, label="right", color="tab:blue", linewidth=1.5)
        axes[2].set_title("EE Pose Jacobian min singular value (lower = closer to singular)")
        axes[2].set_xlabel("received frame")
        axes[2].set_ylabel("min singular value")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="best")
    else:
        axes[1].set_xlabel("received frame")

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved EE plot: {path}")


def load_replay_records(path: Path) -> list[dict[str, object]]:
    """Load an NPY replay trajectory into a list of dict records."""
    records = np.load(path, allow_pickle=True)
    out: list[dict[str, object]] = []
    for record in records:
        if isinstance(record, np.ndarray):
            record = record.item()
        if not isinstance(record, dict):
            raise ValueError(f"invalid replay record type: {type(record)!r}")
        meta = record.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("replay record must contain a meta dict")
        out.append(record)
    return out


def select_realtime_replay_record(
    replay_records: list[dict[str, object]],
    replay_index: int,
    replay_started_at: float,
    replay_rate: float,
) -> tuple[dict[str, object], int, int]:
    """Return one replay frame, dropping stale frames when processing is late."""
    replay_record = replay_records[replay_index]
    replay_index += 1
    if replay_rate <= 0 or not DEFAULT_REPLAY_DROP_STALE_FRAMES:
        return replay_record, replay_index, 0

    replay_t = float(replay_record.get("t", 0.0)) / replay_rate
    wait_s = replay_started_at + replay_t - time.monotonic()
    if wait_s > 0:
        time.sleep(wait_s)
        return replay_record, replay_index, 0

    replay_elapsed_t = (time.monotonic() - replay_started_at) * replay_rate
    latest_index = replay_index - 1
    while latest_index + 1 < len(replay_records):
        next_t = float(replay_records[latest_index + 1].get("t", 0.0))
        if next_t > replay_elapsed_t:
            break
        latest_index += 1

    dropped = latest_index - (replay_index - 1)
    if dropped <= 0:
        return replay_record, replay_index, 0
    return replay_records[latest_index], latest_index + 1, dropped


def feedback_q_from_replay_record(record: dict[str, object]) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract recorded robot feedback q seed from a trajectory record."""
    left_q = record.get("left_q_feedback")
    right_q = record.get("right_q_feedback")
    if left_q is None or right_q is None:
        return None
    left_q = np.asarray(left_q, dtype=float)
    right_q = np.asarray(right_q, dtype=float)
    if left_q.shape != (6,) or right_q.shape != (6,):
        return None
    return left_q, right_q
