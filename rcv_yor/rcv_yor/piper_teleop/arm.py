"""Single-arm pyAgxArm handle.

Thin adapter over a pyAgxArm driver: it hides the create_agx_arm_config
boilerplate, turns feedback into numpy, runs the enable/feedback wait loops,
and turns on software joint limits. Anything not wrapped here is reachable
directly via `self.robot` (motor states, CPV, gripper, ...).
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from pyAgxArm import AgxArmFactory, create_agx_arm_config

from .config import ArmConfig

PIPER_JOINT_LIMITS = np.asarray(
    [
        [-2.6180, +2.1680],
        [0.0000, +3.1400],
        [-2.9670, +0.0000],
        [-1.7450, +1.7450],
        [-1.2200, +1.2200],
        [-2.0944, +2.0944],
    ],
    dtype=float,
)
PIPER_COMMAND_JOINT_LIMIT_MARGIN = 0.01

# ── 제어 방식 요약 (삽질 끝에 정착한 구조) ───────────────────────────────
# Piper를 위치명령(move_j)으로 잡으면 문제가 많았다:
#   · 명령이 끊기면 컨트롤러가 "저장된 0 타깃"으로 복귀 → 0으로 돌진
#   · move_j는 매 호출 trajectory를 재계획 → 고주파로 쏘면 안 움직임
# 그래서 piperlib처럼 "MIT 임피던스를 백그라운드 스레드로 끊김없이 스트리밍":
#   · _send_mit  : 관절별 move_mit(p_des=타깃, kp, kd) → "명령=타깃"이라 0 복귀 없음
#   · set_target : goal만 설정 → _stream_loop가 goal로 stream_vel(rad/s) 제한 램프(부드럽게)
#   · enable 전  : _enter_standby(잔여모드 정리) + _set_crawl_joint_speed_limit(펌웨어 속도캡)
# ────────────────────────────────────────────────────────────────────────


class PiperArm:
    def __init__(self, cfg: ArmConfig):
        self.cfg = cfg
        self.name = cfg.name
        agx_cfg = create_agx_arm_config(
            robot=cfg.model,
            firmeware_version=cfg.firmware,
            interface="socketcan",
            channel=cfg.channel,
            bitrate=cfg.bitrate,
        )
        self.robot = AgxArmFactory.create_arm(agx_cfg)

        # continuous command streaming (Piper reverts to its stale zero target
        # if commands stop, so we keep sending the current target at a fixed
        # rate -- the same thing the old piperlib C++ loop did).
        self._goal: Optional[list[float]] = None      # commanded goal pose
        self._goal_vel: Optional[list[float]] = None  # optional v_des feedforward
        self._target: Optional[list[float]] = None    # ramped value sent to MIT
        self._target_vel: Optional[list[float]] = None
        self._stream_hz = float(cfg.stream_hz)
        self._streaming = False
        self._stream_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stream_stats_lock = threading.Lock()
        self._stream_stats = self._new_stream_stats()
        self._auto_mode_before_stream: Optional[bool] = None

    # ---- lifecycle ----
    def connect(self, feedback_timeout: float = 8.0) -> "PiperArm":
        self.robot.connect()
        if self.cfg.enforce_joint_limits:
            self.robot.set_joint_limits_enabled(True)
        self._wait_feedback(feedback_timeout)
        return self

    def _wait_feedback(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if (
                self.robot.get_joint_angles() is not None
                and self.robot.get_arm_status() is not None
            ):
                return
            time.sleep(0.05)
        raise TimeoutError(
            f"[{self.name}] no feedback on {self.cfg.channel} within {timeout}s"
        )

    def enable(self, timeout: float = 5.0) -> bool:
        """Power on and HOLD the current pose via continuous command streaming.

        Root cause of the "rush to all-zeros": Piper reverts to its stale
        target register (zeros) whenever position commands stop arriving. A
        one-shot command therefore drifts back to 0 as soon as we stop sending.
        The fix (what the old piperlib loop did) is to NEVER stop: latch the
        target to the current pose and start a background thread that streams
        MIT impedance (move_mit) at a fixed rate. The firmware speed cap (set
        first) keeps even the mode-entry transient to a crawl.

        한 줄 요약: 모터 ON → 현재자세 잠금 → MIT 임피던스 연속 스트리밍 시작.
        """
        self._enter_standby()            # 잔여 CAN/MOVE 모드 정리 (토크 켜기 전)
        self._set_crawl_joint_speed_limit()  # 펌웨어 속도캡 (혹시 모를 돌진도 기게)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.robot.enable():       # 모터 전원 ON (전 관절 enabled여야 True)
                q = self.get_joint_angles()
                if q is None:
                    raise RuntimeError(
                        f"[{self.name}] enabled but no joint feedback; "
                        "aborting before any motion command"
                    )
                q = self._clip_to_joint_limits(q)
                # Latch target = current, enter MIT impedance holding it, then
                # stream MIT(target) continuously (this is what piperlib did:
                # MIT command IS the target -> no drift to zero, no trajectory
                # re-plan, safe for high-rate streaming).
                self.set_target(q)  # goal = current
                with self._lock:    # ramp start = current (no initial motion)
                    self._target = [float(v) for v in q]
                self._disable_auto_mode_for_stream()
                self._engage_mit(q)
                self._start_stream()
                time.sleep(0.3)  # let streaming stabilize the hold
                return True
            time.sleep(0.02)
        # timeout -> say WHICH joints failed and why (e.g. a latched fault)
        print(f"[{self.name}] enable() timed out:\n{self.fault_report()}")
        return False

    # ---- continuous command streaming ----
    def set_target(self, q, dq=None) -> None:
        """Set the GOAL joint pose. The stream ramps the actually-sent target
        toward it at cfg.stream_vel, so even a far goal moves smoothly.

        `dq` is optional MIT velocity feedforward. Static callers omit it and
        get v_des=0 hold behavior; trajectory replay can pass dq_cmd so the kd
        term damps around the desired motion instead of braking all motion.
        """
        q = self._clip_to_joint_limits(q)
        with self._lock:
            self._goal = [float(v) for v in q]
            self._goal_vel = None if dq is None else [float(v) for v in dq]

    def get_target(self) -> Optional[list[float]]:
        with self._lock:
            return None if self._goal is None else list(self._goal)

    def _stream_loop(self) -> None:
        # 끊김없이 MIT 전송하는 백그라운드 루프 (멈추면 0으로 복귀하므로)
        dt = 1.0 / self._stream_hz
        max_step = self.cfg.stream_vel * dt  # 한 사이클당 최대 이동량 = 속도제한
        next_t = time.perf_counter()
        while self._streaming:
            with self._lock:
                goal = None if self._goal is None else np.asarray(self._goal)
                goal_vel = None if self._goal_vel is None else np.asarray(self._goal_vel)
                tgt = None if self._target is None else np.asarray(self._target)
            if goal is not None and tgt is not None:
                # 보내는 타깃을 goal 쪽으로 max_step만큼만 이동 (먼 목표도 부드럽게)
                delta = goal - tgt
                step = np.clip(delta, -max_step, max_step)
                clipped = np.any(np.abs(delta) > max_step + 1e-12)
                tgt = tgt + step
                if goal_vel is None:
                    vel_des = np.zeros_like(tgt)
                elif clipped:
                    vel_des = step / dt
                else:
                    vel_des = goal_vel
                with self._lock:
                    self._target = tgt.tolist()
                    self._target_vel = vel_des.tolist()
                try:
                    send_started_at = time.perf_counter()
                    self._send_mit(tgt, vel_des)
                    self._record_stream_send((time.perf_counter() - send_started_at) * 1000.0)
                except Exception as exc:
                    self._record_stream_error()
                    print(f"[{self.name}] stream MIT error: {exc}")
            next_t += dt
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                self._record_stream_overrun()
                next_t = time.perf_counter()

    def _start_stream(self) -> None:
        if self._streaming:
            return
        self._reset_stream_stats()
        self._streaming = True
        self._stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._stream_thread.start()

    def _stop_stream(self) -> None:
        self._streaming = False
        t = self._stream_thread
        if t is not None:
            t.join(timeout=1.0)
        self._stream_thread = None
        self._restore_auto_mode_after_stream()

    def _disable_auto_mode_for_stream(self) -> None:
        """스트리밍 중엔 타깃 프레임만 보냄(ModeCtrl 재전송 X). auto-mode를 끔."""
        try:
            if self._auto_mode_before_stream is None:
                self._auto_mode_before_stream = self.robot.get_auto_set_motion_mode_enabled()
            self.robot.set_auto_set_motion_mode_enabled(False)
        except Exception as exc:
            print(f"[{self.name}] WARN: disable auto motion-mode failed: {exc}")

    def _restore_auto_mode_after_stream(self) -> None:
        if self._auto_mode_before_stream is None:
            return
        try:
            self.robot.set_auto_set_motion_mode_enabled(self._auto_mode_before_stream)
        except Exception as exc:
            print(f"[{self.name}] WARN: restore auto motion-mode failed: {exc}")
        finally:
            self._auto_mode_before_stream = None

    def _send_mit(self, q, dq_des=None) -> None:
        """관절별 MIT 임피던스 명령으로 q를 잡거나(hold) 따라가게(track) 함.

        토크 = kp*(p_des-p) + kd*(v_des-v) + t_ff. v_des=0, p_des=q면 q에서 유지.
        auto motion-mode가 꺼져 있어야 매 호출마다 ModeCtrl을 재전송 안 함.
        kp/kd는 관절별(config.mit_kp/mit_kd) — 근위 관절일수록 큼(중력/관성).
        """
        q_cmd = self._clip_to_joint_limits(q)
        if dq_des is None:
            v_cmd = np.zeros_like(q_cmd)
        else:
            v_cmd = np.asarray(dq_des, dtype=float)
        for i in range(1, self.robot.joint_nums + 1):
            self.robot.move_mit(
                i, p_des=float(q_cmd[i - 1]), v_des=float(v_cmd[i - 1]),
                kp=float(self.cfg.mit_kp[i - 1]), kd=float(self.cfg.mit_kd[i - 1]),
                t_ff=0.0,
            )

    def _new_stream_stats(self) -> dict[str, float]:
        now = time.perf_counter()
        return {
            "started_at": now,
            "last_at": now,
            "send_count": 0.0,
            "send_total_ms": 0.0,
            "send_max_ms": 0.0,
            "overrun_count": 0.0,
            "error_count": 0.0,
            "target_hz": float(self._stream_hz),
        }

    def _reset_stream_stats(self) -> None:
        with self._stream_stats_lock:
            self._stream_stats = self._new_stream_stats()

    def _record_stream_send(self, elapsed_ms: float) -> None:
        with self._stream_stats_lock:
            self._stream_stats["send_count"] += 1.0
            self._stream_stats["send_total_ms"] += float(elapsed_ms)
            self._stream_stats["send_max_ms"] = max(self._stream_stats["send_max_ms"], float(elapsed_ms))
            self._stream_stats["last_at"] = time.perf_counter()

    def _record_stream_overrun(self) -> None:
        with self._stream_stats_lock:
            self._stream_stats["overrun_count"] += 1.0

    def _record_stream_error(self) -> None:
        with self._stream_stats_lock:
            self._stream_stats["error_count"] += 1.0

    def stream_stats(self) -> dict[str, float]:
        with self._stream_stats_lock:
            stats = dict(self._stream_stats)
        elapsed_s = max(stats["last_at"] - stats["started_at"], 1e-9)
        send_count = stats["send_count"]
        stats["elapsed_s"] = elapsed_s
        stats["actual_hz"] = send_count / elapsed_s if send_count > 0 else 0.0
        stats["send_avg_ms"] = stats["send_total_ms"] / send_count if send_count > 0 else 0.0
        return stats

    def _engage_mit(self, q) -> None:
        """Enter MIT mode already holding `q` (impedance grab)."""
        qf = [float(v) for v in q]
        try:
            self.robot._msg_mode.ctrl_mode = 0x01  # CAN command control
        except Exception:
            pass
        self.robot.set_motion_mode("mit")  # ModeCtrl -> CAN_CTRL + MIT (once)
        for _ in range(5):
            self._send_mit(qf)
            time.sleep(0.01)

    def _engage_joint_control(self, q) -> None:
        """Preload `q`, then switch from STANDBY into CAN/MOVE_J safely."""
        qf = [float(v) for v in q]
        try:
            self.robot.set_auto_set_motion_mode_enabled(False)
            for _ in range(5):
                self.robot.move_j(qf)
                time.sleep(0.01)

            self.robot._msg_mode.ctrl_mode = 0x01  # CAN command control
            self.robot._msg_mode.move_spd_rate_ctrl = self.cfg.enable_speed_percent
            self.robot.set_motion_mode("j")

            for _ in range(5):
                self.robot.move_j(qf)
                time.sleep(0.01)
        finally:
            self.robot.set_auto_set_motion_mode_enabled(True)

    def _enter_standby(self) -> None:
        """Clear any stale CAN/MOVE_* mode before motor torque is enabled."""
        try:
            self.robot._msg_mode.ctrl_mode = 0x00
            self.robot._msg_mode.move_mode = 0x00
            self.robot._msg_mode.move_spd_rate_ctrl = 0
            self.robot._msg_mode.mit_mode = 0x00
            self.robot._set_mode()
            time.sleep(0.05)
        except Exception as exc:
            print(f"[{self.name}] WARN: standby mode command failed: {exc}")


# 초기 시작할 때, 갑자기 init 포즈로 튀어올라가는 거 속도 엄청 늦춰놓는 함수....
    def _set_crawl_joint_speed_limit(self) -> None: 
        """Firmware speed cap so a bad/stale target can only crawl.

        The all-joints (255) call is UNRELIABLE -- it reaches only some joints
        and leaves the rest at the firmware default (~655 rad/s), which is how
        the arm rushed: j4/j5/j6 stayed uncapped. So set each joint
        individually and VERIFY via read-back, retrying. If any joint cannot be
        capped, raise -- never enable with an uncapped joint.
        """
        target = float(self.cfg.max_joint_spd)
        for i in range(1, self.robot.joint_nums + 1):
            applied = None
            for _ in range(6):
                try:
                    self.robot.set_joint_angle_vel_limits(i, max_joint_spd=target)
                except Exception as exc:
                    print(f"[{self.name}] WARN: set j{i} max_joint_spd: {exc}")
                time.sleep(0.08)
                m = self.robot.get_joint_angle_vel_limits(i)
                applied = m.msg.max_joint_spd if m is not None else None
                if applied is not None and abs(applied - target) < 0.05:
                    break
            else:
                raise RuntimeError(
                    f"[{self.name}] could not cap j{i} speed "
                    f"(max_joint_spd={applied}); refusing to enable uncapped"
                )

    def fault_report(self) -> str:
        """Per-joint enable + latched fault flags (collision/overcurrent/...)."""
        en = self.robot.get_joints_enable_status_list()
        lines = [f"  enabled = {en}"]
        for i in range(1, self.robot.joint_nums + 1):
            ds = self.robot.get_driver_states(i)
            if ds is None:
                continue
            f = ds.msg.foc_status
            faults = [
                k for k in dir(f)
                if not k.startswith("_")
                and k != "driver_enable_status"
                and isinstance(getattr(f, k, None), bool)
                and getattr(f, k)
            ]
            if faults:
                lines.append(f"  j{i} FAULT: {faults}")
        return "\n".join(lines)

    def clear_errors(self) -> None:
        """Clear latched joint faults on all joints (config cmd, no motion)."""
        self.robot.clear_joint_error(255)

    def disable(self) -> None:
        self._stop_stream()      # 스트림 먼저 정지 (그 다음 모터 OFF)
        self.robot.disable()

    def reset(self) -> None:
        self.robot.reset()

    def disconnect(self) -> None:
        self.robot.disconnect()

    # ---- state (numpy, None if no feedback yet) ----
    def get_joint_angles(self) -> Optional[np.ndarray]:
        ja = self.robot.get_joint_angles()
        return None if ja is None else np.asarray(ja.msg, dtype=float)

    def get_flange_pose(self) -> Optional[np.ndarray]:
        fp = self.robot.get_flange_pose()
        return None if fp is None else np.asarray(fp.msg, dtype=float)

    def fk(self, q) -> np.ndarray:
        """Offline FK (modified-DH) -> flange pose [x,y,z,r,p,y]."""
        return np.asarray(self.robot.fk([float(v) for v in q]), dtype=float)

    # ---- motion (thin pass-through) ----
    def move_j(self, q) -> None:
        if self._streaming:
            self.set_target(q)
        else:
            self.robot.move_j([float(v) for v in q])

    def move_p(self, pose) -> None:
        self.robot.move_p([float(v) for v in pose])

    def move_mit(
        self,
        joint_index: int,
        p_des: float = 0.0,
        v_des: float = 0.0,
        kp: float = 10.0,
        kd: float = 0.8,
        t_ff: float = 0.0,
    ) -> None:
        self.robot.move_mit(joint_index, p_des, v_des, kp, kd, t_ff)

    def reset_to_home(self) -> None:
        # update the streamed target (firmware speed cap makes this a safe glide)
        self.set_target(self.cfg.home)

    def reset_to_disable_pose(self) -> None:
        """Update the streamed target to the configured shutdown pose."""
        self.set_target(self.cfg.disable_pose or self.cfg.home)

    def _clip_to_joint_limits(self, q) -> np.ndarray:
        """Clamp command targets slightly inside Piper joint limits before sending."""
        q_arr = np.asarray(q, dtype=float)
        if q_arr.shape != (6,):
            raise ValueError("joint command must have shape (6,)")
        return np.clip(
            q_arr,
            PIPER_JOINT_LIMITS[:, 0] + PIPER_COMMAND_JOINT_LIMIT_MARGIN,
            PIPER_JOINT_LIMITS[:, 1] - PIPER_COMMAND_JOINT_LIMIT_MARGIN,
        )

    # ---- context manager: connect-only; enable stays explicit (it applies torque) ----
    def __enter__(self) -> "PiperArm":
        return self.connect()

    def __exit__(self, *exc) -> None:
        try:
            self.disable()
        finally:
            self.disconnect()
