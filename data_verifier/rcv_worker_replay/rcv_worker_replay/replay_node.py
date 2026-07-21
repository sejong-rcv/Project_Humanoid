#!/usr/bin/env python3
"""검증 통과 궤적(rcv_worker_traj/v1)을 rcv_worker 실기에서 재생하는 CLI.

흐름: load → preflight → (--dry-run 종료) → setup(lift→head→arm_l→arm_r, quintic)
      → 확인 → execute(양팔 goal 동시 전송 + 감시) → 추종오차 리포트 저장.
안전: 한쪽 팔 abort 시 반대쪽 즉시 cancel, /joint_states 0.5s 워치독, Ctrl+C 전체 cancel.
종료코드: 0=성공, 2=preflight 실패, 3=실행 중 abort, 4=사용자 중단.

사용:
  replay_episode <traj.json> [--time-scale 2.0] [--setup-duration 5.0]
                 [--dry-run] [--yes] [--force] [--report-dir DIR]
                 [--path-tolerance 0.35] [--goal-tolerance 0.05]
"""
import argparse
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState

from rcv_worker_replay.builders import build_arm_goal, build_setup_goal
from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS, EXPECTED_JOINT_NAMES
from rcv_worker_replay.report import tracking_errors, write_report
from rcv_worker_replay.traj_file import load_traj, preflight_static

ACTIONS = {
    "arm_l": "/arm_l_controller/follow_joint_trajectory",
    "arm_r": "/arm_r_controller/follow_joint_trajectory",
    "head": "/head_controller/follow_joint_trajectory",
    "lift": "/lift_controller/follow_joint_trajectory",
}
WATCHDOG_S = 0.5
_DONE = (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED)


def monitor_decision(status_l, status_r, js_age_s, watchdog_s=WATCHDOG_S):
    """실행 감시 1틱의 판정(순수 함수).

    반환: 'wait' | 'cancel_all' | 'done_ok' | 'done_abort'
    """
    if js_age_s > watchdog_s:
        return "cancel_all"
    l_done, r_done = status_l in _DONE, status_r in _DONE
    if l_done and r_done:
        ok = (status_l == GoalStatus.STATUS_SUCCEEDED
              and status_r == GoalStatus.STATUS_SUCCEEDED)
        return "done_ok" if ok else "done_abort"
    if (l_done and status_l != GoalStatus.STATUS_SUCCEEDED) or \
       (r_done and status_r != GoalStatus.STATUS_SUCCEEDED):
        return "cancel_all"
    return "wait"


class ReplayNode(Node):

    def __init__(self):
        super().__init__("rcv_worker_replay")
        self.ac = {k: ActionClient(self, FollowJointTrajectory, v)
                   for k, v in ACTIONS.items()}
        self.js_pos = {}
        self.js_stamp = None
        self.recording = None   # None 또는 [(t_exec, {joint: pos})]
        self.record_t0 = None
        self.active_handles = []
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)

    def _on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            self.js_pos[n] = p
        self.js_stamp = time.monotonic()
        if self.recording is not None:
            snap = {n: self.js_pos.get(n) for n in EXPECTED_JOINT_NAMES}
            self.recording.append((time.monotonic() - self.record_t0, snap))

    def js_age(self):
        return float("inf") if self.js_stamp is None else time.monotonic() - self.js_stamp

    def wait_ready(self, timeout_s=5.0):
        """오류 문자열 반환, 정상이면 None."""
        deadline = time.monotonic() + timeout_s
        needed = set(EXPECTED_JOINT_NAMES) | {"lift_joint", "head_joint1", "head_joint2"}
        while time.monotonic() < deadline and not needed.issubset(self.js_pos):
            rclpy.spin_once(self, timeout_sec=0.1)
        missing = needed - set(self.js_pos)
        if missing:
            return (f"/joint_states 미수신 조인트: {sorted(missing)} "
                    "(bringup 실행 여부 / ROS_DOMAIN_ID 확인)")
        for k, c in self.ac.items():
            if not c.wait_for_server(timeout_sec=max(0.1, deadline - time.monotonic())):
                return f"액션 서버 미응답: {ACTIONS[k]}"
        return None

    def current(self, names):
        return [self.js_pos[n] for n in names]

    def cancel_all(self):
        for h in self.active_handles:
            try:
                h.cancel_goal_async()
            except Exception:
                pass
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _send(self, key, goal):
        """goal 전송 + accept 대기. 반환: goal handle 또는 None."""
        f = self.ac[key].send_goal_async(goal)
        deadline = time.monotonic() + 5.0
        while not f.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        h = f.result() if f.done() else None
        if h is None or not h.accepted:
            return None
        self.active_handles.append(h)
        return h

    def run_goal_blocking(self, key, goal, timeout_s):
        """setup 단계용 동기 실행. 반환: GoalStatus 상수."""
        h = self._send(key, goal)
        if h is None:
            return GoalStatus.STATUS_UNKNOWN
        rf = h.get_result_async()
        deadline = time.monotonic() + timeout_s
        while not rf.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not rf.done():
            h.cancel_goal_async()
            return GoalStatus.STATUS_UNKNOWN
        self.active_handles.remove(h)
        return rf.result().status

    def execute_arms(self, goal_l, goal_r, duration_s):
        """양팔 동시 실행 + 감시. 반환: ('ok'|'abort'|'watchdog', status_l, status_r)."""
        h_l = self._send("arm_l", goal_l)
        h_r = self._send("arm_r", goal_r)
        if h_l is None or h_r is None:
            self.cancel_all()
            return ("abort", GoalStatus.STATUS_UNKNOWN, GoalStatus.STATUS_UNKNOWN)
        rf_l, rf_r = h_l.get_result_async(), h_r.get_result_async()
        st_l = st_r = GoalStatus.STATUS_EXECUTING
        deadline = time.monotonic() + duration_s + 10.0
        while True:
            rclpy.spin_once(self, timeout_sec=0.05)
            if rf_l.done():
                st_l = rf_l.result().status
            if rf_r.done():
                st_r = rf_r.result().status
            d = monitor_decision(st_l, st_r, self.js_age())
            if d == "wait":
                if time.monotonic() > deadline:
                    d = "cancel_all"
                else:
                    continue
            if d == "cancel_all":
                was_watchdog = self.js_age() > WATCHDOG_S
                self.cancel_all()
                st_l = rf_l.result().status if rf_l.done() else GoalStatus.STATUS_UNKNOWN
                st_r = rf_r.result().status if rf_r.done() else GoalStatus.STATUS_UNKNOWN
                return ("watchdog" if was_watchdog else "abort", st_l, st_r)
            return ("ok" if d == "done_ok" else "abort", st_l, st_r)


def _confirm(prompt, auto_yes):
    if auto_yes:
        return True
    return input(f"{prompt} [y/N] ").strip().lower() == "y"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="1.0 이상(감속 전용). 2.0 = 절반 속도")
    ap.add_argument("--setup-duration", type=float, default=5.0)
    ap.add_argument("--path-tolerance", type=float, default=0.35, help="rad")
    ap.add_argument("--goal-tolerance", type=float, default=0.05, help="rad")
    ap.add_argument("--dry-run", action="store_true",
                    help="preflight + goal 구성까지만 (ROS 연결/전송 없음)")
    ap.add_argument("--yes", action="store_true", help="오퍼레이터 확인 생략")
    ap.add_argument("--force", action="store_true", help="verdict!=PASS 우회")
    ap.add_argument("--report-dir", default=None,
                    help="리포트 저장 디렉토리 (기본: traj 파일 옆)")
    args = ap.parse_args()

    try:
        traj = load_traj(args.traj)
    except (OSError, ValueError, KeyError) as e:
        msg = f"traj 파일 로드 불가: {e}"
        print(f"[preflight 실패] {msg}")
        # 스펙 §5: 모든 종료 경로에서 리포트 — episode 를 모르므로 파일명은 traj 경로에서 유도
        fail_dir = Path(args.report_dir) if args.report_dir else Path(args.traj).parent
        try:
            write_report(fail_dir / f"{Path(args.traj).stem}.replay_report.json",
                         {"traj_file": str(args.traj), "result": "preflight_failed",
                          "exit_code": 2, "errors": [msg]})
        except OSError as we:
            print(f"리포트 저장 실패: {we}")   # 리포트 불가여도 종료코드 계약(2)은 지킨다
        sys.exit(2)
    report_dir = Path(args.report_dir) if args.report_dir else Path(args.traj).parent
    report_path = report_dir / f"{traj.episode}.replay_report.json"
    report = {"episode": traj.episode, "traj_file": str(args.traj),
              "time_scale": args.time_scale, "result": None, "exit_code": None,
              "status": {}, "tracking": {}}

    errs = preflight_static(traj, args.time_scale, args.force)
    if errs:
        print("[preflight 실패]")
        for e in errs:
            print(" -", e)
        report.update(result="preflight_failed", exit_code=2, errors=errs)
        write_report(report_path, report)   # 스펙 §5: 모든 종료 경로에서 리포트
        sys.exit(2)

    goal_l = build_arm_goal(traj, "l", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    goal_r = build_arm_goal(traj, "r", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    exec_duration = (traj.t[-1] - traj.t[0]) * args.time_scale
    print(f"에피소드 {traj.episode}: {len(traj.t)} 포인트, "
          f"실행 {exec_duration:.1f}s (time_scale {args.time_scale})")

    if args.dry_run:
        print("[dry-run] preflight 통과, goal 구성 완료 — 전송하지 않음")
        print(f"  arm_l 시작 {[round(x, 3) for x in goal_l.trajectory.points[0].positions]}")
        print(f"  arm_l 종료 {[round(x, 3) for x in goal_l.trajectory.points[-1].positions]}")
        print(f"  arm_r 시작 {[round(x, 3) for x in goal_r.trajectory.points[0].positions]}")
        print(f"  arm_r 종료 {[round(x, 3) for x in goal_r.trajectory.points[-1].positions]}")
        sys.exit(0)

    rclpy.init()
    node = ReplayNode()
    code = 0
    try:
        err = node.wait_ready()
        if err:
            print(f"[preflight 실패] {err}")
            report["result"] = "preflight_failed"
            report["errors"] = [err]
            code = 2
            sys.exit(code)

        setup_plan = [
            ("lift", ["lift_joint"], [traj.locked_joints["lift_joint"]]),
            ("head", ["head_joint1", "head_joint2"],
             [traj.locked_joints["head_joint1"], traj.locked_joints["head_joint2"]]),
            ("arm_l", ARM_L_JOINTS, [float(x) for x in traj.q[0][:7]]),
            ("arm_r", ARM_R_JOINTS, [float(x) for x in traj.q[0][7:]]),
        ]
        print("Setup 이동 목표(현재 → 목표 최대 이동량):")
        for key, names, target in setup_plan:
            cur = node.current(names)
            dmax = max(abs(a - b) for a, b in zip(cur, target))
            print(f"  {key}: 최대 {dmax:.3f}")
        if not _confirm("Setup 이동을 시작할까요?", args.yes):
            report["result"] = "user_cancel"
            code = 4
            sys.exit(code)
        for key, names, target in setup_plan:
            g = build_setup_goal(names, node.current(names), target, args.setup_duration)
            st = node.run_goal_blocking(key, g, args.setup_duration + 5.0)
            if st != GoalStatus.STATUS_SUCCEEDED:
                print(f"[setup 실패] {key}: status={st}")
                report["result"] = "setup_failed"
                report["status"][key] = int(st)
                code = 3
                sys.exit(code)
            print(f"  setup {key} 완료")

        if not _confirm(f"본 궤적을 실행할까요? ({exec_duration:.1f}s)", args.yes):
            report["result"] = "user_cancel"
            code = 4
            sys.exit(code)
        node.recording, node.record_t0 = [], time.monotonic()
        kind, st_l, st_r = node.execute_arms(goal_l, goal_r, exec_duration)
        samples = node.recording
        node.recording = None
        report["status"] = {"arm_l": int(st_l), "arm_r": int(st_r)}
        report["tracking"] = tracking_errors(traj, samples, args.time_scale)
        report["result"] = {"ok": "success", "abort": "aborted",
                            "watchdog": "watchdog_cancel"}[kind]
        code = 0 if kind == "ok" else 3
        if code == 0:
            worst = max((v["max"] for v in report["tracking"].values()), default=0.0)
            print(f"[성공] 최대 추종 오차 {worst:.4f} rad")
        else:
            print(f"[중단] {report['result']} (arm_l={st_l}, arm_r={st_r})")
    except KeyboardInterrupt:
        print("\n[사용자 중단] goal 전체 cancel — 로봇은 현 위치 유지")
        node.cancel_all()
        report["result"] = "user_cancel"
        code = 4
    except Exception as e:
        # 예기치 못한 예외 → goal cancel + 리포트 + exit 3 — 클라이언트만 죽고
        # 로봇이 계속 움직이는 것을 방지
        print(f"[오류] 예기치 못한 예외: {e}")
        try:
            node.cancel_all()
        except Exception:
            pass
        report["result"] = "error"
        report["errors"] = [str(e)]
        code = 3
        sys.exit(3)
    finally:
        report["exit_code"] = code
        try:
            p = write_report(report_path, report)
            print(f"리포트: {p}")
        except OSError as e:
            print(f"리포트 저장 실패: {e}")
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
