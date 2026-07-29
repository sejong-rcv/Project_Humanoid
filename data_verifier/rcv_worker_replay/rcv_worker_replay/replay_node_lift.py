#!/usr/bin/env python3
"""rcv_worker_traj/v2(lift 트랙 포함)를 실기에서 재생하는 CLI (add-on — replay_node.py 무수정).

replay_node 와의 차이: v2 로더/preflight, setup lift 목표 = points[0].lift,
execute 는 arm_l/arm_r/lift 3-goal 동시 전송(동일 타임베이스), lift 추종오차 리포트 포함.
흐름·안전장치·종료코드는 replay_node 와 동일(0/2/3/4).

사용:
  replay_episode_lift <traj.json> [--time-scale 2.0] [--setup-duration 5.0]
                      [--dry-run] [--yes] [--force] [--report-dir DIR]
                      [--path-tolerance 0.35] [--goal-tolerance 0.05]
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import rclpy
from action_msgs.msg import GoalStatus

from rcv_worker_replay.builders import build_arm_goal, build_setup_goal
from rcv_worker_replay.builders_lift import build_head_goal, build_lift_goal
from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS, EXPECTED_JOINT_NAMES
from rcv_worker_replay.replay_node import _DONE, WATCHDOG_S, ReplayNode, _confirm
from rcv_worker_replay.report import tracking_errors, write_report
from rcv_worker_replay.traj_file_v2 import load_traj_v2, preflight_static_v2


def monitor_decision_multi(statuses, js_age_s, watchdog_s=WATCHDOG_S):
    """N-goal 실행 감시 1틱 판정(순수 함수) — replay_node.monitor_decision 의 일반화.

    반환: 'wait' | 'cancel_all' | 'done_ok' | 'done_abort'
    """
    if js_age_s > watchdog_s:
        return "cancel_all"
    done = {k: s in _DONE for k, s in statuses.items()}
    if all(done.values()):
        ok = all(s == GoalStatus.STATUS_SUCCEEDED for s in statuses.values())
        return "done_ok" if ok else "done_abort"
    if any(d and statuses[k] != GoalStatus.STATUS_SUCCEEDED for k, d in done.items()):
        return "cancel_all"
    return "wait"


class LiftReplayNode(ReplayNode):
    """v2 재생 노드 — /joint_states 기록에 lift_joint 포함, N-goal 동시 실행."""

    def _on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            self.js_pos[n] = p
        self.js_stamp = time.monotonic()
        if self.recording is not None:
            snap = {n: self.js_pos.get(n)
                    for n in EXPECTED_JOINT_NAMES + ["lift_joint", "head_joint1", "head_joint2"]}
            self.recording.append((time.monotonic() - self.record_t0, snap))

    def execute_all(self, goals: dict, duration_s):
        """goals: {'arm_l':g,'arm_r':g,'lift':g} 동시 전송 + 감시.

        반환: ('ok'|'abort'|'watchdog', {key: GoalStatus})."""
        handles = {}
        for key, goal in goals.items():
            h = self._send(key, goal)
            if h is None:
                self.cancel_all()
                return ("abort", {k: GoalStatus.STATUS_UNKNOWN for k in goals})
            handles[key] = h
        futures = {k: h.get_result_async() for k, h in handles.items()}
        status = {k: GoalStatus.STATUS_EXECUTING for k in goals}
        deadline = time.monotonic() + duration_s + 10.0
        while True:
            rclpy.spin_once(self, timeout_sec=0.05)
            for k, rf in futures.items():
                if rf.done():
                    status[k] = rf.result().status
            d = monitor_decision_multi(status, self.js_age())
            if d == "wait":
                if time.monotonic() > deadline:
                    d = "cancel_all"
                else:
                    continue
            if d == "cancel_all":
                was_watchdog = self.js_age() > WATCHDOG_S
                self.cancel_all()
                for k, rf in futures.items():
                    status[k] = (rf.result().status if rf.done()
                                 else GoalStatus.STATUS_UNKNOWN)
                return ("watchdog" if was_watchdog else "abort", status)
            return ("ok" if d == "done_ok" else "abort", status)


def _lift_view(traj2):
    """tracking_errors 재사용을 위한 lift 트랙의 traj 뷰."""
    return SimpleNamespace(t=traj2.t, joint_names=["lift_joint"],
                           q=[[v] for v in traj2.lift])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--setup-duration", type=float, default=5.0)
    ap.add_argument("--path-tolerance", type=float, default=0.35, help="rad (팔)")
    ap.add_argument("--goal-tolerance", type=float, default=0.05, help="rad (팔)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--force", action="store_true", help="verdict!=PASS 우회")
    ap.add_argument("--report-dir", default=None)
    args = ap.parse_args()

    try:
        traj2 = load_traj_v2(args.traj)
    except (OSError, ValueError, KeyError) as e:
        msg = f"traj 파일 로드 불가: {e}"
        print(f"[preflight 실패] {msg}")
        fail_dir = Path(args.report_dir) if args.report_dir else Path(args.traj).parent
        try:
            write_report(fail_dir / f"{Path(args.traj).stem}.replay_report.json",
                         {"traj_file": str(args.traj), "result": "preflight_failed",
                          "exit_code": 2, "errors": [msg]})
        except OSError as we:
            print(f"리포트 저장 실패: {we}")
        sys.exit(2)
    v1 = traj2.v1
    report_dir = Path(args.report_dir) if args.report_dir else Path(args.traj).parent
    report_path = report_dir / f"{traj2.episode}.replay_report.json"
    report = {"episode": traj2.episode, "traj_file": str(args.traj),
              "time_scale": args.time_scale, "result": None, "exit_code": None,
              "status": {}, "tracking": {}}

    errs = preflight_static_v2(traj2, args.time_scale, args.force)
    if errs:
        print("[preflight 실패]")
        for e in errs:
            print(" -", e)
        report.update(result="preflight_failed", exit_code=2, errors=errs)
        write_report(report_path, report)
        sys.exit(2)

    goal_l = build_arm_goal(v1, "l", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    goal_r = build_arm_goal(v1, "r", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    goal_lift = build_lift_goal(traj2, args.time_scale)
    goal_head = build_head_goal(traj2, args.time_scale) if traj2.head is not None else None
    exec_duration = (v1.t[-1] - v1.t[0]) * args.time_scale
    print(f"에피소드 {traj2.episode}: {len(v1.t)} 포인트, 실행 {exec_duration:.1f}s "
          f"(time_scale {args.time_scale}), lift [{min(traj2.lift):+.3f},"
          f"{max(traj2.lift):+.3f}] ref {traj2.lift_ref:+.3f}")

    if args.dry_run:
        print("[dry-run] preflight 통과, goal 구성 완료 — 전송하지 않음")
        print(f"  arm_l 시작 {[round(x, 3) for x in goal_l.trajectory.points[0].positions]}")
        print(f"  arm_r 시작 {[round(x, 3) for x in goal_r.trajectory.points[0].positions]}")
        print(f"  lift 시작 {goal_lift.trajectory.points[0].positions} "
              f"종료 {goal_lift.trajectory.points[-1].positions}")
        if goal_head:
            print(f"  head 시작 {goal_head.trajectory.points[0].positions} "
                  f"종료 {goal_head.trajectory.points[-1].positions}")
        sys.exit(0)

    rclpy.init()
    node = LiftReplayNode()
    code = 0
    try:
        err = node.wait_ready()
        if err:
            print(f"[preflight 실패] {err}")
            report.update(result="preflight_failed", errors=[err])
            code = 2
            sys.exit(code)

        setup_plan = [
            ("lift", ["lift_joint"], [traj2.lift[0]]),   # 잠금값이 아니라 첫 웨이포인트
            ("head", ["head_joint1", "head_joint2"],
             [float(x) for x in traj2.head[0]] if traj2.head is not None
             else [v1.locked_joints["head_joint1"], v1.locked_joints["head_joint2"]]),
            ("arm_l", ARM_L_JOINTS, [float(x) for x in v1.q[0][:7]]),
            ("arm_r", ARM_R_JOINTS, [float(x) for x in v1.q[0][7:]]),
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
                report.update(result="setup_failed")
                report["status"][key] = int(st)
                code = 3
                sys.exit(code)
            print(f"  setup {key} 완료")

        if not _confirm(f"본 궤적을 실행할까요? ({exec_duration:.1f}s, lift 포함)", args.yes):
            report["result"] = "user_cancel"
            code = 4
            sys.exit(code)
        node.recording, node.record_t0 = [], time.monotonic()
        goals = {"arm_l": goal_l, "arm_r": goal_r, "lift": goal_lift}
        if goal_head is not None:
            goals["head"] = goal_head
        kind, status = node.execute_all(goals, exec_duration)
        samples = node.recording
        node.recording = None
        report["status"] = {k: int(s) for k, s in status.items()}
        report["tracking"] = tracking_errors(v1, samples, args.time_scale)
        report["tracking"].update(tracking_errors(_lift_view(traj2), samples,
                                                  args.time_scale))
        if traj2.head is not None:
            report["tracking"].update(tracking_errors(
                SimpleNamespace(t=traj2.t, joint_names=["head_joint1", "head_joint2"],
                                q=traj2.head), samples, args.time_scale))
        report["result"] = {"ok": "success", "abort": "aborted",
                            "watchdog": "watchdog_cancel"}[kind]
        code = 0 if kind == "ok" else 3
        if code == 0:
            worst = max((v["max"] for v in report["tracking"].values()), default=0.0)
            print(f"[성공] 최대 추종 오차 {worst:.4f} (팔 rad / lift m)")
        else:
            print(f"[중단] {report['result']} {report['status']}")
    except KeyboardInterrupt:
        print("\n[사용자 중단] goal 전체 cancel — 로봇은 현 위치 유지")
        node.cancel_all()
        report["result"] = "user_cancel"
        code = 4
    except Exception as e:
        print(f"[오류] 예기치 못한 예외: {e}")
        try:
            node.cancel_all()
        except Exception:
            pass
        report.update(result="error", errors=[str(e)])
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
