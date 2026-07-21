#!/usr/bin/env python3
"""traj 디렉토리를 화살표 키로 순회하며 실기 재생하는 인터랙티브 플레이어.

에피소드당: preflight → setup(lift/head/arm→frame0, quintic) → execute(양팔 goal)
→ home_q 복귀(quintic) → idle 키 대기. 첫 에피소드 시작 전에만 오퍼레이터 확인
(--yes 생략 가능) — 이후는 화살표 입력 자체가 오퍼레이터 확인이다.
키: → 다음, ← 이전, Enter/Space 다시, q 종료 (idle 에서만; 실행 중 중단은 Ctrl+C
→ 기존 cancel_all 경로). FAIL verdict 는 기본 스킵, --force 로 재생.
--auto N: 키 없이 앞 N개 재생(mock 통합 검증용).
안전장치는 replay_node 와 동일: preflight/양팔 연동 cancel/워치독/Ctrl+C cancel.
"""
import argparse
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus

from rcv_worker_replay.builders import build_arm_goal, build_setup_goal
from rcv_worker_replay.keys import RawTerminal
from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS
from rcv_worker_replay.replay_node import ReplayNode, _confirm
from rcv_worker_replay.report import tracking_errors, write_report
from rcv_worker_replay.traj_file import load_traj, preflight_static


def play_one(node, traj_path, args, report_dir):
    """에피소드 1개: preflight→setup→execute→home 복귀. 반환: 결과 문자열."""
    traj = load_traj(traj_path)
    errs = preflight_static(traj, args.time_scale, args.force)
    if errs:
        print(f"[skip] {traj.episode}: preflight 실패")
        for e in errs:
            print("  -", e)
        return "preflight_failed"
    report = {"episode": traj.episode, "traj_file": str(traj_path),
              "time_scale": args.time_scale, "result": None, "status": {}, "tracking": {}}
    exec_duration = (traj.t[-1] - traj.t[0]) * args.time_scale
    print(f"▶ {traj.episode}: {len(traj.t)}pt {exec_duration:.1f}s "
          f"verdict={traj.verdict}", flush=True)

    setup_plan = [
        ("lift", ["lift_joint"], [traj.locked_joints["lift_joint"]]),
        ("head", ["head_joint1", "head_joint2"],
         [traj.locked_joints["head_joint1"], traj.locked_joints["head_joint2"]]),
        ("arm_l", ARM_L_JOINTS, [float(x) for x in traj.q[0][:7]]),
        ("arm_r", ARM_R_JOINTS, [float(x) for x in traj.q[0][7:]]),
    ]
    for key, names, target in setup_plan:
        g = build_setup_goal(names, node.current(names), target, args.setup_duration)
        st = node.run_goal_blocking(key, g, args.setup_duration + 5.0)
        if st != GoalStatus.STATUS_SUCCEEDED:
            report.update(result="setup_failed", status={key: int(st)})
            write_report(report_dir / f"{traj.episode}.player_report.json", report)
            print(f"[setup 실패] {key}: status={st}")
            return "setup_failed"

    goal_l = build_arm_goal(traj, "l", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    goal_r = build_arm_goal(traj, "r", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    node.recording, node.record_t0 = [], time.monotonic()
    kind, st_l, st_r = node.execute_arms(goal_l, goal_r, exec_duration)
    samples = node.recording
    node.recording = None
    report["status"] = {"arm_l": int(st_l), "arm_r": int(st_r)}
    report["tracking"] = tracking_errors(traj, samples, args.time_scale)
    report["result"] = {"ok": "success", "abort": "aborted",
                        "watchdog": "watchdog_cancel"}[kind]

    home_ok = True
    if kind == "ok" and traj.home_q is not None:
        for key, names, target in (("arm_l", ARM_L_JOINTS, traj.home_q[:7]),
                                   ("arm_r", ARM_R_JOINTS, traj.home_q[7:])):
            g = build_setup_goal(names, node.current(names),
                                 [float(x) for x in target], args.setup_duration)
            if node.run_goal_blocking(key, g, args.setup_duration + 5.0) \
                    != GoalStatus.STATUS_SUCCEEDED:
                home_ok = False
                break
    elif traj.home_q is None:
        print("  (home_q 없음 — 홈 복귀 생략)")
    report["home_returned"] = bool(kind == "ok" and traj.home_q is not None and home_ok)
    write_report(report_dir / f"{traj.episode}.player_report.json", report)
    if kind != "ok":
        print(f"[중단] {report['result']} (arm_l={st_l}, arm_r={st_r})")
        return report["result"]
    worst = max((v["max"] for v in report["tracking"].values()), default=0.0)
    print(f"  완료 — 최대 추종오차 {worst:.4f} rad, 홈 복귀 {'OK' if home_ok else '실패'}")
    return "success" if home_ok else "home_failed"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj_dir")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--setup-duration", type=float, default=5.0)
    ap.add_argument("--path-tolerance", type=float, default=0.35)
    ap.add_argument("--goal-tolerance", type=float, default=0.05)
    ap.add_argument("--force", action="store_true", help="verdict!=PASS 도 재생")
    ap.add_argument("--yes", action="store_true", help="첫 확인 생략")
    ap.add_argument("--auto", type=int, default=0, help="키 없이 앞 N개(mock 검증용)")
    ap.add_argument("--report-dir", default=None)
    args = ap.parse_args()

    epis = sorted(Path(args.traj_dir).glob("*.traj.json"))
    if not epis:
        print(f"traj 파일 없음: {args.traj_dir}")
        sys.exit(2)
    report_dir = Path(args.report_dir) if args.report_dir else Path(args.traj_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(epis)} 에피소드 — → 다음 | ← 이전 | Enter 다시 | q 종료")

    rclpy.init()
    node = ReplayNode()
    code = 0
    try:
        err = node.wait_ready()
        if err:
            print(f"[preflight 실패] {err}")
            code = 2
            sys.exit(code)
        if not _confirm(f"첫 에피소드({epis[0].name})를 시작할까요?", args.yes):
            code = 4
            sys.exit(code)
        if args.auto:
            for p in epis[: args.auto]:
                play_one(node, p, args, report_dir)
            return
        cur = -1
        with RawTerminal() as keys:
            while True:
                rclpy.spin_once(node, timeout_sec=0.05)   # idle: /joint_states 갱신 유지
                for act in keys.poll_actions():
                    if act == "quit":
                        return
                    if act == "next":
                        if cur + 1 >= len(epis):
                            print("[마지막 에피소드]")
                            continue
                        cur += 1
                    elif act == "prev":
                        cur = max(cur - 1, 0)
                    elif act == "replay":
                        cur = max(cur, 0)
                    play_one(node, epis[cur], args, report_dir)
                    print("→ 다음 | ← 이전 | Enter 다시 | q 종료", flush=True)
    except KeyboardInterrupt:
        print("\n[사용자 중단] goal 전체 cancel — 로봇은 현 위치 유지")
        node.cancel_all()
        code = 4
    finally:
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
