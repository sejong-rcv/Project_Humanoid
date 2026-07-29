#!/usr/bin/env python3
"""UMI traj 디렉토리를 실기에서 에피소드 루프로 재생하며 15Hz raw 기록 (add-on).

replay_node 무수정 재사용: 에피소드마다 setup(lift→head→arm_l→arm_r quintic) →
양팔 JTC 재생 ∥ 15Hz tick(q_cmd/q_meas/카메라 5토픽) 기록 → 사람 확인 → 다음.
종료 시 lerobot venv 의 pack_rollout 을 서브프로세스로 자동 호출(팩+push).
v1 traj 는 항상 UNVERIFIED 이므로 verdict 검사는 상시 우회(안전 검사는 전부 유지).

종료코드: 0=정상(팩 포함), 2=시작 검증/dry-run 실패, 3=예기치 못한 오류(goal cancel),
          4=사용자 중단, 5=자동 팩 실패.

사용:
  ros2 run rcv_worker_replay rollout_recorder --traj-dir D --out R --cameras C.yaml \
      --source-dataset kimyg119/umi_test_v0 --repo-id user/name \
      [--time-scale 1.0] [--episodes e1,e2] [--resume] [--dry-run] [--auto]
      [--no-pack] [--no-push] [--pack-python P] [--tasks-json f.json]
      [--path-tolerance 0.35] [--goal-tolerance 0.05] [--setup-duration 5.0]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RECORD_FPS = 15.0


def _default_pack_python():
    """레포 안 어디서 실행돼도 vr_lerobot_recorder/.venv 파이썬을 탐색."""
    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        for p in [base, *base.parents]:
            cand = p / "vr_lerobot_recorder" / ".venv" / "bin" / "python"
            if cand.exists():
                return cand
    return None


def validate_start(args, cams):
    """run 시작 시점 검증(스펙 §4) — 오류 목록 반환."""
    errs = []
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo_id or ""):
        errs.append(f"--repo-id {args.repo_id!r} — 'user/name' 형식이어야 함")
    src = args.source_dataset or ""
    if not (Path(src).expanduser().exists()
            or re.fullmatch(r"[\w.-]+/[\w.-]+", src)):
        errs.append(f"--source-dataset {src!r} — 로컬 경로도 repo_id 형식도 아님")
    if not args.no_pack:
        # 팩은 세션 맨 끝에 실행된다 — 잘못된 경로는 시작 시점에 잡아야 한다
        if args.pack_python is None:
            errs.append("lerobot venv python 미발견 — --pack-python 지정 필요")
        elif not Path(args.pack_python).exists():
            errs.append(f"--pack-python {args.pack_python} — 해당 경로가 없음")
    if len(cams) < 1:
        errs.append("cameras.yaml 에 카메라가 없음")
    return errs


def preflight_all(pairs, time_scale):
    """(eid, path) 전부 load+preflight. {eid: 오류목록} (빈 dict = 전부 통과)."""
    from rcv_worker_replay.traj_file import load_traj, preflight_static
    bad = {}
    for eid, path in pairs:
        try:
            traj = load_traj(str(path))
        except (OSError, ValueError, KeyError) as e:
            bad[eid] = [f"로드 불가: {e}"]
            continue
        errs = preflight_static(traj, time_scale, force=True)  # verdict 상시 우회
        if errs:
            bad[eid] = errs
    return bad


def _prompt(parse, text, auto):
    if auto:
        return parse("")        # Enter 기본값(go/next)
    while True:
        choice = parse(input(text))
        if choice:
            return choice


def count_success(out_dir, read_meta):
    """run 디렉토리의 result=success 에피소드 수 — 자동 팩 여부 판단(스펙 §4)."""
    n = 0
    for d in sorted(out_dir.iterdir()):
        if not (d / "meta.json").exists():
            continue
        try:
            meta = read_meta(d)
        except (OSError, ValueError) as e:   # 잘림/손상 meta 하나가 팩 전체를 막지 않게
            print(f"[경고] {d.name}/meta.json 읽기 실패 — success 로 세지 않음: {e}")
            continue
        if meta.get("result") == "success":
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--source-dataset", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--episodes", default=None, help="쉼표구분 eid 필터")
    ap.add_argument("--resume", action="store_true",
                    help="--out 의 success 에피소드는 건너뜀")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--auto", action="store_true",
                    help="프롬프트 전부 자동 진행 — mock 통합 테스트 전용, 실기 금지")
    ap.add_argument("--no-pack", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--pack-python", default=None)
    ap.add_argument("--tasks-json", default=None,
                    help="pack 에 그대로 전달 (통합 테스트용)")
    ap.add_argument("--path-tolerance", type=float, default=0.35)
    ap.add_argument("--goal-tolerance", type=float, default=0.05)
    ap.add_argument("--setup-duration", type=float, default=5.0)
    args = ap.parse_args()

    from rcv_worker_replay.recording import (
        TickWriter, check_locked_pose, command_at, load_cameras_yaml,
        parse_end_choice, parse_start_choice, patch_meta, read_meta,
        select_episodes)
    from rcv_worker_replay.traj_file import load_traj

    try:
        cams = load_cameras_yaml(args.cameras)
    except (OSError, ValueError) as e:
        print(f"[시작 검증 실패] cameras.yaml: {e}")
        sys.exit(2)
    args.pack_python = (Path(args.pack_python) if args.pack_python
                        else _default_pack_python())
    errs = validate_start(args, cams)
    if errs:
        print("[시작 검증 실패]")
        for e in errs:
            print(" -", e)
        sys.exit(2)

    traj_paths = sorted(Path(args.traj_dir).glob("*.traj.json"))
    only = set(args.episodes.split(",")) if args.episodes else None
    out = Path(args.out)
    done = set()
    if args.resume and out.exists():
        for d in out.iterdir():
            if not (d / "meta.json").exists():
                continue
            try:
                meta = read_meta(d)
            except (OSError, ValueError) as e:   # 잘린 meta = resume 이 존재하는 이유
                print(f"[경고] {d.name}/meta.json 읽기 실패 — 재기록 대상: {e}")
                continue
            if meta.get("result") == "success":
                done.add(d.name)
    pairs = select_episodes(traj_paths, only=only, done=done)
    if not pairs:
        print("[시작 검증 실패] 대상 에피소드가 없음 "
              f"(traj {len(traj_paths)}개, resume 스킵 {len(done)}개)")
        sys.exit(2)
    print(f"대상 {len(pairs)} 에피소드 (resume 스킵 {len(done)}개)")

    bad = preflight_all(pairs, args.time_scale)
    if args.dry_run:
        for eid, _ in pairs:
            mark = "FAIL" if eid in bad else "ok"
            print(f"  [{mark}] {eid}")
            for e in bad.get(eid, []):
                print("      -", e)
        sys.exit(2 if bad else 0)

    # ---- ROS 시작 (dry-run/검증 경로는 여기 도달 전에 종료 — rclpy 미로드) ----
    import rclpy
    from action_msgs.msg import GoalStatus
    from rcv_worker_replay.builders import build_arm_goal, build_setup_goal
    from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS
    from rcv_worker_replay.report import tracking_errors

    RolloutNode = _make_rollout_node_class()
    rclpy.init()
    node = RolloutNode(cams)
    code = 0
    try:
        err = node.wait_ready() or node.wait_cameras()
        if err:
            print(f"[시작 검증 실패] {err}")
            code = 2
            sys.exit(code)
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_meta.json").write_text(json.dumps({
            "schema": "rollout_raw/v1", "traj_dir": str(args.traj_dir),
            "cameras": cams, "fps": RECORD_FPS, "time_scale": args.time_scale,
            "robot_type": "rcv_worker", "source_dataset": args.source_dataset,
            "repo_id": args.repo_id,
            "started": datetime.now(timezone.utc).astimezone().isoformat()},
            indent=1))

        for n_ep, (eid, path) in enumerate(pairs):
            while True:   # retry 루프
                print(f"\n=== [{n_ep + 1}/{len(pairs)}] {eid} ===")
                if eid in bad:
                    print("[preflight 실패]")
                    for e in bad[eid]:
                        print(" -", e)
                    _write_failed(out, eid, cams, "preflight_failed",
                                  str(path), bad[eid])
                    if not args.auto:
                        input("확인 후 Enter → 다음 에피소드 ")
                    break
                choice = _prompt(parse_start_choice,
                                 "씬 리셋 확인 — 시작? [Enter=진행/s=스킵/q=종료] ",
                                 args.auto)
                if choice == "skip":
                    break
                if choice == "quit":
                    raise _Quit()

                traj = load_traj(str(path))
                result = _run_episode(node, traj, out / eid, args,
                                      build_arm_goal, build_setup_goal,
                                      ARM_L_JOINTS, ARM_R_JOINTS, GoalStatus,
                                      check_locked_pose, command_at,
                                      TickWriter, tracking_errors, str(path))
                print(f"[에피소드 결과] {result}")
                choice = _prompt(parse_end_choice,
                                 "[Enter=다음/r=재시도/d=폐기/q=종료] ", args.auto)
                if choice == "retry":
                    shutil.rmtree(out / eid, ignore_errors=True)
                    continue
                if choice == "discard" and result == "success":
                    patch_meta(out / eid, result="discarded")
                    print("→ discarded 마킹")
                if choice == "quit":
                    raise _Quit()
                break
    except _Quit:
        print("[사용자 종료] 지금까지의 raw 는 보존됨")
        code = 4
    except KeyboardInterrupt:
        print("\n[사용자 중단] goal 전체 cancel — 로봇은 현 위치 유지")
        node.cancel_all()
        code = 4
    except Exception as e:
        # replay_node 와 동일 철학: 클라이언트만 죽고 로봇이 계속 움직이는 것을 방지
        print(f"[오류] 예기치 못한 예외: {e}")
        try:
            node.cancel_all()
        except Exception:
            pass
        code = 3
    finally:
        node.destroy_node()
        rclpy.shutdown()

    # 에필로그는 비싼 실기 세션 뒤에 온다 — 어떤 실패도 traceback 이 아니라
    # 종료코드 5 + 수동 재실행 안내로 떨어져야 한다
    if not args.no_pack and out.exists():
        fail = None
        try:
            if count_success(out, read_meta) == 0:
                print("[자동 팩 생략] success 에피소드가 0개 — raw 만 보존")
            else:
                pack_rc = run_auto_pack(args.pack_python, out, not args.no_push,
                                        args.tasks_json)
                fail = None if pack_rc == 0 else f"rc={pack_rc}"
        except Exception as e:
            fail = f"예기치 못한 예외: {e}"
        if fail:
            print(f"[자동 팩 실패 {fail}] raw 는 보존됨 — 수동 재실행:\n"
                  f"  {args.pack_python} -m vr_lerobot_recorder.pack_rollout "
                  f"--run-dir {out}" + ("" if args.no_push else " --push"))
            code = code or 5
    sys.exit(code)


class _Quit(Exception):
    pass


def _write_failed(out, eid, cams, result, traj_file, errors):
    """재생 전에 실패 확정된 에피소드의 meta 만 기록."""
    from rcv_worker_replay.recording import TickWriter
    w = TickWriter(out / eid, list(cams))
    w.finish({"eid": eid, "traj_file": traj_file, "result": result,
              "errors": errors})


def _run_episode(node, traj, ep_dir, args, build_arm_goal, build_setup_goal,
                 ARM_L_JOINTS, ARM_R_JOINTS, GoalStatus, check_locked_pose,
                 command_at, TickWriter, tracking_errors, traj_file):
    """setup → 재생+기록 → meta 기록. result 문자열 반환."""
    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    lj = traj.locked_joints
    setup_plan = [
        ("lift", ["lift_joint"], [lj["lift_joint"]]),
        ("head", ["head_joint1", "head_joint2"],
         [lj["head_joint1"], lj["head_joint2"]]),
        ("arm_l", ARM_L_JOINTS, [float(x) for x in traj.q[0][:7]]),
        ("arm_r", ARM_R_JOINTS, [float(x) for x in traj.q[0][7:]]),
    ]
    writer = TickWriter(ep_dir, list(node.cam_names))
    base_meta = {"eid": ep_dir.name, "traj_file": traj_file,
                 "time_scale": args.time_scale}
    # TickWriter 는 ticks.jsonl 핸들을 finish() 에서만 닫는다 — 예기치 못한 예외
    # (Ctrl-C 포함)에도 핸들 정리 + meta 기록 후 재전파. 종료 처리는 main 담당.
    try:
        for key, names, target in setup_plan:
            g = build_setup_goal(names, node.current(names), target,
                                 args.setup_duration)
            st = node.run_goal_blocking(key, g, args.setup_duration + 5.0)
            if st != GoalStatus.STATUS_SUCCEEDED:
                print(f"[setup 실패] {key}: status={st}")
                writer.finish(dict(base_meta, result="setup_failed",
                                   errors=[f"setup {key} status={st}"]))
                return "setup_failed"
        errs = check_locked_pose(node.js_pos, lj)
        if errs:
            print("[잠금 자세 검증 실패]")
            for e in errs:
                print(" -", e)
            writer.finish(dict(base_meta, result="setup_failed", errors=errs))
            return "setup_failed"

        goal_l = build_arm_goal(traj, "l", args.time_scale,
                                args.path_tolerance, args.goal_tolerance)
        goal_r = build_arm_goal(traj, "r", args.time_scale,
                                args.path_tolerance, args.goal_tolerance)
        exec_duration = (traj.t[-1] - traj.t[0]) * args.time_scale
        print(f"재생 {len(traj.t)} 포인트, {exec_duration:.1f}s "
              f"(time_scale {args.time_scale})")
        kind, st_l, st_r = node.execute_with_recording(
            goal_l, goal_r, exec_duration, traj, args.time_scale, writer,
            command_at)
        result = {"ok": "success", "abort": "aborted",
                  "watchdog": "watchdog_cancel"}[kind]
        tracking = tracking_errors(traj, writer.samples, args.time_scale)
        writer.finish(dict(base_meta, result=result,
                           status={"arm_l": int(st_l), "arm_r": int(st_r)},
                           tracking=tracking))
    except BaseException as e:
        writer.finish(dict(base_meta, result="error", errors=[repr(e)]))
        raise
    if result == "success":
        worst = max((v["max"] for v in tracking.values()), default=0.0)
        print(f"[성공] {writer.n} tick, 최대 추종 오차 {worst:.4f} rad, "
              f"stale {writer.stale}")
    return result


def run_auto_pack(pack_python, run_dir, push, tasks_json=None):
    cmd = [str(pack_python), "-m", "vr_lerobot_recorder.pack_rollout",
           "--run-dir", str(run_dir)]
    if push:
        cmd.append("--push")
    if tasks_json:
        cmd += ["--tasks-json", str(tasks_json)]
    print("[auto-pack]", " ".join(cmd))
    # lerobot venv(py3.12)는 ROS(py3.10) PYTHONPATH 를 물려받으면 import 가 깨진다
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.call(cmd, env=env)


def _make_rollout_node_class():
    """rclpy import 를 main 경로에서만 일어나게 하는 지연 정의."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from rcv_worker_replay.limits import EXPECTED_JOINT_NAMES
    from rcv_worker_replay.recording import decode_image_msg
    from rcv_worker_replay.replay_node import ReplayNode

    class RolloutNode(ReplayNode):
        """ReplayNode + 카메라 최신 프레임 캐시 + 15Hz tick 기록."""

        def __init__(self, cameras):
            super().__init__()
            self.cam_names = list(cameras)
            self.cam_latest = {}    # 이름 → (stamp_s, rgb)
            self._cam_subs = [
                self.create_subscription(
                    Image, topic,
                    (lambda m, n=name: self._on_image(n, m)),
                    qos_profile_sensor_data)
                for name, topic in cameras.items()]

        def _on_image(self, name, msg):
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            try:
                rgb = decode_image_msg(msg.encoding, msg.height, msg.width,
                                       msg.step, msg.data)
            except ValueError as e:
                self.get_logger().warning(f"{name}: {e}")
                return
            self.cam_latest[name] = (stamp, rgb)

        def wait_cameras(self, timeout_s=5.0):
            """모든 카메라 최초 프레임 수신 확인 — 오류 문자열 또는 None."""
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline and \
                    len(self.cam_latest) < len(self.cam_names):
                rclpy.spin_once(self, timeout_sec=0.1)
            missing = [n for n in self.cam_names if n not in self.cam_latest]
            if missing:
                return f"카메라 프레임 미수신: {missing} (토픽/발행 확인)"
            return None

        def execute_with_recording(self, goal_l, goal_r, duration_s, traj,
                                   time_scale, writer, command_at,
                                   fps=RECORD_FPS):
            """execute_arms + 15Hz tick 타이머 (spin_once 가 콜백 처리)."""
            t0 = time.monotonic()

            def _tick():
                t_exec = time.monotonic() - t0
                q_cmd = command_at(traj.t, traj.q, traj.qd, t_exec, time_scale)
                q_meas = [self.js_pos.get(n) for n in EXPECTED_JOINT_NAMES]
                writer.write_tick(t_exec, q_cmd, q_meas, self.js_age(),
                                  dict(self.cam_latest))

            timer = self.create_timer(1.0 / fps, _tick)
            try:
                return self.execute_arms(goal_l, goal_r, duration_s)
            finally:
                timer.cancel()
                self.destroy_timer(timer)

    return RolloutNode


if __name__ == "__main__":
    main()
