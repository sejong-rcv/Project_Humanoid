"""에피소드 플레이어 — traj JSON(export)을 Isaac GUI 로 화살표 넘기며 kinematic 재생.

흐름: idle(홈 유지) → [→] 씬 리셋 → 홈→frame0 quintic → 30fps 실시간 재생(팔=traj q14,
박스=데이터셋 EE 손간거리 carry 모델) → settle → 마지막→홈 quintic → idle.
키(터미널): → 다음, ← 이전, Enter/Space 다시, q 종료. 재생 중엔 q 만 처리.

  ~/isaacsim/python.sh -m umi_verifier.cli.replay_player \\
      --traj-dir <export 디렉토리> --dataset <변환 데이터셋 루트> \\
      [--config <run yaml>] [--auto N] [--headless]

--auto N: 키 없이 앞 N개 연속 재생 후 종료(스모크용 — 판정은 player_log.jsonl 아티팩트).
"""
import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--auto", type=int, default=0, help="키 없이 앞 N개 재생 후 종료")
    ap.add_argument("--headless", action="store_true", help="--auto 스모크 전용(렌더 없음)")
    ap.add_argument("--record", action="store_true",
                    help="재생을 mp4 로 녹화(고정 부감 카메라). --headless 와 함께 쓰면 GUI 없이 저장")
    ap.add_argument("--record-dir", default=None, help="mp4 저장 루트(기본: <traj-dir>/video)")
    args = ap.parse_args()

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless})
    try:
        _run(args)
    finally:
        app.close()


def _sleep_until(target):
    d = target - time.monotonic()
    if d > 0:
        time.sleep(d)


def _run(args):
    import numpy as np
    from isaacsim.core.api import World
    from umi_verifier.config import load_config
    from umi_verifier.player import RawTerminal, quintic_q
    from umi_verifier.retarget import retarget_hand_gap
    from umi_verifier.sim.replay import ReplayController
    from umi_verifier.sim.scene import build_scene, reset_scene
    from umi_verifier.sources.lerobot_source import LeRobotDatasetSource
    from umi_verifier.types import IKFrameResult

    cfg = load_config(args.config)
    cfg["scene"]["kinematic_replay"] = True   # 플레이어는 항상 kinematic 시각 재생
    render = not args.headless
    dt = cfg["physics"]["dt"]

    traj_dir = Path(args.traj_dir)
    epis = sorted(traj_dir.glob("*.traj.json"))
    if not epis:
        raise SystemExit(f"traj 파일 없음: {traj_dir}")
    source = LeRobotDatasetSource(args.dataset, cfg)
    ds_ids = {m.episode_id for m in source.episodes()}
    log_path = traj_dir / "player_log.jsonl"
    print(f"[player] traj {len(epis)}개 / 데이터셋 {len(ds_ids)} 에피소드 "
          f"(누락 {len(ds_ids) - len(epis)}개는 IK 예외 등으로 export 안 됨)", flush=True)

    world = World(physics_dt=dt)
    handles = build_scene(world, cfg)
    rc = ReplayController(world, handles, cfg, render=render)

    recorder = None
    if args.record:
        from umi_verifier.sim.recorder import EpisodeRecorder
        rec_root = Path(args.record_dir) if args.record_dir else (traj_dir / "video")
        # hz=source_hz=데이터 fps → every=1(프레임당 1캡처), mp4 프레임레이트=fps(실시간 재생 속도).
        recorder = EpisodeRecorder(cfg, rec_root, hz=source.fps, source_hz=source.fps)
        print(f"[player] 녹화 on → {rec_root}/episodes/<episode>.mp4 (fps {source.fps})", flush=True)

    def set_arm(q14):
        full = np.asarray(handles.robot.get_joint_positions(), float).copy()
        full[handles.arm_dof_indices] = q14
        for i, v in handles.locked_dof.items():
            full[i] = v
        handles.robot.set_joint_positions(full)
        handles.robot.set_joint_velocities(np.zeros_like(full))

    def glide(q_from, q_to, dur_s=1.5):
        t0 = time.monotonic()
        for i, q in enumerate(quintic_q(q_from, q_to, int(round(dur_s / dt)))):
            set_arm(q)
            world.step(render=render)
            _sleep_until(t0 + (i + 1) * dt)

    def log(entry):
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def play(idx, keys=None):
        """에피소드 1개: 홈→재생→settle→홈. 반환: 로그 entry(dict)."""
        path = epis[idx]
        eid = path.name[: -len(".traj.json")]
        entry = {"episode": eid, "index": idx, "completed": False, "home_returned": False}
        try:
            doc = json.loads(path.read_text())
            if doc.get("schema") != "rcv_worker_traj/v1":
                raise ValueError(f"스키마 불일치: {doc.get('schema')!r}")
            if eid not in ds_ids:
                raise ValueError("데이터셋에 없는 에피소드 (id 불일치)")
            frames = list(source.frames(eid))
            delta = float(doc.get("retarget_hand_gap_m") or 0.0)
            if delta:   # 박스 carry(손간거리) 판정을 IK 와 동일한 보정 궤적 기준으로
                retarget_hand_gap(frames, delta)
            pts = doc["points"]
            n = min(len(pts), len(frames))
            entry.update(verdict=doc.get("verdict"), frames=n,
                         duration_s=round(frames[n - 1].t - frames[0].t, 2),
                         retarget=delta)
            home = np.asarray(doc.get("home_q") or handles.arm_home, float)
            print(f"[{idx + 1}/{len(epis)}] {eid} verdict={entry['verdict']} "
                  f"{n}f {entry['duration_s']}s retarget={'on' if delta else 'off'}",
                  flush=True)

            reset_scene(world, handles, cfg)
            rc.reset()
            glide(home, np.asarray(pts[0]["q"], float))
            if recorder:
                recorder.start(eid)
            t0 = time.monotonic() - frames[0].t
            for i in range(n):
                ik = IKFrameResult(success=True, q=np.asarray(pts[i]["q"], float),
                                   pos_err=0.0, rot_err=0.0)
                rc.step_frame(frames[i], ik)
                if recorder:
                    recorder.capture()      # 프레임당 1회(부감 카메라 render)
                else:
                    _sleep_until(t0 + frames[i].t)   # 녹화 시엔 실시간 페이싱 불필요(mp4 fps 고정)
                if keys and "quit" in keys.poll_actions():   # 재생 중엔 q 만
                    entry["interrupted"] = True
                    break
            else:
                rc.settle(frames[n - 1])
                entry["completed"] = True
            if recorder:
                recorder.finish()           # <rec_root>/episodes/<eid>.mp4 인코딩
            glide(np.asarray(pts[n - 1]["q"], float) if n else home, home)
            entry["home_returned"] = True
        except Exception as e:   # 에피소드 단위 격리 — 다음 에피소드 진행 가능해야 함
            entry["error"] = str(e)
            print(f"[skip] {eid}: {e}", flush=True)
        log(entry)
        return entry

    if args.auto:
        for i in range(min(args.auto, len(epis))):
            e = play(i)
            if e.get("interrupted"):
                break
        print(f"[player] auto 종료 — 로그: {log_path}", flush=True)
        return

    print("[player] → 다음 | ← 이전 | Enter/Space 다시 | q 종료", flush=True)
    cur = -1
    with RawTerminal() as keys:
        while True:
            world.step(render=render)   # idle 에서도 뷰어 유지
            for act in keys.poll_actions():
                if act == "quit":
                    print(f"[player] 종료 — 로그: {log_path}", flush=True)
                    return
                if act == "next":
                    if cur + 1 >= len(epis):
                        print("[player] 마지막 에피소드", flush=True)
                        continue
                    cur += 1
                elif act == "prev":
                    if cur <= 0:
                        print("[player] 첫 에피소드", flush=True)
                        cur = 0
                    else:
                        cur -= 1
                elif act == "replay":
                    cur = max(cur, 0)
                e = play(cur, keys)
                if e.get("interrupted"):
                    print(f"[player] 종료 — 로그: {log_path}", flush=True)
                    return
            time.sleep(0.03)


if __name__ == "__main__":
    main()
