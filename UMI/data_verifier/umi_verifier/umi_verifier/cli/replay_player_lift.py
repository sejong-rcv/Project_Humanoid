"""lift 에피소드 플레이어 — traj v2 JSON 을 Isaac GUI 로 kinematic 재생 (add-on).

replay_player 의 lift 확장(기존 파일 무수정): rcv_worker_traj/v2 의 points[].lift 를
프레임마다 lift_joint dof 에 직접 세팅한다. lift 는 build_scene 의 locked_dof 에서 제거
(kinematic 재생은 매 서브스텝 관절을 직접 세팅하므로 별도 컨트롤러 불필요 —
ReplayController._kinematic_arm 은 locked_dof 밖 dof 의 현재 위치를 보존한다).
umi_lift.yaml 은 physics.lift_limit_margin=0 으로 lift limit 클램프를 꺼 URDF 원 한계
[-0.5, 0] 을 유지한다. 홈 글라이드는 팔14+lift 15-벡터 quintic.

  ~/isaacsim/python.sh -m umi_verifier.cli.replay_player_lift \\
      --traj-dir <v2 export 디렉토리> --dataset <head packed 데이터셋 루트> \\
      [--config config/umi_lift.yaml] [--auto N] [--headless] [--record] [--record-dir DIR]
"""
import argparse
import json
import time
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "umi_lift.yaml"
SCHEMA = "rcv_worker_traj/v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--auto", type=int, default=0, help="키 없이 앞 N개 재생 후 종료")
    ap.add_argument("--headless", action="store_true", help="--auto 스모크 전용(렌더 없음)")
    ap.add_argument("--record", action="store_true",
                    help="재생을 mp4 로 녹화(고정 부감 카메라)")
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
    from umi_verifier.lift.source import LeRobotHeadSource
    from umi_verifier.player import RawTerminal, quintic_q
    from umi_verifier.retarget import retarget_hand_gap
    from umi_verifier.sim.replay import ReplayController
    from umi_verifier.sim.scene import build_scene, reset_scene
    from umi_verifier.types import IKFrameResult

    cfg = load_config(args.config)
    cfg["scene"]["kinematic_replay"] = True   # 플레이어는 항상 kinematic 시각 재생
    lift_ref = float(cfg["lift"]["lift_ref"])
    render = not args.headless
    dt = cfg["physics"]["dt"]

    traj_dir = Path(args.traj_dir)
    epis = sorted(traj_dir.glob("*.traj.json"))
    if not epis:
        raise SystemExit(f"traj 파일 없음: {traj_dir}")
    source = LeRobotHeadSource(args.dataset, cfg)
    ds_ids = {m.episode_id for m in source.episodes()}
    log_path = traj_dir / "player_log.jsonl"
    print(f"[player-lift] traj {len(epis)}개 / 데이터셋 {len(ds_ids)} 에피소드", flush=True)

    world = World(physics_dt=dt)
    handles = build_scene(world, cfg)
    rc = ReplayController(world, handles, cfg, render=render)

    lift_idx = list(handles.robot.dof_names).index("lift_joint")
    handles.locked_dof.pop(lift_idx, None)   # lift 는 잠금이 아님 — 플레이어가 직접 세팅

    recorder = None
    if args.record:
        from umi_verifier.sim.recorder import EpisodeRecorder
        rec_root = Path(args.record_dir) if args.record_dir else (traj_dir / "video")
        recorder = EpisodeRecorder(cfg, rec_root, hz=source.fps, source_hz=source.fps)
        print(f"[player-lift] 녹화 on → {rec_root}/episodes/<episode>.mp4", flush=True)

    def set_arm_lift(q14, lift_v):
        full = np.asarray(handles.robot.get_joint_positions(), float).copy()
        full[handles.arm_dof_indices] = q14
        full[lift_idx] = lift_v
        for i, v in handles.locked_dof.items():
            full[i] = v
        handles.robot.set_joint_positions(full)
        handles.robot.set_joint_velocities(np.zeros_like(full))

    def set_lift(v):
        full = np.asarray(handles.robot.get_joint_positions(), float).copy()
        full[lift_idx] = float(v)
        handles.robot.set_joint_positions(full)

    def glide(q15_from, q15_to, dur_s=1.5):
        """팔14+lift 15-벡터 quintic 글라이드."""
        t0 = time.monotonic()
        for i, q in enumerate(quintic_q(q15_from, q15_to, int(round(dur_s / dt)))):
            set_arm_lift(q[:14], q[14])
            world.step(render=render)
            _sleep_until(t0 + (i + 1) * dt)

    def log(entry):
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def play(idx, keys=None):
        path = epis[idx]
        eid = path.name[: -len(".traj.json")]
        entry = {"episode": eid, "index": idx, "completed": False, "home_returned": False}
        try:
            doc = json.loads(path.read_text())
            if doc.get("schema") != SCHEMA:
                raise ValueError(f"스키마 불일치: {doc.get('schema')!r} (기대: {SCHEMA})")
            if abs(float(doc["lift"]["ref"]) - lift_ref) > 1e-9:
                raise ValueError(f"traj lift.ref({doc['lift']['ref']}) != config({lift_ref})")
            if eid not in ds_ids:
                raise ValueError("데이터셋에 없는 에피소드 (id 불일치)")
            frames = list(source.frames(eid))
            delta = float(doc.get("retarget_hand_gap_m") or 0.0)
            if delta:
                retarget_hand_gap(frames, delta)
            pts = doc["points"]
            n = min(len(pts), len(frames))
            lifts = [float(p["lift"]) for p in pts]
            entry.update(verdict=doc.get("verdict"), frames=n,
                         duration_s=round(frames[n - 1].t - frames[0].t, 2),
                         lift_min=round(min(lifts), 4), lift_max=round(max(lifts), 4))
            home15 = np.append(np.asarray(doc.get("home_q") or handles.arm_home, float),
                               lift_ref)
            start15 = np.append(np.asarray(pts[0]["q"], float), lifts[0])
            print(f"[{idx + 1}/{len(epis)}] {eid} {n}f {entry['duration_s']}s "
                  f"lift [{entry['lift_min']},{entry['lift_max']}]", flush=True)

            reset_scene(world, handles, cfg)
            rc.reset()
            glide(home15, start15)
            if recorder:
                recorder.start(eid)
            t0 = time.monotonic() - frames[0].t
            for i in range(n):
                set_lift(lifts[i])   # lift 먼저 — step_frame 의 kinematic 세팅이 현재값을 보존
                ik = IKFrameResult(success=True, q=np.asarray(pts[i]["q"], float),
                                   pos_err=0.0, rot_err=0.0)
                rc.step_frame(frames[i], ik)
                if recorder:
                    recorder.capture()
                else:
                    _sleep_until(t0 + frames[i].t)
                if keys and "quit" in keys.poll_actions():
                    entry["interrupted"] = True
                    break
            else:
                rc.settle(frames[n - 1])
                entry["completed"] = True
            if recorder:
                recorder.finish()
            end15 = (np.append(np.asarray(pts[n - 1]["q"], float), lifts[n - 1])
                     if n else home15)
            glide(end15, home15)
            entry["home_returned"] = True
        except Exception as e:   # 에피소드 단위 격리
            entry["error"] = str(e)
            print(f"[skip] {eid}: {e}", flush=True)
        log(entry)
        return entry

    if args.auto:
        for i in range(min(args.auto, len(epis))):
            e = play(i)
            if e.get("interrupted"):
                break
        print(f"[player-lift] auto 종료 — 로그: {log_path}", flush=True)
        return

    print("[player-lift] → 다음 | ← 이전 | Enter/Space 다시 | q 종료", flush=True)
    cur = -1
    with RawTerminal() as keys:
        while True:
            world.step(render=render)
            for act in keys.poll_actions():
                if act == "quit":
                    print(f"[player-lift] 종료 — 로그: {log_path}", flush=True)
                    return
                if act == "next":
                    if cur + 1 >= len(epis):
                        print("[player-lift] 마지막 에피소드", flush=True)
                        continue
                    cur += 1
                elif act == "prev":
                    cur = max(cur - 1, 0)
                elif act == "replay":
                    cur = max(cur, 0)
                e = play(cur, keys)
                if e.get("interrupted"):
                    print(f"[player-lift] 종료 — 로그: {log_path}", flush=True)
                    return
            time.sleep(0.03)


if __name__ == "__main__":
    main()
