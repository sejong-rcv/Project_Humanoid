"""verify_dataset — 데이터셋(또는 합성 궤적) 전 에피소드를 3-tier 검증한다.

Isaac python(~/isaacsim/python.sh)으로 실행. cuRobo IK 서버가 떠 있어야 한다
(ik.zmq_addr). 에피소드마다: source → Tier0 → (batch IK → Tier1) → (재생 → Tier2)
→ verdict → JSON 리포트. `--synthetic` 이 있으면 SyntheticSource 사용(데이터셋 불필요).

  python -m umi_verifier.cli.verify_dataset \
      --synthetic success,too_wide,drop --headless --out <dir> [--config <yaml>]
      [--dataset <path>] [--tiers 0,1,2] [--resume] [--record]
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--synthetic", help="쉼표 구분 시나리오 (데이터셋 대신)")
    ap.add_argument("--posture", default="top", choices=["top", "front"],
                    help="합성 궤적 자세: top(위→아래 강하, 기본) / front(전방 수평 진입). synthetic 경로에만 적용")
    ap.add_argument("--config")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--tiers", default="0,1,2")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless})
    try:
        _run(args)
    finally:
        app.close()


def _run(args):
    from isaacsim.core.api import World
    from umi_verifier.config import load_config
    from umi_verifier.sources.synthetic import SyntheticSource
    from umi_verifier.sources.lerobot_source import LeRobotDatasetSource
    # IKServerError는 별도 처리 없이 아래 per-episode 격리(except Exception)로 흡수된다 —
    # IK 서버는 살아있고 이 요청만 실패한 경우이므로 나머지 에피소드는 계속 진행해도 안전하다.
    # IKTimeoutError만 서버 자체가 응답불능이라는 신호이므로 배치를 중단한다(spec §10).
    from umi_verifier.ik.client import ZmqIKClient, IKTimeoutError, IKServerError
    from umi_verifier.verifier import tier0, tier1, tier2
    from umi_verifier.verifier.verdict import aggregate
    from umi_verifier.report import ReportWriter
    from umi_verifier.sim.scene import build_scene, reset_scene
    from umi_verifier.sim.replay import ReplayController
    from umi_verifier.types import TierResult

    cfg = load_config(args.config)
    tiers = {int(x) for x in args.tiers.split(",")}
    out = args.out or cfg["report"]["out_dir"]
    writer = ReportWriter(out)
    export_dir = (cfg["report"].get("export_dir", "verified_trajectories")
                  if cfg["report"].get("export_trajectory", False) else None)

    if args.synthetic:
        source = SyntheticSource(cfg, args.synthetic.split(","), posture=args.posture)
    else:
        source = LeRobotDatasetSource(args.dataset, cfg)

    cli = ZmqIKClient(cfg)
    cli.ping_or_raise()

    world = World(physics_dt=cfg["physics"]["dt"])
    handles = build_scene(world, cfg)
    rc = ReplayController(world, handles, cfg)

    if args.record:
        # recorder 는 Task 15 — 필요할 때만(--record) lazy import.
        from umi_verifier.sim.recorder import EpisodeRecorder
        # 영상(mp4)은 리포트(--out)와 분리해 log 폴더에 모은다(report.video_dir; 상대경로는
        # 패키지 루트 기준이라 실행 CWD/--out 과 무관하게 한곳에 쌓인다). 실행마다 타임스탬프
        # 하위 폴더를 만들어 연속 실행이 서로 덮어쓰지 않는다. 키가 없으면 종전대로 --out 아래.
        vdir = cfg["report"].get("video_dir")
        if vdir:
            import time
            from pathlib import Path
            base = Path(vdir)
            if not base.is_absolute():
                base = Path(__file__).resolve().parents[2] / base
            rec_out = base / time.strftime("%Y%m%d-%H%M%S")
        else:
            rec_out = out
        recorder = EpisodeRecorder(cfg, rec_out)
    else:
        recorder = None

    # true면 완료된 tier가 실패한 뒤 나머지 tier를 건너뛰고 완료된 tier만으로 verdict 산출
    # (spec §7). 기본 false = 현행 동작(모든 지정 tier를 항상 실행).
    skip_later = cfg["report"].get("skip_later_tiers_on_fail", False)

    aborted = False
    for meta in source.episodes():
        eid = meta.episode_id
        if args.resume and writer.has_episode(eid):
            print(f"[skip] {eid}", flush=True)
            continue
        frames = list(source.frames(eid))
        delta = cfg.get("retarget", {}).get("hand_gap_delta_m", 0.0)
        if delta:
            from umi_verifier.retarget import retarget_hand_gap
            frames, n_skip = retarget_hand_gap(frames, delta)
            if n_skip:
                print(f"[retarget] {eid}: {n_skip} frames skipped "
                      f"(hand_dist <= {abs(delta)})", flush=True)
        results, ts = [], {}
        iks = None
        try:
            if 0 in tiers:
                results.append(tier0.check(frames, cfg))
            skip_rest = skip_later and results and not results[-1].passed
            if 1 in tiers and not skip_rest:
                cli.reset()
                iks = cli.solve_batch(frames)
                results.append(tier1.check(iks, [f.t for f in frames], cfg))
            skip_rest = skip_later and results and not results[-1].passed
            if 2 in tiers and not skip_rest:
                # 에피소드 간 물리 상태를 완전히 초기화: box teleport + arm/lock 재스냅
                # (reset_scene) 그리고 replay 의 _last_t/_last_q 초기화(rc.reset). 둘 다 필수 —
                # rc.reset 을 빼면 다음 에피소드 첫 프레임에서 stale _last_t 로 스텝 수가 폭증.
                reset_scene(world, handles, cfg)
                rc.reset()
                snaps = []
                if iks is None:
                    cli.reset()
                    iks = cli.solve_batch(frames)
                if recorder:
                    recorder.start(eid)
                for fr, ik in zip(frames, iks):
                    snaps += rc.step_frame(fr, ik)
                    if recorder:
                        recorder.capture()
                snaps += rc.settle(frames[-1])   # settle 은 항상 snaps 를 채운다(≥1)
                if recorder:
                    recorder.finish()
                # all-IK-fail 에피소드로 snaps 가 비면 tier2.check([]) 가 IndexError → 가드.
                # (settle 이 항상 스냅을 넣으므로 정상 경로에선 도달하지 않지만 방어적으로 둔다.)
                if not snaps:
                    results.append(TierResult(tier=2, passed=False,
                                              fail_codes=["SIM_UNSTABLE"],
                                              metrics={"error": "no snapshots"}))
                else:
                    results.append(tier2.check(snaps, cfg))
                    ts = _timeseries(snaps, frames, iks)
        except IKTimeoutError as e:
            # IK 서버 자체가 응답불능 — 계속 진행하면 남은 에피소드가 전부 같은 이유로
            # 오판정된다. 배치를 중단하고(현재 에피소드는 verdict 없이 스킵) 기존에 쓰인
            # 리포트는 보존한다(spec §10: 배치 중단 + 기존 리포트 보존).
            print(f"[abort] IK server unreachable: {e}", flush=True)
            aborted = True
            break
        except Exception as e:   # 에피소드 단위 격리 (spec §10) — IKServerError 도 여기로 흡수
            import traceback
            print(f"[error] {eid}: {e}\n{traceback.format_exc()}", flush=True)
            results.append(TierResult(tier=-1, passed=False, fail_codes=["SIM_UNSTABLE"],
                                      metrics={"error": str(e)}))
        v = aggregate(eid, results)
        writer.write_episode(v, ts)
        if export_dir:
            from umi_verifier.export import export_episode
            ep = export_episode(export_dir, eid, v, [f.t for f in frames], iks, cfg, meta.fps)
            if ep:
                print(f"[export] {ep}", flush=True)
        print(f"[{'PASS' if v.passed else 'FAIL'}] {eid} {v.fail_codes}", flush=True)
    writer.write_summary()
    cli.close()
    if aborted:
        raise SystemExit(2)


def _timeseries(snaps, frames, iks):
    """리포트 timeseries: 필수(track_err/box_front_z/hand_dist/ik_pos_err) + 튜닝 진단용."""
    return {
        "track_err": [float(np.linalg.norm(s.cmd_left.pos - s.meas_left.pos)) for s in snaps],
        "track_err_r": [float(np.linalg.norm(s.cmd_right.pos - s.meas_right.pos)) for s in snaps],
        "box_front_z": [float(s.box_front_pose.pos[2]) for s in snaps],
        "hand_dist": [float(np.linalg.norm(f.left_pose.pos - f.right_pose.pos)) for f in frames],
        "ik_pos_err": [float(r.pos_err) for r in iks],
        # 진단(튜닝용): 패드 접촉/안착 접촉이 언제 붙는지
        "snap_t": [float(s.t) for s in snaps],
        "left_pad": [int(s.left_pad_contact) for s in snaps],
        "right_pad": [int(s.right_pad_contact) for s in snaps],
        "front_on_rear": [int(s.front_on_rear) for s in snaps],
    }


if __name__ == "__main__":
    main()
