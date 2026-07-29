"""verify_stream — 온라인(스트리밍) 검증 CLI.

Isaac python(~/isaacsim/python.sh)으로 실행. cuRobo IK 서버가 떠 있어야 한다(ik.zmq_addr).
ZmqStreamSource(stream.zmq_bind)로 에피소드를 프레임 단위로 수신하며 수신 즉시
solve_stream IK + step_frame 재생(실시간 피드백; IK 실패 시 warning PUB 즉시 발행)한다.
에피소드 종료(episode_end) 시 settle → Tier0(frames)+Tier1(iks)+Tier2(snaps) → verdict를
JSON 리포트로 저장하고 PUB 소켓(zmq_bind 포트+1)으로 발행한다.

  python -m umi_verifier.cli.verify_stream \
      [--config <yaml>] [--headless] [--out <dir>] [--once]
"""
import argparse
import zmq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--once", action="store_true", help="에피소드 1개 처리 후 종료 (테스트용)")
    args = ap.parse_args()

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless})
    try:
        _run(args)
    finally:
        app.close()


def _pub_addr(bind_addr: str) -> str:
    host, port = bind_addr.rsplit(":", 1)
    return f"{host}:{int(port) + 1}"


def _run(args):
    from isaacsim.core.api import World
    from umi_verifier.config import load_config
    from umi_verifier.sources.zmq_source import ZmqStreamSource
    from umi_verifier.ik.client import ZmqIKClient
    from umi_verifier.verifier import tier0, tier1, tier2
    from umi_verifier.verifier.verdict import aggregate
    from umi_verifier.report import ReportWriter
    from umi_verifier.sim.scene import build_scene, reset_scene
    from umi_verifier.sim.replay import ReplayController
    from umi_verifier.types import TierResult

    cfg = load_config(args.config)
    writer = ReportWriter(args.out or cfg["report"]["out_dir"])
    source = ZmqStreamSource(cfg)
    cli = ZmqIKClient(cfg)
    cli.ping_or_raise()

    pub = zmq.Context.instance().socket(zmq.PUB)
    pub.bind(_pub_addr(cfg["stream"]["zmq_bind"]))

    world = World(physics_dt=cfg["physics"]["dt"])
    handles = build_scene(world, cfg)
    rc = ReplayController(world, handles, cfg)

    print("[verify_stream] waiting for episodes...", flush=True)
    while True:
        eid = source.next_episode(timeout_s=30.0 if args.once else None)
        if eid is None:
            if args.once:
                break
            continue
        print(f"[episode] {eid}", flush=True)
        try:
            reset_scene(world, handles, cfg)
            rc.reset()
            cli.reset()
            frames, iks, snaps = [], [], []
            for fr in source.frames(eid):
                ik = cli.solve_stream(fr.left_pose, fr.right_pose)
                if not ik.success:
                    pub.send_json({"type": "warning", "code": "IK_FAIL", "t": fr.t})
                frames.append(fr)
                iks.append(ik)
                snaps += rc.step_frame(fr, ik)
            if not frames:
                if args.once:
                    break
                continue
            snaps += rc.settle(frames[-1])   # settle 은 항상 snaps 를 채운다(≥1)
            results = [tier0.check(frames, cfg), tier1.check(iks, [f.t for f in frames], cfg)]
            # all-IK-fail 에피소드로 snaps 가 비면 tier2.check([]) 가 IndexError → 가드
            # (verify_dataset과 동일 패턴; settle이 정상 경로에선 항상 채우므로 방어적으로 둔다).
            if not snaps:
                results.append(TierResult(tier=2, passed=False, fail_codes=["SIM_UNSTABLE"],
                                          metrics={"error": "no snapshots"}))
            else:
                results.append(tier2.check(snaps, cfg))
            v = aggregate(eid, results)
            for t in v.tiers:
                t.metrics["mode"] = "stream"
            ts = {"box_front_z": [float(s.box_front_pose.pos[2]) for s in snaps]}
        except Exception as e:   # 에피소드 단위 격리 (spec §10)
            import traceback
            print(f"[error] {eid}: {e}\n{traceback.format_exc()}", flush=True)
            v = aggregate(eid, [TierResult(tier=-1, passed=False, fail_codes=["SIM_UNSTABLE"],
                                           metrics={"error": str(e), "mode": "stream"})])
            ts = {}
        writer.write_episode(v, ts)
        pub.send_json({"type": "verdict", **v.to_dict()})
        print(f"[{'PASS' if v.passed else 'FAIL'}] {eid} {v.fail_codes}", flush=True)
        writer.write_summary()
        if args.once:
            break

    cli.close()
    source.close()
    pub.close(linger=0)


if __name__ == "__main__":
    main()
