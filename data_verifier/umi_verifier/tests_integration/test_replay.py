"""~/isaacsim/python.sh -m pytest tests_integration/test_replay.py -v -s

KIT110 fastShutdown 이 app.close() 에서 프로세스를 강제 종료하고 exit code 를 0으로
덮으므로, pytest exit/summary 는 신뢰할 수 없다. 따라서 이 테스트는 app.close() 전에
검증 결과를 JSON 아티팩트(UMI_REPLAY_VERDICT, 기본 /tmp/umi_replay_verdict.json)로 쓰고,
러너가 그 파일로 통과를 판정한다. 실제 assert 문도 그대로 두어 fastShutdown=false CI
에서는 정상적으로 실패/통과한다.
"""
import os
import json
import tempfile
import pytest

pytestmark = pytest.mark.isaac


def _verdict_path():
    return os.environ.get("UMI_REPLAY_VERDICT",
                          os.path.join(tempfile.gettempdir(), "umi_replay_verdict.json"))


def _write_verdict(v):
    with open(_verdict_path(), "w") as f:
        json.dump(v, f, indent=2, default=str)


def test_replay_tracks_canned_joints():
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    verdict = {"all_ok": False, "stage": "start"}
    checks = {}
    try:
        try:
            import numpy as np
            from isaacsim.core.api import World
            from umi_verifier.config import load_config
            from umi_verifier.sim.scene import build_scene
            from umi_verifier.sim.replay import ReplayController
            from umi_verifier.types import TrajectoryFrame, Pose, IKFrameResult

            cfg = load_config()
            lift_pos = cfg["scene"]["lift_position"]
            world = World(physics_dt=cfg["physics"]["dt"])
            h = build_scene(world, cfg)
            lift_idx = list(h.robot.dof_names).index("lift_joint")
            rc = ReplayController(world, h, cfg)

            # (A) step_frame 없이 60 스텝 → 잠금 lift 드라이브 타깃 유지 (torso sag 방지)
            for _ in range(60):
                world.step(render=False)
            lift_noop = float(np.asarray(h.robot.get_joint_positions())[lift_idx])

            dummy = Pose(pos=np.array([0.5, 0, 0.9]), quat=np.array([1.0, 0, 0, 0]))
            snaps = []
            for i in range(90):                       # 3초 @30fps
                q = np.zeros(14)
                q[3] = 0.4 * np.sin(i / 90 * np.pi)   # 왼팔 arm_l_joint4 사인
                q[10] = -0.4 * np.sin(i / 90 * np.pi) # 오른팔 arm_r_joint4 사인
                fr = TrajectoryFrame(t=i / 30, left_pose=dummy, right_pose=dummy)
                ik = IKFrameResult(success=True, q=q, pos_err=0.0, rot_err=0.0)
                snaps += rc.step_frame(fr, ik)

            lift_replay = float(np.asarray(h.robot.get_joint_positions())[lift_idx])
            s_end = rc.settle(fr)

            peak = float(max(abs(s.joint_pos[3]) for s in snaps))
            all_finite = all(bool(np.all(np.isfinite(s.joint_pos))) for s in snaps)
            settle_expected = int(round(cfg["tier2"]["settle_time_s"] / cfg["physics"]["dt"]))
            table_seen = any(bool(s.front_on_table) for s in snaps)

            checks = {
                "num_snaps": int(len(snaps)),
                "num_snaps_ok": bool(len(snaps) > 300),
                "peak_j3": peak,
                "peak_j3_ok": bool(peak > 0.25),
                "all_finite_ok": bool(all_finite),
                "settle_count": int(len(s_end)),
                "settle_count_ok": bool(len(s_end) == settle_expected),
                "lift_noop": lift_noop,
                "lift_noop_ok": bool(abs(lift_noop - lift_pos) < 0.02),
                "lift_replay": lift_replay,
                "lift_replay_ok": bool(abs(lift_replay - lift_pos) < 0.02),
                # informational (게이트 아님): box_front 는 테이블 위 → contact 감지되면 True
                "front_on_table_seen": bool(table_seen),
            }
            verdict = dict(checks)
            verdict["all_ok"] = all(v for k, v in checks.items() if k.endswith("_ok"))
        except Exception as e:
            import traceback
            verdict = {"all_ok": False, "error": repr(e), "traceback": traceback.format_exc()}
            raise
        finally:
            _write_verdict(verdict)   # app.close() 이전에 항상 기록

        assert checks["num_snaps_ok"], "expected > 300 step snapshots"
        assert checks["peak_j3_ok"], "drive did not track canned sine (peak |j3| <= 0.25)"
        assert checks["all_finite_ok"], "non-finite joint_pos in snapshots"
        assert checks["settle_count_ok"], "settle snapshot count != settle_time_s/dt"
        assert checks["lift_noop_ok"], "lift dof drifted during no-op steps"
        assert checks["lift_replay_ok"], "lift dof drifted during canned replay"
    finally:
        app.close()
