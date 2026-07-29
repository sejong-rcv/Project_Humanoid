"""Isaac python으로 실행: ~/isaacsim/python.sh -m pytest tests_integration/test_scene.py -v -s

KIT110 fastShutdown이 app.close()에서 프로세스를 강제 종료하고 exit code를 0으로
덮으므로, pytest exit/summary는 신뢰할 수 없다. 따라서 이 테스트는 app.close() 전에
검증 결과를 JSON 아티팩트(UMI_SCENE_VERDICT, 기본 /tmp/umi_scene_verdict.json)로 쓰고,
러너가 그 파일로 통과를 판정한다(test_replay.py와 동일 컨벤션). 실제 assert 문도 그대로
두어 fastShutdown=false CI에서는 정상적으로 실패/통과한다.
"""
import os
import json
import tempfile
import pytest

pytestmark = pytest.mark.isaac


def _verdict_path():
    return os.environ.get("UMI_SCENE_VERDICT",
                          os.path.join(tempfile.gettempdir(), "umi_scene_verdict.json"))


def _write_verdict(v):
    with open(_verdict_path(), "w") as f:
        json.dump(v, f, indent=2, default=str)


def test_scene_builds_headless():
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    verdict = {"all_ok": False, "stage": "start"}
    checks = {}
    try:
        try:
            import numpy as np
            from isaacsim.core.api import World
            from umi_verifier.config import load_config
            from umi_verifier.sim.scene import build_scene, reset_scene

            cfg = load_config()
            world = World(physics_dt=cfg["physics"]["dt"])
            h = build_scene(world, cfg)

            for _ in range(60):
                world.step(render=False)
            pos, _ = h.box_front.get_world_pose()

            reset_scene(world, h, cfg)
            pos2, _ = h.box_front.get_world_pose()

            checks = {
                "arm_dof_shape_ok": bool(tuple(h.arm_dof_indices.shape) == (14,)),
                "left_tcp_path_ok": bool("left_tcp" in h.left_tcp_path),
                "right_tcp_path_ok": bool("right_tcp" in h.right_tcp_path),
                "box_settled_z": float(pos[2]),
                "box_settled_z_ok": bool(abs(float(pos[2]) - 0.75) < 0.01),
                "box_reset_xy": [float(x) for x in pos2[:2]],
                "box_reset_xy_ok": bool(np.allclose(
                    pos2[:2], cfg["scene"]["box"]["front_center"][:2], atol=1e-3)),
            }
            verdict = dict(checks)
            verdict["all_ok"] = all(v for k, v in checks.items() if k.endswith("_ok"))
        except Exception as e:
            import traceback
            verdict = {"all_ok": False, "error": repr(e), "traceback": traceback.format_exc()}
            raise
        finally:
            _write_verdict(verdict)   # app.close() 이전에 항상 기록

        assert checks["arm_dof_shape_ok"], "arm_dof_indices shape != (14,)"
        assert checks["left_tcp_path_ok"] and checks["right_tcp_path_ok"], \
            "left_tcp/right_tcp path missing"
        assert checks["box_settled_z_ok"], "박스가 테이블 위에 정지하지 않음 (관통/낙하)"
        assert checks["box_reset_xy_ok"], "reset_scene이 box front xy를 복원하지 않음"
    finally:
        app.close()
