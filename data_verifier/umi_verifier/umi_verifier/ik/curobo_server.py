"""cuRobo v2 (0.8.0) bimanual IK ZMQ server. Run inside ~/workspace/curobo/.venv.

Wire protocol matches umi_verifier.ik.protocol / ZmqIKClient (Task 4):
  ping         -> {"type":"pong","robot":"rcv_worker"}
  reset        -> {"ok": true}
  solve_stream -> result dict (single pose pair)
  solve_batch  -> {"results": [result dict, ...]}  with 3-pass world/self diagnosis.

Pose wire format is [x, y, z, qw, qx, qy, qz] (quaternion wxyz), which is exactly
cuRobo's Pose(position=[x,y,z], quaternion=[w,x,y,z]) convention.

q output is remapped to umi_verifier.types.JOINT_ORDER
(arm_l_joint1..7 + arm_r_joint1..7). pos_err / rot_err in each reply are the max
over the two tool frames (cuRobo already reports position_error/rotation_error as
the max over goal links), in meters / radians.

Success semantics (see task-5-report.md, RISK-1): ``success`` means the pose is
KINEMATICALLY REACHABLE without self-collision. World (scene) collision is reported
as a separate, non-fatal ``world_collision`` diagnostic, and self-collision as
``self_collision``. This split (rather than folding world collision into success)
is required by the integration test, which asserts that arm-reachable poses over
the table "solve"; on this robot several such poses are reachable+self-free but do
collide with the table surface, so they return success=True, world_collision=True.
The 3-pass diagnosis below assigns the flags:
  full (scene+self) ok            -> success=True,  no flags
  full fails, self ok             -> success=True,  world_collision=True
  self fails, bare ok             -> success=False, self_collision=True
  bare fails                      -> success=False, no flags  (pure REACH_FAIL)
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import zmq

from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.types import GoalToolPose, JointState, Pose

from umi_verifier.config import load_config, repo_root
from umi_verifier.ik import protocol
from umi_verifier.types import JOINT_ORDER

ROBOT_YML = Path(__file__).resolve().parents[2] / "curobo_cfg" / "rcv_worker.yml"


def _resolve_robot_yml(yml_path) -> str:
    """curobo_cfg yml 의 {{REPO_ROOT}} 플레이스홀더를 repo 루트로 치환한 temp yml 경로 반환.

    cuRobo 는 yml 파일을 직접 읽어 urdf_path/asset_root_path 를 쓰므로, 다른 머신에서도
    동작하도록 로드 직전에 절대경로로 치환한다. 플레이스홀더가 없으면(구 절대경로 yml)
    원본 경로를 그대로 돌려준다. 텍스트 치환이라 YAML anchor(&id001) 를 보존한다.
    """
    text = Path(yml_path).read_text()
    if "{{REPO_ROOT}}" not in text:
        return str(yml_path)
    import tempfile
    resolved = text.replace("{{REPO_ROOT}}", str(repo_root()))
    fd, tmp = tempfile.mkstemp(prefix="rcv_worker_", suffix=".yml")
    with os.fdopen(fd, "w") as f:
        f.write(resolved)
    return tmp

NUM_SEEDS = 64
BATCH_MAX = 1           # frames are solved one at a time (sequential warm-start), so
                        # every solve_pose call is a single pose — no batch padding waste
APPROACH_MAX_STEPS = 600  # frame-0 홈 접근 보행 상한: 클램프 스텝(v_limit·dt) 600회 ≈ 가상 20s
_DEV = "cuda"


class BimanualIK:
    """Dual-arm collision-aware IK backed by cuRobo IKSolver instances.

    Four solvers are built once at startup (memory is small, ~0.4 GB each):
      _ik_track : scene + self, velocity-CLAMPED, warm-started  (continuity)
      _ik_full  : scene + self, unclamped, global               (3-pass, pass 1)
      _ik_self  : self-collision only, unclamped, global        (3-pass, pass 2)
      _ik_bare  : no collision, unclamped, global               (3-pass, pass 3)

    Frames are solved ONE AT A TIME. Continuity across adjacent frames is enforced
    by _ik_track, a velocity-clamped solve (cuRobo ``optimization_dt`` +
    ``current_state``) warm-started from frame i-1's accepted config: the clamp
    bounds every joint to ``prev +/- v_limit*dt``, which locks the solution to the
    SAME IK branch of this redundant 7-DoF arm instead of hopping between
    elbow/shoulder configs (the independent-per-frame batch solve produced
    100+ rad/s jumps). Seed-only warm-start does NOT achieve this — cuRobo
    converges all seeds to the single lowest-pose-error branch regardless of the
    seed, so the branch must be constrained, not merely seeded.

    Flag semantics are IDENTICAL to the original independent 3-pass because the
    clamped tracker can only ever REPLACE the returned joint vector for a frame
    the unclamped pass would already have accepted (clamped success => unclamped
    success, since the clamp is an extra constraint). Per frame:
      1. _ik_track (clamped, warm): success -> continuous solution, update warm.
      2. else _ik_full (global scene+self): success -> reachable+clean but the
         clamp could not reach it within one step (cold start / legitimate jump);
         accept and RE-ACQUIRE (update warm to this branch).
      3. else _ik_self (self only): success -> world_collision=True, keep warm.
      4. else _ik_bare (bare): success -> self_collision=True (success=False),
         keep warm; else pure REACH_FAIL, keep warm.
    Passes 2-4 run global/unclamped so world/self diagnosis matches the original
    exactly, and only a successful track/re-acquire updates the warm config.

    ``solve_batch`` threads a local warm config across its frames. Frame 0 is
    reached by WALKING the clamped tracker from the robot home/retract config
    (_approach_from_home, 2026-07-10) instead of a global random-seed solve.
    ``solve_stream`` threads a persistent warm config across calls (first frame
    after ``reset()`` also uses the home approach walk).
    """

    def __init__(self, cfg: dict):
        scene = self._build_scene(cfg)
        # {{REPO_ROOT}} 플레이스홀더를 절대경로로 치환한 temp yml 을 cuRobo 에 넘긴다(이식성).
        yml = _resolve_robot_yml(ROBOT_YML)
        _yml_is_tmp = yml != str(ROBOT_YML)
        dt = 1.0 / float(cfg["stream"].get("fps", 30.0)) if "fps" in cfg.get("stream", {}) \
            else 1.0 / 30.0

        # Continuity tracker: scene+self with a per-step velocity clamp bounding each
        # joint to prev +/- v_limit*dt (dt=frame period). Always warm-started.
        self._ik_track = InverseKinematics(InverseKinematicsCfg.create(
            robot=yml, scene_model=scene, num_seeds=NUM_SEEDS,
            self_collision_check=True, max_batch_size=BATCH_MAX,
            optimization_dt=dt))
        # Diagnosis solvers: unclamped, global (current_state=None) -> original 3-pass.
        self._ik_full = InverseKinematics(InverseKinematicsCfg.create(
            robot=yml, scene_model=scene, num_seeds=NUM_SEEDS,
            self_collision_check=True, max_batch_size=BATCH_MAX))
        self._ik_self = InverseKinematics(InverseKinematicsCfg.create(
            robot=yml, num_seeds=NUM_SEEDS,
            self_collision_check=True, max_batch_size=BATCH_MAX))
        self._ik_bare = InverseKinematics(InverseKinematicsCfg.create(
            robot=yml, num_seeds=NUM_SEEDS,
            self_collision_check=False, max_batch_size=BATCH_MAX))
        if _yml_is_tmp:
            os.unlink(yml)   # 4개 solver 가 모두 읽은 뒤 temp yml 제거

        self._tool_frames = list(self._ik_full.tool_frames)
        self._remap = self._build_joint_remap()
        self._active_names = list(self._ik_full.joint_names)   # cuRobo active order (14)
        # Default active config: warm seed for the first frame / after a reset.
        self._default_active = self._ik_full.default_joint_position.detach().cpu().numpy().copy()
        self._warm = self._default_active                      # persistent stream warm config
        self._warmup()

    # ------------------------------------------------------------------ setup
    def _build_scene(self, cfg: dict) -> dict:
        """IK world obstacles as cuRobo cuboids (pose = [x,y,z,qw,qx,qy,qz]).

        Built from cfg["ik"]["world_obstacles"] (default ["table"]) so box_rear can
        be re-enabled as a hard IK obstacle with a single config edit; it is left
        out by default because it is a manipulation object verified by physics
        (Tier 2), and as a hard IK obstacle it blocks every valid bimanual grasp.
        """
        sc = cfg["scene"]
        obstacles = cfg.get("ik", {}).get("world_obstacles", ["table"])
        cuboids = {}
        for name in obstacles:
            if name == "table":
                cuboids["table"] = {"dims": list(sc["table"]["dims"]),
                                     "pose": list(sc["table"]["center"]) + [1.0, 0.0, 0.0, 0.0]}
            elif name == "box_rear":
                cuboids["box_rear"] = {"dims": list(sc["box"]["dims"]),
                                       "pose": list(sc["box"]["rear_center"]) + [1.0, 0.0, 0.0, 0.0]}
            else:
                raise ValueError(f"unknown ik.world_obstacles entry: {name!r}")
        return {"cuboid": cuboids}

    def _build_joint_remap(self):
        """Index map from cuRobo's active joint order to umi_verifier JOINT_ORDER."""
        names = [list(ik.joint_names) for ik in
                 (self._ik_track, self._ik_full, self._ik_self, self._ik_bare)]
        for n in names[1:]:
            assert n == names[0], f"solver joint order mismatch: {n} vs {names[0]}"
        active = names[0]
        assert sorted(active) == sorted(JOINT_ORDER), (
            f"active joints {active} != JOINT_ORDER {JOINT_ORDER}")
        remap = [active.index(j) for j in JOINT_ORDER]
        print(f"[curobo_server] tool_frames={self._tool_frames}", flush=True)
        print(f"[curobo_server] active joint order={active}", flush=True)
        print(f"[curobo_server] remap active->JOINT_ORDER={remap} "
              f"(identity={remap == list(range(len(remap)))})", flush=True)
        return remap

    def _warmup(self):
        """Trigger CUDA graph capture on every solver so live requests are fast.

        Each solver is warmed with EXACTLY the goal-buffer structure it is used
        with live: _ik_track always warm-started (current_state given, clamped);
        the diagnosis solvers always cold (current_state=None). Mixing the two on
        one solver would force a CUDA-graph re-capture, which this build rejects.
        """
        for ik in (self._ik_track, self._ik_full, self._ik_self, self._ik_bare):
            tf = ik.tool_frames
            ks = ik.compute_kinematics(ik.default_joint_state)
            lp = ks.tool_poses.get_link_pose(tf[0])
            rp = ks.tool_poses.get_link_pose(tf[1])
            goal = GoalToolPose.from_poses(
                {tf[0]: Pose(position=lp.position, quaternion=lp.quaternion),
                 tf[1]: Pose(position=rp.position, quaternion=rp.quaternion)},
                ordered_tool_frames=tf, num_goalset=1)
            cur = self._current_state(self._default_active) if ik is self._ik_track else None
            ik.solve_pose(goal_tool_poses=goal, current_state=cur)
        torch.cuda.synchronize()

    # ---------------------------------------------------------------- helpers
    def _goal(self, ik, lefts, rights):
        L = np.atleast_2d(np.asarray(lefts, dtype=np.float32))
        R = np.atleast_2d(np.asarray(rights, dtype=np.float32))
        Lp = torch.as_tensor(L, device=_DEV)
        Rp = torch.as_tensor(R, device=_DEV)
        tf = ik.tool_frames
        d = {tf[0]: Pose(position=Lp[:, :3].contiguous(), quaternion=Lp[:, 3:7].contiguous()),
             tf[1]: Pose(position=Rp[:, :3].contiguous(), quaternion=Rp[:, 3:7].contiguous())}
        return GoalToolPose.from_poses(d, ordered_tool_frames=tf, num_goalset=1)

    def _current_state(self, q_active):
        """Wrap an active-order joint vector (14,) as a cuRobo warm-start JointState."""
        q = torch.as_tensor(np.asarray(q_active, dtype=np.float32)[None, :], device=_DEV)
        return JointState.from_position(q, joint_names=self._active_names)

    def _solve_one(self, ik, left7, right7, warm_active=None):
        """Solve one pose pair. Returns (result_dict, active_solution[14]).

        ``warm_active`` (an active-order 14-vector) is fed as ``current_state`` so
        this solve is warm-started from it; None gives a plain global multi-seed
        solve. The returned active_solution is in cuRobo active order (for reuse
        as the next warm seed); the dict's ``q`` is remapped to JOINT_ORDER.
        """
        cur = self._current_state(warm_active) if warm_active is not None else None
        res = ik.solve_pose(goal_tool_poses=self._goal(ik, [left7], [right7]),
                            current_state=cur)
        sol = res.solution.detach().cpu().numpy().reshape(-1)[:len(self._remap)]
        succ = bool(res.success.detach().cpu().numpy().reshape(-1)[0])
        perr = float(res.position_error.detach().cpu().numpy().reshape(-1)[0])
        rerr = float(res.rotation_error.detach().cpu().numpy().reshape(-1)[0])
        d = protocol.result_to_dict(succ, sol[self._remap], perr, rerr)
        return d, sol

    def _solve_frame(self, left7, right7, warm_active):
        """Solve one frame; return (result_dict, next_warm_active).

        The velocity-clamped tracker enforces continuity; the unclamped 3-pass
        (identical to the original) determines flags whenever the tracker cannot
        step to the pose. Only a successful track or re-acquire updates the warm
        config; diagnosis frames keep it unchanged.
        """
        dT, solT = self._solve_one(self._ik_track, left7, right7, warm_active)  # clamped, warm
        if dT["success"]:
            return dT, solT                        # continuous solution
        # tracker could not step here -> resolve flags with the unclamped 3-pass
        d1, sol1 = self._solve_one(self._ik_full, left7, right7, None)          # global scene+self
        if d1["success"]:                          # reachable + clean, but needed a jump
            return d1, sol1                        # RE-ACQUIRE branch (cold start / fast segment)
        d2, _ = self._solve_one(self._ik_self, left7, right7, None)            # self only
        if d2["success"]:                          # reachable, world blocked it
            d2["world_collision"] = True           # success stays True
            return d2, warm_active
        d3, _ = self._solve_one(self._ik_bare, left7, right7, None)            # bare
        if d3["success"]:                          # reachable, self-collision blocked it
            d3["success"] = False
            d3["self_collision"] = True
            return d3, warm_active
        return d2, warm_active                     # pure REACH_FAIL: self-pass diagnostics

    def _approach_from_home(self, left7, right7):
        """frame 0: 홈(retract)에서 클램프 트래커를 반복 보행시켜 첫 타깃까지 연속 도달.

        (2026-07-10 사용자 지시) 종전에는 홈에서 한 클램프 스텝에 첫 타깃에 못 미치면
        _ik_full 글로벌 64-랜덤시드 재획득으로 frame 0 분기를 잡았다(RNG 의존 → 프레시
        서버 첫 solve 만 결정적이던 원인). 이를 제거하고 홈에서 warm start 보행으로만
        도달시킨다 — 실기가 홈 자세에서 시작 포즈로 이동하는 것과 동형이고, 분기가 홈
        분기에서 연속으로 이어진다. 보행이 정체(스텝 변화 ~0)하면 그 지점에서 기존
        _solve_frame 진단 경로로 폴백해 도달성 플래그 의미(success=reach+self-free)를
        보존한다 — 폴백은 첫 타깃이 홈 분기에서 보행 불가능할 때만 발동한다.
        """
        warm = self._default_active
        for i in range(APPROACH_MAX_STEPS):
            d, sol = self._solve_one(self._ik_track, left7, right7, warm)
            step = float(np.max(np.abs(sol - warm)))
            warm = sol
            if d["success"]:
                print(f"[curobo_server] frame-0 approach: converged in {i + 1} steps",
                      flush=True)
                return d, warm
            if step < 1e-6:
                break
        print("[curobo_server] frame-0 approach: stalled -> 3-pass diagnosis fallback",
              flush=True)
        return self._solve_frame(left7, right7, warm)

    # ------------------------------------------------------------------ solve
    def solve_stream(self, left7, right7):
        if self._warm is self._default_active:   # 리셋 직후 첫 프레임: 홈 접근 보행
            d, self._warm = self._approach_from_home(left7, right7)
            return d
        d, self._warm = self._solve_frame(left7, right7, self._warm)
        return d

    def solve_batch(self, lefts, rights):
        if not len(lefts):
            return []
        out = []
        d, warm = self._approach_from_home(lefts[0], rights[0])  # frame 0: 홈 보행(무 RNG)
        out.append(d)
        for l, r in zip(lefts[1:], rights[1:]):
            d, warm = self._solve_frame(l, r, warm)
            out.append(d)
        return out

    def reset(self):
        self._warm = self._default_active      # clear stream warm seed back to global default
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default=None)
    ap.add_argument("--config", default=None)
    # 변형 robot cfg 오버라이드(예: front 자세 리프트 −0.41 을 잠근 rcv_worker_front.yml). 미지정 시
    # 기본 rcv_worker.yml. sim(config lift_position)과 반드시 커플링해 함께 바꿔야 한다.
    ap.add_argument("--robot-yml", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    addr = args.addr or cfg["ik"]["zmq_addr"]

    global ROBOT_YML
    if args.robot_yml:
        # 절대경로로 해석 — cuRobo 는 비절대 robot 경로를 자기 config 디렉터리 기준으로 찾는다.
        ROBOT_YML = Path(args.robot_yml).resolve()
        print(f"[curobo_server] robot yml override: {ROBOT_YML}", flush=True)

    ik = BimanualIK(cfg)

    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(addr)
    print(f"[curobo_server] listening on {addr}", flush=True)
    while True:
        raw = sock.recv()
        try:
            req = protocol.decode(raw)
            t = req.get("type")
            if t == "ping":
                rep = {"type": "pong", "robot": "rcv_worker"}
            elif t == "reset":
                ik.reset()
                rep = {"ok": True}
            elif t == "solve_stream":
                rep = ik.solve_stream(req["left"], req["right"])
            elif t == "solve_batch":
                rep = {"results": ik.solve_batch(req["left"], req["right"])}
            else:
                rep = {"error": f"unknown type {t}"}
        except Exception as e:
            rep = {"error": f"{type(e).__name__}: {e}"}
        sock.send(protocol.encode(rep))


if __name__ == "__main__":
    main()
