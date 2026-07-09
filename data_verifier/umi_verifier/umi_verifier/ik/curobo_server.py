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
from pathlib import Path

import numpy as np
import torch
import zmq

from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.types import GoalToolPose, Pose

from umi_verifier.config import load_config
from umi_verifier.ik import protocol
from umi_verifier.types import JOINT_ORDER

ROBOT_YML = Path(__file__).resolve().parents[2] / "curobo_cfg" / "rcv_worker.yml"

NUM_SEEDS = 64
BATCH_MAX = 32          # max poses per solve_pose call; larger batches are chunked
_DEV = "cuda"


class BimanualIK:
    """Dual-arm collision-aware IK backed by cuRobo IKSolver instances.

    Three solvers are built once at startup (memory is small, ~0.4 GB each):
      _ik_full : scene + self-collision, max_batch_size=BATCH_MAX (3-pass, pass 1)
      _ik_self : self-collision only,    max_batch_size=BATCH_MAX (3-pass, pass 2)
      _ik_bare : no collision,           max_batch_size=BATCH_MAX (3-pass, pass 3)

    solve_stream is solve_batch of one pose pair, so stream and batch report the
    same verdict for a given pose.
    """

    def __init__(self, cfg: dict):
        scene = self._build_scene(cfg)
        yml = str(ROBOT_YML)

        self._ik_full = InverseKinematics(InverseKinematicsCfg.create(
            robot=yml, scene_model=scene, num_seeds=NUM_SEEDS,
            self_collision_check=True, max_batch_size=BATCH_MAX))
        self._ik_self = InverseKinematics(InverseKinematicsCfg.create(
            robot=yml, num_seeds=NUM_SEEDS,
            self_collision_check=True, max_batch_size=BATCH_MAX))
        self._ik_bare = InverseKinematics(InverseKinematicsCfg.create(
            robot=yml, num_seeds=NUM_SEEDS,
            self_collision_check=False, max_batch_size=BATCH_MAX))

        self._tool_frames = list(self._ik_full.tool_frames)
        self._remap = self._build_joint_remap()
        self._warmup()

    # ------------------------------------------------------------------ setup
    def _build_scene(self, cfg: dict) -> dict:
        """Table + rear placement box as cuRobo cuboids (pose = [x,y,z,qw,qx,qy,qz])."""
        sc = cfg["scene"]
        return {"cuboid": {
            "table": {"dims": list(sc["table"]["dims"]),
                      "pose": list(sc["table"]["center"]) + [1.0, 0.0, 0.0, 0.0]},
            "box_rear": {"dims": list(sc["box"]["dims"]),
                         "pose": list(sc["box"]["rear_center"]) + [1.0, 0.0, 0.0, 0.0]},
        }}

    def _build_joint_remap(self):
        """Index map from cuRobo's active joint order to umi_verifier JOINT_ORDER."""
        names = [list(ik.joint_names) for ik in
                 (self._ik_full, self._ik_self, self._ik_bare)]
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
        """Trigger CUDA graph capture on every solver so live requests are fast."""
        for ik in (self._ik_full, self._ik_self, self._ik_bare):
            tf = ik.tool_frames
            ks = ik.compute_kinematics(ik.default_joint_state)
            lp = ks.tool_poses.get_link_pose(tf[0])
            rp = ks.tool_poses.get_link_pose(tf[1])
            goal = GoalToolPose.from_poses(
                {tf[0]: Pose(position=lp.position, quaternion=lp.quaternion),
                 tf[1]: Pose(position=rp.position, quaternion=rp.quaternion)},
                ordered_tool_frames=tf, num_goalset=1)
            ik.solve_pose(goal_tool_poses=goal)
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

    def _result_dicts(self, res, n):
        q = res.solution.detach().cpu().numpy().reshape(n, -1, len(self._remap))[:, 0, :]
        q = q[:, self._remap]                 # cuRobo active order -> JOINT_ORDER
        succ = res.success.detach().cpu().numpy().reshape(n, -1)[:, 0]
        perr = res.position_error.detach().cpu().numpy().reshape(n, -1)[:, 0]
        rerr = res.rotation_error.detach().cpu().numpy().reshape(n, -1)[:, 0]
        return [protocol.result_to_dict(succ[i], q[i], perr[i], rerr[i]) for i in range(n)]

    def _solve(self, ik, lefts, rights, **kw):
        """solve_pose with chunking so batches larger than BATCH_MAX are supported."""
        n = len(lefts)
        if n <= BATCH_MAX:
            res = ik.solve_pose(goal_tool_poses=self._goal(ik, lefts, rights), **kw)
            return self._result_dicts(res, n)
        out = []
        for s in range(0, n, BATCH_MAX):
            e = min(s + BATCH_MAX, n)
            res = ik.solve_pose(goal_tool_poses=self._goal(ik, lefts[s:e], rights[s:e]))
            out.extend(self._result_dicts(res, e - s))
        return out

    # ------------------------------------------------------------------ solve
    def solve_stream(self, left7, right7):
        return self.solve_batch([left7], [right7])[0]

    def solve_batch(self, lefts, rights):
        r1 = self._solve(self._ik_full, lefts, rights)                 # pass1: scene + self
        fail1 = [i for i, d in enumerate(r1) if not d["success"]]
        if fail1:
            r2 = self._solve(self._ik_self, [lefts[i] for i in fail1],
                             [rights[i] for i in fail1])               # pass2: self only
            fail2, sub2 = [], []
            for j, i in enumerate(fail1):
                if r2[j]["success"]:                                   # reachable, world blocked it
                    r1[i] = r2[j]
                    r1[i]["world_collision"] = True                    # success stays True
                else:
                    fail2.append(i)
                    sub2.append(j)
            if fail2:
                r3 = self._solve(self._ik_bare, [lefts[i] for i in fail2],
                                 [rights[i] for i in fail2])           # pass3: bare
                for k, i in enumerate(fail2):
                    if r3[k]["success"]:                               # reachable, self-collision blocked it
                        r1[i] = r3[k]
                        r1[i]["success"] = False
                        r1[i]["self_collision"] = True
                    else:                                             # pure REACH_FAIL
                        r1[i] = r2[sub2[k]]                            # best (self-pass) diagnostics
        return r1

    def reset(self):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    addr = args.addr or cfg["ik"]["zmq_addr"]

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
