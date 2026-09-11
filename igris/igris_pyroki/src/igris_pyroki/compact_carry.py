"""Bounded offline object-pose beam search. No hardware or global-optimum claim."""
from copy import copy
from dataclasses import dataclass, replace
import math
import time
import numpy as np

from igris_pyroki._rigid import relative_pose, rotate_vector, quaternion_multiply
from igris_pyroki.geometry import Pose


def forward_protrusion(box_pose, box_size, torso_pose, torso_front_m):
    """Frontmost box surface minus torso front plane, in torso coordinates."""
    size = np.asarray(box_size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("box size must be positive finite xyz")
    local = relative_pose(torso_pose, box_pose)
    support = sum(abs(rotate_vector(local.wxyz, axis)[0])*extent/2
                  for axis, extent in zip(np.eye(3), size))
    return float(local.position[0] + support - torso_front_m)


@dataclass(frozen=True)
class CompactCarryResult:
    plan: object
    start_protrusion_m: float
    end_protrusion_m: float
    offsets: tuple[float, float, float]
    attempts: tuple[dict, ...]
    stop_reason: str
    elapsed_s: float
    start_elbow_span_m: float
    end_elbow_span_m: float


def search_compact_carry(session, box_size, *, torso_front_m,
                         max_edges=240, max_rounds=20, time_budget_s=45.,
                         beam_width=2, cancelled=None):
    """Search inward, height and object-Y tilt jointly; validate each edge.

    2cm / 10deg grid, inward [0, 36cm], height [-10, 16cm], tilt +/-80deg.
    Grasp offsets and all non-arm joints remain at the captured values.
    A successful result is an improved checked path, NOT the closest possible
    carry pose. Beam pruning and budgets can miss better routes. The time
    budget is checked between edges; an in-flight IK call is not interrupted.
    """
    if min(max_edges, max_rounds, beam_width) < 1 or not math.isfinite(time_budget_s) or time_budget_s <= 0:
        raise ValueError("positive search budgets required")
    session._require_grasp()
    if hasattr(session.ik, "begin_search"):
        session.ik.begin_search()
    started = time.perf_counter()
    torso = session.ik.forward_upper_body(session.configuration).torso
    original = session.object_pose
    initial_q = session.configuration
    start_front = forward_protrusion(original, box_size, torso, torso_front_m)
    def span(q):
        ik = session.ik
        if not hasattr(ik, "robot"):
            return 0.
        fk = np.asarray(ik.robot.forward_kinematics(ik.to_pyroki(q)))
        points = [relative_pose(torso, Pose(fk[ik.robot.links.names.index(n),4:],
                                           fk[ik.robot.links.names.index(n),:4])).position[1]
                  for n in ("l_elbow_bracket", "r_elbow_bracket")]
        return abs(points[0]-points[1])
    start_span = span(initial_q)
    # Shallow local session copies share IK, never advance caller lifecycle.
    probe = copy(session)
    template = probe.plan_object_path([])
    initial = dict(key=(0,0,0), qs=(initial_q,), poses=(original,), plan=template,
                   front=start_front, span=start_span, score=start_front)
    best, beam = initial, [initial]
    seen = {(0,0,0)}
    attempts = []
    stop = "round_budget"
    moves = ((1,0,0), (1,0,-1), (1,0,1), (1,1,0), (1,-1,0),
             (0,0,-1), (0,0,1), (0,1,0), (0,-1,0))
    for _ in range(max_rounds):
        children = []
        for node in beam:
            if cancelled is not None and cancelled():
                stop = "cancelled"
                break
            if len(attempts) >= max_edges or time.perf_counter()-started >= time_budget_s:
                stop = "edge_budget" if len(attempts) >= max_edges else "time_budget"
                break
            pending = []
            for move in moves:
                key = tuple(a+b for a,b in zip(node["key"], move))
                if key in seen or not (0 <= key[0] <= 18 and -5 <= key[1] <= 8 and -8 <= key[2] <= 8):
                    continue
                inward, height, angle = key[0]*.02, key[1]*.02, math.radians(key[2]*10)
                pose = Pose(original.position + rotate_vector(torso.wxyz, [-inward,0,height]),
                    quaternion_multiply(original.wxyz, [math.cos(angle/2),0,math.sin(angle/2),0]))
                pending.append((key,pose))
            pending = pending[:max_edges-len(attempts)]
            if hasattr(session.ik, "prepare_paths") and pending:
                trial = copy(session)
                trial.configuration, trial.object_pose = node["qs"][-1], node["poses"][-1]
                session.ik.prepare_paths([(trial.configuration,
                    [h for h,_,_ in trial._object_path_targets([p])]) for _,p in pending])
            for key, pose in pending:
                if cancelled is not None and cancelled():
                    stop = "cancelled"
                    break
                if len(attempts) >= max_edges or time.perf_counter()-started >= time_budget_s:
                    stop = "edge_budget" if len(attempts) >= max_edges else "time_budget"
                    break
                trial = copy(session)
                trial.configuration, trial.object_pose = node["qs"][-1], node["poses"][-1]
                edge = trial.plan_object_path([pose], cancelled=cancelled)
                front = forward_protrusion(pose, box_size, torso, torso_front_m)
                attempts.append(dict(grid=key, parent_grid=node["key"], success=edge.success,
                                     reasons=list(edge.reasons), protrusion_m=front))
                if not edge.success:
                    continue
                seen.add(key)
                qs, poses = node["qs"]+edge.configurations[1:], node["poses"]+edge.object_poses[1:]
                elbow_span = span(qs[-1])
                score = front + .05*max(0., elbow_span-start_span)
                plan = replace(template, configurations=qs, object_poses=poses,
                    min_self_clearance_m=min(node["plan"].min_self_clearance_m, edge.min_self_clearance_m),
                    min_payload_clearance_m=min(x for x in
                        (node["plan"].min_payload_clearance_m, edge.min_payload_clearance_m, math.inf)
                        if x is not None),
                    candidate_attempts=node["plan"].candidate_attempts+edge.candidate_attempts)
                child = dict(key=key, qs=qs, poses=poses, plan=plan, front=front,
                             span=elbow_span, score=score)
                children.append(child)
                if front < start_front-.001 and score < best["score"]:
                    best = child
            if stop != "round_budget":
                break
        if stop != "round_budget":
            break
        if not children:
            stop = "frontier_exhausted"
            break
        beam = sorted(children, key=lambda n:n["score"])[:beam_width]
    improved = best is not initial and stop != "cancelled"
    plan = replace(best["plan"], success=improved,
                   reasons=() if improved else (("cancelled",) if stop == "cancelled" else ("no_compact_improvement",)))
    return CompactCarryResult(plan, start_front, best["front"],
        (best["key"][0]*.02, best["key"][1]*.02, math.radians(best["key"][2]*10)),
        tuple(attempts), stop, time.perf_counter()-started, start_span, best["span"])
