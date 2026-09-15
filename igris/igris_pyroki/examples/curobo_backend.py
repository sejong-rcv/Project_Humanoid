"""Offline cuRobo IK and moveL through igris_pyroki records; no robot I/O."""
import json

from igris_pyroki import FixedWaistWorkspace, RobotConfiguration
from igris_pyroki.backends.curobo import BimanualIK, HandIKConfig
from igris_pyroki.backends.curobo.robot import BimanualTrajectoryPlanner


def main():
    ik = BimanualIK(HandIKConfig(recovery_after_frames=0))
    # Offline test seed, not a robot startup/home command.
    q = ik.default_configuration().q_sdk.copy()
    q[[15, 22]] = -.5
    q[[16, 23]] = [.4, -.4]
    q[[18, 25]] = -1.7
    q = RobotConfiguration(q)
    ik.warmup(q)
    hands = ik.forward(q)
    hold = ik.solve(q, hands.left, hands.right)
    assert hold.success, hold.reasons
    planner = BimanualTrajectoryPlanner(ik, FixedWaistWorkspace.igris_default())
    plan = planner.plan_move_l(q, left=hands.left.translated([.005, 0, 0]),
                               duration_s=1., rate_hz=20.)
    assert plan.max_position_residual_m < .005
    print(json.dumps({
        "backend": "curobo", "hand_frames": ["l_hand_root", "r_hand_root"],
        "sdk_dof": len(hold.q_sdk), "hold_success": hold.success,
        "hold_solve_time_s": hold.diagnostics.solve_time_s,
        "hold_clearance_m": hold.diagnostics.min_collision_distance_m,
        "move_l_samples": len(plan.command.full_q),
        "move_l_duration_s": plan.command.duration_s,
        "move_l_max_position_residual_m": plan.max_position_residual_m,
    }, indent=2))


if __name__ == "__main__":
    main()
