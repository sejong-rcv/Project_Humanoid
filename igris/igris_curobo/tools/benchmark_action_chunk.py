"""Offline cuRobo action-chunk integration check. Writes evidence; no robot sockets."""
import argparse
import json
from pathlib import Path

import numpy as np

from igris_ik import IKConfig
from igris_ik.geometry import multiply_wxyz
from igris_ik.realtime.torso_arms import TorsoArmIK
from igris_ik.robot.action_chunk import ActionChunkIK, PoseActionChunk
from igris_ik.robot.trajectory_planner import PlanFailure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ik = TorsoArmIK(IKConfig(waist_mode='fixed', torso_yaw_only=True,
        control_dt_s=.05, recovery_after_frames=0, local_num_iters=40,
        null_space_weight={**IKConfig().null_space_weight, 'arm': .016}, rest_weight=5/64,
        local_acceleration_weight=.001/64, local_joint_limit_weight=100000.,
        self_collision_cost_margin_m=.001, elbow_out_weight=.05,
        hand_axes_weight=(1, 1, 1, .5, .5, .5)))
    q0 = ik.default_configuration().q_sdk.copy()
    q0[:3] = 0.
    q0[15:29] = [-.65,.48,-.10,-1.84,.49,.11,.40,-.65,-.48,.09,-1.85,-.48,-.11,.41]
    offsets = .005*np.sin(np.arange(31))
    ik.lock_to(q0, joint_offsets=offsets)
    ik.warmup(q0)
    planner = ActionChunkIK(ik)

    def targets(start_s, count=16):
        times = start_s + np.arange(1, count+1)*.05
        q = np.tile(q0, (count, 1))
        # Reachable FK reference, with torso turning and both arms moving together.
        amount = 1-np.cos(times*1.5)
        q[:, 0] += .08*amount
        q[:, [15, 22]] -= .035*amount[:, None]
        q[:, [18, 25]] += .06*amount[:, None]
        poses = [ik.forward(row) for row in q]
        chunk = PoseActionChunk(
            np.array([np.r_[p.left.position, p.left.wxyz] for p in poses]),
            np.array([np.r_[p.right.position, p.right.wxyz] for p in poses]), q[:, 0])
        return chunk, q

    report = {'conditions': {'frame': 'torso', 'dt_s': .05, 'max_velocity_rad_s': .5,
              'max_acceleration_rad_s2': 2., 'self_collision_buffer_m': ik.config.self_collision_buffer_m,
              'validation_dt_s': .02,
              'arm_tracking': 'off', 'waist': 'prescribed motor yaw', 'physics_executed': False}, 'cases': []}
    for count in (8, 16, 32):
        chunk, known_q = targets(0., count)
        plan = planner.plan(q0, np.zeros(31), chunk, joint_offsets=offsets)
        # Planning is transactional, even when successful; execution owns the splice.
        assert ik.warm_start()[0] is None
        np.testing.assert_allclose(plan.q_sdk[1:, 0], chunk.waist_yaw, atol=1e-10)
        np.testing.assert_array_equal(plan.q_sdk[:, 1:3], np.tile(q0[1:3], (count+1, 1)))
        assert plan.diagnostics['max_position_error_m'] <= .008
        assert plan.diagnostics['max_orientation_error_rad'] <= .08
        assert plan.duration_s == count*.05
        np.savez(args.output/f'chunk_{count}.npz', left=chunk.left, right=chunk.right,
                 waist_yaw=chunk.waist_yaw, dt_s=chunk.dt_s, frame=chunk.frame, q_sdk=plan.q_sdk,
                 dq_sdk=plan.dq_sdk, ddq_sdk=plan.ddq_sdk, reference_q=known_q,
                 joint_offsets=offsets)
        report['cases'].append({'name': f'horizon_{count}', **plan.diagnostics})
        print(f'horizon_{count}: {plan.diagnostics}', flush=True)
        if count == 16:
            # Replan halfway through a horizon using its exact command q and dq.
            q_splice, v_splice, _ = plan.sample(.4)
            following, _ = targets(.4)
            continued = planner.plan(q_splice, v_splice, following, joint_offsets=offsets)
            np.testing.assert_array_equal(continued.q_sdk[0], q_splice)
            np.testing.assert_array_equal(continued.dq_sdk[0], v_splice)
            report['cases'].append({'name': 'splice_at_0.4s', **continued.diagnostics})

    initial = ik.forward(q0)
    amount = 1-np.cos(np.arange(1, 17)*.05*1.5)
    hands = []
    for hand in (initial.left, initial.right):
        hands.append(np.array([np.r_[hand.position+u*np.array([.03, 0., .01]),
            multiply_wxyz([np.cos(.05*u), 0., 0., np.sin(.05*u)], hand.wxyz)] for u in amount]))
    cartesian = PoseActionChunk(*hands, q0[0]+.08*amount)
    measured = []
    for repeat in range(5):
        plan = planner.plan(q0, np.zeros(31), cartesian, joint_offsets=offsets)
        measured.append(plan.diagnostics['total_s'])
    report['cases'].append({'name': 'cartesian_translation_rotation', **plan.diagnostics,
                            'repeat_total_s': measured, 'median_s': float(np.median(measured)),
                            'p95_s': float(np.percentile(measured, 95))})
    np.savez(args.output/'cartesian_16.npz', left=cartesian.left, right=cartesian.right,
             waist_yaw=cartesian.waist_yaw, dt_s=cartesian.dt_s, frame=cartesian.frame, q_sdk=plan.q_sdk,
             dq_sdk=plan.dq_sdk, ddq_sdk=plan.ddq_sdk, joint_offsets=offsets)
    constrained = ActionChunkIK(ik, max_acceleration_rad_s2=.55).plan(q0, np.zeros(31), cartesian)
    assert constrained.diagnostics['max_acceleration_rad_s2'] <= .55+1e-7
    report['cases'].append({'name': 'active_acceleration_bound_0.55', **constrained.diagnostics})

    chunk, _ = targets(0.)
    bad_left = chunk.left.copy(); bad_left[:, 0] += 1.
    # Reachable poses, but too little arm acceleration to reach them on time.
    # Keep yaw stationary so this exercises post-fit EE validation, not yaw limits.
    slow_arms = PoseActionChunk(*hands, np.full(len(amount), q0[0]))
    failures = [('unreachable', PoseActionChunk(bad_left, chunk.right, chunk.waist_yaw), .5, 2.),
                ('post_fit_cartesian_error', slow_arms, .5, .001),
                ('impossible_timing', chunk, .001, .001)]
    report['rejections'] = []
    for name, bad, vmax, amax in failures:
        try:
            ActionChunkIK(ik, max_velocity_rad_s=vmax, max_acceleration_rad_s2=amax).plan(q0, np.zeros(31), bad)
        except PlanFailure as exc:
            if name == 'post_fit_cartesian_error':
                assert 'trajectory_validation' in exc.reasons, exc.reasons
            report['rejections'].append({'name': name, 'sample_index': exc.sample_index, 'reasons': exc.reasons})
            assert ik.warm_start()[0] is None
            np.testing.assert_allclose(ik.forward(q0).torso.position, np.zeros(3), atol=1e-7)
        else:
            raise AssertionError(f'{name} must not produce an executable plan')
    # Reuse the recorded collision and the vendor's slanted wrist-boundary regression.
    collision = json.loads((Path(__file__).parents[1]/'tests/data/ik_collision_recovery.json').read_text())
    colliding = np.array(collision['colliding']); colliding[1:3] = 0.
    outside = q0.copy(); outside[20:22] = [.8, -.4]
    for name, invalid_q, reason in [('self_collision', colliding, 'self_collision'),
                                    ('wrist_polygon', outside, 'joint_limits')]:
        try:
            planner.plan(invalid_q, np.zeros(31), chunk, joint_offsets=np.zeros(31))
        except PlanFailure as exc:
            assert reason in exc.reasons, (name, exc.reasons)
            report['rejections'].append({'name': name, 'sample_index': exc.sample_index, 'reasons': exc.reasons})
            assert ik.warm_start()[0] is None
        else:
            raise AssertionError(f'{name} must be rejected')
    ik.check_configuration(q0, ik.forward(q0), update_warm_start=True)
    position, _, _ = ik.warm_start()
    snapshot = (position, position.new_full(position.shape, .02), 3)
    ik.restore_warm_start(snapshot)
    try:
        planner.plan(q0, np.zeros(31), PoseActionChunk(bad_left, chunk.right, chunk.waist_yaw))
    except PlanFailure:
        after = ik.warm_start()
        assert after[0] is snapshot[0] and after[1] is snapshot[1] and after[2] == snapshot[2]
    else:
        raise AssertionError('unreachable chunk must fail with a populated warm start too')
    report['warm_start_rollback_verified'] = True
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(args.output/'report.json')


if __name__ == '__main__':
    main()
