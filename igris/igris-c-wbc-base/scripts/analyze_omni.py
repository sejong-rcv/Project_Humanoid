#!/usr/bin/env python3
"""Direction-specific metrics from actual Isaac or native vendor trajectories."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_knee_validation import qualified_touchdowns
from slow_policy_runtime import PhysicsLog


def yaw(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def body_velocity(t, pos, quat):
    angle = np.unwrap(yaw(quat))
    world = np.gradient(pos[:, :2], t, axis=0)
    return np.column_stack((np.cos(angle)*world[:, 0]+np.sin(angle)*world[:, 1],
                            -np.sin(angle)*world[:, 0]+np.cos(angle)*world[:, 1],
                            np.gradient(angle, t)))


def width(points, quat):
    d = points[:, 0] - points[:, 1]
    a = yaw(quat)
    return -np.sin(a)*d[:, 0] + np.cos(a)*d[:, 1]


def sole_gap(pos, quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    zx, zy, zz = 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)
    return pos[..., 2]+.048*zx-.0685*zz-.1*abs(zx)-.035*abs(zy)-.0025*abs(zz)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--physics', type=Path)
    args = p.parse_args()
    a = np.load(args.directory/'rollout.npz')
    s = json.loads((args.directory/'summary.json').read_text())
    t = a['t']; vendor = 'body_pose' in a
    if vendor:
        if args.physics is None:
            p.error('Native knee FK requires --physics and the vendor MuJoCo runtime')
        import mujoco
        log = PhysicsLog(args.physics)
        n = (args.physics.stat().st_size-12)//(8*log.width)
        raw = np.memmap(args.physics, dtype=np.float64, mode='r', offset=12, shape=(n, log.width))
        model = mujoco.MjModel.from_binary_path(str(args.physics)+'.mjb'); data = mujoco.MjData(model)
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ['l_lower_leg', 'r_lower_leg']]
        assert min(ids) >= 0
        knees = []
        for wall in a['physics_wall']:
            i = min(np.searchsorted(raw[:, 0], wall), n-1)
            assert abs(raw[i, 0]-wall) < .004
            data.qpos[:] = raw[i, 2:2+log.nq]; mujoco.mj_forward(model, data)
            knees.append(data.xpos[ids].copy())
        knees = np.asarray(knees)[:, None]
        np.savez_compressed(args.directory/'kinematics.npz', knee_pos=knees[:, 0])
        b = a['body_pose']
        pos, pq, tq = b[:, None, 0, :3], b[:, None, 0, 3:], b[:, None, 1, 3:]
        feet, contact, gyro = b[:, None, 2:4, :3], a['foot_force'][:, None] > 5, a['gyro'][:, None]
        feet_q = b[:, None, 2:4, 3:]
        command = a['command_xyz'][:, None]
        alive = np.ones((len(t), 1), bool)
        if s['stop_reason'] != 'completed': alive[-1] = False
        sequence = s.get('sequence')
        cases = [s.get('command_keys') or 'W']
    else:
        pos, pq, tq = a['pelvis_pos'], a['pelvis_quat'], a['root_quat']
        feet, contact, gyro = a['feet_pos'], a['feet_contact'], a['root_ang_vel']
        feet_q = a['feet_quat']
        command, alive, knees = a['command_xyz'], a['alive'], a['knee_pos']
        sequence = s.get('command_cases') if s.get('sequence') else None
        cases = a['case_names'].tolist()
    rows = []
    for e in range(pos.shape[1]):
        velocity = body_velocity(t, pos[:, e], pq[:, e])
        angle = np.unwrap(yaw(pq[:, e]))
        tilt = np.rad2deg(np.arccos(np.clip(1-2*(tq[:, e, 1]**2+tq[:, e, 2]**2), -1, 1)))
        fw, kw = width(feet[:, e], pq[:, e]), width(knees[:, e], pq[:, e])
        gap = sole_gap(feet[:, e], feet_q[:, e])
        events = qualified_touchdowns(t, contact[:, e] & alive[:, e, None])
        for k, key in enumerate(sequence or [cases[e]]):
            start, end = (5+10*k, 13+10*k) if sequence else (5, 20)
            # Exclude the sample preceding an automatic reset from central differences.
            valid = (t >= start) & (t < end) & alive[:, e] & np.r_[alive[1:, e], alive[-1, e]]
            indices = np.flatnonzero(valid)
            row = {'env': e, 'key': key, 'start_s': start, 'end_s': end,
                   'survived_segment': bool(t[-1] >= end-.1 and alive[t < end, e].all()),
                   'survived_run': bool(alive[:, e].all() and t[-1] >= s.get('duration_s', s.get('requested_duration_s', 30))-.1)}
            if len(indices) > 1:
                first, last = indices[[0, -1]]
                delta = pos[last, e, :2]-pos[first, e, :2]; heading = angle[first]
                chosen = [(i, f) for i, f in events if valid[i]]
                clear = [0, 0]; strides = []; spans = []; previous = {}
                for i, f in chosen:
                    j = i-1
                    while j > 0 and not contact[j-1, e, f]: j -= 1
                    clear[f] += int(((t[j:i]-t[j] >= .08-1e-9) & (gap[j:i, f] >= .008)).any())
                    delta_feet = feet[i, e, 0]-feet[i, e, 1]
                    spans.append(abs(np.cos(angle[i])*delta_feet[0]+np.sin(angle[i])*delta_feet[1]))
                    if f in previous:
                        strides.append(np.linalg.norm(feet[i, e, f, :2]-feet[previous[f], e, f, :2]))
                    previous[f] = i
                row.update(command_xyz=command[valid, e].mean(0).tolist(),
                           measured_velocity_mean=velocity[valid].mean(0).tolist(),
                           velocity_mae=np.abs(velocity[valid]-command[valid, e]).mean(0).tolist(),
                           displacement_start_frame_m=[float(delta@[np.cos(heading), np.sin(heading)]),
                                                       float(delta@[-np.sin(heading), np.cos(heading)])],
                           yaw_change_deg=float(np.rad2deg(angle[last]-angle[first])),
                           torso_tilt_p95_deg=float(np.percentile(tilt[valid], 95)),
                           torso_rp_rate_rms=float(np.sqrt(np.mean(np.sum(gyro[valid, e, :2]**2, axis=1)))),
                           foot_width_median_m=float(np.median(fw[valid])), knee_width_median_m=float(np.median(kw[valid])),
                           foot_width_in_band=float(np.mean((fw[valid] >= .20) & (fw[valid] <= .30))),
                           knee_width_in_band=float(np.mean((kw[valid] >= .17) & (kw[valid] <= .26))),
                           touchdowns_L_R=[sum(f == j for i, f in chosen) for j in [0, 1]],
                           clear_lifts_L_R=clear, max_sole_gap_L_R_m=gap[valid].max(0).tolist(),
                           stride_distance_median_m=float(np.median(strides)) if strides else None,
                           step_span_foreaft_p95_m=float(np.percentile(spans, 95)) if spans else None,
                           alternation=float(np.mean(np.diff([f for i, f in chosen]) != 0)) if len(chosen) > 1 else None)
            rows.append(row)
    groups = {}
    for key in dict.fromkeys(row['key'] for row in rows):
        group = [r for r in rows if r['key'] == key]
        result = {'n': len(group), 'survived_segment': sum(r['survived_segment'] for r in group),
                  'survived_run': sum(r['survived_run'] for r in group)}
        for name in set().union(*(r.keys() for r in group))-{'key', 'env', 'survived_segment', 'survived_run', 'start_s', 'end_s'}:
            vals = [r[name] for r in group if r.get(name) is not None]
            if vals: result[name+'_mean'] = np.mean(vals, axis=0).tolist()
        groups[key] = result
    result = {'directory': str(args.directory), 'scope': 'Pre-first-failure only; failure denominators retain all environments; body-frame velocity from measured pelvis pose',
              'groups': groups, 'environments': rows}
    (args.directory/'omni_metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(groups, indent=2))


if __name__ == '__main__':
    main()
