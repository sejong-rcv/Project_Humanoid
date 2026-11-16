"""Synthetic CPU-only comparison; never imports/constructs a Robot or DDS.

Run: uv run python scripts/compare_continuous_tracking.py --output /tmp/tracking-review
Input is 50Hz; output arrays are 100Hz command positions. No plant dynamics.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from igris_object_qp.tow3_handover import Tow3Handover
from igris_object_qp.continuous_tracking import ArmTrackingLimits, ContinuousArmTracker


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    limits = ArmTrackingLimits()
    result = {'scope': 'synthetic command targets only, not plant/DDS/QP/grasp validation',
              'input_hz': 50, 'output_sample_hz': 100,
              'limits_rad_s': {'shoulder': limits.shoulder, 'elbow': limits.elbow, 'wrist': limits.wrist},
              'acceleration_ramp_s': limits.ramp_seconds, 'cases': {}}
    for name in ('step', 'sine'):
        old = Tow3Handover(np.zeros(31)); old.enable()
        # Same legacy algorithm with .4 shoulder ceiling: isolates the method
        # from increasing the scalar speed cap, for shoulder-only input.
        same_cap = Tow3Handover(np.zeros(31), velocity=.4); same_cap.enable()
        new = ContinuousArmTracker(np.zeros(31)); new.begin_transition()
        old_q = old.q.copy(); same_q = same_cap.q.copy()
        traces = {'target': [], 'legacy': [], 'legacy_shoulder_04': [], 'continuous': []}
        for k in range(800):
            t = k*.02
            target = np.zeros(31)
            target[15] = (np.deg2rad(30) if 3 <= t < 9 else 0.) if name == 'step' else (
                .4*np.sin(2*np.pi*.15*(t-3)) if t >= 3 else 0.)
            old_start, same_start = old_q.copy(), same_q.copy()
            old_q, _ = old.step(target, fresh=True)
            same_q, _ = same_cap.step(target, fresh=True)
            # Legacy 20ms quintic is sampled at 10ms (blend .5 then 1).
            for blend in (.5, 1.):
                traces['target'].append(target.copy())
                traces['legacy'].append(old_start + blend*(old_q-old_start))
                traces['legacy_shoulder_04'].append(same_start + blend*(same_q-same_start))
                traces['continuous'].append(new.step(target))
        arrays = {key: np.asarray(value) for key, value in traces.items()}
        np.savez(args.output/f'{name}.npz', **arrays)
        report = {}
        for key in ('legacy', 'legacy_shoulder_04', 'continuous'):
            q = arrays[key][:,15]; target = arrays['target'][:,15]
            v = np.diff(np.r_[0., q])/.01
            a = np.diff(np.r_[0., v])/.01
            value = {'mean_abs_error_deg': float(np.rad2deg(abs(q-target)).mean()),
                     'max_speed_rad_s': float(abs(v).max()),
                     'max_discrete_acceleration_rad_s2': float(abs(a).max())}
            if name == 'step':
                hits = np.flatnonzero(abs(q[300:900]-target[300:900]) < np.deg2rad(1))
                value['step_to_1deg_s'] = None if not len(hits) else float((hits[0]+1)*.01)
                value['overshoot_deg'] = float(np.rad2deg(max(0.,q[300:900].max()-np.deg2rad(30))))
            report[key] = value
        result['cases'][name] = report
    (args.output/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
