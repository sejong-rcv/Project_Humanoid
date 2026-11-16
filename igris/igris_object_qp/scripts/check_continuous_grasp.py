"""CPU FK/QP-only preflight. No DDS, Robot instance or physical simulation."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from igris_pyroki.object_live import LiveObjectController
from igris_pyroki.object_command import ObjectOperatorCommand
from igris_pyroki.bimanual_object import compose_pose_wxyz_xyz, invert_pose_wxyz_xyz
from igris_pyroki.bimanual_movel_pyroki import spatial_rotation_error
from igris_object_qp.core_limits import CoreArmLimits
from igris_object_qp.continuous_tracking import ContinuousArmTracker
from igris_object_qp.tow3_handover import Tow3Handover


def relative(hands):
    return compose_pose_wxyz_xyz(invert_pose_wxyz_xyz(hands[0]), hands[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ready', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=200)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    ready = json.loads(a.ready.read_text())
    initial = np.asarray(ready['samples'][-1]['q31'])
    qp = LiveObjectController(joint_limits=CoreArmLimits(), downstream_managed_motion=True,
                              object_input_mode='ee_center', elbow_clearance=True)
    qp.elbow_clearance.mode='spread'; qp.elbow_clearance.spread_deg=20.
    qp.q=initial.copy()
    tracker=ContinuousArmTracker(initial);tracker.begin_transition()
    legacy=Tow3Handover(initial);legacy.enable()
    rows=[];targets=[];outputs=[];failure=None
    for k in range(a.steps):
        raw=initial.copy()
        # First align for 2s, then a small shoulder reference sweep.
        if k >= 100: raw[22] += .08*np.sin((k-100)*.02)
        start=time.monotonic()
        result=qp.update(ObjectOperatorCommand(raw,True,mode_request='OBJECT' if k==0 else None),
                         10+k*.02,.02)
        if not result['accepted'] or result['mode']!='QP':
            failure={'step':k,'reason':result['reason']};break
        target=np.asarray(result['q'])
        legacy_start=legacy.q.copy()
        legacy_end,_=legacy.step(target,fresh=True)
        ref=relative(qp.adapter.hand_poses(target))
        reference_margin=float(np.min(qp.adapter.linearize(target).distances))
        for sub in range(2):
            output=tracker.step(target)
            legacy_output=legacy_start+(sub+1)/2*(legacy_end-legacy_start)
            actual=relative(qp.adapter.hand_poses(output))
            old_relative=relative(qp.adapter.hand_poses(legacy_output))
            margin=float(np.min(qp.adapter.linearize(output).distances))
            rows.append(dict(step=k,substep=sub,
                relative_position_error_mm=float(np.linalg.norm(actual[4:]-ref[4:])*1000),
                relative_rotation_error_deg=float(np.rad2deg(np.linalg.norm(spatial_rotation_error(ref[:4],actual[:4])))),
                legacy_relative_position_error_mm=float(np.linalg.norm(old_relative[4:]-ref[4:])*1000),
                legacy_relative_rotation_error_deg=float(np.rad2deg(np.linalg.norm(spatial_rotation_error(ref[:4],old_relative[:4])))),
                min_collision_distance_m=margin,reference_min_collision_distance_m=reference_margin,
                elapsed_s=k*.02+(sub+1)*.01))
            targets.append(target.copy());outputs.append(output.copy())
        if k%50==0: print(f'preflight {k}/{a.steps}',flush=True)
    summary=dict(scope='open-loop offline QP target replay + FK; not physical grasp validation',
        requested_steps=a.steps,completed_steps=len(rows)//2,qp_failure=failure,
        ready=str(a.ready.resolve()),ready_sha256=hashlib.sha256(a.ready.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for label,selected in [('all_samples',rows),('after_entry_2s',[r for r in rows if r['elapsed_s']>2.])]:
        summary[label]=None if not selected else dict(samples=len(selected),
            max_relative_position_error_mm=max(r['relative_position_error_mm'] for r in selected),
            max_relative_rotation_error_deg=max(r['relative_rotation_error_deg'] for r in selected),
            legacy_max_relative_position_error_mm=max(r['legacy_relative_position_error_mm'] for r in selected),
            legacy_max_relative_rotation_error_deg=max(r['legacy_relative_rotation_error_deg'] for r in selected),
            min_collision_distance_m=min(r['min_collision_distance_m'] for r in selected),
            reference_min_collision_distance_m=min(r['reference_min_collision_distance_m'] for r in selected))
    summary['passed']=failure is None and len(rows)==a.steps*2 and all(
        r['relative_position_error_mm']<=5. and r['relative_rotation_error_deg']<=5.
        and r['min_collision_distance_m']>=.005 for r in rows)
    (a.output/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    (a.output/'trace.json').write_text(json.dumps(rows)+'\n')
    np.savez(a.output/'commands.npz',targets=np.asarray(targets),outputs=np.asarray(outputs))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
