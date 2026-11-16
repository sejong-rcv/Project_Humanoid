"""CPU-only, applied-command-feedback QP preflight; no Robot/DDS/physics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from igris_pyroki.object_live import LiveObjectController
from igris_pyroki.bimanual_object import compose_pose_wxyz_xyz, invert_pose_wxyz_xyz, palm_center_poses_wxyz_xyz
from igris_pyroki.bimanual_movel_pyroki import spatial_rotation_error
from igris_object_qp.core_limits import CoreArmLimits
from igris_object_qp.phased_tracking import PhasedContinuousHandover


def relative(hands):
    return compose_pose_wxyz_xyz(invert_pose_wxyz_xyz(hands[0]),hands[1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ready',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1200)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    initial=np.asarray(json.loads(a.ready.read_text())['samples'][-1]['q31'])
    qp=LiveObjectController(joint_limits=CoreArmLimits(),downstream_managed_motion=True,
        object_input_mode='ee_center',elbow_clearance=True)
    qp.elbow_clearance.mode='spread';qp.elbow_clearance.spread_deg=20.
    h=PhasedContinuousHandover(initial,qp,initial);h.enable();h.action('qp')
    rows=[];outputs=[];failures=[];first_continuous=None
    for k in range(a.steps):
        raw=initial.copy()
        # Exercise normal tracking only after the gate has actually opened.
        if first_continuous is not None:
            elapsed=(k-first_continuous)*.02
            raw[22]+=.08*np.sin(elapsed)
        samples,status=h.samples(raw,fresh=True,now=10+k*.02)
        if status.startswith('QP_REJECTED'):
            failures.append(dict(step=k,reason=h.reason));break
        if h.continuous and first_continuous is None:first_continuous=k
        qp_target=qp.q.copy()
        ref=relative(qp.adapter.hand_poses(qp_target))
        contact_targets=qp.state()['contacts']
        for sub,q in enumerate(samples):
            hands=qp.adapter.hand_poses(q)
            actual=relative(hands)
            contact_actual=palm_center_poses_wxyz_xyz(hands,qp.root_contacts)
            lin=qp.adapter.linearize(q)
            rows.append(dict(step=k,substep=sub,status=status,continuous=h.continuous,
                position_error_mm=float(np.linalg.norm(actual[4:]-ref[4:])*1000),
                rotation_error_deg=float(np.rad2deg(np.linalg.norm(spatial_rotation_error(ref[:4],actual[:4])))),
                contact_error_mm=float(np.max(np.linalg.norm(contact_actual[:,4:]-contact_targets[:,4:],axis=1))*1000),
                contact_rotation_error_deg=float(max(np.rad2deg(np.linalg.norm(spatial_rotation_error(t[:4],v[:4]))) for t,v in zip(contact_targets,contact_actual))),
                min_collision_distance_m=float(np.min(lin.distances))))
            outputs.append(q.copy())
        # h.q already equals last applied output; ObjectHandover feeds it to QP.
        if k%100==0:print(f'{k}/{a.steps} continuous={h.continuous} status={status}',flush=True)
    active=[r for r in rows if r['continuous']]
    result=dict(scope='applied COMMAND feedback only; no physical tracking/contact validation',
        requested_steps=a.steps,completed_steps=len(rows)//2,failures=failures,
        first_continuous_step=first_continuous,continuous_samples=len(active),total_samples=len(rows),
        ready_sha256=hashlib.sha256(a.ready.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for label,values in [('all',rows),('continuous',active)]:
        result[label]=None if not values else dict(
            max_relative_position_error_mm=max(r['position_error_mm'] for r in values),
            max_relative_rotation_error_deg=max(r['rotation_error_deg'] for r in values),
            max_contact_error_mm=max(r['contact_error_mm'] for r in values),
            max_contact_rotation_error_deg=max(r['contact_rotation_error_deg'] for r in values),
            min_collision_distance_m=min(r['min_collision_distance_m'] for r in values))
    result['passed']=len(active)>=200 and len(rows)==a.steps*2 and not failures and all(
        r['position_error_mm']<=5 and r['rotation_error_deg']<=5
        and r['contact_error_mm']<=5 and r['contact_rotation_error_deg']<=5
        and r['min_collision_distance_m']>=.005 for r in active)
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (a.output/'trace.json').write_text(json.dumps(rows)+'\n')
    np.savez(a.output/'commands.npz',q=np.asarray(outputs))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
