"""Offline local pose fitting for Motion's controller limits; no robot I/O.

Refine recorded arm knots with bounded SciPy optimization, preserving waist and
the recorded posture branch. The normal VR/policy cuRobo IK is unchanged.
build_motion_replay subsequently checks the full spline with independent FK,
coupled limits and full-body collision corridors before exporting for execution.
"""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy.spatial.transform import Rotation

from igris_ik.assets import load_visual_urdf, HAND_TOOL_FRAMES, FIXED_HAND_JOINT_VALUES
from igris_core import URDF_JOINT_NAMES, JOINT_POSITION_MIN, JOINT_POSITION_MAX
from replay_q import joint_limit_constraints


class ArmFK:
    """Only the selected torso-to-TCP chain, read from the current URDF."""
    def __init__(self,urdf,side):
        self.indices=np.arange(15+side*7,22+side*7)
        children={joint.child:joint for joint in urdf.joint_map.values()}
        joints=[];link=HAND_TOOL_FRAMES[side]
        while link!='torso':
            joint=children[link];joints.append(joint);link=joint.parent
        self.joints=list(reversed(joints))
        self.active={URDF_JOINT_NAMES[i]:k for k,i in enumerate(self.indices)}

    def __call__(self,q):
        transform=np.eye(4)
        for joint in self.joints:
            transform=transform@joint.origin
            if joint.type!='fixed':
                angle=(q[self.active[joint.name]] if joint.name in self.active
                       else FIXED_HAND_JOINT_VALUES.get(joint.name,0.))
                turn=np.eye(4)
                turn[:3,:3]=Rotation.from_rotvec(np.asarray(joint.axis)*angle).as_matrix()
                transform=transform@turn
        return transform


def fit(source,output):
    output.mkdir(parents=True,exist_ok=True)
    with np.load(source/'ik_knots.npz') as data:
        times=data['times'].copy();reference=data['q'].copy()
    with np.load(source/'prepared.npz') as data:
        goal_reference=data['reference'].copy() if 'reference' in data else reference
    urdf=load_visual_urdf(); fk=[ArmFK(urdf,side) for side in (0,1)]
    low,high,a,b=joint_limit_constraints()
    low=np.maximum(low,JOINT_POSITION_MIN)+.002
    high=np.minimum(high,JOINT_POSITION_MAX)-.002
    result=reference.copy();errors=np.zeros((len(times),2,2));unfinished=0;refined=0
    started=time.monotonic()
    for i,q in enumerate(reference):
        for side,forward in enumerate(fk):
            indices=forward.indices;seed=q[indices];goal=forward(goal_reference[i,indices])
            if i==0:
                if np.any(seed<low[indices]-.002-1e-9) or np.any(seed>high[indices]+.002+1e-9):
                    raise ValueError('cannot preserve initial pose within controller bounds')
                continue
            rows=np.any(a[:,indices]!=0,axis=1)
            if (np.all(seed>=low[indices]) and np.all(seed<=high[indices]) and
                    np.all(a[rows][:,indices]@seed<=b[rows]-.002)):
                continue  # zero residual is already the closest feasible solution
            constraints=LinearConstraint(a[rows][:,indices],-np.inf,b[rows]-.002)
            def pose_margin(x):
                pose=forward(x)
                dp=(pose[:3,3]-goal[:3,3])/.014
                dr=Rotation.from_matrix(pose[:3,:3]@goal[:3,:3].T).as_rotvec()/np.deg2rad(1.75)
                return np.array([1-dp@dp,1-dr@dr])
            initial=seed if i==0 else seed+(result[i-1,indices]-reference[i-1,indices])
            initial=np.clip(initial,low[indices],high[indices])
            def objective(x):
                # Use the permitted Cartesian error to retain the recorded
                # joint branch; chasing zero pose error can swing a redundant
                # shoulder by >1 rad when the elbow reaches its new bound.
                r=x-seed
                return float(r@r)
            opt=minimize(objective,initial,
                method='SLSQP',bounds=list(zip(low[indices],high[indices])),
                constraints=[constraints,dict(type='ineq',fun=pose_margin)],
                options=dict(maxiter=120,ftol=1e-8))
            pose=forward(opt.x)
            error=[np.linalg.norm(pose[:3,3]-goal[:3,3]),
                   Rotation.from_matrix(pose[:3,:3]@goal[:3,:3].T).magnitude()]
            if (not np.isfinite(opt.x).all() or np.any(opt.x<low[indices]-1e-8) or
                    np.any(opt.x>high[indices]+1e-8) or np.any(a[rows][:,indices]@opt.x>b[rows]-.0019) or
                    np.any(pose_margin(opt.x)<-1e-5)):
                raise ValueError(f'fit failed at {i}/{side}: {opt.message}, '
                                 f'{error[0]*1000:.3f} mm / {np.rad2deg(error[1]):.3f} deg')
            result[i,indices]=opt.x;errors[i,side]=error
            unfinished+=int(not opt.success);refined+=1
        if i%100==0:
            np.savez_compressed(output/'fit_checkpoint.npz',completed_index=i,
                                times=times,q=result,refit_errors=errors)
            print(f'fit {i}/{len(times)}, max mm={1000*errors[:,:,0].max():.3f}, '
                  f'deg={np.rad2deg(errors[:,:,1].max()):.3f}',flush=True)
    shutil.copyfile(source/'prepared.npz',output/'prepared.npz')
    np.savez_compressed(output/'ik_knots.npz',times=times,q=result,refit_errors=errors)
    report=dict(hardware_executed=False,source=str(source.resolve()),knots=len(times),
        elapsed_s=time.monotonic()-started,max_position_m=float(errors[:,:,0].max()),
        refined_arm_knots=refined,feasible_nonconverged_arm_knots=unfinished,
        max_orientation_deg=float(np.rad2deg(errors[:,:,1].max())),
        waist_unchanged=bool(np.array_equal(result[:,:3],reference[:,:3])))
    (output/'fit_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();fit(args.source_run,args.output)
