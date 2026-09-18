"""Reuse validated Cartesian IK knots to create a shorter 100 Hz Motion archive."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from igris_core.joint_trajectory import JointTrajectory
from igris_core import JOINT_POSITION_MIN, JOINT_POSITION_MAX
from igris_ik.assets import HAND_TOOL_FRAMES
from igris_ik.robot_geometry import RobotGeometry
from replay_q import OWNED, check_joint_limits
from replay_motion import load_motion


def build(source_run,output,velocity=.5,acceleration=3.,jerk=100.,position_tolerance=.005):
    if any(not np.isfinite(v) or v<=0 for v in (velocity,acceleration,jerk)) or velocity>.5:
        raise ValueError('positive v/a/jerk required; velocity must not exceed 0.5 rad/s')
    if not np.isfinite(position_tolerance) or not 0<position_tolerance<=.015:
        raise ValueError('position tolerance must be >0 and <=0.015 m')
    output.mkdir(parents=True,exist_ok=True)
    prepared=np.load(source_run/'prepared.npz'); knots=np.load(source_run/'ik_knots.npz')
    q=np.zeros_like(knots['q']); q[:,OWNED]=knots['q'][:,OWNED]
    if not np.array_equal(knots['times'],prepared['knots']):
        raise ValueError('prepared and IK knot timestamps do not match')
    curve=JointTrajectory(knots['times'],q)
    curve.check_position_limits(JOINT_POSITION_MIN,JOINT_POSITION_MAX,OWNED)
    raw=np.array([curve.derivative_bound(n,OWNED) for n in (1,2,3)])
    factor=max(1.,raw[0]/velocity,np.sqrt(raw[1]/acceleration),np.cbrt(raw[2]/jerk))*1.005
    duration=np.ceil(curve.duration_s*factor*100)/100
    factor=duration/curve.duration_s
    curve=curve.retimed(factor)
    times=np.arange(round(duration*100)+1)/100.
    progress=times/factor
    frames=curve.sample(times)
    check_joint_limits(frames)
    original=np.column_stack([np.interp(progress,prepared['times'],prepared['q'][:,j]) for j in range(31)])
    actual_geometry,source_geometry=RobotGeometry(),RobotGeometry()
    previous=original[0].copy(); previous[OWNED]=frames[0,OWNED]
    errors=[]; poses=[]
    print(json.dumps(dict(duration_s=duration,time_scale=factor,samples=len(times),
                         bounds=(raw/np.array([factor,factor**2,factor**3])).tolist())),flush=True)
    for i,(command,reference) in enumerate(zip(frames,original)):
        physical=reference.copy(); physical[OWNED]=command[OWNED]
        reason=actual_geometry.command_guard(previous,physical)
        if reason:
            raise ValueError(f'collision corridor {i}: {reason}')
        source_geometry.update(reference)
        row=[]; pose=[]
        for root in ('torso','base_link'):
            hand_errors=[]
            for link in HAND_TOOL_FRAMES:
                a=actual_geometry.urdf.get_transform(link,root)
                b=source_geometry.urdf.get_transform(link,root)
                dp=float(np.linalg.norm(a[:3,3]-b[:3,3]))
                dr=float((Rotation.from_matrix(a[:3,:3])*Rotation.from_matrix(b[:3,:3]).inv()).magnitude())
                if dp>position_tolerance or dr>np.deg2rad(2):
                    raise ValueError(f'FK error at {i}/{root}/{link}: {dp*1000:.3f} mm, {np.rad2deg(dr):.3f} deg')
                hand_errors.append([dp,dr])
                if root=='torso':
                    pose.append(np.r_[a[:3,3],Rotation.from_matrix(a[:3,:3]).as_quat()[[3,0,1,2]]])
            row.append(hand_errors)
        errors.append(row); poses.append(pose); previous=physical
        if i%2000==0: print(f'validate {i}/{len(times)}',flush=True)
    errors=np.asarray(errors)
    result=dict(hardware_executed=False,physics_executed=False,rate_hz=100.,
        source_run=str(source_run.resolve()),duration_s=float(duration),time_scale=float(factor),samples=len(times),
        requested_bounds=[velocity,acceleration,jerk],
        position_tolerance_m=position_tolerance,orientation_tolerance_deg=2.,
        continuous_derivative_bounds=(raw/np.array([factor,factor**2,factor**3])).tolist(),
        sampled_derivative_maxima=[float(np.abs(np.diff(frames[:,OWNED],n=n,axis=0)/.01**n).max()) for n in (1,2,3)],
        torso_max_position_m=float(errors[:,0,:,0].max()),torso_max_orientation_deg=float(np.rad2deg(errors[:,0,:,1].max())),
        pelvis_max_position_m=float(errors[:,1,:,0].max()),pelvis_max_orientation_deg=float(np.rad2deg(errors[:,1,:,1].max())),
        collision_corridors=len(times),collision_pair_clearance_m=2*actual_geometry.buffer_m,
        source_hashes={name:hashlib.sha256((source_run/name).read_bytes()).hexdigest() for name in ('prepared.npz','ik_knots.npz')})
    destination=output/'motion_100hz.npz'
    with destination.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream,motion_knot_t_s=curve.times,motion_knot_q_rad=curve.positions[:,OWNED],
            q_command_rad=frames[:,OWNED],command_t_s=times,command_sdk_indices=OWNED,
            mode=np.full(len(times),'FOLLOWING'),trip=np.full(len(times),''),source_time_s=progress,
            fk_errors=errors,ee_pose_torso=poses,frame='torso',rate_hz=100.)
    load_motion(destination.with_suffix('.tmp'))
    destination.with_suffix('.tmp').replace(destination)
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--velocity',type=float,default=.5)
    parser.add_argument('--acceleration',type=float,default=3.)
    parser.add_argument('--jerk',type=float,default=100.)
    parser.add_argument('--position-tolerance',type=float,default=.005)
    args=parser.parse_args()
    build(args.source_run,args.output,args.velocity,args.acceleration,args.jerk,args.position_tolerance)
