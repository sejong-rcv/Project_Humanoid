"""CPU-only kinematic A/B replay; never opens a transport or robot backend.

Run: JAX_PLATFORMS=cpu uv run python examples/verify_palm_horizontal.py --output outputs/horizontal
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from igris_pyroki.object_live import LiveObjectController
from igris_pyroki.object_command import ObjectOperatorCommand
from igris_pyroki.palm_horizontal import PalmHorizontalConfig, horizontal_error_deg, virtual_palm_z_axis_in_object
from igris_pyroki.palm_contact import rcv_friction_clamp_frames
from igris_pyroki.bimanual_object_runtime import palm_center_poses_wxyz_xyz
from igris_pyroki.bimanual_virtual_object import (
    rotate_vector_wxyz, compose_pose_wxyz_xyz, invert_pose_wxyz_xyz,
)
from igris_pyroki.bimanual_movel_pyroki import spatial_rotation_error


def run(enabled, steps, destination, *, elbow_clearance=False, shrink=False, elbow_mode='outward', object_input_mode='right_contact'):
    qp=LiveObjectController(horizontal_config=PalmHorizontalConfig() if enabled else None,elbow_clearance=elbow_clearance)
    qp.object_input_mode=object_input_mode
    if qp.elbow_clearance is not None:
        qp.elbow_clearance.mode=elbow_mode
    q=qp.default.copy()
    gravity=np.array([.15,.30,-1.]);gravity/=np.linalg.norm(gravity)
    physical=rcv_friction_clamp_frames(qp.adapter.ik.robot,qp.adapter.to_pyroki(q))
    offsets=np.stack([np.r_[p.pose.wxyz,p.pose.position] for p in (physical.left,physical.right)])
    command=ObjectOperatorCommand(q,True,width_axis=-1. if shrink else 0.)
    qp.update(command,100.,.02,gravity_qp=gravity)
    qp.update(ObjectOperatorCommand(q,True,mode_request="OBJECT"),100.02,.02,gravity_qp=gravity)
    rows=[]
    previous_velocity=qp.velocity.copy()
    for i in range(steps+1):
        elapsed_ms=0.
        if i:
            start=time.perf_counter()
            qp.update(command,100.02+.02*i,.02,gravity_qp=gravity)
            elapsed_ms=1000*(time.perf_counter()-start)
        hands=qp.adapter.hand_poses(qp.q)
        palms=palm_center_poses_wxyz_xyz(hands,offsets)
        contact=palm_center_poses_wxyz_xyz(hands,qp.root_contacts)
        actual_rel=compose_pose_wxyz_xyz(invert_pose_wxyz_xyz(hands[0]),hands[1])
        target_rel=compose_pose_wxyz_xyz(invert_pose_wxyz_xyz(qp.attachments[0]),qp.attachments[1])
        rel_m=float(np.linalg.norm(actual_rel[4:]-target_rel[4:]))
        rel_deg=float(np.degrees(np.linalg.norm(spatial_rotation_error(target_rel[:4],actual_rel[:4]))))
        def angles(poses,axis=(1,0,0)):
            return [horizontal_error_deg(rotate_vector_wxyz(p[:4],axis),gravity) for p in poses]
        finger=rotate_vector_wxyz(qp.object_pose[:4],virtual_palm_z_axis_in_object(qp.attachments,offsets))
        actual_fingers=[rotate_vector_wxyz(p[:4],[0,0,1]) for p in palms]
        rows.append(dict(step=i,accepted=qp.accepted,mode=qp.mode,reason=qp.reason,
            elbow={} if qp.elbow_clearance is None else qp.elbow_clearance.diagnostics,
            min_distance_m=float(min(qp.adapter.linearize(qp.q).distances)),
            control_quantity="virtual_palm_z_roll_about_grasp_axis",common_finger_axis_qp=finger.tolist(),
            virtual_z_box_z_dot=float(finger@rotate_vector_wxyz(qp.object_pose[:4],[0,0,1])),
            finger_error_deg=horizontal_error_deg(finger,gravity),
            palm_z_error_deg_left_right=angles(palms,(0,0,1)),
            palm_z_alignment_error_deg=float(np.degrees(np.arccos(np.clip(actual_fingers[0]@actual_fingers[1],-1,1)))),
            dt_s=.02,gravity_qp=gravity.tolist(),object_pose=qp.object_pose.tolist(),
            width_m=qp.width,physical_palm_poses=palms.tolist(),contact_poses=contact.tolist(),
            object_error_deg=horizontal_error_deg(rotate_vector_wxyz(qp.object_pose[:4],[0,1,0]),gravity),
            palm_error_deg_left_right=angles(palms),contact_error_deg_left_right=angles(contact),
            relative_position_error_m=rel_m,relative_rotation_error_deg=rel_deg,
            contact_error_mm=qp.contact_errors.tolist(),alignment_progress=qp.alignment_progress,
            max_qdot_rad_s=float(max(abs(qp.velocity))),
            max_acceleration_rad_s2=float(max(abs(qp.velocity-previous_velocity))/.02),
            joint_range_excess_rad=float(max(0.,max(qp.lower-qp.q[15:29]),max(qp.q[15:29]-qp.upper))),
            update_ms=elapsed_ms,q=qp.q.tolist(),horizontal=qp.horizontal_diagnostics))
        previous_velocity=qp.velocity.copy()
        if not qp.accepted:
            break
    with destination.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    timing=[r["update_ms"] for r in rows[1:]]
    return dict(enabled=enabled,requested_steps=steps,completed_steps=len(rows)-1,
        accepted_steps=sum(r["accepted"] for r in rows[1:]),
        failed_steps=sum(not r["accepted"] for r in rows[1:]),
        not_run_steps=steps-(len(rows)-1),initial=rows[0],final=rows[-1],
        max_relative_position_error_m=max(r["relative_position_error_m"] for r in rows),
        max_relative_rotation_error_deg=max(r["relative_rotation_error_deg"] for r in rows),
        max_qdot_rad_s=max(r["max_qdot_rad_s"] for r in rows),
        max_acceleration_rad_s2=max(r["max_acceleration_rad_s2"] for r in rows),
        joint_range_excess_rad=max(r["joint_range_excess_rad"] for r in rows),
        median_update_ms=float(np.median(timing)) if timing else None,
        p95_update_ms=float(np.percentile(timing,95)) if timing else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=400)
    args=parser.parse_args()
    if not 1<=args.steps<=2000:
        parser.error("steps must be in [1,2000]")
    args.output.mkdir(parents=True,exist_ok=False)
    results={name:run(enabled,args.steps,args.output/f"{name}.jsonl")
             for name,enabled in (("baseline",False),("horizontal",True))}
    (args.output/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for name,result in results.items():
        print(name,json.dumps({k:result[k] for k in (
            "completed_steps","accepted_steps","failed_steps","not_run_steps",
            "max_relative_position_error_m","max_relative_rotation_error_deg",
            "max_qdot_rad_s","max_acceleration_rad_s2","median_update_ms","p95_update_ms")}))
        print("initial/final common Z horizontal",result["initial"]["finger_error_deg"],result["final"]["finger_error_deg"],
              "palm Z",result["final"]["palm_z_error_deg_left_right"],"reason",result["final"]["reason"])


if __name__=="__main__":
    main()
