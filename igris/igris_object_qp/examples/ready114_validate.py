"""Generate the approved 114-degree READY variant with matched QP hand geometry."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import jax
from igris_object_qp.ready_table import TableCheck, trajectory
from igris_object_qp.skill_recording import save_recording
from igris_object_qp.core_limits import CoreArmLimits
from igris_pyroki.object_live import LiveObjectController

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--directory',type=Path,required=True)
p.add_argument('--search-wider',action='store_true')
a=p.parse_args()
limits=CoreArmLimits()
qp=LiveObjectController(object_input_mode='ee_center',joint_limits=limits,downstream_managed_motion=True)
checker=TableCheck(hand_q=qp.adapter.hand_q)
roll=60
trials=[]
if a.search_wider:
    for candidate in (65,70,75,80,85,90):
        trial=trajectory(20,roll_deg=candidate,elbow_deg=114,hz=10)
        for row in trial:limits.validate(row['q31'])
        clearance=min(checker.check(row['q31'])[0] for row in trial)
        trials.append(dict(roll_deg=candidate,min_expanded_table_clearance_m=clearance))
        print(trials[-1],flush=True)
        if clearance>=0:
            roll=candidate;break
    else:
        raise RuntimeError('No passing wider-roll candidate')
rows=trajectory(20,roll_deg=roll,elbow_deg=114)
for row in rows:limits.validate(row['q31'])
print('Core limits: all 801 samples passed',flush=True)
checks=[checker.check(row['q31']) for row in rows]
worst=min(range(len(checks)),key=lambda i:checks[i][0])
passed=checks[worst][0]>=0
for row,(clearance,link) in zip(rows,checks):
    row['table_clearance_m']=clearance;row['closest_link']=link
model=qp.adapter.ik.collision;robot=qp.adapter.ik.robot
q_batch=np.array([qp.adapter.to_pyroki(r['q31']) for r in rows])
distances=np.asarray(jax.jit(jax.vmap(lambda q:model.compute_self_collision_distance(robot,q)))(q_batch))
frame,pair=np.unravel_index(np.argmin(distances),distances.shape)
validation=dict(sampled_table_check_passed=passed,diagnostic_only=not passed,
    method='All visual-mesh convex hulls clipped to expanded table halfspaces',
    margin_m=.01,sampled_hz=100,samples=len(rows),
    min_expanded_table_clearance_m=checks[worst][0],worst_t_s=rows[worst]['t_s'],worst_link=checks[worst][1],
    core_limits_passed=True,continuous_collision_checked=False,self_collision_checked=True,
    roll_trials=trials,
    self_collision_model='existing QP spheres; incomplete mesh coverage',
    self_collision_min_m=float(distances[frame,pair]),self_collision_pair=qp.adapter.pair_labels[pair],
    self_collision_t_s=rows[frame]['t_s'],self_collision_margin_passed=bool(np.min(distances)>=.005))
data=dict(schema='tow3-skill-v1',source='Generated 114-degree READY; no robot commands',
    created_utc=datetime.now(timezone.utc).isoformat(),joint_names=list(__import__('igris_pyroki.constants',fromlist=['SDK_JOINT_NAMES']).SDK_JOINT_NAMES),
    units='rad',time_basis='synthetic seconds',home_verified=False,collision_validated=False,
    samples=rows,raw_samples=[],validation=validation,
    hand_q=qp.adapter.hand_q.tolist(),mcp_flexion_deg=qp.mcp_flexion_deg,
    environment=dict(table_height_m=.86,table_front_x_m=checker.wall,torso_front_x_m=checker.front,
        torso_gap_m=.15,root_z_m=checker.root_z,table_model='x >= front, z <= height; infinite lateral/depth extent'),
    waypoints=dict(shoulder_pitch_deg=20,elbow_deg=-114,shoulder_roll_deg=[roll,-roll]))
prefix='ready_table86_elbow114_' if passed else 'BLOCKED_table86_elbow114_'
path=save_recording(a.directory,prefix+datetime.now().strftime('%Y%m%d_%H%M%S'),data)
print('SAVED',path,flush=True)
print(json.dumps(validation,indent=2),flush=True)
