"""Offline geometry-search helper, not the registered pitch-dominant READY asset."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from igris_pyroki.constants import SDK_JOINT_NAMES
from .skill_recording import save_recording


def clipped_front(vertices, edges, top):
    """Maximum X of a convex polyhedron clipped to Z <= top."""
    below = vertices[:, 2] <= top
    maximum = float(np.max(vertices[below, 0])) if np.any(below) else -float('inf')
    a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
    crosses = (a[:, 2] < top) != (b[:, 2] < top)
    a, b = a[crosses], b[crosses]
    if len(a):
        x = a[:, 0]+(top-a[:, 2])/(b[:, 2]-a[:, 2])*(b[:, 0]-a[:, 0])
        maximum = max(maximum, float(np.max(x)))
    return maximum


class TableCheck:
    def __init__(self, height=.86, gap=.15, root_z=.89064, margin=.01, hand_q=None):
        from igris_pyroki.solver import load_pyroki_urdf
        from igris_pyroki.joint_map import IgrisJointMap
        self.u = load_pyroki_urdf(load_meshes=True)
        self.mapping = IgrisJointMap.from_pyroki_names(self.u.actuated_joint_names)
        self.height, self.root_z, self.margin = height, root_z, margin
        self.hand_q=hand_q
        parents = {b:a for a,b,_ in self.u.scene.graph.to_edgelist()}
        self.parts = []
        self.u.update_cfg(self.mapping.sdk_to_pyroki(np.zeros(31),hand_q))
        front = -float('inf')
        for node in self.u.scene.graph.nodes_geometry:
            tf, geom = self.u.scene.graph[node]
            hull = self.u.scene.geometry[geom].convex_hull
            self.parts.append((node,parents[node],hull.vertices,hull.edges_unique))
            if parents[node] == 'torso':
                front = max(front,float(np.max(hull.vertices@tf[0,:3]+tf[0,3])))
        if not np.isfinite(front):
            raise ValueError('Torso visual geometry unavailable')
        self.front = front
        self.wall = front+gap

    def check(self, q):
        self.u.update_cfg(self.mapping.sdk_to_pyroki(q,self.hand_q))
        max_x, closest = -float('inf'), ''
        for node,link,vertices,edges in self.parts:
            tf,_ = self.u.scene.graph[node]
            world = vertices@tf[:3,:3].T+tf[:3,3]
            world[:,2] += self.root_z
            extent = clipped_front(world,edges,self.height+self.margin)
            if extent > max_x:
                max_x,closest = extent,link
        return self.wall-self.margin-max_x,closest


# Keep the generated READY asset inside the deployed joint-space scalar bound
# (elbow lower limit: -2.000 rad).  The earlier 120 degree default exceeded it
# by about 5.4 degrees and made the actual READY playback fault before TOW3.
READY_ELBOW_FOLD_DEG = 114.0


def trajectory(pitch_deg, elbow_deg=READY_ELBOW_FOLD_DEG, hz=100, roll_deg=5):
    home=np.zeros(31)
    opened=home.copy(); opened[[16,23]]=np.deg2rad([roll_deg,-roll_deg])
    folded=opened.copy(); folded[[15,22]]=np.deg2rad(pitch_deg); folded[[18,25]]=-np.deg2rad(elbow_deg)
    end=folded.copy(); end[[15,22]]=0.
    rows=[]; elapsed=0.
    for start,finish,duration,label in ((home,opened,1.,'open_shoulders'),
            (opened,folded,4.,'retract_and_fold'),(folded,end,3.,'return_shoulder_pitch')):
        for k in range(int(duration*hz)):
            u=k/(duration*hz); s=10*u**3-15*u**4+6*u**5
            rows.append(dict(t_s=elapsed+k/hz,q31=(start+s*(finish-start)).tolist(),segment=label))
        elapsed+=duration
    rows.append(dict(t_s=elapsed,q31=end.tolist(),segment='ready'))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--max-roll',type=float,default=5,help='Search outward roll from 5 degrees in 5-degree steps')
    args=p.parse_args()
    checker=TableCheck()
    trials=[]; chosen=None
    if not 5 <= args.max_roll <= 60:
        raise ValueError('max-roll must be within 5–60 degrees')
    for roll in np.arange(5,args.max_roll+0.01,5):
        for pitch in (20,30,40,50,59):
            rows=trajectory(pitch,hz=10,roll_deg=float(roll))
            values=[checker.check(r['q31'])[0] for r in rows]
            trials.append(dict(pitch_deg=pitch,roll_deg=float(roll),min_expanded_table_clearance_m=min(values)))
            print(trials[-1],flush=True)
            if min(values)>=0:
                dense=trajectory(pitch,roll_deg=float(roll))
                if min(checker.check(r['q31'])[0] for r in dense)>=0:
                    chosen=trials[-1]; break
        if chosen is not None: break
    if chosen is None:
        chosen=max(trials,key=lambda t:t['min_expanded_table_clearance_m'])
    rows=trajectory(chosen['pitch_deg'],roll_deg=chosen['roll_deg'])
    checks=[checker.check(row['q31']) for row in rows]
    worst=min(range(len(checks)),key=lambda i:checks[i][0])
    passed=checks[worst][0]>=0
    for row,(clearance,link) in zip(rows,checks):
        row['table_clearance_m']=clearance
        row['closest_link']=link
    data=dict(schema='tow3-skill-v1',source='Generated ready motion; no TOW3 capture or robot commands',
        created_utc=datetime.now(timezone.utc).isoformat(),joint_names=list(SDK_JOINT_NAMES),units='rad',
        time_basis='synthetic trajectory seconds',collision_validated=False,home_verified=False,
        samples=rows,raw_samples=[],
        environment=dict(table_height_m=.86,table_front_x_m=checker.wall,torso_front_x_m=checker.front,
            torso_gap_m=.15,root_z_m=checker.root_z,table_model='x >= front, z <= height; infinite lateral/depth extent'),
        validation=dict(method='All visual mesh convex hulls clipped to expanded table halfspaces',
            sampled_table_check_passed=passed, diagnostic_only=not passed,
            margin_m=checker.margin,sampled_hz=100,samples=len(rows),
            min_expanded_table_clearance_m=checks[worst][0],worst_link=checks[worst][1],worst_t_s=rows[worst]['t_s'],
            continuous_collision_checked=False,self_collision_checked=False,trials=trials),
        waypoints=dict(shoulder_pitch_deg=chosen['pitch_deg'],elbow_deg=-READY_ELBOW_FOLD_DEG,
                       shoulder_roll_deg=[chosen['roll_deg'],-chosen['roll_deg']]))
    prefix='ready_table86_' if passed else 'BLOCKED_table86_diagnostic_'
    path=save_recording(args.directory,prefix+datetime.now().strftime('%Y%m%d_%H%M%S'),data)
    print('SAVED',path,flush=True)
    print(json.dumps(data['validation'],indent=2),flush=True)


if __name__=='__main__':
    main()
