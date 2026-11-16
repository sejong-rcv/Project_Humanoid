"""Canonical pitch-dominant READY trajectory; offline asset authoring only."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
from igris_pyroki.constants import SDK_JOINT_NAMES
from igris_pyroki.object_live import MCP_FLEXION_DEG, rcv_hand_q_with_mcp_flexion
from .core_limits import CoreArmLimits
from .ready_table import TableCheck
from .skill_recording import save_recording


# User-specified READY posture: the small roll only clears the shoulder line;
# the obstacle-avoidance motion is the positive shoulder-pitch retraction.
READY_ROLL_DEG = 5.0
READY_PITCH_BACK_DEG = 59.0
READY_ELBOW_STAGE_DEG = -40.0
READY_ELBOW_FINAL_DEG = -114.0


def pitch_trajectory(hz=100, *, clearance_roll_deg=READY_ROLL_DEG):
    if not np.isfinite(clearance_roll_deg) or not READY_ROLL_DEG <= clearance_roll_deg <= 60:
        raise ValueError('clearance roll must be within 5–60 degrees')
    home=np.zeros(31)
    opened=home.copy();opened[[16,23]]=np.deg2rad([READY_ROLL_DEG,-READY_ROLL_DEG])
    back=opened.copy();back[[15,22]]=np.deg2rad(READY_PITCH_BACK_DEG);back[[18,25]]=np.deg2rad(READY_ELBOW_STAGE_DEG)
    folded=back.copy();folded[[18,25]]=np.deg2rad(READY_ELBOW_FINAL_DEG)
    end=folded.copy();end[[15,22]]=0.
    segments=[(home,opened,1.,'roll_5'),(opened,back,3.,'pitch_back_59_elbow_40'),
              (back,folded,3.,'hold_pitch_fold_elbow_114')]
    if clearance_roll_deg > READY_ROLL_DEG:
        spread=folded.copy();spread[[16,23]]=np.deg2rad([clearance_roll_deg,-clearance_roll_deg])
        forward=spread.copy();forward[[15,22]]=0.
        segments.extend(((folded,spread,2.,'folded_elbows_spread_roll'),
                         (spread,forward,3.,'spread_elbows_pitch_returns_0'),
                         (forward,end,2.,'restore_ready_roll')))
    else:
        segments.append((folded,end,3.,'elbow_held_pitch_returns_0'))
    rows=[];elapsed=0.
    for start,finish,duration,name in segments:
        for i in range(int(duration*hz)):
            u=i/(duration*hz);s=u**3*(10+u*(-15+6*u))
            rows.append(dict(t_s=elapsed+i/hz,q31=(start+s*(finish-start)).tolist(),segment=name))
        elapsed+=duration
    rows.append(dict(t_s=elapsed,q31=end.tolist(),segment='ready'))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--clearance-roll-deg',type=float,default=READY_ROLL_DEG,
        help='Offline candidate: spread shoulders after folding, then restore READY roll')
    args=p.parse_args()
    rows=pitch_trajectory(clearance_roll_deg=args.clearance_roll_deg)
    limits=CoreArmLimits()
    for r in rows:limits.validate(r['q31'])
    print(f'Core limits: all {len(rows)} poses passed',flush=True)
    hand_q=rcv_hand_q_with_mcp_flexion(MCP_FLEXION_DEG)
    checker=TableCheck(hand_q=hand_q)
    checks=[checker.check(r['q31']) for r in rows]
    worst=min(range(len(checks)),key=lambda i:checks[i][0])
    for r,(clearance,link) in zip(rows,checks):
        r.update(table_clearance_m=clearance,closest_link=link)
    validation=dict(diagnostic_only=True,sampled_table_check_passed=checks[worst][0]>=0,
        core_limits_passed=True,table_geometry_complete=False,side_obstacles_validated=False,continuous_collision_checked=False,
        self_collision_checked=False,margin_m=.01,sampled_hz=100,samples=len(rows),
        min_expanded_table_clearance_m=checks[worst][0],worst_t_s=rows[worst]['t_s'],worst_link=checks[worst][1],
        method='Prior front table approximation only; photo side boundaries NOT modeled')
    data=dict(schema='tow3-skill-v1',source='Synthetic pitch-dominant candidate; NO robot commands',
        created_utc=datetime.now(timezone.utc).isoformat(),joint_names=list(SDK_JOINT_NAMES),units='rad',
        time_basis='synthetic seconds',home_verified=False,collision_validated=False,samples=rows,raw_samples=[],
        hand_q=np.asarray(hand_q).tolist(),mcp_flexion_deg=MCP_FLEXION_DEG,validation=validation,
        waypoints=dict(shoulder_roll_deg=[READY_ROLL_DEG,-READY_ROLL_DEG],
                       clearance_roll_deg=args.clearance_roll_deg,
                       shoulder_pitch_back_deg=READY_PITCH_BACK_DEG,
                       elbow_back_stage_deg=READY_ELBOW_STAGE_DEG,
                       elbow_final_deg=READY_ELBOW_FINAL_DEG,shoulder_pitch_final_deg=0),
        environment=dict(table_height_m=.86,table_front_x_m=checker.wall,torso_front_x_m=checker.front,
            torso_gap_m=.15,root_z_m=checker.root_z,side_geometry='unknown',
            table_model='Previous front solid halfspace approximation; not calibrated to photograph'))
    path=save_recording(args.directory,f'REVIEW_pitch59_clearance_roll{args.clearance_roll_deg:g}_'+datetime.now().strftime('%Y%m%d_%H%M%S'),data)
    print('SAVED',path,flush=True);print(json.dumps(validation,indent=2),flush=True)


if __name__=='__main__':main()
