"""Recorded URDF-EE stalls must recover through valid, bounded Cartesian steps."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from igris_ik import IKConfig, UpperBodyIK
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime.cartesian import track_step


def test_hand_pose_priority_and_yaw_task_preserve_motion_constraints():
    ik=UpperBodyIK(IKConfig(
        null_space_weight={**IKConfig().null_space_weight,'arm':.016},
        local_num_iters=40,local_acceleration_weight=.001,local_joint_limit_weight=100000.,
        self_collision_cost_margin_m=.001,torso_axes_weight=(0,0,0,3,3,5),torso_yaw_only=True,
        elbow_out_weight=.4,hand_axes_weight=(8,8,8,4,4,4),recovery_after_frames=0))
    ik.warmup(ik.default_configuration())
    data=Path(__file__).parent/'data'
    rows=json.loads((data/'controller_ee_cost_cases.json').read_text())
    recovery=json.loads((data/'controller_ee_recovery_case.json').read_text())
    rows.append({**recovery,'q_seed':recovery['seed'],'id':'seated_recovery'})
    for row in rows:
        seed=np.array(row['q_seed']);locked=seed.copy()
        for name,value in row['locked'].items():locked[URDF_JOINT_NAMES.index(name)]=value
        ik.lock_to(locked)
        warm=torch.tensor(row['warm'],device=ik.model.device_cfg.device,dtype=torch.float32)
        velocity=None if row['velocity'] is None else torch.tensor(row['velocity'],device=warm.device)
        ik.restore_warm_start((warm,velocity,0))
        commanded=ik.joint_map.active_to_sdk(warm.cpu().numpy().ravel(),seed)
        goal=UpperBodyTargets(**{n:None if p is None else Pose(p['position'],p['wxyz']) for n,p in row['targets'].items()})
        def checked_step(left,right,torso,**options):
            nonlocal commanded
            target=UpperBodyTargets(left,right,torso=torso);previous=ik.warm_start()
            result=ik.solve(seed,target)
            if result.success:result=ik.check_motion(commanded,result.q_sdk,target)
            if result.success:commanded=result.q_sdk.copy()
            else:ik.restore_warm_start(previous)
            return result
        start=goal
        for _ in range(24):
            before=commanded.copy()
            result,start,_=track_step(SimpleNamespace(set_hand_targets=checked_step),start,goal,.03)
            if not result.success:
                # Rebase only the requested waypoint. Never replace the pressure
                # command by measurement or accept a rejected joint configuration.
                np.testing.assert_array_equal(commanded,before)
                fk=ik.forward(commanded);start=UpperBodyTargets(fk.left,fk.right,torso=fk.torso)
            final=ik.check_configuration(commanded,goal)
            if final.success:break
        assert final.success,(row['id'],final.reasons)
        assert final.diagnostics.max_hand_position_error_m<=.008
        assert final.diagnostics.max_hand_orientation_error_rad<=.08
        assert final.diagnostics.head_orientation_error_rad<=.087


def test_yaw_gate_ignores_lean_but_keeps_heading_and_wrap():
    from scipy.spatial.transform import Rotation
    from igris_ik.ik import _yaw_error
    def q(rpy):return Rotation.from_euler('xyz',rpy,degrees=True).as_quat()[[3,0,1,2]]
    assert np.isclose(_yaw_error(q([12,-20,179]),q([0,0,-179])),np.deg2rad(2))
    assert _yaw_error(q([0,0,10]),q([0,0,0]))>.087


def test_normalized_cost_solves_upright_grasp_and_full_turn():
    ik=UpperBodyIK(IKConfig(
        null_space_weight={**IKConfig().null_space_weight,'arm':.016},rest_weight=5/64,
        local_num_iters=40,local_acceleration_weight=.001/64,local_joint_limit_weight=100000.,
        self_collision_cost_margin_m=.001,torso_axes_weight=(0,0,0,2.5,2.5,.625),torso_yaw_only=True,
        elbow_out_weight=.05,hand_axes_weight=(1,1,1,.5,.5,.5),recovery_after_frames=0))
    ik.warmup(ik.default_configuration())
    rows=json.loads((Path(__file__).parent/'data/upright_box_ee_cases.json').read_text())
    for row in rows:
        seed=np.array(row['q_seed']);ik.lock_to(seed)
        goal=UpperBodyTargets(**{n:Pose(p['position'],p['wxyz']) for n,p in row['targets'].items()})
        result=ik.solve(seed,goal)
        assert result.success,result.reasons
        assert result.feasible and result.collision_free
        assert np.max(np.abs(result.q_sdk[1:3]))<np.deg2rad(1.)
