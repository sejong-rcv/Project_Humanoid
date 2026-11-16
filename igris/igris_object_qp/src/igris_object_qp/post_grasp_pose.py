"""A saved arm target with optional captured LowCmd PD gains."""
import json
from pathlib import Path

import numpy as np
from igris_core import URDF_JOINT_NAMES

from .core_limits import CoreArmLimits
from .ready_trial import plan_init_pose


DEFAULT_POSE_PATH=Path(__file__).resolve().parents[2]/'config/post_grasp_pose.json'


def load_post_grasp_pose(path=None):
    """Validate joint-space identity as well as scalar and wrist safe-set limits."""
    with Path(path or DEFAULT_POSE_PATH).open() as stream:
        data=json.load(stream)
    if (not isinstance(data,dict) or data.get('schema')!='igris-post-grasp-pose-v1'
            or data.get('coordinate_space')!='joint' or data.get('unit')!='rad'
            or data.get('joint_names')!=list(URDF_JOINT_NAMES[15:29])):
        raise ValueError('post grasp pose: expected ordered 14-arm joint coordinates in radians')
    try:
        positions=np.asarray(data.get('positions'),dtype=float)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError('post grasp pose: expected 14 finite arm positions') from exc
    if positions.shape!=(14,) or not np.isfinite(positions).all():
        raise ValueError('post grasp pose: expected 14 finite arm positions')
    target=np.zeros(31);target[15:29]=positions
    CoreArmLimits().validate(target)
    if data.get('source_topic')=='rt/lowcmd':
        modes=data.get('captured_kinematic_modes')
        if not isinstance(modes,list) or len(modes)!=5 or modes[3:]!=[1,1]:
            raise ValueError('post grasp pose: captured LowCmd wrists must use PJS joint coordinates')
    if type(data.get('apply_captured_gains',False)) is not bool:
        raise ValueError('post grasp pose: apply_captured_gains must be boolean')
    if data.get('apply_captured_gains'):
        if data.get('source_topic')!='rt/lowcmd':
            raise ValueError('post grasp pose: captured gains require rt/lowcmd provenance')
        for key in ('captured_kp','captured_kd'):
            try:
                values=np.asarray(data.get(key),dtype=float)
            except (TypeError,ValueError,OverflowError) as exc:
                raise ValueError(f'post grasp pose: invalid {key}') from exc
            if values.shape!=(14,) or not np.isfinite(values).all() or np.any(values<0):
                raise ValueError(f'post grasp pose: {key} needs 14 finite nonnegative gains')
    return data


def plan_post_grasp_pose(current,velocity=.5):
    """Connect from the current command to the captured arms; never recapture."""
    data=load_post_grasp_pose()
    endpoint=np.asarray(current,dtype=float).copy()
    if endpoint.shape!=(31,) or not np.isfinite(endpoint).all():
        raise ValueError('post grasp pose: expected 31 finite current command positions')
    endpoint[15:29]=data['positions']
    recording=dict(samples=[dict(t_s=0.,q31=endpoint.tolist()),
                            dict(t_s=.01,q31=endpoint.tolist())])
    plan=plan_init_pose(recording,current,velocity,already_operating=True)
    plan.direction='post_grasp_pose'
    if data.get('apply_captured_gains'):
        plan.captured_arm_gains={name:dict(kp=float(kp),kd=float(kd))
            for name,kp,kd in zip(URDF_JOINT_NAMES[15:29],data['captured_kp'],data['captured_kd'])}
    return plan
