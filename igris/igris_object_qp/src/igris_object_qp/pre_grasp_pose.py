"""A fixed measured pre-grasp arm pose using the existing READY limits."""
import json
from pathlib import Path

import numpy as np
from igris_core import URDF_JOINT_NAMES

from .core_limits import CoreArmLimits
from .ready_trial import plan_init_pose


DEFAULT_POSE_PATH=Path(__file__).resolve().parents[2]/'config/pre_grasp_pose.json'


def load_pre_grasp_pose(path=None):
    """Validate joint-space identity as well as scalar and wrist safe-set limits."""
    with Path(path or DEFAULT_POSE_PATH).open() as stream:
        data=json.load(stream)
    if (not isinstance(data,dict) or data.get('schema')!='igris-pre-grasp-pose-v1'
            or data.get('coordinate_space')!='joint' or data.get('unit')!='rad'
            or data.get('joint_names')!=list(URDF_JOINT_NAMES[15:29])):
        raise ValueError('pre grasp pose: expected ordered 14-arm joint coordinates in radians')
    try:
        positions=np.asarray(data.get('positions'),dtype=float)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError('pre grasp pose: expected 14 finite arm positions') from exc
    if positions.shape!=(14,) or not np.isfinite(positions).all():
        raise ValueError('pre grasp pose: expected 14 finite arm positions')
    target=np.zeros(31);target[15:29]=positions
    CoreArmLimits().validate(target)
    return data


def plan_pre_grasp_pose(current,velocity=.5):
    """Connect from the current command to the captured arms; never recapture."""
    data=load_pre_grasp_pose()
    endpoint=np.asarray(current,dtype=float).copy()
    if endpoint.shape!=(31,) or not np.isfinite(endpoint).all():
        raise ValueError('pre grasp pose: expected 31 finite current command positions')
    endpoint[15:29]=data['positions']
    recording=dict(samples=[dict(t_s=0.,q31=endpoint.tolist()),
                            dict(t_s=.01,q31=endpoint.tolist())])
    plan=plan_init_pose(recording,current,velocity,already_operating=True)
    plan.direction='pre_grasp_pose'
    return plan
