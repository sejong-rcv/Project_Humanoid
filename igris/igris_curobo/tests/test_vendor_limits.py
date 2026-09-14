"""IK and the command bridge must respect the same vendor joint-space envelope."""
import json
from pathlib import Path

import numpy as np
import torch

from igris_ik import IKConfig, UpperBodyIK
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.model import data_root
from igris_ik.vendor_limits import coupled_halfspaces


def test_command_acceleration_stays_inside_slanted_wrist_boundary():
    from igris_ik.constants import ARM_SDK_INDICES
    from igris_ik.realtime.robot_control import ArmController, ControlConfig
    from igris_ik.realtime.robot_io import RobotState
    a,b = coupled_halfspaces(list(URDF_JOINT_NAMES))
    q = np.zeros(31); q[20:22] = [.7,-.36]
    target = q.copy(); target[20:22] = [.8,-.1]
    assert np.all(a@q <= b) and np.all(a@target <= b)
    c = ArmController(ControlConfig(accel_rad_s2=2.), np.full(31,-3.), np.full(31,3.),
                      joint_halfspaces=(a,b))
    c.arm(RobotState(1,0.,None,'test',q,np.zeros(31),np.zeros(31),'PJS'))
    c._cmd_velocity[20] = .5
    for _ in range(100):
        c._slew(ARM_SDK_INDICES,target[ARM_SDK_INDICES],'test',.02)
        assert np.all(a@c.q_cmd <= b+1e-6)
    assert c.coupled_limit_steps > 0
    np.testing.assert_allclose(c.q_cmd,target,atol=1e-6)


def test_vendor_bounds_and_coupled_wrist_reach_solver_and_command():
    snapshot = json.loads((data_root() / 'vendor/joint_limits.json').read_text())
    vendor = Path(__file__).resolve().parents[2] / 'configs/controller'
    if vendor.exists():
        for pair, stem in zip(snapshot['coupled_limits'], ('waist', 'wrist_L', 'wrist_R')):
            assert pair['vertices'] == json.loads((vendor / 'safe_set_polygons' / f'{stem}_joint_safe_polygon.json').read_text())['vertices']
    ik = UpperBodyIK(IKConfig(self_collision_check=False))
    lower, upper = ik.model.full_joint_limits()
    from igris_ik.assets import validate_urdf
    urdf_limits = validate_urdf().joint_limits
    for i, name in enumerate(URDF_JOINT_NAMES):
        lo, hi = urdf_limits[name]
        assert lower[i] >= lo - 1e-6 and upper[i] <= hi + 1e-6
    assert abs(lower[18] + np.deg2rad(120)) < 1e-6
    assert abs(upper[21] - np.deg2rad(40)) < 1e-6
    q = ik.default_configuration().q_sdk.copy()
    q[[15,22]] = -.5; q[[16,23]] = [.4,-.4]; q[[18,25]] = -1.7
    q[20:22] = [.8, -.4]  # individually in range, outside the wrist polygon
    result = ik.check_configuration(q, ik.forward(q))
    assert not result.feasible and 'joint_limits' in result.reasons
    assert result.collision_free
    from curobo.types import JointState
    for solver in (ik._global, ik._local):
        rollout = solver.core.optimizer_rollouts[-1]
        cost = rollout.cost_manager.get_cost('cspace')
        cost.setup_batch_tensors(1, 1)
        cost.disable_cspace_target()  # isolate bounds from the home-posture penalty
        active = torch.tensor(ik.joint_map.sdk_to_active(q), device='cuda', dtype=torch.float32).view(1, 1, -1).requires_grad_()
        value = cost.forward(JointState.from_position(active)).sum()
        gradient = torch.autograd.grad(value, active)[0]
        assert value > 1., 'the optimizer must penalize the coupled violation itself'
        assert torch.isfinite(gradient).all()
        # Gradient descent must pull roll inward at this slanted boundary.
        assert gradient[0, 0, ik.model.active_joint_names.index('l_wrist_roll')] > 0
