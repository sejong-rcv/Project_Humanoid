"""Packaged vendor joint-space limits, including coupled wrist/waist safe sets."""
from functools import lru_cache
from importlib.resources import files
import json

import numpy as np


@lru_cache
def vendor_limits():
    return json.loads((files('igris_ik') / 'data/vendor/joint_limits.json').read_text())


def coupled_halfspaces(joint_names):
    """Return A, b for A q <= b, preserving each convex vendor polygon exactly."""
    rows, bounds = [], []
    for pair in vendor_limits()['coupled_limits']:
        if not all(name in joint_names for name in pair['joints']):
            continue  # held joints are owned by the vendor balance/hold controller
        vertices = np.array(pair['vertices'])
        # JointManager loads HARD sets with kPlaHardSafeSetCoef=0.95;
        # SafeSet2D::UseSoftBoundary scales about the arithmetic vertex mean.
        center = vertices.mean(axis=0)
        vertices = center + .95 * (vertices - center)
        edge = np.roll(vertices, -1, axis=0) - vertices
        normal = np.column_stack((edge[:, 1], -edge[:, 0]))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        b = np.sum(normal * vertices, axis=1)
        if np.any(vertices @ normal.T - b > 1e-8):
            raise ValueError('vendor safe polygon must be convex and counterclockwise')
        a = np.zeros((len(vertices), len(joint_names)))
        a[:, [joint_names.index(n) for n in pair['joints']]] = normal
        rows.extend(a); bounds.extend(b)
    return np.array(rows).reshape(-1, len(joint_names)), np.array(bounds)


def add_coupled_limits(solver):
    """Augment native cspace cost/constraints before cuRobo captures CUDA graphs."""
    import torch

    a, b = coupled_halfspaces(list(solver.joint_names))
    if not len(b):
        return
    seen = set()
    for rollout in solver.get_all_rollout_instances(include_optimizer_rollouts=True):
        for manager_name in ('cost_manager', 'metrics_cost_manager', 'constraint_manager',
                             'metrics_constraint_manager', 'hybrid_cost_constraint_manager',
                             'metrics_hybrid_cost_constraint_manager'):
            manager = getattr(rollout, manager_name)
            cost = None if manager is None else manager.get_cost('cspace')
            if cost is None or id(cost) in seen:
                continue
            seen.add(id(cost))
            device = cost.device_cfg
            matrix = torch.as_tensor(a.T, device=device.device, dtype=device.dtype)
            bound = torch.as_tensor(b, device=device.device, dtype=device.dtype)
            constraint = 'constraint' in manager_name
            # 1 mrad of early cost avoids numerical boundary rejections; hard geometry stays intact.
            margin = -1e-6 if constraint else .001
            weight = cost.config.weight[0].clone()
            native = cost.forward

            def forward(state_batch, *args, _native=native, _a=matrix, _b=bound,
                        _margin=margin, _weight=weight, **kwargs):
                value = _native(state_batch, *args, **kwargs)
                violation = (state_batch.position @ _a - _b + _margin).clamp_min(0.)
                return value + _weight * violation.square().sum(-1, keepdim=True) / value.shape[-1]

            cost.forward = forward
