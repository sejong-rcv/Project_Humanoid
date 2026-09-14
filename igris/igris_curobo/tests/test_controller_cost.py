"""Recorded off-mode targets that the home/acceleration cost previously held back."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from igris_ik import IKConfig, UpperBodyIK
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.geometry import Pose, UpperBodyTargets


def test_controller_cost_tracks_recorded_targets_without_relaxing_gates():
    config = IKConfig(
        null_space_weight={**IKConfig().null_space_weight, "arm": .016},
        local_acceleration_weight=.001, local_joint_limit_weight=100000.,
        self_collision_cost_margin_m=.001,
        torso_axes_weight=(0, 0, 0, 5, 5, 5), recovery_after_frames=0,
    )
    ik = UpperBodyIK(config)
    ik.warmup(ik.default_configuration())
    rows = json.loads((Path(__file__).parent / "data/controller_cost_cases.json").read_text())
    for row in rows:
        seed = np.array(row["q_seed"])
        locked = seed.copy()
        for name, value in row["locked"].items():
            locked[URDF_JOINT_NAMES.index(name)] = value
        ik.lock_to(locked)
        warm = torch.tensor(row["warm"], device=ik.model.device_cfg.device, dtype=torch.float32)
        velocity = None if row["velocity"] is None else torch.tensor(row["velocity"], device=warm.device)
        ik.restore_warm_start((warm, velocity, 0))
        target = UpperBodyTargets(**{k: None if v is None else Pose(v["position"], v["wxyz"])
                                     for k, v in row["targets"].items()})
        result = ik.solve(seed, target)
        previous = ik.joint_map.active_to_sdk(warm.cpu().numpy().ravel(), seed)
        if not ik.check_configuration(previous, ik.forward(previous)).feasible:
            # The old samples include upper-arm/torso overlap, previously unchecked.
            # Such a corridor must now be refused, regardless of wrist residual quality.
            assert not ik.check_motion(previous, result.q_sdk, target).success
            continue
        assert result.success, (row["id"], result.reasons)
        assert ik.check_motion(previous, result.q_sdk, target).success
        assert result.diagnostics.max_hand_position_error_m <= .008
    bad = result.q_sdk.copy()
    bad[28] = .71  # outside physical wrist pitch range, even with the new cost
    assert not ik.check_configuration(bad, ik.forward(bad)).feasible


@pytest.mark.parametrize("field,value", [("local_acceleration_weight", -1.),
                                        ("local_acceleration_weight", float("nan")),
                                        ("local_joint_limit_weight", 0.),
                                        ("local_joint_limit_weight", float("inf")),
                                        ("self_collision_cost_margin_m", -1.),
                                        ("self_collision_cost_margin_m", float("nan")),
                                        ("elbow_out_weight", -1.),
                                        ("elbow_out_weight", float("inf")),
                                        ("elbow_out_offset_m", -1.),
                                        ("elbow_out_offset_m", float("nan"))])
def test_invalid_local_cost_rejected(field, value):
    with pytest.raises(ValueError):
        IKConfig(**{field: value})


def test_collision_cost_warns_early_without_changing_hard_clearance():
    ik = UpperBodyIK(IKConfig(self_collision_cost_margin_m=.001))
    metric = ik._local.metrics_rollout.get_cost_component_by_name("self_collision")[0]
    padding = metric.config.self_collision_kin_config.sphere_padding
    torch.testing.assert_close(padding, torch.full_like(padding, .005))
    for rollout in ik._local.core.optimizer_rollouts:
        cost = rollout.get_cost_component_by_name("self_collision")[0]
        early = cost.config.self_collision_kin_config.sphere_padding
        torch.testing.assert_close(early, padding + .0005)
        assert early.data_ptr() != padding.data_ptr()
