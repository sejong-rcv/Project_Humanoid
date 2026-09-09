import numpy as np
import pytest

from tests.cuda import CUDA_AVAILABLE


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_locked_posture_matches_full_fk_after_walk_low_entry():
    from igris_ik import IKConfig, UpperBodyIK, RobotConfiguration

    ik = UpperBodyIK(IKConfig(waist_mode="fixed", neck_mode="fixed"))
    q = ik.default_configuration().q_sdk.copy()
    q[0:3] = [.2, -.1, -.3]
    ik.lock_to(RobotConfiguration.from_sdk(q))
    target = ik.forward(q)
    actual = ik.model.forward_full(q)
    np.testing.assert_allclose(target.left.position, actual["l_wrist_connector"][0], atol=1e-5)
    result = ik.solve(q, target)
    assert result.diagnostics.max_hand_position_error_m < .01
    np.testing.assert_array_equal(result.q_sdk[:15], q[:15])


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_live_lock_updates_match_curobo_rebuild():
    import copy
    from curobo.kinematics import KinematicsCfg
    from igris_ik import IKConfig
    from igris_ik.model import RobotModel

    model = RobotModel(IKConfig(waist_mode="fixed", neck_mode="fixed"))
    for sign in (1., -1.):
        values = {name: value + sign * .07 for name, value in model.locked_joint_values.items()}
        actual = model.relock(values)
        expected = KinematicsCfg.from_robot_yaml_file(copy.deepcopy(model.robot_dict), device_cfg=model.device_cfg).kinematics_config
        np.testing.assert_allclose(actual.fixed_transforms.cpu(), expected.fixed_transforms.cpu(), atol=2e-6)
        np.testing.assert_allclose(actual.lock_jointstate.position.cpu(), expected.lock_jointstate.position.cpu(), atol=1e-6)
