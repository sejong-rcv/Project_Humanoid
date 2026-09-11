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
    np.testing.assert_allclose(target.left.position, actual["end_effector_left"][0], atol=1e-5)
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


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_balance_relock_keeps_local_solver_and_updates_locked_fk():
    from igris_ik import IKConfig, UpperBodyIK
    ik=UpperBodyIK(IKConfig(waist_mode='ik',neck_mode='fixed',third_keypoint='torso'))
    q=ik.default_configuration().q_sdk.copy()
    ik.warmup(q)
    target=ik.forward(q)
    first=ik.solve(q,target)
    q=first.q_sdk.copy();q[6]+=.02
    previous=ik.warm_start()[0]
    ik.lock_to(q,preserve_warm_start=True)
    assert ik.warm_start()[0] is previous
    result=ik.solve(q,ik.forward(q))
    assert not result.diagnostics.used_global
    assert result.collision_free
    assert result.diagnostics.max_hand_position_error_m<.01
    np.testing.assert_allclose(result.q_sdk[3:15],q[3:15],atol=1e-8)
    full=ik.model.forward_full(q)
    np.testing.assert_allclose(ik.forward(q).left.position,full['end_effector_left'][0],atol=1e-5)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_checked_recovery_refuses_old_overlap_and_connects_safe_branch():
    import json, threading
    from pathlib import Path
    from types import SimpleNamespace
    from igris_ik import IKConfig, UpperBodyIK, RobotConfiguration
    from igris_ik.gui.robot_monitor import RobotMonitor
    from igris_ik.realtime.robot_control import ControlConfig
    rows=json.loads((Path(__file__).parent/'data/ik_collision_recovery.json').read_text())
    ik=UpperBodyIK(IKConfig(waist_mode='ik',neck_mode='fixed',third_keypoint='torso',
                          hand_axes_weight=(1,1,1,1,1,1),torso_axes_weight=(0,0,0,5,5,5)))
    ik.lock_to(rows['global'])
    assert not ik.check_configuration(rows['global'],ik.forward(rows['global'])).feasible
    # The old 'global' fixture relied on the torso/upper-arm collision exclusion.
    # Exercise continuation from the current open ready posture instead.
    q=ik.default_configuration().q_sdk.copy()
    q[[15,22]]=-.5;q[[16,23]]=[.4,-.4];q[[18,25]]=-1.7
    previous=q.copy();previous[19]+=.12
    ik.lock_to(q);ik.warmup(q)
    target=ik.forward(q)
    before=ik.warm_start()[0]
    bad=ik.check_configuration(rows['colliding'],target,update_warm_start=True)
    assert not bad.collision_free and ik.warm_start()[0] is before
    good=ik.check_configuration(q,target)
    assert good.success
    m=RobotMonitor.__new__(RobotMonitor);m._lock=threading.Lock();m.ik=ik
    m.controller=SimpleNamespace(mode='FOLLOWING');m.control=ControlConfig(command_waist=True)
    m.branch_guard_rad=.1;m._ik_ok=True
    m._ik_configuration=RobotConfiguration.from_sdk(previous)
    recovered=m._continue_recovery(good,m._ik_configuration,target)
    assert recovered is not None and recovered.success
    assert m._on_branch(recovered,m._ik_configuration)
    assert np.max(abs(recovered.q_sdk-good.q_sdk))>.01
    np.testing.assert_allclose(ik.warm_start()[0].cpu().numpy()[0],
                               ik.joint_map.sdk_to_active(recovered.q_sdk),atol=1e-6)
    assert not ik.solve(recovered.configuration,target).diagnostics.used_global
    far=type(target)(left=type(target.left)(target.left.position+[1,0,0],target.left.wxyz),
                     right=target.right,torso=target.torso)
    assert not ik.check_configuration(q,far).success
