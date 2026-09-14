import math
import numpy as np
import pytest
from igris_pyroki.geometry import Pose


def test_protrusion_uses_rotated_surface_not_box_center():
    from igris_pyroki.compact_carry import forward_protrusion
    torso = Pose([0,0,0], [1,0,0,0])
    box = Pose([.5,0,0], [1,0,0,0])
    assert forward_protrusion(box, [.2,.3,.1], torso, .1) == pytest.approx(.5)
    box = Pose([.5,0,0], [2**-.5,0,2**-.5,0])
    assert forward_protrusion(box, [.2,.3,.1], torso, .1) == pytest.approx(.45)
    # Rotate the entire scene by +90 around Z: same torso-relative result.
    torso = Pose([0,0,0], [2**-.5,0,0,2**-.5])
    box = Pose([0,.5,0], torso.wxyz)
    assert forward_protrusion(box, [.2,.3,.1], torso, .1) == pytest.approx(.5)


def test_object_path_keeps_capture_and_all_gates():
    from tests.test_box_skills import CartesianIK
    from igris_pyroki.box_skills import BoxSkillSession
    from igris_pyroki.configuration import RobotConfiguration
    q = np.zeros(31)
    q[15:18], q[18] = [.4,.2,.4], 1.
    q[22:25], q[25] = [.4,-.2,.4], 1.
    start = RobotConfiguration(q)
    ik = CartesianIK()
    session = BoxSkillSession(ik, return_configuration=start)
    session.capture_grasp(start, operator_confirmed=True)
    end = session.object_pose.translated([-.03,0,0])
    plan = session.plan_object_path([end])
    assert plan.success
    np.testing.assert_allclose(plan.object_poses[-1].position, [.37,0,.525])
    np.testing.assert_array_equal(session.configuration.q_sdk, q)
    ik.collide = True
    blocked = session.plan_object_path([end])
    assert not blocked.success
    assert len(blocked.configurations) == 1


def test_compact_search_improves_with_checked_path_and_preserves_session():
    from tests.test_box_skills import CartesianIK
    from igris_pyroki.box_skills import BoxSkillSession
    from igris_pyroki.configuration import RobotConfiguration
    from igris_pyroki.compact_carry import search_compact_carry
    q = np.zeros(31)
    q[15:18], q[18] = [.4,.2,.4], 1.
    q[22:25], q[25] = [.4,-.2,.4], 1.
    start = RobotConfiguration(q)
    ik = CartesianIK()
    session = BoxSkillSession(ik, return_configuration=start)
    session.capture_grasp(start, operator_confirmed=True)
    result = search_compact_carry(session, [.2,.4,.1], torso_front_m=.1,
                                  max_edges=24, max_rounds=3, time_budget_s=10)
    assert result.plan.success
    assert result.end_protrusion_m < result.start_protrusion_m - .015
    np.testing.assert_array_equal(result.plan.configurations[0].q_sdk, q)
    np.testing.assert_array_equal(session.configuration.q_sdk, q)
    assert len(result.attempts) <= 24
    ik.collide = True
    blocked = search_compact_carry(session, [.2,.4,.1], torso_front_m=.1,
                                   max_edges=10, max_rounds=2)
    assert not blocked.plan.success
    assert len(blocked.plan.configurations) == 1
