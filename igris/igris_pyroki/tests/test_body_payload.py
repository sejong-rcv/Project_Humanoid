import numpy as np
import pytest
from types import SimpleNamespace
from igris_pyroki.geometry import Pose


def test_sphere_box_distance_includes_box_orientation():
    from igris_pyroki.payload_collision import sphere_box_clearances
    pose = Pose([0,0,0], [1,0,0,0])
    gap = sphere_box_clearances(pose, [.2,.4,.6], [[.2,0,0],[0,0,0]], [.05,.05])
    np.testing.assert_allclose(gap, [.05,-.15])
    rotated = Pose([0,0,0], [2**-.5,0,0,2**-.5])
    assert sphere_box_clearances(rotated, [.2,.4,.6], [[.2,0,0]], [.05])[0] == pytest.approx(-.05)


def test_body_guard_checks_head_and_forearm_but_excludes_contact_hands():
    from igris_pyroki.payload_collision import BodyPayloadGuard
    rows = np.array([[1,0,0,0,0,0,0], [1,0,0,0,1,0,0], [1,0,0,0,0,1,0], [1,0,0,0,0,0,0]],float)
    robot = SimpleNamespace(links=SimpleNamespace(names=('torso','head','l_forearm','l_hand_root')),
                            forward_kinematics=lambda q: rows)
    ik = SimpleNamespace(robot=robot, to_pyroki=lambda q:q,
        collision_spheres={'l_forearm':{'centers':[[0,0,0]], 'radii':[.05]},
                           'l_hand_root':{'centers':[[0,0,0]], 'radii':[10.]}})
    spec = dict(shape='box', center=[0,0,0], size_m=[.2,.2,.2])
    guard = BodyPayloadGuard(ik, {'torso':spec}, [.1,.1,.1], head_spec=spec)
    assert guard(None, Pose([1,0,0],[1,0,0,0])) < 0
    assert guard(None, Pose([0,1,0],[1,0,0,0])) < 0
    assert guard(None, Pose([.5,0,0],[1,0,0,0])) > .1
