import math
import numpy as np
import pytest
from igris_pyroki.geometry import Pose


def test_box_sat_handles_separation_penetration_and_rotation():
    from igris_pyroki.payload_collision import box_clearance
    origin = Pose([0, 0, 0], [1, 0, 0, 0])
    assert box_clearance(origin, [2, 2, 2], Pose([2.1, 0, 0], [1,0,0,0]), [2,2,2]) == pytest.approx(.1)
    assert box_clearance(origin, [2,2,2], Pose([1.9,0,0], [1,0,0,0]), [2,2,2]) == pytest.approx(-.1)
    rotated = Pose([2.1,0,0], [math.cos(math.pi/8),0,0,math.sin(math.pi/8)])
    assert box_clearance(origin, [2,2,2], rotated, [2,2,2]) < 0
    for bad in ([0, 1, 1], [float("nan"), 1, 1]):
        with pytest.raises(ValueError):
            box_clearance(origin, bad, origin, [1,1,1])


def test_payload_uses_joint_dependent_torso_pose():
    from igris_pyroki.payload_collision import TorsoPayloadGuard
    from igris_pyroki.solver import BimanualIK
    ik = BimanualIK()
    guard = TorsoPayloadGuard(ik, dict(center=[0,0,.14], size_m=[.21,.23,.28]), [.25,.3,.12])
    q = ik.default_configuration()
    torso = ik.forward_upper_body(q).torso
    from igris_pyroki._rigid import compose_pose
    overlapping = compose_pose(torso, Pose([0,0,.14], [1,0,0,0]))
    distant = compose_pose(torso, Pose([1,0,.14], [1,0,0,0]))
    assert guard(q, overlapping) < 0
    assert guard(q, distant) > .5
