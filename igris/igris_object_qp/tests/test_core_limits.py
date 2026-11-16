import numpy as np

from igris_object_qp.core_limits import CoreArmLimits
from igris_pyroki.bimanual_movel_pyroki import BimanualMoveLPyroki


def test_default_pyroki_pose_satisfies_v2_core_adapter():
    q = BimanualMoveLPyroki().ik.default_configuration().q_sdk
    limits = CoreArmLimits()
    limits.validate(q)
    constraint = limits.velocity_constraint(q, 0.02, None)
    assert constraint.matrix.shape[1] == 14
    assert np.isfinite(constraint.upper).all()
