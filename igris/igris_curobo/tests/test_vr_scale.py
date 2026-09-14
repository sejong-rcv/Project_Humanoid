import pytest
from igris_ik.realtime.vr_teleop import run_vr_teleop


def test_nonunit_vr_scale_is_rejected_before_connecting():
    with pytest.raises(ValueError, match='fixed delta_scale=1.0'):
        run_vr_teleop('127.0.0.1', 5557, state_endpoint='unused',
                     cmd_endpoint='unused', delta_scale=0.75)
