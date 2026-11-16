import numpy as np

from igris_object_qp.controller import TeleopState
from igris_object_qp.core_bridge import CoreMotionBridge


class Motion:
    def __init__(self):
        self.calls = []

    def wait(self, duration, *, duration_unit):
        self.calls.append(("wait", duration, duration_unit))
        return "waited"

    def servo(self, targets, **kwargs):
        self.calls.append(("servo", targets, kwargs))
        return "moved"


def state(mode="QP", accepted=True):
    return TeleopState(
        q=np.arange(31, dtype=float) / 100.0,
        mode=mode,
        accepted=accepted,
        enabled=True,
        reason="test",
        width_m=0.2,
        waist_yaw_rad=0.0,
        qp_state={},
    )


def test_bridge_uses_public_servo_for_waist_and_arms_only():
    motion = Motion()
    assert CoreMotionBridge(motion).step(state()) == "moved"
    _, targets, kwargs = motion.calls[0]
    assert len(targets) == 15
    assert "waist_yaw" in targets and "l_shoulder_pitch" in targets
    assert kwargs == {"unit": "rad", "duration": 0.02, "duration_unit": "s"}


def test_paused_state_uses_public_wait():
    motion = Motion()
    assert CoreMotionBridge(motion).step(state("PAUSED")) == "waited"
    assert motion.calls == [("wait", 0.02, "s")]
