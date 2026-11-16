import time

import numpy as np

from igris_object_qp.controller import ObjectTeleopController
from igris_object_qp.core_limits import CoreArmLimits
from igris_object_qp.tow3_adapter import Tow3ObjectCommandAdapter
from igris_pyroki.object_live import LiveObjectController
from tow3.transport import MasterArmSample


def _sample(sequence, q, now, *, left_a=False, right_c=False, right_a=False, right_b=False):
    buttons = [0] * 8
    buttons[2] = int(left_a)
    buttons[4] = int(right_c)
    buttons[5] = int(right_b)
    buttons[6] = int(right_a)
    return MasterArmSample(
        sequence=sequence,
        received_ns=int(now * 1e9),
        q31=np.asarray(q, dtype=float),
        right_a_pressed=right_a,
        axes=np.zeros(6),
        buttons=tuple(buttons),
    )


def test_tow3_edges_drive_real_object_qp_state_machine_without_io():
    qp = LiveObjectController(
        joint_limits=CoreArmLimits(),
        downstream_managed_motion=True,
    )
    controller = ObjectTeleopController(qp, initially_enabled=False)
    adapter = Tow3ObjectCommandAdapter()
    q = qp.default.copy()
    now = time.monotonic()

    baseline = adapter.consume(_sample(1, q, now), now=now)
    assert controller.update(baseline, now=now, dt=0.02).mode == "PAUSED"

    capture = adapter.consume(
        _sample(2, q, now + 0.02, right_c=True, right_a=True),
        now=now + 0.02,
    )
    entered = controller.update(capture, now=now + 0.02, dt=0.02)
    assert entered.enabled and entered.mode == "QP" and entered.accepted

    release = adapter.consume(_sample(3, q, now + 0.04), now=now + 0.04)
    controller.update(release, now=now + 0.04, dt=0.02)
    raw = adapter.consume(
        _sample(4, q, now + 0.06, right_b=True),
        now=now + 0.06,
    )
    returned = controller.update(raw, now=now + 0.06, dt=0.02)
    assert returned.mode == "TOW3" and returned.accepted


def test_qp_to_tow3_transition_uses_minimum_jerk_arm_blend():
    qp = LiveObjectController(
        joint_limits=CoreArmLimits(), downstream_managed_motion=True
    )
    controller = ObjectTeleopController(
        qp, initially_enabled=True, transition_duration_s=1.0
    )
    adapter = Tow3ObjectCommandAdapter()
    now = time.monotonic()
    source = qp.default.copy()
    first = adapter.consume(_sample(1, source, now), now=now)
    controller.update(first, now=now, dt=0.02)

    capture = adapter.consume(
        _sample(2, source, now + 0.02, right_a=True), now=now + 0.02
    )
    controller.update(capture, now=now + 0.02, dt=0.02)
    release = adapter.consume(_sample(3, source, now + 0.04), now=now + 0.04)
    before_raw = controller.update(release, now=now + 0.04, dt=0.02)

    raw_target = source.copy()
    raw_target[15:29] += 0.2
    raw = adapter.consume(
        _sample(4, raw_target, now + 0.06, right_b=True), now=now + 0.06
    )
    transition = controller.update(raw, now=now + 0.06, dt=0.02)
    assert transition.mode == "TOW3"
    assert "mode transition 2.0%" in transition.reason
    assert np.max(np.abs(transition.q[15:29] - before_raw.q[15:29])) < 1.0e-4
    assert np.max(np.abs(transition.q[15:29] - raw_target[15:29])) > 0.1
