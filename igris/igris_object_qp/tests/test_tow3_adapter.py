import time

import numpy as np
import pytest

from igris_object_qp.tow3_adapter import Tow3ObjectCommandAdapter
from tow3.transport import MasterArmSample


def sample(sequence, *, axes=None, buttons=None, received=None):
    return MasterArmSample(
        sequence=sequence,
        received_ns=int((time.monotonic() if received is None else received) * 1e9),
        q31=np.linspace(-0.1, 0.1, 31),
        right_a_pressed=bool((buttons or [0] * 8)[6]),
        axes=np.asarray([0.0] * 6 if axes is None else axes, dtype=float),
        buttons=tuple([0] * 8 if buttons is None else buttons),
    )


def test_edges_and_physical_x_axes_map_to_neutral_contract():
    adapter = Tow3ObjectCommandAdapter()
    now = time.monotonic()
    first = adapter.consume(sample(1, received=now), now=now)
    assert first.command.mode_request is None and not first.enable_toggle
    axes = [0.5, 0.0, 0.8, -0.75, 0.0, 0.9]
    buttons = [0, 0, 1, 0, 1, 0, 1, 0]
    second = adapter.consume(sample(2, axes=axes, buttons=buttons, received=now + 0.01), now=now + 0.01)
    assert second.enable_toggle
    assert second.command.mode_request == "OBJECT"
    assert second.waist_axis == 0.5
    assert second.command.width_axis == -0.75


def test_vertical_axes_and_analog_buttons_do_not_move_waist_or_width():
    adapter=Tow3ObjectCommandAdapter()
    command=adapter.consume(sample(1,axes=[0.,1.,1.,0.,-1.,1.],received=10.),now=10.)
    assert command.waist_axis==0.
    assert command.command.width_axis==0.


def test_left_b_is_arm_hold_not_global_enable():
    adapter=Tow3ObjectCommandAdapter()
    adapter.consume(sample(1,received=10.),now=10.)
    command=adapter.consume(sample(2,buttons=[0,1,0,0,0,0,0,0],received=10.01),now=10.01)
    assert command.arm_hold_toggle and not command.enable_toggle
    command=adapter.consume(sample(3,buttons=[0,1,0,0,0,0,0,0],received=10.02),now=10.02)
    assert not command.arm_hold_toggle


def test_right_b_wins_as_raw_request_and_duplicates_fail():
    adapter = Tow3ObjectCommandAdapter()
    now = time.monotonic()
    adapter.consume(sample(1, received=now), now=now)
    buttons = [0, 0, 0, 0, 0, 1, 1, 0]
    command = adapter.consume(sample(2, buttons=buttons, received=now + 0.01), now=now + 0.01)
    assert command.command.mode_request == "RAW"
    with pytest.raises(ValueError, match="duplicate"):
        adapter.consume(sample(2, received=now + 0.02), now=now + 0.02)


def test_stale_sample_fails_closed():
    now = time.monotonic()
    with pytest.raises(ValueError, match="stale"):
        Tow3ObjectCommandAdapter().consume(sample(1, received=now - 1.0), now=now)


def test_left_a_imu_reset_does_not_toggle_app_right_c_does():
    adapter=Tow3ObjectCommandAdapter()
    adapter.consume(sample(1,received=10.),now=10.)
    left_a=adapter.consume(sample(2,buttons=[0,0,1,0,0,0,0,0],received=10.01),now=10.01)
    assert not left_a.enable_toggle
    right_c=adapter.consume(sample(3,buttons=[0,0,0,0,1,0,0,0],received=10.02),now=10.02)
    assert right_c.enable_toggle
