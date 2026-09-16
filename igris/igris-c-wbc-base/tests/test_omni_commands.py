import pytest

from wbc_base.omni import KeyCommand, command_for_keys, sequence_command


def test_keys_cancel_release_and_repeat_without_sticking():
    keys = KeyCommand()
    keys.update('W', True)
    keys.update('W', True)
    keys.update('A', True)
    keys.update('Q', True)
    assert keys.command() == (.06, .04, .2)
    keys.update('S', True)
    assert keys.command() == (0, .04, .2)
    keys.update('W', False)
    assert keys.command() == (-.06, .04, .2)
    keys.update('SPACE', True)
    keys.update('A', False)
    assert keys.command() == (0, 0, 0)
    for key, want in [('S', (-.06, 0, 0)), ('D', (0, -.04, 0)), ('E', (0, 0, -.2))]:
        assert command_for_keys(key) == want
    with pytest.raises(ValueError):
        command_for_keys('FORWARD')


def test_sequence_has_zero_commands_between_directions_and_after_end():
    assert sequence_command(0, ['W', 'E'])[0] == (0, 0, 0)
    assert sequence_command(5, ['W', 'E']) == ((.06, 0, 0), 'W')
    assert sequence_command(13, ['W', 'E'])[0] == (0, 0, 0)
    assert sequence_command(15, ['W', 'E']) == ((0, 0, -.2), 'E')
    assert sequence_command(25, ['W', 'E'])[0] == (0, 0, 0)


def test_higher_speed_preset_keeps_key_and_sequence_semantics():
    speeds = (.12, .08, .30)
    keys = KeyCommand(speeds)
    keys.update('W', True); keys.update('Q', True)
    assert keys.command() == (.12, 0, .30)
    assert command_for_keys('AD', speeds) == (0, 0, 0)
    assert sequence_command(15, ['W', 'E'], speeds) == ((0, 0, -.30), 'E')
    for invalid in [(-.12, .08, .3), (.12, .08, float('nan')), (.12, .08)]:
        with pytest.raises(ValueError):
            command_for_keys('STOP', invalid)


def test_distinct_training_commands_keep_zero_axes_and_sample_signed_speed_bands():
    import torch
    from wbc_base.omni import DISTINCT_SPEED_BANDS, distinct_commands
    value = torch.tensor([[1., 0., -1.], [-1., 1., 0.], [0., 0., 0.]]).repeat(1024, 1)
    sampled = distinct_commands(value)
    assert torch.equal(sampled.sign(), value.sign())
    for axis, (low, high) in enumerate(DISTINCT_SPEED_BANDS):
        moving = sampled[:, axis][value[:, axis] != 0].abs()
        assert (moving >= low).all() and (moving <= high).all()


def test_keyboard_ramp_reaches_speed_without_jumps_and_stops_without_overshoot():
    from wbc_base.omni import ramp_command
    speeds = (.12, .08, .30)
    value = (0., 0., 0.)
    for _ in range(20):
        next_value = ramp_command(value, speeds, speeds, .02, .4)
        assert all(abs(b-a) <= speed*.05+1e-9 for a,b,speed in zip(value,next_value,speeds))
        value = next_value
    assert value == pytest.approx(speeds)
    for _ in range(40):
        value = ramp_command(value, tuple(-v for v in speeds), speeds, .02, .4)
    assert value == pytest.approx(tuple(-v for v in speeds))
    for _ in range(21):
        value = ramp_command(value, (0., 0., 0.), speeds, .02, .4)
    assert value == (0., 0., 0.)
    assert ramp_command(value, speeds, speeds, .02, 0) == speeds
    for invalid in [-.1, float('nan')]:
        with pytest.raises(ValueError):
            ramp_command(value, speeds, speeds, .02, invalid)
