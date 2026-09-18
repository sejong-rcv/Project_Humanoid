"""Robot-frame WASD/QE commands shared by interactive play and recorded evaluation."""

from math import isfinite

DEFAULT_SPEEDS = (.06, .04, .20)
DISTINCT_SPEED_BANDS = ((.08, .18), (.05, .10), (.20, .40))
KEYS = {'W': (1, 0, 0), 'S': (-1, 0, 0),
        'A': (0, 1, 0), 'D': (0, -1, 0),
        'Q': (0, 0, 1), 'E': (0, 0, -1)}


def command_for_keys(keys, speeds=DEFAULT_SPEEDS):
    if len(speeds) != 3 or not all(isfinite(v) and v > 0 for v in speeds):
        raise ValueError('Command speeds must be three finite positive values: vx, vy, wz')
    keys = keys.upper() if isinstance(keys, str) else ''.join(keys).upper()
    if keys in ('', 'STOP'):
        return (0., 0., 0.)
    if set(keys) - KEYS.keys():
        raise ValueError(f'Expected WASD/QE or STOP, got {keys!r}')
    return tuple(speeds[axis] * sum(KEYS[key][axis] for key in set(keys)) for axis in range(3))


def distinct_commands(value):
    """Preserve zero axes and signs; separate v5 motion commands from standing."""
    import torch
    bands = value.new_tensor(DISTINCT_SPEED_BANDS)
    return value.sign() * (bands[:, 0] + (bands[:, 1]-bands[:, 0])*torch.rand_like(value))


def ramp_command(current, target, speeds, dt, ramp_s):
    """Limit each command-axis rate; one full preset change takes ramp_s seconds."""
    if not isfinite(ramp_s) or ramp_s < 0:
        raise ValueError('Command ramp must be finite and nonnegative')
    if ramp_s == 0:
        return tuple(target)
    return tuple(now + max(-speed*dt/ramp_s, min(speed*dt/ramp_s, goal-now))
                 for now, goal, speed in zip(current, target, speeds))


class KeyCommand:
    """Pressed-key set: auto-repeat is idempotent; release never reverses a command."""
    def __init__(self, speeds=DEFAULT_SPEEDS):
        command_for_keys('STOP', speeds)
        self.speeds = tuple(speeds)
        self.pressed = set()

    def update(self, key, pressed):
        if key == 'SPACE' and pressed:
            self.pressed.clear()
        elif key in KEYS:
            if pressed:
                self.pressed.add(key)
            else:
                self.pressed.discard(key)

    def command(self):
        return command_for_keys(self.pressed, self.speeds)


def sequence_command(t, keys, speeds=DEFAULT_SPEEDS):
    """5 s initial stand, then 8 s per key combination and 2 s stop between."""
    index = int((t - 5) // 10)
    if t < 5 or index >= len(keys) or (t - 5) % 10 >= 8:
        return (0., 0., 0.), 'STOP'
    return command_for_keys(keys[index], speeds), keys[index]
