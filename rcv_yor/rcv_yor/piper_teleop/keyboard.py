"""Shared keyboard helpers for teleop scripts.

getch() reads one raw char; JOINT_KEYMAP maps keys to (joint_index, sign).
Extracted from the old piper_*_teleop.py so fk_teleop / ik_teleop reuse it.
"""
from __future__ import annotations

import sys
import termios
import tty


def getch() -> str:
    """Read a single character from stdin in raw mode."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return ch


# key -> (joint index 0..5, sign +/-1)
JOINT_KEYMAP: dict[str, tuple[int, int]] = {
    "u": (0, +1), "j": (0, -1),
    "i": (1, +1), "k": (1, -1),
    "o": (2, +1), "l": (2, -1),
    "y": (3, +1), "h": (3, -1),
    "t": (4, +1), "g": (4, -1),
    "r": (5, +1), "f": (5, -1),
}

JOINT_KEYS_HELP = (
    "  u/j i/k o/l y/h t/g r/f : joint 1..6 +/-\n"
    "  p : print state   0 : reset to home   ? : help   q : quit"
)
