"""Composition layer for TOW3, igris-pyroki, igris-core and rcv-hand."""

from importlib import import_module


def __getattr__(name):
    # Recording/replay needs NumPy and core, not the QP/JAX runtime or TOW3.
    modules = {
        'ObjectTeleopController': '.controller', 'TeleopState': '.controller',
        'CoreArmLimits': '.core_limits', 'Tow3ObjectCommandAdapter': '.tow3_adapter',
    }
    if name not in modules:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "CoreArmLimits",
    "ObjectTeleopController",
    "TeleopState",
    "Tow3ObjectCommandAdapter",
]
