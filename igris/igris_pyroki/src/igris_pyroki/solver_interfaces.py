"""Backend-neutral solver families used by the existing pipeline type gates.

Registration preserves the wrist/full-arm distinctions without importing JAX.
Each backend remains responsible for its numeric input and joint-ownership checks.
"""
from abc import ABC


class BimanualSolver(ABC):
    pass


class RealtimeBimanualSolver(BimanualSolver):
    pass


class WristOrientationSolver(BimanualSolver):
    pass


class WristAxisAlignmentSolver(WristOrientationSolver):
    pass
