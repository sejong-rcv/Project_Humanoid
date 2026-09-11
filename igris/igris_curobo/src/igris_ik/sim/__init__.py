"""Optional MuJoCo integration for the packaged IGRIS-C model."""

from igris_ik.sim.mujoco_model import (
    MujocoModelBundle,
    build_fixed_hand_model,
    load_fixed_hand_model,
)
from igris_ik.sim.gmr_replay import FixedPelvisGmrSimulator

__all__ = [
    "FixedPelvisGmrSimulator",
    "MujocoModelBundle",
    "build_fixed_hand_model",
    "load_fixed_hand_model",
]
