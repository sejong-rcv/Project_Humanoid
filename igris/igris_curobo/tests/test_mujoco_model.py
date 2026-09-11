from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from igris_ik.sim import build_fixed_hand_model, load_fixed_hand_model


class MujocoModelTest(unittest.TestCase):
    def test_build_is_deterministic_and_loaded_model_has_31_axes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = build_fixed_hand_model(Path(directory) / "first.xml")
            second = build_fixed_hand_model(Path(directory) / "second.xml")
            self.assertEqual(first.read_bytes(), second.read_bytes())

        bundle = load_fixed_hand_model()
        self.assertEqual(
            (bundle.model.nq, bundle.model.nv, bundle.model.nu), (31, 31, 31)
        )
        self.assertEqual(len(bundle.qpos_addresses), 31)
        self.assertEqual(len(bundle.dof_addresses), 31)
        self.assertEqual(len(bundle.actuator_ids), 31)


if __name__ == "__main__":
    unittest.main()
