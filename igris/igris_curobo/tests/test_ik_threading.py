"""UpperBodyIK serialises its cuRobo calls (no GPU needed: the model is faked)."""
from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from igris_ik.assets import load_default_pose
from igris_ik.ik import UpperBodyIK

_POSE = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))


class _SlowModel:
    """Stand-in for RobotModel whose forward() is slow enough for a race to be visible."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def forward(self, q_active):
        self.events.append("enter")
        time.sleep(0.01)
        self.events.append("exit")
        return {name: _POSE for name in ("end_effector_left", "end_effector_right", "head", "torso")}


class _PassThroughJointMap:
    def sdk_to_active(self, q_sdk):
        return np.asarray(q_sdk)


class ForwardIsSerialisedTest(unittest.TestCase):
    def test_failed_global_warmup_still_compiles_local(self) -> None:
        ik = object.__new__(UpperBodyIK)
        ik._lock = threading.RLock()
        ik.model = _SlowModel()
        ik.model.device_cfg = SimpleNamespace(device="cpu")
        ik.joint_map = _PassThroughJointMap()
        calls = []
        # A failed global solve leaves _prev_solution unset.
        ik.solve = lambda *args: calls.append(ik._prev_solution is not None)
        ik.warmup(load_default_pose())
        self.assertEqual(calls, [False, True])
        self.assertIsNone(ik._prev_solution)

    def test_two_threads_never_overlap_in_the_model(self) -> None:
        # The benchmark hands one solver to the tracker thread (forward) and to the IK worker
        # (solve); both walk cuRobo's preallocated FK buffers, so they must not interleave.
        ik = object.__new__(UpperBodyIK)
        ik._lock = threading.RLock()
        ik.model = _SlowModel()
        ik.joint_map = _PassThroughJointMap()
        q0 = load_default_pose()

        threads = [threading.Thread(target=ik.forward, args=(q0,)) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(ik.model.events, ["enter", "exit", "enter", "exit"])


if __name__ == "__main__":
    unittest.main()
