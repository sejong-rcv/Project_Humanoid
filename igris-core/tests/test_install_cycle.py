import unittest
import numpy as np
from igris_capture_control.install_cycle import check_action


class InstallCycleTests(unittest.TestCase):
    def test_home_is_blocked_with_board_attached(self):
        with self.assertRaises(ValueError):
            check_action('MOVE_HOME', True, np.zeros(31), np.zeros(31), np.zeros(31))

    def test_install_requires_settled_install_pose(self):
        for q,dq in [(np.ones(31)*.02,np.zeros(31)),(np.zeros(31),np.ones(31)*.03)]:
            with self.assertRaises(ValueError):
                check_action('ATTACH',False,q,np.zeros(31),dq)

    def test_remove_requires_board_and_settled_install_pose(self):
        with self.assertRaises(ValueError):
            check_action('DETACH',False,np.zeros(31),np.zeros(31),np.zeros(31))
        check_action('DETACH',True,np.zeros(31),np.zeros(31),np.zeros(31))

    def test_attach_then_home_without_board_allowed(self):
        check_action('ATTACH',False,np.zeros(31),np.zeros(31),np.zeros(31))
        check_action('MOVE_HOME',False,np.zeros(31),np.zeros(31),np.zeros(31))
