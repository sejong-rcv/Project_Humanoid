"""Contact preload is not an IK branch jump; retain the separate tracking gate."""
import threading
from types import SimpleNamespace
import numpy as np
from igris_ik.configuration import RobotConfiguration
from igris_ik.gui.robot_monitor import RobotMonitor
from igris_ik.realtime.robot_control import ControlConfig


def test_contact_branch_continuity_uses_last_target_only_while_following():
    monitor=RobotMonitor.__new__(RobotMonitor)
    monitor.branch_guard_rad=.5;monitor.control=ControlConfig();monitor._lock=threading.Lock()
    monitor.controller=SimpleNamespace(mode='FOLLOWING');monitor._ik_ok=True
    measured=RobotConfiguration.from_sdk(np.zeros(31));previous=np.zeros(31);previous[15]=.4
    monitor._ik_configuration=RobotConfiguration.from_sdk(previous)
    def result(value):
        q=np.zeros(31);q[15]=value;return SimpleNamespace(q_sdk=q)
    assert monitor._on_branch(result(.6),measured)
    assert not monitor._on_branch(result(1.),measured)
    monitor.controller.mode='ARMED'
    assert not monitor._on_branch(result(.6),measured)
    assert monitor.control.max_track_error_rad==.5
