"""Hardware-free checks against the selected calibration executor directory."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.environ['CALIBRATION_EXECUTOR_ROOT'])
from calibration_executor import CalibrationExecutor, MemoryDriver
from calibration_web import WebExecutor

CONFIG = dict(joint_names=[f'j{i}' for i in range(31)],
              joint_limits=[[-2, 2]] * 31, kp=[5] * 31, kd=[.2] * 31)


class Driver(MemoryDriver):
    def __init__(self):
        super().__init__([.1] * 31)
        self.handoffs = 0
        self.requested = threading.Event()
        self.allow_ack = threading.Event()
        self.allow_ack.set()

    def handoff(self):
        self.handoffs += 1
        self.requested.set()
        if not self.allow_ack.wait(2):
            raise RuntimeError('test handoff timed out')
        super().handoff()
        self.mode = 'ROBOT_STATE_STOP'


class ImmediateHoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = 100.
        self.driver = Driver()
        self.core = CalibrationExecutor(self.driver, CONFIG, self.tmp.name, clock=lambda: self.now)
        self.web = WebExecutor.__new__(WebExecutor)
        self.web.core = self.core
        self.web.preparation_lock = threading.Lock()
        self.web.shutdown_stage = self.web.shutdown_error = ''
        q = [.1] * 31
        goal = list(q); goal[15] = .2
        plan = self.core.prepare(dict(candidate='test', joint_names=CONFIG['joint_names'],
            start_q=q, goal_q=goal, duration_s=6., passes_geometry_screen=True,
            min_board_clearance_m=.02, joint_limit_margin_rad=1.))
        self.core.execute(plan['plan_id'], True)

    def test_stop_requests_hold_before_any_more_lowcmd(self):
        self.web.stop()
        self.assertEqual(self.driver.handoffs, 1)
        self.assertEqual(self.core.phase, 'RELEASED')
        self.now += .01; self.core.tick()
        self.assertEqual(self.driver.sent, [])

    def test_pending_handoff_does_not_report_released_or_publish(self):
        self.driver.allow_ack.clear()
        errors = []
        def stop():
            try: self.web.stop()
            except Exception as exc: errors.append(exc)
        t = threading.Thread(target=stop)
        t.start()
        try:
            self.assertTrue(self.driver.requested.wait(.5))
            self.assertTrue(self.core.status()['releasing'])
            self.assertNotEqual(self.core.status()['phase'], 'RELEASED')
            self.now += .01; self.core.tick()
            self.assertEqual(self.driver.sent, [])
        finally:
            self.driver.allow_ack.set(); t.join(2)
        self.assertEqual(errors, [])

    def test_failed_hold_never_resumes_old_target_or_retries(self):
        self.driver.handoff_ok = False
        with self.assertRaises(RuntimeError): self.web.stop()
        self.assertEqual(self.core.phase, 'FAULT')
        for _ in range(5):
            self.now += .01; self.core.tick()
        self.assertEqual(self.driver.sent, [])
        self.assertEqual(self.driver.handoffs, 1)

    def test_heartbeat_expiry_requests_hold_without_goal_holding(self):
        self.now += 1.1
        self.core.tick()
        self.assertEqual(self.driver.handoffs, 1)
        self.assertEqual(self.core.phase, 'RELEASED')

    def test_settling_timeout_requests_hold_instead_of_persistent_lowcmd(self):
        # Simulate a stationary tracking residual below the execution fault limit.
        self.driver.publish = lambda q, kp, kd: self.driver.sent.append(list(q))
        for _ in range(802):
            self.now += .01; self.core.heartbeat(); self.core.tick()
        self.assertEqual(self.driver.handoffs, 1)
        self.assertEqual(self.core.phase, 'RELEASED')
        self.assertFalse(self.core.reached)

    def test_stale_feedback_fault_does_not_issue_blind_hold(self):
        self.driver.fresh = False
        self.now += .01; self.core.tick()
        self.assertEqual(self.core.phase, 'FAULT')
        self.assertEqual(self.driver.handoffs, 0)
        self.assertEqual(self.driver.sent, [])


if __name__ == '__main__':
    unittest.main()
