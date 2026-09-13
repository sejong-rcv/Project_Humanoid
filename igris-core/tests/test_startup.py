import unittest
from dataclasses import replace

from igris_capture_control.startup import Feedback, Phase, Startup, StartupError


class Clock:
    value = 10.0
    def __call__(self):
        return self.value


class Services:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail
    def call(self, action):
        self.calls.append(action)
        if action == self.fail:
            raise RuntimeError('service timeout')


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.services = Services()
        self.control = Startup(self.services, [0.] * 31, clock=self.clock,
                               expected_environment='ROBOT_ENV_SIM')

    def feedback(self, mode='ROBOT_STATE_IDLE', q=0., dq=0.):
        return Feedback(self.clock(), self.clock(), (q,) * 31, (dq,) * 31,
                        mode, 'ROBOT_ENV_SIM')

    def step(self, mode='ROBOT_STATE_IDLE', q=0., dq=0., dt=.05):
        self.clock.value += dt
        return self.control.tick(self.feedback(mode, q, dq))

    def reach_home_wait(self):
        self.control.begin(self.feedback())
        self.step()
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HIGH_LEVEL'])
        self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HIGH_LEVEL', 'HOME'])

    def reach_low_wait(self):
        self.reach_home_wait()
        for _ in range(22):
            self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.assertEqual(self.control.phase, Phase.WAIT_LOW)

    def test_order_and_post_ack_feedback(self):
        old = self.feedback()
        self.control.begin(old)
        self.control.tick(old)
        self.assertEqual(self.services.calls, ['TORQUE_ON'])
        self.step()
        self.assertEqual(self.control.phase, Phase.WAIT_HIGH)
        self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.assertEqual(self.control.phase, Phase.WAIT_HOME)
        for _ in range(22):
            self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HIGH_LEVEL', 'HOME', 'LOW_LEVEL'])
        self.step('ROBOT_STATE_LOW')
        self.control.require_low_level(self.feedback('ROBOT_STATE_LOW'))
        self.assertEqual(self.control.phase, Phase.LOW_CONFIRMED)

    def test_service_failure_locks_out_next_commands(self):
        self.services.fail = 'HOME'
        self.control.begin(self.feedback())
        self.step()
        with self.assertRaises(StartupError):
            self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.assertEqual(self.control.phase, Phase.FAULT)
        with self.assertRaises(StartupError):
            self.step()
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HIGH_LEVEL', 'HOME'])

    def test_home_ack_does_not_mean_home_arrived(self):
        self.reach_home_wait()
        for _ in range(30):
            self.step('ROBOT_STATE_HIGH_MOTION_STANDBY', q=.2)
        self.assertEqual(self.control.phase, Phase.WAIT_HOME)
        self.assertEqual(len(self.services.calls), 3)

    def test_home_motion_resets_settling_window(self):
        self.reach_home_wait()
        for _ in range(15):
            self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.step('ROBOT_STATE_HIGH_MOTION_STANDBY', dq=.3)
        for _ in range(15):
            self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.assertEqual(self.control.phase, Phase.WAIT_HOME)

    def test_stale_feedback_blocks_before_torque(self):
        with self.assertRaises(StartupError):
            self.control.begin(replace(self.feedback(), low_received_s=1.))
        self.assertEqual(self.services.calls, [])

    def test_nonfinite_feedback_blocks_before_torque(self):
        with self.assertRaises(StartupError):
            self.control.begin(self.feedback(q=float('nan')))
        self.assertEqual(self.services.calls, [])

    def test_real_sim_mismatch_blocks_before_torque(self):
        with self.assertRaises(StartupError):
            self.control.begin(replace(self.feedback(), environment='ROBOT_ENV_REAL'))
        self.assertEqual(self.services.calls, [])

    def test_active_initial_state_is_rejected(self):
        with self.assertRaises(StartupError):
            self.control.begin(self.feedback('ROBOT_STATE_LOW'))
        self.assertEqual(self.services.calls, [])

    def test_stopped_home_does_not_advance(self):
        self.reach_home_wait()
        with self.assertRaises(StartupError):
            self.step('ROBOT_STATE_STOP')
        self.assertEqual(len(self.services.calls), 3)

    def test_home_timeout(self):
        self.reach_home_wait()
        self.clock.value += 61.
        with self.assertRaises(StartupError):
            self.control.tick(self.feedback('ROBOT_STATE_HIGH_MOTION_ACTIVE'))
        self.assertEqual(len(self.services.calls), 3)

    def test_high_level_ack_alone_cannot_trigger_home(self):
        self.control.begin(self.feedback())
        self.step()
        for _ in range(20):
            self.step('ROBOT_STATE_IDLE')
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HIGH_LEVEL'])

    def test_existing_high_standby_does_not_need_mode_switch(self):
        self.control.begin(self.feedback('ROBOT_STATE_HIGH_MOTION_STANDBY'))
        self.step('ROBOT_STATE_HIGH_MOTION_STANDBY')
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HOME'])

    def test_stop_does_not_attempt_blocked_mode_switch(self):
        self.control.begin(self.feedback('ROBOT_STATE_STOP'))
        self.step('ROBOT_STATE_STOP')
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HOME'])

    def test_high_level_failure_cannot_send_home(self):
        self.services.fail = 'HIGH_LEVEL'
        self.control.begin(self.feedback())
        with self.assertRaises(StartupError):
            self.step()
        self.assertEqual(self.services.calls, ['TORQUE_ON', 'HIGH_LEVEL'])

    def test_low_confirmation_required_and_revoked_if_stale(self):
        self.reach_low_wait()
        self.step('ROBOT_STATE_LOW')
        old = self.feedback('ROBOT_STATE_LOW')
        self.clock.value += 1.
        with self.assertRaises(StartupError):
            self.control.require_low_level(old)
        self.assertEqual(self.control.phase, Phase.FAULT)

    def test_no_implicit_restart(self):
        self.control.begin(self.feedback())
        with self.assertRaises(StartupError):
            self.control.begin(self.feedback())
        self.assertEqual(self.services.calls, ['TORQUE_ON'])

    def test_reference_requires_31_finite_values(self):
        for values in ([0.] * 30, [float('nan')] * 31):
            with self.assertRaises(ValueError):
                Startup(self.services, values)

    def test_unknown_home_requires_active_then_standby_and_captures_measured_pose(self):
        self.control = Startup(self.services, None, clock=self.clock,
                               expected_environment='ROBOT_ENV_SIM')
        self.reach_home_wait()
        for _ in range(25):
            self.step('ROBOT_STATE_HIGH_MOTION_STANDBY', q=.123)
        self.assertEqual(self.control.phase, Phase.WAIT_HOME)
        active_at = self.clock.value + .01
        for _ in range(23):
            self.clock.value += .05
            self.control.tick(replace(self.feedback('ROBOT_STATE_HIGH_MOTION_STANDBY', q=.123),
                                      last_motion_active_s=active_at))
        self.assertEqual(self.control.phase, Phase.WAIT_LOW)
        self.assertEqual(self.control.home_q_measured, (.123,) * 31)

    def test_unknown_home_does_not_accept_slow_drift_with_zero_reported_velocity(self):
        self.control = Startup(self.services, None, clock=self.clock,
                               expected_environment='ROBOT_ENV_SIM')
        self.reach_home_wait()
        active_at = self.clock.value + .01
        for i in range(40):
            self.clock.value += .05
            self.control.tick(replace(self.feedback('ROBOT_STATE_HIGH_MOTION_STANDBY', q=i * .001),
                                      last_motion_active_s=active_at))
        self.assertEqual(self.control.phase, Phase.WAIT_HOME)


if __name__ == '__main__':
    unittest.main()
