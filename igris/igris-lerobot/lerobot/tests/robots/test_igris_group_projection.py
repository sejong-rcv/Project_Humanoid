"""Offline endpoint conditioning, including the recorded Bucheon stall."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot.robots.igris_c.act_direct import InterpolatedTarget
from lerobot.robots.igris_c.core_safe_set import SafeSetPolygon


def recorded_target():
    record = json.loads(
        (Path(__file__).parents[1] / "fixtures/igris/bucheon_325_boundary.json").read_text()
    )
    contract = SimpleNamespace(owned=(0, 1, 2, *range(15, 29)), fps=15)
    cfg = dict(boundary_policy="project", start_tolerance=1.0, max_action_step=1.5,
               max_tracking_error=.3, interpolation_delay=.8, endpoint_velocity="zero",
               max_velocity=.5, max_acceleration=1., max_jerk=100.)
    target = InterpolatedTarget(np.array(record["q"]), contract, contract.owned,
                                (np.array(record["lower"]), np.array(record["upper"])), cfg)
    return target, np.array(record["requested"])


class GroupProjection(unittest.TestCase):
    def test_recorded_elbow_boundary_does_not_cancel_requested_waist_turn(self):
        target, requested = recorded_target()
        goal, _ = target._prepare_goal(requested)
        self.assertEqual(goal[0], -0.04237091541290283)
        self.assertEqual(goal[25], -1.98)
        unchanged = [i for i in range(31) if i != 25]
        np.testing.assert_array_equal(goal[unchanged], requested[unchanged])
        target._positions(goal, projection=True)

    def diamond_target(self, axes=(0, 1, 2)):
        target, _ = recorded_target()
        target.initial = target.q = np.zeros(31)
        target.axes = list(axes)
        target.lower, target.upper = np.full(31, -1.), np.full(31, 1.)
        polygon = SafeSetPolygon("waist", "waist", "joint", 1, 2,
                                 ((0., -1.), (1., 0.), (0., 1.), (-1., 0.)), "test", 0.)
        target.polygons = target.projection_polygons = [polygon]
        target.cfg = target.cfg | {"max_projection_correction_rad": 1.}
        return target

    def test_nearest_coupled_correction_preserves_independent_axis(self):
        target = self.diamond_target()
        requested = np.zeros(31)
        requested[:3] = [.4, .8, .5]
        goal, _ = target._prepare_goal(requested)
        self.assertEqual(goal[0], .4)
        np.testing.assert_allclose(goal[1:3], [.65, .35], atol=1e-8)
        target._positions(goal, projection=True)

    def test_coupled_projection_intersects_scalar_box(self):
        target = self.diamond_target()
        target.upper[1] = .6
        requested = np.zeros(31)
        requested[1:3] = [.95, .6]
        goal, _ = target._prepare_goal(requested)
        np.testing.assert_allclose(goal[1:3], [.599999, .400001], atol=1e-8)
        target._positions(goal, projection=True)

    def test_partial_coupled_group_keeps_unowned_coordinate_fixed(self):
        target = self.diamond_target(axes=(0, 1))
        target.initial[2] = .4
        requested = target.initial.copy()
        requested[:2] = [.4, .9]
        goal, _ = target._prepare_goal(requested)
        self.assertEqual(goal[0], .4)
        self.assertEqual(goal[2], .4)
        self.assertAlmostEqual(goal[1], .6, places=8)
        target._positions(goal, projection=True)

    def test_actual_stop_value_is_projected_with_warning_and_waist_kept(self):
        target, requested = recorded_target()
        requested[25] = -2.010964
        target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
        self.assertEqual(target.goal[25], -1.98)
        self.assertEqual(target.goal[0], requested[0])
        self.assertEqual(target.seq, 0)
        warning = target.correction_warnings[0]
        self.assertEqual(warning['axis'], 25)
        self.assertEqual(warning['requested'], requested[25])
        self.assertEqual(warning['corrected'], -1.98)
        self.assertAlmostEqual(warning['correction_rad'], .030964)
        self.assertAlmostEqual(warning['threshold_rad'], .03)
        self.assertEqual(target.diagnostics()['correction_warnings'], target.correction_warnings)

    def test_correction_diagnostics_identify_elbow_not_waist(self):
        target, requested = recorded_target()
        target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
        diagnostics = target.diagnostics()
        self.assertTrue(diagnostics["target_projected"])
        self.assertEqual(diagnostics["correction_axes"], [25])
        self.assertAlmostEqual(diagnostics["max_correction_rad"], .021143693923950213)
        self.assertEqual(diagnostics["projection_mode"], "axis_group_minimum")

    def test_previous_stop_value_also_warns_without_rejecting(self):
        target, requested = recorded_target()
        requested[25] = -2.010500
        target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
        self.assertEqual(target.goal[25], -1.98)
        self.assertAlmostEqual(target.correction_warnings[0]['correction_rad'], .030500)

    def test_each_elbow_backs_off_only_on_lower_projection_margin_violation(self):
        for axis in (18, 25):
            for requested_elbow, expected in (
                (-2., -1.98), (-2.004, -1.98), (-1.9999995, -1.98),
                (-1.995, -1.995), (-1.9999985, -1.9999985),
            ):
                with self.subTest(axis=axis, requested=requested_elbow):
                    target, _ = recorded_target()
                    requested = target.q.copy()
                    requested[[18, 25]] = -1.9
                    requested[axis] = requested_elbow
                    requested[0] = -.1
                    goal, _ = target._prepare_goal(requested)
                    self.assertEqual(goal[axis], expected)
                    other_axes = [i for i in range(31) if i != axis]
                    np.testing.assert_array_equal(goal[other_axes], requested[other_axes])
                    target._positions(goal, projection=True)

    def test_both_elbows_back_off_without_changing_any_other_axis(self):
        target, requested = recorded_target()
        requested[[18, 25]] = -2.004
        goal, _ = target._prepare_goal(requested)
        np.testing.assert_array_equal(goal[[18, 25]], [-1.98, -1.98])
        other_axes = [i for i in range(31) if i not in (18, 25)]
        np.testing.assert_array_equal(goal[other_axes], requested[other_axes])

    def test_lower_backoff_above_warning_threshold_still_projects(self):
        for axis in (18, 25):
            with self.subTest(axis=axis):
                target, requested = recorded_target()
                requested[axis] = -2.0101
                target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
                self.assertEqual(target.goal[axis], -1.98)
                self.assertEqual([w['axis'] for w in target.correction_warnings], [axis])

    def test_backoff_adds_to_custom_warning_threshold(self):
        for maximum, overshoot, warns in ((.005, .004, False), (.005, .0051, True),
                                          (.015, .014, False), (.015, .0151, True)):
            with self.subTest(maximum=maximum, overshoot=overshoot):
                target, requested = recorded_target()
                target.cfg = target.cfg | {"max_projection_correction_rad": maximum}
                requested[25] = -2. - overshoot
                target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
                self.assertEqual(target.goal[25], -1.98)
                self.assertEqual(bool(target.correction_warnings), warns)
                if warns:
                    self.assertAlmostEqual(target.correction_warnings[0]['threshold_rad'], maximum+.02)

    def test_allowed_elbow_correction_does_not_mask_other_axis_warning(self):
        for axis, request in ((18, .0101), (25, .0101), (26, -1.581)):
            with self.subTest(axis=axis):
                target, requested = recorded_target()
                target.cfg['start_tolerance'] = 3.
                requested[25 if axis != 25 else 18] = -2.004
                requested[axis] = request
                target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
                self.assertEqual([w['axis'] for w in target.correction_warnings], [axis])
                self.assertEqual(target.correction_warnings[0]['threshold_rad'], .01)
                target._positions(target.goal, projection=True)

    def test_all_exceeded_axes_warn_and_next_normal_goal_clears_warnings(self):
        target, requested = recorded_target()
        requested[[18,25]] = -2.02
        target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
        self.assertEqual([w['axis'] for w in target.correction_warnings], [18,25])
        target.submit(1, 1.07, 1.07, target.goal[target.axes], target.q, 1.07)
        self.assertEqual(target.correction_warnings, [])

    def test_failed_step_keeps_last_accepted_warning_and_goal(self):
        target, requested = recorded_target()
        requested[25] = -2.010964
        target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
        goal, warnings = target.goal.copy(), list(target.correction_warnings)
        target.cfg['max_action_step'] = .01
        requested[0] += .1
        with self.assertRaisesRegex(ValueError, 'max_action_step'):
            target.submit(1, 1.07, 1.07, requested[target.axes], target.q, 1.07)
        self.assertEqual(target.seq, 0)
        np.testing.assert_array_equal(target.goal, goal)
        self.assertEqual(target.correction_warnings, warnings)

    def test_warning_does_not_hide_first_frame_mismatch_or_nonfinite_action(self):
        target, requested = recorded_target()
        requested[25] = -2.010964
        target.cfg['start_tolerance'] = .01
        with self.assertRaisesRegex(ValueError, 'start mismatch'):
            target.submit(0, 1., 1., requested[target.axes], target.q, 1.)
        self.assertEqual(target.seq, -1)
        self.assertEqual(target.correction_warnings, [])
        for value in (float('nan'),float('inf')):
            requested[25] = value
            with self.assertRaisesRegex(ValueError, 'invalid unnormalized'):
                target.submit(0, 1., 1., requested[target.axes], target.q, 1.)

    def test_over_threshold_request_reaches_corrected_goal_at_100hz(self):
        target, requested = recorded_target()
        target.cfg.update(velocity_limit_gate=False,acceleration_limit_gate=False,jerk_limit_gate=False)
        requested[25] = -2.010964
        seq = 0
        for tick in range(150):
            now = 10. + tick*.01
            if now+1e-9 >= 10.+seq/15.:
                target.submit(seq,now,now,requested[target.axes],target.q,now)
                seq += 1
            command = target.sample(now,target.q)
            target._positions(command)
        self.assertAlmostEqual(command[25], -1.98, places=7)
        self.assertAlmostEqual(command[0], requested[0], places=7)
        self.assertEqual(target.replan_rejections, 0)
        self.assertTrue(target.correction_warnings)

    def test_unowned_elbow_is_never_backed_off(self):
        target, requested = recorded_target()
        target.axes.remove(18)
        requested[18] = -2.004
        goal, _ = target._prepare_goal(requested)
        self.assertEqual(goal[18], -2.004)
        self.assertEqual(goal[25], -1.98)

    def test_reject_mode_still_rejects_small_scalar_violation(self):
        target, requested = recorded_target()
        target.cfg = target.cfg | {"boundary_policy": "reject"}
        self.assertEqual(target.diagnostics()["projection_mode"], "reject")
        with self.assertRaisesRegex(ValueError, "joint limits"):
            target._prepare_goal(requested)

    def test_feasible_point_is_unchanged_by_polygon_projection(self):
        target = self.diamond_target()
        point = np.array([.1, .2])
        result = target.polygons[0].project(point, [-.9, -.9], [.9, .9])
        np.testing.assert_array_equal(result, point)

    def test_polygon_projection_rejects_infeasible_fixed_axis(self):
        target = self.diamond_target()
        with self.assertRaisesRegex(ValueError, "no feasible point"):
            target.polygons[0].project([0., 2.], [-.9, -.9], [.9, .9], movable=(True, False))
