"""Adapter exposing bounded arm-only IK through the upper-body worker API."""

from __future__ import annotations

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import UpperBodyPoses
from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult
from igris_pyroki.solver_interfaces import RealtimeBimanualSolver as RealtimeBimanualIK


class FixedWaistUpperBodyAdapter:
    """Ignore torso targets while retaining upper-body result diagnostics."""

    def __init__(self, ik: RealtimeBimanualIK) -> None:
        if not isinstance(ik, RealtimeBimanualIK):
            raise ValueError("ik must be a RealtimeBimanualIK")
        self.ik = ik
        self._default = ik.default_configuration()

    def default_configuration(self) -> RobotConfiguration:
        return self._default

    def reset(self, configuration: RobotConfiguration) -> None:
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        self.ik.reset(configuration)
        self._default = configuration

    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses:
        return self.ik.forward_upper_body(configuration)

    def warmup(self, configuration: RobotConfiguration) -> None:
        self.reset(configuration)
        targets = self.forward(configuration)
        self.solve(configuration, targets)

    def solve(
        self,
        configuration: RobotConfiguration,
        targets: UpperBodyPoses,
    ) -> UpperBodyIKResult:
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if not isinstance(targets, UpperBodyPoses):
            raise ValueError("targets must be UpperBodyPoses")
        result = self.ik.solve(configuration, targets.left, targets.right)
        diagnostics = result.diagnostics
        if diagnostics is None:
            raise RuntimeError("bimanual solver returned no diagnostics")
        return UpperBodyIKResult(
            configuration=result.configuration,
            success=result.success,
            collision_free=result.collision_free,
            reasons=result.reasons,
            diagnostics=UpperBodyDiagnostics(
                solve_time_s=diagnostics.solve_time_s,
                torso_position_error_m=0.0,
                torso_orientation_error_rad=0.0,
                left_position_error_m=diagnostics.left_position_error_m,
                right_position_error_m=diagnostics.right_position_error_m,
                left_orientation_error_rad=diagnostics.left_orientation_error_rad,
                right_orientation_error_rad=diagnostics.right_orientation_error_rad,
                min_collision_distance_m=diagnostics.min_collision_distance_m,
            ),
        )
