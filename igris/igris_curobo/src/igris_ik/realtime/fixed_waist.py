"""Adapter exposing bounded arm-only IK through the upper-body worker API."""

from __future__ import annotations

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import UpperBodyTargets
from igris_ik.hand_ik import BimanualIK
from igris_ik.result import IKDiagnostics, SolveResult


class FixedWaistUpperBodyAdapter:
    """Ignore torso targets while retaining upper-body result diagnostics."""

    def __init__(self, ik: BimanualIK) -> None:
        if not isinstance(ik, BimanualIK):
            raise ValueError("ik must be a BimanualIK")
        self.ik = ik
        self._default = ik.default_configuration()

    def default_configuration(self) -> RobotConfiguration:
        return self._default

    def reset(self, configuration: RobotConfiguration) -> None:
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        self.ik.reset(configuration)
        self._default = configuration

    def forward(self, configuration: RobotConfiguration) -> UpperBodyTargets:
        return self.ik.forward_upper_body(configuration)

    def warmup(self, configuration: RobotConfiguration) -> None:
        self.reset(configuration)
        targets = self.forward(configuration)
        self.solve(configuration, targets)

    def solve(
        self,
        configuration: RobotConfiguration,
        targets: UpperBodyTargets,
    ) -> SolveResult:
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if not isinstance(targets, UpperBodyTargets):
            raise ValueError("targets must be UpperBodyTargets")
        result = self.ik.solve(configuration, targets.left, targets.right)
        diagnostics = result.diagnostics
        if diagnostics is None:
            raise RuntimeError("bimanual solver returned no diagnostics")
        return SolveResult(
            configuration=result.configuration,
            success=result.success,
            collision_free=result.collision_free,
            reasons=result.reasons,
            diagnostics=IKDiagnostics(
                solve_time_s=diagnostics.solve_time_s,
                left_position_error_m=diagnostics.left_position_error_m,
                right_position_error_m=diagnostics.right_position_error_m,
                left_orientation_error_rad=diagnostics.left_orientation_error_rad,
                right_orientation_error_rad=diagnostics.right_orientation_error_rad,
                head_orientation_error_rad=0.0,
                used_global=diagnostics.used_global,
            ),
        )
