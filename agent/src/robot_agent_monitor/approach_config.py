"""Immutable demo-only configuration for visual approach monitoring."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ApproachConfig:
    version: str = "approach-demo-v0"
    demo_only: bool = True
    freshness_limit_s: float = 0.20
    maximum_camera_skew_s: float = 0.05
    maximum_center_error_u: float = 0.05
    maximum_center_error_v: float = 0.05
    maximum_scale_error: float = 0.08
    maximum_rotation_error_rad: float = 0.10
    maximum_perspective_error: float = 0.08
    approach_ready_dwell_s: float = 0.40
    settle_dwell_s: float = 0.30
    vla_stop_timeout_s: float = 2.00

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


APPROACH_DEMO_CONFIG = ApproachConfig()
