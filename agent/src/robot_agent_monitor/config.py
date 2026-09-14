"""Immutable demo-only rule configuration."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    version: str = "demo-v0"
    demo_only: bool = True
    target_lift_m: float = 0.10
    lift_tolerance_m: float = 0.005
    hold_duration_s: float = 10.0
    sensor_stale_after_s: float = 0.50
    stall_window_s: float = 2.0
    minimum_height_progress_m: float = 0.005
    setdown_stability_s: float = 1.0
    settled_vertical_speed_mps: float = 0.01

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DEMO_CONFIG = MonitorConfig()
