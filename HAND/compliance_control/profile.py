from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ComplianceProfile:
    """User-facing bundle for normal single-gripper operation."""

    controller_config: Path
    torque_calibration: Path
    baseline: Path
    duration_s: float = 90.0
    compliance_duration_s: float = 60.0
    maximum_travel_counts: int = 500
    external_torque_limit_Nm: float = 0.20
    current_limit_A: float = 0.12
    pwm_limit_raw: int = 90
    goal_pwm_raw: int = 80
    temperature_limit_C: float = 40.0
    output: Path = Path("hardware_logs/compliance.csv")
    overwrite: bool = True

    @classmethod
    def load(cls, path: str | Path) -> "ComplianceProfile":
        profile_path = Path(path)
        with profile_path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        base = profile_path.parent

        def resolve(value: str) -> Path:
            candidate = Path(value)
            return candidate if candidate.is_absolute() else (base / candidate)

        profile = cls(
            controller_config=resolve(data["controller_config"]),
            torque_calibration=resolve(data["torque_calibration"]),
            baseline=resolve(data["baseline"]),
            duration_s=float(data.get("duration_s", 90.0)),
            compliance_duration_s=float(
                data.get("compliance_duration_s", 60.0)
            ),
            maximum_travel_counts=int(data.get("maximum_travel_counts", 500)),
            external_torque_limit_Nm=float(
                data.get("external_torque_limit_Nm", 0.20)
            ),
            current_limit_A=float(data.get("current_limit_A", 0.12)),
            pwm_limit_raw=int(data.get("pwm_limit_raw", 90)),
            goal_pwm_raw=int(data.get("goal_pwm_raw", 80)),
            temperature_limit_C=float(
                data.get("temperature_limit_C", 40.0)
            ),
            output=resolve(
                data.get("output", "../hardware_logs/compliance.csv")
            ),
            overwrite=bool(data.get("overwrite", True)),
        )
        profile.validate()
        return profile

    def validate(self) -> None:
        if not 2.0 <= self.duration_s <= 90.0:
            raise ValueError("profile duration_s must be between 2 and 90")
        if not 0.5 <= self.compliance_duration_s <= 60.0:
            raise ValueError(
                "profile compliance_duration_s must be between 0.5 and 60"
            )
        if self.duration_s <= self.compliance_duration_s:
            raise ValueError(
                "profile duration_s must leave time for contact approach"
            )
        if not 20 <= self.maximum_travel_counts <= 500:
            raise ValueError(
                "profile maximum_travel_counts must be between 20 and 500"
            )
        if not 0.05 <= self.external_torque_limit_Nm <= 0.80:
            raise ValueError(
                "profile external_torque_limit_Nm must be between 0.05 and 0.50"
            )
        if self.current_limit_A <= 0:
            raise ValueError("profile current_limit_A must be positive")
        if self.pwm_limit_raw < 1:
            raise ValueError("profile pwm_limit_raw must be positive")
        if not 1 <= self.goal_pwm_raw <= self.pwm_limit_raw:
            raise ValueError(
                "profile goal_pwm_raw must be positive and no greater than "
                "pwm_limit_raw"
            )
        if self.temperature_limit_C <= 0:
            raise ValueError("profile temperature_limit_C must be positive")
