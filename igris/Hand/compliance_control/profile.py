from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ProfileOptions:
    """Optional hardware features. Off by default for single-MCP bring-up."""

    thumb: bool = False
    bimanual: bool = False
    bimanual_balance: bool = False


@dataclass(frozen=True)
class JointProfile:
    """One independently calibrated 1-DoF compliance joint."""

    name: str
    hand: str
    role: str
    controller_config: Path
    torque_calibration: Path
    baseline: Path
    enabled: bool = True

    def validate(self) -> None:
        if self.hand not in ("left", "right"):
            raise ValueError(f"joint hand must be left or right, got {self.hand!r}")
        if self.role not in ("mcp", "thumb"):
            raise ValueError(f"joint role must be mcp or thumb, got {self.role!r}")
        if not self.name:
            raise ValueError("joint name must be non-empty")


@dataclass(frozen=True)
class ComplianceProfile:
    """User-facing bundle for single- or multi-joint operation."""

    controller_config: Path
    torque_calibration: Path
    baseline: Path
    forever: bool = False
    duration_s: float = 90.0
    compliance_duration_s: float = 60.0
    maximum_travel_counts: int = 500
    external_torque_limit_Nm: float = 0.20
    current_limit_A: float = 0.12
    pwm_limit_raw: int = 90
    goal_pwm_raw: int = 80
    temperature_limit_C: float = 40.0
    output: Path | None = Path("hardware_logs/compliance.csv")
    overwrite: bool = True
    options: ProfileOptions = ProfileOptions()
    joints: tuple[JointProfile, ...] = ()

    @classmethod
    def load(cls, path: str | Path) -> "ComplianceProfile":
        profile_path = Path(path)
        with profile_path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        base = profile_path.parent

        def resolve(value: str) -> Path:
            candidate = Path(value)
            return candidate if candidate.is_absolute() else (base / candidate)

        output_value = data.get("output", "../hardware_logs/compliance.csv")
        output: Path | None
        if output_value is None or output_value == "":
            output = None
        else:
            output = resolve(str(output_value))

        options_data = data.get("options") or {}
        options = ProfileOptions(
            thumb=bool(options_data.get("thumb", False)),
            bimanual=bool(options_data.get("bimanual", False)),
            bimanual_balance=bool(options_data.get("bimanual_balance", False)),
        )

        joints: list[JointProfile] = []
        for item in data.get("joints") or []:
            joints.append(
                JointProfile(
                    name=str(item["name"]),
                    hand=str(item.get("hand", "right")),
                    role=str(item.get("role", "mcp")),
                    controller_config=resolve(item["controller_config"]),
                    torque_calibration=resolve(item["torque_calibration"]),
                    baseline=resolve(item["baseline"]),
                    enabled=bool(item.get("enabled", True)),
                )
            )

        if "controller_config" in data:
            controller_config = resolve(data["controller_config"])
            torque_calibration = resolve(data["torque_calibration"])
            baseline = resolve(data["baseline"])
        elif joints:
            controller_config = joints[0].controller_config
            torque_calibration = joints[0].torque_calibration
            baseline = joints[0].baseline
        else:
            raise ValueError(
                "profile requires controller_config/torque_calibration/baseline "
                "or a non-empty joints list"
            )

        profile = cls(
            controller_config=controller_config,
            torque_calibration=torque_calibration,
            baseline=baseline,
            forever=bool(data.get("forever", False)),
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
            output=output,
            overwrite=bool(data.get("overwrite", True)),
            options=options,
            joints=tuple(joints),
        )
        profile.validate()
        return profile

    def legacy_joint(self) -> JointProfile:
        return JointProfile(
            name="mcp",
            hand="right",
            role="mcp",
            controller_config=self.controller_config,
            torque_calibration=self.torque_calibration,
            baseline=self.baseline,
            enabled=True,
        )

    def active_joints(self) -> tuple[JointProfile, ...]:
        """Joints enabled by the profile list and runtime options."""

        source = self.joints if self.joints else (self.legacy_joint(),)
        selected: list[JointProfile] = []
        for joint in source:
            if not joint.enabled:
                continue
            if joint.role == "thumb" and not self.options.thumb:
                continue
            if joint.hand == "left" and not self.options.bimanual:
                continue
            selected.append(joint)
        if not selected:
            raise ValueError(
                "no active joints after applying options "
                f"(thumb={self.options.thumb}, bimanual={self.options.bimanual})"
            )
        return tuple(selected)

    def validate(self) -> None:
        if not self.forever:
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
        if self.options.bimanual_balance and not self.options.bimanual:
            raise ValueError("bimanual_balance requires options.bimanual=true")
        names: set[str] = set()
        for joint in self.joints:
            joint.validate()
            key = f"{joint.hand}:{joint.name}"
            if key in names:
                raise ValueError(f"duplicate joint entry: {key}")
            names.add(key)
        # Ensure options can resolve at least one joint when listed.
        if self.joints:
            self.active_joints()
