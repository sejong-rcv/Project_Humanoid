"""Small, strict configuration loader for :mod:`igris_core`."""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Mapping
from pathlib import Path
import tomllib


_ROBOT_KEYS = {
    "namespace",
    "domain_id",
    "cyclonedds_xml",
    "status_url",
    "service_timeout_ms",
    "stale_after_s",
    "writer_quiet_s",
}
_MOTION_KEYS = {
    "duration_unit",
    "gains",
    "gain_profile",
    "kinematic_modes",
    "safety",
    "safety_collision_margin_m",
    "max_velocity_rad_s",
    "max_session_excursion_rad",
    "minimum_motion_duration_s",
    "tracking_error_limit_rad",
    "fixed_axis_drift_limit_rad",
}


def load_config(config=None) -> dict:
    """Return a validated copy of an inline mapping or TOML file.

    The schema intentionally contains only transport and motion settings.  A
    misspelled key therefore fails before a robot connection is attempted.
    """

    if config is None:
        return {}
    config_path = None
    if isinstance(config, (str, os.PathLike, Path)):
        path = Path(config)
        config_path = path.resolve()
        try:
            with path.open("rb") as stream:
                value = tomllib.load(stream)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"IGRIS config file not found: {path}") from exc
    elif isinstance(config, Mapping):
        value = copy.deepcopy(dict(config))
    else:
        raise TypeError("config must be a TOML path or mapping")

    if not isinstance(value, dict):
        raise ValueError("config must contain a TOML table")
    unknown = set(value) - {"robot", "motion"}
    if unknown:
        raise ValueError(f"unknown config section(s): {sorted(unknown)}")

    result: dict = {}
    robot = value.get("robot", {})
    if not isinstance(robot, Mapping):
        raise ValueError("config.robot must be a table")
    unknown_robot = set(robot) - _ROBOT_KEYS
    if unknown_robot:
        raise ValueError(f"unknown robot config key(s): {sorted(unknown_robot)}")
    if robot:
        result["robot"] = copy.deepcopy(dict(robot))
        # A checked-in config should not depend on the absolute path of the
        # machine that created it. Resolve a relative CycloneDDS path beside
        # the TOML file, while preserving inline mappings and absolute paths.
        xml_path = result["robot"].get("cyclonedds_xml")
        if config_path is not None and isinstance(xml_path, str):
            candidate = Path(xml_path).expanduser()
            if not candidate.is_absolute():
                result["robot"]["cyclonedds_xml"] = str(
                    (config_path.parent / candidate).resolve()
                )

    motion = value.get("motion", {})
    if not isinstance(motion, Mapping):
        raise ValueError("config.motion must be a table")
    unknown_motion = set(motion) - _MOTION_KEYS
    if unknown_motion:
        raise ValueError(f"unknown motion config key(s): {sorted(unknown_motion)}")
    if motion:
        result["motion"] = {}
        if "duration_unit" in motion:
            result["motion"]["duration_unit"] = motion["duration_unit"]
        if "gains" in motion:
            gains = motion["gains"]
            if not isinstance(gains, Mapping):
                raise ValueError("config.motion.gains must be a table")
            result["motion"]["gains"] = copy.deepcopy(dict(gains))
        if "gain_profile" in motion:
            profile = motion["gain_profile"]
            if not isinstance(profile, str) or profile not in {"live", "manufacturer"}:
                raise ValueError("motion.gain_profile must be 'live' or 'manufacturer'")
            result["motion"]["gain_profile"] = profile
        if "kinematic_modes" in motion:
            modes = motion["kinematic_modes"]
            if (
                not isinstance(modes, (list, tuple))
                or len(modes) != 5
                or any(type(value) not in (int, bool) or int(value) not in (0, 1) for value in modes)
            ):
                raise ValueError("motion.kinematic_modes must contain five 0/1 values")
            result["motion"]["kinematic_modes"] = [int(value) for value in modes]
        if "safety" in motion:
            safety = motion["safety"]
            if not isinstance(safety, str) or safety not in {"none", "limits", "pyroki"}:
                raise ValueError("motion.safety must be 'none', 'limits' or 'pyroki'")
            result["motion"]["safety"] = safety
        for key in (
            "safety_collision_margin_m",
            "max_velocity_rad_s",
            "max_session_excursion_rad",
            "minimum_motion_duration_s",
            "tracking_error_limit_rad",
            "fixed_axis_drift_limit_rad",
        ):
            if key not in motion:
                continue
            value = motion[key]
            if value is None and key == "max_session_excursion_rad":
                result["motion"][key] = None
                continue
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise ValueError(f"motion.{key} must be a finite number")
            if key == "safety_collision_margin_m" and float(value) < 0.0:
                raise ValueError("motion.safety_collision_margin_m must be non-negative")
            if key != "safety_collision_margin_m" and float(value) <= 0.0:
                raise ValueError(f"motion.{key} must be positive")
            result["motion"][key] = float(value)
    return result
