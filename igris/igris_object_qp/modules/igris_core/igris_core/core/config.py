"""Small, strict configuration loader for :mod:`igris_core`."""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Mapping
from pathlib import Path
import tomllib

from .joints import joint_index


_ROBOT_KEYS = {
    "namespace",
    "domain_id",
    "cyclonedds_xml",
    "status_url",
    "service_timeout_ms",
    "stale_after_s",
    "lowstate_stale_policy",
    "lowstate_disconnect_after_s",
    "robotstate_stale_after_s",
    "status_stale_after_s",
    "writer_quiet_s",
}
_MOTION_KEYS = {
    "duration_unit",
    "gains",
    "gain_profile",
    "kinematic_modes",
    "safety",
    "safety_collision_margin_m",
    "boundary_policy",
    "safe_set_coefficient",
    "guard_mode",
    "research_abort_multiplier",
    "max_velocity_rad_s",
    "max_session_excursion_rad",
    "minimum_motion_duration_s",
    "tracking_error_limit_rad",
    "fixed_axis_drift_limit_rad",
    "fixed_axis_drift_limits",
    "walk_low_owned_joints",
    "walk_low_max_velocity_rad_s",
    "walk_low_minimum_motion_duration_s",
}
_EXECUTION_KEYS = {"profile", "backend"}
_SIMULATOR_KEYS = {
    "transport",
    "namespace",
    "domain_id",
    "cyclonedds_xml",
    "lowcmd_topic",
    "lowstate_topic",
    "robotstate_topic",
    "fixed_timestep_s",
    "seed",
    "simulator_version",
}
_SIMULATOR_REQUIRED_KEYS = _SIMULATOR_KEYS - {"simulator_version"}
_SIMULATOR_STRING_KEYS = {
    "transport",
    "namespace",
    "cyclonedds_xml",
    "lowcmd_topic",
    "lowstate_topic",
    "robotstate_topic",
}


def load_config(config=None) -> dict:
    """Return a validated copy of an inline mapping or TOML file.

    A misspelled key fails before a real or simulated connection is attempted.
    """

    config_path = None
    if config is None:
        value = {}
    elif isinstance(config, (str, os.PathLike, Path)):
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
    unknown = set(value) - {"robot", "motion", "execution", "simulator"}
    if unknown:
        raise ValueError(f"unknown config section(s): {sorted(unknown)}")

    execution = value.get("execution", {})
    if not isinstance(execution, Mapping):
        raise ValueError("config.execution must be a table")
    unknown_execution = set(execution) - _EXECUTION_KEYS
    if unknown_execution:
        raise ValueError(
            f"unknown execution config key(s): {sorted(unknown_execution)}"
        )
    profile = execution.get("profile", "real")
    backend = execution.get("backend", "cyclonedds")
    if not isinstance(profile, str) or profile not in {"real", "sim"}:
        raise ValueError("execution.profile must be 'real' or 'sim'")
    if not isinstance(backend, str) or backend not in {
        "cyclonedds",
        "manufacturer_sim",
    }:
        raise ValueError(
            "execution.backend must be 'cyclonedds' or 'manufacturer_sim'"
        )
    expected_backends = {
        "real": {"cyclonedds"},
        "sim": {"manufacturer_sim"},
    }[profile]
    if backend not in expected_backends:
        raise ValueError(
            f"execution profile {profile!r} requires backend in "
            f"{sorted(expected_backends)!r}"
        )

    result: dict = {
        "execution": {
            "profile": profile,
            "backend": backend,
        }
    }

    if "simulator" not in value:
        if profile == "sim":
            raise ValueError("config.simulator is required for execution profile 'sim'")
    else:
        simulator = value["simulator"]
        if not isinstance(simulator, Mapping):
            raise ValueError("config.simulator must be a table")
        unknown_simulator = set(simulator) - _SIMULATOR_KEYS
        if unknown_simulator:
            raise ValueError(
                f"unknown simulator config key(s): {sorted(unknown_simulator)}"
            )
        missing_simulator = _SIMULATOR_REQUIRED_KEYS - set(simulator)
        if missing_simulator:
            raise ValueError(
                f"missing simulator config key(s): {sorted(missing_simulator)}"
            )
        for key in _SIMULATOR_STRING_KEYS:
            item = simulator[key]
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"simulator.{key} must be a non-empty string")
        if simulator["transport"] not in {"dds", "native_api"}:
            raise ValueError("simulator.transport must be 'dds' or 'native_api'")
        domain_id = simulator["domain_id"]
        if type(domain_id) is not int or domain_id < 0:
            raise ValueError("simulator.domain_id must be a non-negative integer")
        fixed_timestep_s = simulator["fixed_timestep_s"]
        if (
            type(fixed_timestep_s) not in (int, float)
            or not math.isfinite(float(fixed_timestep_s))
            or float(fixed_timestep_s) <= 0.0
        ):
            raise ValueError(
                "simulator.fixed_timestep_s must be a positive finite number"
            )
        seed = simulator["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("simulator.seed must be a non-negative integer")
        if "simulator_version" in simulator:
            simulator_version = simulator["simulator_version"]
            if not isinstance(simulator_version, str) or not simulator_version.strip():
                raise ValueError(
                    "simulator.simulator_version must be a non-empty string"
                )

        result["simulator"] = copy.deepcopy(dict(simulator))
        result["simulator"]["fixed_timestep_s"] = float(fixed_timestep_s)
        xml_path = result["simulator"]["cyclonedds_xml"]
        if config_path is not None:
            candidate = Path(xml_path).expanduser()
            if not candidate.is_absolute():
                result["simulator"]["cyclonedds_xml"] = str(
                    (config_path.parent / candidate).resolve()
                )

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
        if "boundary_policy" in motion:
            boundary_policy = motion["boundary_policy"]
            if (
                not isinstance(boundary_policy, str)
                or boundary_policy not in {"reject", "truncate", "project"}
            ):
                raise ValueError(
                    "motion.boundary_policy must be 'reject', 'truncate' or 'project'"
                )
            result["motion"]["boundary_policy"] = boundary_policy
        if "guard_mode" in motion:
            guard_mode = motion["guard_mode"]
            if not isinstance(guard_mode, str) or guard_mode not in {"strict", "research"}:
                raise ValueError("motion.guard_mode must be 'strict' or 'research'")
            result["motion"]["guard_mode"] = guard_mode
        if "fixed_axis_drift_limits" in motion:
            limits = motion["fixed_axis_drift_limits"]
            if not isinstance(limits, Mapping):
                raise ValueError("motion.fixed_axis_drift_limits must be a table")
            normalized_limits = {}
            for joint, limit in limits.items():
                if not isinstance(joint, str) or not joint.strip():
                    raise ValueError(
                        "motion.fixed_axis_drift_limits keys must be joint names"
                    )
                try:
                    joint_index(joint)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"motion.fixed_axis_drift_limits has unsupported joint: {joint!r}"
                    ) from exc
                if (
                    type(limit) not in (int, float)
                    or not math.isfinite(float(limit))
                    or float(limit) <= 0.0
                ):
                    raise ValueError(
                        "motion.fixed_axis_drift_limits values must be positive finite numbers"
                    )
                normalized_limits[joint] = float(limit)
            result["motion"]["fixed_axis_drift_limits"] = normalized_limits
        if "walk_low_owned_joints" in motion:
            owned = motion["walk_low_owned_joints"]
            if isinstance(owned, str):
                owned = [owned]
            if (
                not isinstance(owned, (list, tuple))
                or not owned
                or any(not isinstance(item, str) or not item.strip() for item in owned)
            ):
                raise ValueError(
                    "motion.walk_low_owned_joints must be a non-empty string/list"
                )
            result["motion"]["walk_low_owned_joints"] = list(owned)
        for key in (
            "safety_collision_margin_m",
            "safe_set_coefficient",
            "research_abort_multiplier",
            "max_velocity_rad_s",
            "max_session_excursion_rad",
            "minimum_motion_duration_s",
            "tracking_error_limit_rad",
            "fixed_axis_drift_limit_rad",
            "walk_low_max_velocity_rad_s",
            "walk_low_minimum_motion_duration_s",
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
            if key == "safe_set_coefficient" and not 0.0 < float(value) <= 1.0:
                raise ValueError("motion.safe_set_coefficient must be in (0, 1]")
            if key == "research_abort_multiplier" and float(value) < 1.0:
                raise ValueError("motion.research_abort_multiplier must be at least 1")
            if key != "safety_collision_margin_m" and float(value) <= 0.0:
                raise ValueError(f"motion.{key} must be positive")
            result["motion"][key] = float(value)
    return result
