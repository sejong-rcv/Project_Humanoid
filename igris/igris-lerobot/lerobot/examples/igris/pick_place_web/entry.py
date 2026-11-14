"""Verified observation-to-command offset for the first ACT command only."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np


def _verified(path, expected, label):
    path = Path(path).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"first-frame {label} hash mismatch: {path}")
    return path


def _joints(value, label, size):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"first-frame {label} must be finite {size}D")
    return value


def load_entry_profile(cfg):
    """Run before entering the runner, hence before DDS or sensor connections."""
    from lerobot.robots.igris_c.act_pregrasp import ARMS, UPPER_BODY
    from lerobot.robots.igris_c.igris_c import joint_names

    pose = json.loads(Path(cfg["pregrasp_pose"]).read_text())
    source = pose["dataset_source"]
    schemas = {"igris-init-pose-v1": UPPER_BODY, "igris-pre-grasp-pose-v1": ARMS}
    if (pose["schema"] not in schemas or (pose["coordinate_space"], pose["unit"]) != ("joint", "rad")
            or source["feature"] not in ("action", "observation.state")):
        raise ValueError("first-frame pose schema/coordinates do not match")
    axes = schemas[pose["schema"]]
    size = len(axes)
    names = [joint_names()[i].replace("left_", "l_").replace("right_", "r_") for i in axes]
    if pose["joint_names"] != names:
        raise ValueError(f"first-frame joint order does not match {size}D model")
    sample = _verified(source["sample"], source["sample_sha256"], "sample")
    if sample != Path(cfg["sample"]).resolve(strict=True):
        raise ValueError("first-frame sample is not the configured model sample")
    original = _verified(source["original_sample"], source["original_sample_sha256"], "original sample")
    _verified(cfg["dataset_info"], source["dataset_info_sha256"], "dataset info")
    train = _verified(Path(cfg["checkpoint"]) / "train_config.json", source["train_config_sha256"], "train config")
    episodes = json.loads(train.read_text())["dataset"].get("episodes")
    first_episode = int(episodes[0]) if episodes else 0
    if source["episode_index"] != first_episode or source["frame_index"] != 0:
        raise ValueError("first-frame metadata is not the first training episode/frame")
    with np.load(sample, allow_pickle=False) as data:
        q0 = _joints(data["observation.state"], "sample state", size)
    with np.load(original, allow_pickle=False) as data:
        original_q0 = _joints(data["observation.state"], "original state", size)
        action0 = _joints(data["action"], "recorded action", size)
    pose0 = action0 if source["feature"] == "action" else q0
    if not (np.array_equal(q0, original_q0)
            and np.array_equal(pose0, _joints(pose["positions"], "pose", size))
            and np.array_equal(action0, _joints(source[f"recorded_action{size}"], "action metadata", size))):
        raise ValueError("first-frame pose/action differs from the verified recording")
    q0.setflags(write=False)
    action0.setflags(write=False)
    return {"q0": q0, "action0": action0, "pose0": pose0, "feature": source["feature"],
            "axes": tuple(axes),
            "episode_index": first_episode, "frame_index": 0,
            "measured_tolerance": 0.05, "action_tolerance": 0.05,
            "original_sample_sha256": source["original_sample_sha256"]}


def first_frame_target_class(base, profile, events):
    """Bind one verified model profile to one sequential web run."""
    from lerobot.robots.igris_c.act_direct import MAX_AGE, polynomial_controls

    class FirstFrameTarget(base):
        def __init__(self, initial, contract, axes, limits, cfg):
            super().__init__(initial, contract, axes, limits, dict(cfg))
            self.entry_available = True
            self.entry_known_offset = False
            self.entry_until = None
            self.entry_deferred = None
            self.entry_profile_matches = tuple(axes) == profile["axes"]

        def _entry_matches(self, goal, measured):
            measured = np.asarray(measured, dtype=float)
            if not self.entry_profile_matches or measured.shape != (31,) or not np.isfinite(measured).all():
                return False
            if profile["feature"] == "action":
                return False
            return (np.max(abs(measured[self.axes] - profile["pose0"])) <= profile["measured_tolerance"]
                    and np.max(abs(goal[self.axes] - profile["action0"])) <= profile["action_tolerance"])

        def check_start(self, goal, measured):
            try:
                return super().check_start(goal, measured)
            except ValueError:
                if not self.entry_available or not self._entry_matches(goal, measured):
                    raise
                if not self.entry_known_offset:
                    self.entry_known_offset = True
                    events.append({"event": "verified_recorded_offset", "known_offset_used": True,
                                   "episode_index": profile["episode_index"], "frame_index": 0,
                                   "measured_q0_max_error_rad": float(np.max(abs(np.asarray(measured)[self.axes] - profile["q0"]))),
                                   "predicted_action0_max_error_rad": float(np.max(abs(goal[self.axes] - profile["action0"])))})

        def submit(self, seq, observed, finished, action, measured, now):
            super().submit(seq, observed, finished, action, measured, now)
            if self.entry_until is not None and now < self.entry_until:
                self.entry_deferred = self.pending
                self.pending = None

        def _entry_duration(self, now, goal, velocity, observed):
            if np.any(velocity):
                raise ValueError("verified first entry requires a stationary endpoint")
            if any(np.max(abs(self.curve.sample(now, order)[self.axes])) > 1e-8 for order in (1, 2, 3)):
                raise ValueError("verified first entry requires a stationary command")
            probe = copy.copy(self.curve)
            probe.retarget(now, goal, 1., velocity=velocity)
            bounds = [max(float(np.max(abs(polynomial_controls(c, 1., order)[..., self.axes])))
                          for c in (probe.coefficients, probe.stop_coefficients)) for order in (1, 2, 3)]
            required = max(((bound / limit) ** (1 / order)
                           for order, (bound, limit) in enumerate(zip(bounds, self.derivative_limits), 1)
                           if self.derivative_limit_enabled(order)), default=0.0)
            original = max(2 * self.period, observed + self.cfg["interpolation_delay"] - now)
            duration = max(original, 1.02 * required)
            return duration, original, [bound / duration ** order for order, bound in enumerate(bounds, 1)]

        def sample(self, now, measured):
            if self.entry_until is not None and now >= self.entry_until:
                self.entry_until = None
                if self.entry_deferred is not None:
                    if self.pending is None:
                        self.pending = self.entry_deferred
                    self.entry_deferred = None
            # A fresh segment after hold also starts at rest; only check_start grants an offset exception.
            if ((self.entry_available or self.planned_endpoint is None) and self.pending is not None
                    and 0 <= now - self.observed <= MAX_AGE):
                goal, velocity, observed = self.pending
                duration, original_duration, bounds = self._entry_duration(now, goal, velocity, observed)
                delay = self.cfg["interpolation_delay"]
                try:
                    self.cfg["interpolation_delay"] = duration + now - observed
                    q = super().sample(now, measured)
                finally:
                    self.cfg["interpolation_delay"] = delay
                known_offset_used = self.entry_available and self.entry_known_offset
                self.entry_available = False
                bridge = known_offset_used or duration > original_duration + 1e-8
                self.entry_until = self.curve.start_s + self.curve.duration_s if bridge else None
                event = {"event": "first_command_curve", "known_offset_used": known_offset_used,
                         "velocity_limit_gate": self.cfg.get("velocity_limit_gate", True),
                         "acceleration_limit_gate": self.cfg.get("acceleration_limit_gate", True),
                         "jerk_limit_gate": self.cfg.get("jerk_limit_gate", True),
                         "fixed_entry_bridge": bridge,
                         "planned_start_duration_s": self.curve.duration_s,
                         "derivative_bounds": bounds, "derivative_limits": list(self.derivative_limits)}
                events.append(event)
                print(json.dumps({"first_frame_entry": event}), flush=True)
                return q
            q = super().sample(now, measured)
            if self.planned_endpoint is not None:
                self.entry_available = False
            if self.holding and self.entry_until is not None:
                events.append({"event": "first_command_interrupted_by_stale_policy"})
                self.entry_until = None
                self.entry_deferred = None
                self.entry_available = False
            return q

    return FirstFrameTarget
