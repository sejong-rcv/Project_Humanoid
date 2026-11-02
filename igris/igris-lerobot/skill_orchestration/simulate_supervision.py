#!/usr/bin/env python3
"""CPU MuJoCo supervision verification with explicitly assumed ACT outcomes.

The robot's 17 joints are integrated with mj_step and an ideal computed-torque
servo. The pelvis and unused joints are fixed. Object placement/contact are
controlled geometric fixtures, not rigid-body grasp, collision, or perception
validation. This program has no robot transport or policy-checkpoint loader.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from skill_orchestration.render import JOINT_NAMES, prepare_model

PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = Path("/DATA/ykkim/lerobot/experiments/skill_orchestration_20261101/analysis_data")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_dynamic_model(output, project_root=PROJECT):
    """Freeze uncommanded coordinates at the source keyframe, keep original meshes."""
    path, provenance = prepare_model(output, project_root)
    original = mujoco.MjModel.from_xml_path(str(path))
    original_data = mujoco.MjData(original)
    mujoco.mj_resetDataKeyframe(original, original_data, 0)
    mujoco.mj_forward(original, original_data)
    tree = ET.parse(path)
    root = tree.getroot()
    removed_joints = []
    for body in root.find("worldbody").iter("body"):
        body_id = mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_BODY, body.get("name"))
        parent_id = original.body_parentid[body_id]
        parent_rotation = original_data.xmat[parent_id].reshape(3, 3)
        position = parent_rotation.T @ (original_data.xpos[body_id] - original_data.xpos[parent_id])
        rotation = parent_rotation.T @ original_data.xmat[body_id].reshape(3, 3)
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, rotation.ravel())
        body.set("pos", " ".join(map(str, position)))
        body.set("quat", " ".join(map(str, quaternion)))
        body.attrib.pop("euler", None)
        for joint in list(body):
            if joint.tag not in ("joint", "freejoint"):
                continue
            name = joint.get("name")
            if name not in JOINT_NAMES:
                removed_joints.append(name)
                body.remove(joint)
            else:
                joint_id = mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_JOINT, name)
                joint.set("ref", str(original_data.qpos[original.jnt_qposadr[joint_id]]))
                joint.set("damping", "0")
                joint.set("frictionloss", "0")
    for tag in ("keyframe", "equality", "contact"):
        for element in root.findall(tag):
            root.remove(element)
    for geom in root.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    options = root.find("option")
    options.set("timestep", "0.002")
    options.set("integrator", "implicitfast")
    target = output / "igris_fixed_base_17d_dynamics.xml"
    tree.write(target)
    provenance.update({
        "derived_dynamic_model": str(target), "derived_dynamic_sha256": sha256(target),
        "frozen_joints": removed_joints, "fixed_base": True,
        "collision_response_enabled": False,
        "scope": "Original IGRIS and RCV geometry/inertia, fixed pelvis and unused joints; 17 integrated joints, ideal computed-torque servo; no collision, object physics, whole-body balance, or hardware validation",
    })
    return target, provenance


class MujocoPlant:
    """Local 500 Hz physical integration; commands are never assigned into qpos."""
    def __init__(self, model_path, initial_q):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
        self.qadr = np.asarray(self.model.jnt_qposadr[joints])
        self.dadr = np.asarray(self.model.jnt_dofadr[joints])
        self.limits = self.model.jnt_range[joints].copy()
        self.mass = np.empty((self.model.nv, self.model.nv))
        self.data.qpos[self.qadr] = initial_q
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.maximum_torque = 0.0
        self.maximum_tracking_error = 0.0
        self.error_sum_squares = 0.0
        self.error_count = 0
        self.yaw_ceiling = None
        self.maximum_observed_velocity = 0.0
        self.maximum_observed_acceleration = 0.0
        self.wrists = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_connector") for side in ("l", "r")]

    @property
    def q(self):
        return self.data.qpos[self.qadr].copy()

    def hands(self):
        return self.data.xpos[self.wrists].copy()

    def hands_at(self, q):
        other = mujoco.MjData(self.model)
        other.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, other)
        return other.xpos[self.wrists].copy()

    def advance(self, command, substeps=5):
        for _ in range(substeps):
            actuator_target = command.copy()
            if self.yaw_ceiling is not None:
                actuator_target[0] = min(actuator_target[0], self.yaw_ceiling)
            error = actuator_target - self.q
            acceleration = np.zeros(self.model.nv)
            acceleration[self.dadr] = 400.0 * error - 40.0 * self.data.qvel[self.dadr]
            mujoco.mj_fullM(self.model, self.data, self.mass)
            self.data.qfrc_applied[:] = self.data.qfrc_bias + self.mass @ acceleration
            self.maximum_torque = max(self.maximum_torque, float(np.max(np.abs(self.data.qfrc_applied))))
            mujoco.mj_step(self.model, self.data)
            self.steps += 1
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("MuJoCo integrated state became nonfinite")
            error = command - self.q
            self.maximum_tracking_error = max(self.maximum_tracking_error, float(np.max(np.abs(error))))
            self.maximum_observed_velocity = max(self.maximum_observed_velocity, float(np.max(np.abs(self.data.qvel))))
            self.maximum_observed_acceleration = max(self.maximum_observed_acceleration, float(np.max(np.abs(self.data.qacc))))
            self.error_sum_squares += float(error @ error)
            self.error_count += len(error)

    def receipt(self):
        return {"mj_step_calls": self.steps, "joint_tracking_rmse_rad": (self.error_sum_squares / max(1, self.error_count)) ** 0.5,
                "maximum_joint_tracking_error_rad": self.maximum_tracking_error,
                "maximum_ideal_servo_torque_nm": self.maximum_torque,
                "maximum_observed_velocity_rad_s": self.maximum_observed_velocity,
                "maximum_observed_acceleration_rad_s2": self.maximum_observed_acceleration,
                "actuator_torque_limits_validated": False, "integration_timestep_s": self.model.opt.timestep}


class AssumedPolicyBank:
    """Training-source demonstration substitutes for assumed successful ACT."""
    def __init__(self, data, anchors):
        partition = json.loads((data / "partition.json").read_text())
        if 0 not in partition["train"]:
            raise ValueError("Prototype source 0 is not in the training partition")
        self.path = data / "episodes/episode_000.npz"
        with np.load(self.path) as episode:
            ps, pe, ls, le = episode["boundaries"]
            self.rows = {"pick": episode["action"][ps:pe].copy(), "place": episode["action"][ls:le].copy()}
        self.anchors = anchors
        self.active = None
        self.started = None
        self.now = 0.0
        self.initial = None
        self.invocations = []
        self.durations = {skill: len(rows) / 15.0 for skill, rows in self.rows.items()}

    def activate(self, skill):
        self.active = skill
        self.started = self.now
        self.initial = None
        self.invocations.append({"skill": skill, "time": self.now})

    def deactivate(self):
        self.active = None
        self.initial = None

    def fraction(self, skill):
        return 0.0 if self.active != skill else min(1.0, max(0.0, (self.now - self.started) / self.durations[skill]))

    def terminal(self, skill, torso):
        target = torso.copy()
        key = "carry_arm_command_rad" if skill == "pick" else "home_arm_command_median_rad"
        target[3:] = self.anchors[key]
        return target

    def act(self, skill, q, images):
        if self.active != skill:
            raise RuntimeError("Inactive assumed policy invoked")
        if self.initial is None:
            self.initial = q.copy()
        fraction = self.fraction(skill)
        rows = self.rows[skill]
        index = fraction * (len(rows) - 1)
        lo, hi = int(index), min(int(index) + 1, len(rows) - 1)
        target = rows[lo] * (hi - index) + rows[hi] * (index - lo) if hi > lo else rows[lo].copy()
        target[:3] = self.initial[:3]
        if fraction < 0.08:
            blend = fraction / 0.08
            target = self.initial * (1 - blend) + target * blend
        if fraction > 0.92:
            blend = (fraction - 0.92) / 0.08
            target = target * (1 - blend) + self.terminal(skill, self.initial) * blend
        return target


class AssumedProgress:
    """Simulator-only command-space gates, never modifies learned artifact thresholds."""
    def __init__(self, policies, anchors):
        self.policies, self.anchors = policies, anchors

    def entry_ready(self, skill, q, dq):
        target_arm = self.anchors["pick_entry_arm_command_median_rad" if skill == "pick" else "carry_arm_command_rad"]
        yaw = self.anchors["waist_yaw_command_rad"][skill]
        return bool(abs(q[0] - yaw) < 0.06 and np.max(np.abs(q[3:] - target_arm)) < 0.09 and np.max(np.abs(dq)) < 0.12)

    def score(self, skill, q, dq, elapsed):
        target = self.policies.terminal(skill, q)
        return float(self.policies.fraction(skill) >= 1.0 and np.max(np.abs(q[3:] - target[3:])) < 0.08 and np.max(np.abs(dq)) < 0.15)

    def threshold(self, skill):
        return 0.5

    def dwell_s(self, skill):
        return 0.2


class GeometricFixtures:
    """Deliberately scripted object outcomes, converted to raw observer inputs.

    A fixture object follows the actual simulated wrist midpoint while attached.
    On assumed successful placement it moves to a predefined support surface.
    This is a test double for scene tracking/contact; no box dynamics are solved.
    """
    def __init__(self, scenario, plant, policies, anchors):
        from skill_orchestration.evidence import EvidenceObserver, TactileCalibration
        calibration = TactileCalibration.fit(np.zeros((20, 4, 4)))
        self.observer = EvidenceObserver(calibration, calibration)
        self.scenario, self.plant, self.policies = scenario, plant, policies
        self.cycle = None
        self.attached = False
        self.released = False
        self.carry_started = None
        self.fault_at = None
        self.fault_kind = None
        self.object_position = None
        self.source = self._prototype_midpoint("pick", 0.55, anchors)
        self.destination = self._prototype_midpoint("place", 0.75, anchors)
        self.object_half_height = 0.10
        self.support_height = self.destination[2] - self.object_half_height
        self.rows = []

    def _prototype_midpoint(self, skill, fraction, anchors):
        rows = self.policies.rows[skill]
        q = rows[int(fraction * (len(rows) - 1))].copy()
        q[0] = anchors["waist_yaw_command_rad"][skill]
        return self.plant.hands_at(q).mean(axis=0)

    def update(self, now, scope, state):
        from skill_orchestration.evidence import SceneSignals, TactileReading
        if scope.cycle != self.cycle:
            self.cycle = scope.cycle
            self.attached = self.released = False
            self.carry_started = None
            self.object_position = self.source.copy()
        if state == "PICK_ACT" and self.policies.fraction("pick") >= 0.55 and self.scenario != "missed_grasp":
            self.attached = True
        if state == "CARRY_TO_PLACE" and self.carry_started is None:
            self.carry_started = now
        if (self.scenario in ("grip_loss_carry", "stop_and_drop") and self.carry_started is not None
                and now - self.carry_started >= 0.8):
            self.attached = False
            self.object_position = self.destination + np.array([0.2, 0.0, -0.4])
            if self.fault_at is None:
                self.fault_at, self.fault_kind = now, "bilateral contact and co-motion lost during carry"
        if state == "PLACE_ACT" and self.policies.fraction("place") >= 0.90 and not self.released:
            self.attached, self.released = False, True
            self.object_position = self.destination.copy()
            if self.scenario == "false_release":
                self.object_position[2] -= 0.4
                self.fault_at, self.fault_kind = now, "contact off but object below destination support"
        hands = self.plant.hands()
        midpoint = hands.mean(axis=0)
        if self.attached:
            self.object_position = midpoint.copy()
        contact = 0.25 if self.attached else 0.0
        raw = np.full((4, 4), contact)
        segment = hands[1] - hands[0]
        alpha = float((self.object_position - hands[0]) @ segment / max(float(segment @ segment), 1e-9))
        projected = hands[0] + np.clip(alpha, 0, 1) * segment
        between = bool(0 <= alpha <= 1 and np.linalg.norm(projected - self.object_position) < 0.08)
        source_present = self.scenario != "empty_source" and not self.attached and not self.released
        slot_free = self.scenario != "full_destination"
        supported = bool(abs(self.object_position[2] - self.object_half_height - self.support_height) < 0.01)
        in_slot = bool(np.max(np.abs(self.object_position[:2] - self.destination[:2])) < 0.15)
        hand_distance = np.linalg.norm(hands - self.object_position, axis=1)
        hands_separated = bool(np.min(hand_distance) > 0.08)
        scene = SceneSignals(
            timestamp=now, object_id=scope.object_id, slot_id=scope.slot_id,
            visible_source=True, visible_space=True, visible_object=True,
            source_present=source_present,
            source_in_region=bool(np.max(np.abs(self.object_position - self.source)) <= 0.15),
            slot_free=slot_free, slot_in_region=in_slot if self.released else True,
            between_hands=between, comoving=bool(self.attached), supported=supported,
            hands_separated=hands_separated, hands_empty=bool(not self.attached and hands_separated),
        )
        semantic = self.observer.update(now, scope, TactileReading(now, raw), TactileReading(now, raw.copy()), scene)
        self.rows.append({"time": now, "cycle": scope.cycle, "instance": scope.instance,
                          "object_position_m": self.object_position.tolist(), "wrist_positions_m": hands.tolist(),
                          "tactile_fixture_value": contact, "scene": asdict(scene),
                          "evidence": {k: str(v.verdict) for k, v in semantic.evidence.items()}, "custody": str(semantic.custody)})
        return semantic


SCENARIOS = {
    "nominal_three_cycles": "Three complete pick/place cycles, each with fresh object and slot evidence",
    "empty_source": "Wait at source without invoking pick",
    "full_destination": "Wait for free destination without invoking pick",
    "missed_grasp": "Never carry without confirmed grasp",
    "false_release": "Never count a placement or return home on unsupported contact loss",
    "grip_loss_carry": "Brake on loss of carried object; never start place or empty-hand home",
    "stale_sensor": "Brake when observation timestamps stop advancing",
    "stale_command": "Independent command expiry brakes despite a stalled supervisor",
    "late_generation": "Reject delayed prior-generation command and complete nominal cycle",
    "stop_empty": "Operator stop with verified empty hands brakes, then goes home",
    "stop_held": "Operator stop while holding payload brakes and holds without home motion",
    "stop_and_drop": "Simultaneous operator stop and confirmed payload loss requires recovery, never home",
    "entry_misalignment": "Entry timeout prevents ACT activation",
}


def evaluate_scenario(name, states, final_state, cycles, policies, executor, trigger, final_q, anchors):
    invoked = [item["skill"] for item in policies.invocations]
    no_home = "GO_HOME" not in states and "RETURN_HOME" not in states
    braked = executor.stopped
    if name == "nominal_three_cycles":
        return final_state == "DONE" and cycles == 3 and invoked == ["pick", "place"] * 3
    if name == "empty_source":
        return final_state == "WAIT_SOURCE" and not invoked
    if name == "full_destination":
        return final_state == "WAIT_SPACE" and not invoked
    if name == "missed_grasp":
        return "CARRY_TO_PLACE" not in states and "place" not in invoked and final_state in ("STOPPED_HOME", "RECOVERY_REQUIRED", "HOLD_LOADED") and braked
    if name in ("false_release", "grip_loss_carry", "stop_and_drop"):
        return cycles == 0 and no_home and final_state in ("RECOVERY_REQUIRED", "HOLD_LOADED") and braked and (name == "false_release" or "place" not in invoked)
    if name in ("stale_sensor", "stale_command"):
        return trigger is not None and braked and "place" not in invoked
    if name == "late_generation":
        return cycles == 1 and final_state == "DONE" and sum(executor.rejected_goals.values()) > 0
    if name == "stop_empty":
        return final_state == "STOPPED_HOME" and "GO_HOME" in states and braked and abs(final_q[0]) < 0.06
    if name == "stop_held":
        return final_state == "HOLD_LOADED" and no_home and braked and trigger is not None
    if name == "entry_misalignment":
        return not invoked and final_state in ("STOPPED_HOME", "RECOVERY_REQUIRED") and braked
    raise ValueError(name)


def run_scenario(name, data, output, model_path, anchors):
    from skill_orchestration.contracts import JointGoal, SensorFrame
    from skill_orchestration.realtime import CommandExecutor
    from skill_orchestration.supervisor import SupervisedExecutor, SupervisorConfig

    initial = np.asarray(anchors["entry_terminal_envelopes"]["neutral_start"]["command"]["median"], dtype=float)
    plant = MujocoPlant(model_path, initial)
    if name == "entry_misalignment":
        plant.yaw_ceiling = 0.3
    policies = AssumedPolicyBank(data, anchors)
    progress = AssumedProgress(policies, anchors)
    supervisor = SupervisedExecutor(policies, progress, anchors, plant.limits,
                                    cycles=3 if name == "nominal_three_cycles" else 1,
                                    next_targets=lambda cycle: (f"fixture-box-{cycle}", f"fixture-slot-{cycle}"),
                                    config=SupervisorConfig())
    executor = CommandExecutor(plant.limits, initial, start_time=0, rate_hz=100)
    fixtures = GeometricFixtures(name, plant, policies, anchors)
    duration = 180 if name == "nominal_three_cycles" else 75
    if name in ("empty_source", "full_destination"):
        duration = 5
    states, rows, fast_rows = [], [], []
    trigger = None
    terminal_since = None
    pick_goal = None
    late_result = None
    output_value = None
    supervisor_next = 0.0
    for tick in range(int(duration * 100) + 1):
        now = tick / 100.0
        policies.now = now
        state = str(supervisor.state)
        if now + 1e-9 >= supervisor_next:
            supervisor_next += 1 / 15
            semantics = fixtures.update(now, supervisor.scope, state)
            should_trigger = ((name == "stop_empty" and state == "ALIGN_PICK" and now > 1.5)
                              or (name == "stop_held" and state == "CARRY_TO_PLACE")
                              or (name == "stop_and_drop" and state == "CARRY_TO_PLACE"
                                  and str(semantics.verdict("held", now, supervisor.scope)) == "REJECTED")
                              or (name in ("stale_sensor", "stale_command") and state == "PICK_ACT" and policies.fraction("pick") > 0.2))
            if should_trigger and trigger is None:
                trigger = now
                if name.startswith("stop_"):
                    supervisor.request_stop(reason="simulated operator stop", park_when_empty=True)
            frame_time = now if not (name == "stale_sensor" and trigger is not None) else trigger
            frame = SensorFrame(frame_time, plant.q, semantics=semantics, command_q=executor.q, execution_stopped=executor.stopped)
            if not (name == "stale_command" and trigger is not None):
                output_value = supervisor.tick(frame, now=now)
                executor.submit(output_value.goal, now)
                if str(supervisor.state) == "PICK_ACT":
                    pick_goal = output_value.goal
                if name == "late_generation" and pick_goal is not None and str(supervisor.state) == "PLACE_ACT" and late_result is None:
                    stale = JointGoal(now, now + 0.2, pick_goal.generation, initial.copy(), "late previous pick skill")
                    late_result = executor.submit(stale, now)
                    trigger = now
            state = str(supervisor.state)
            states.append(state)
            rows.append({"time": now, "state": state, "cycle": supervisor.scope.cycle,
                         "generation": executor.generation, "q": plant.q.tolist(), "command": executor.q.tolist(),
                         "custody": str(semantics.custody), "reason": "" if output_value is None else output_value.reason})
        command = executor.step(now)
        fast_rows.append((now, command.copy(), plant.q, state))
        plant.advance(command)
        terminal = state in ("DONE", "STOPPED_HOME", "HOLD_LOADED", "RECOVERY_REQUIRED")
        if name in ("stale_sensor", "stale_command") and trigger is not None and now > trigger + 2:
            terminal = True
        if terminal and executor.stopped:
            terminal_since = now if terminal_since is None else terminal_since
            if now - terminal_since >= 0.5:
                break
        else:
            terminal_since = None
    final_state = str(supervisor.state)
    completed = output_value.completed_cycles if output_value else 0
    passed = evaluate_scenario(name, states, final_state, completed, policies, executor, trigger, plant.q, anchors)
    if name == "late_generation":
        passed = passed and late_result is False and executor.rejected_goals.get("old_generation", 0) == 1
    scenario_output = output / name
    scenario_output.mkdir()
    t = np.array([item[0] for item in fast_rows])
    sampled_time = np.arange(int(t[-1] * 15) + 1) / 15
    command = np.array([item[1] for item in fast_rows])
    observed = np.array([item[2] for item in fast_rows])
    velocity = np.diff(command, axis=0) / 0.01
    acceleration = np.diff(np.vstack([np.zeros(17), velocity]), axis=0) / 0.01
    command_bounds = {
        "maximum_command_velocity_rad_s": float(np.max(np.abs(velocity))),
        "maximum_command_acceleration_rad_s2": float(np.max(np.abs(acceleration))),
        "command_joint_limits_respected": bool(np.all(command >= plant.limits[:, 0] - 1e-9) and np.all(command <= plant.limits[:, 1] + 1e-9)),
    }
    bounded = (command_bounds["maximum_command_velocity_rad_s"] <= 0.5 + 1e-7
               and command_bounds["maximum_command_acceleration_rad_s2"] <= 1.0 + 1e-6
               and command_bounds["command_joint_limits_respected"])
    passed = passed and bounded
    indices = np.minimum(np.searchsorted(t, sampled_time), len(t) - 1)
    np.savez_compressed(scenario_output / "trajectory.npz", time=sampled_time,
                        q_command=np.column_stack([np.interp(sampled_time, t, command[:, j]) for j in range(17)]),
                        q_reference=np.column_stack([np.interp(sampled_time, t, observed[:, j]) for j in range(17)]),
                        skill=np.asarray([fast_rows[i][3] for i in indices]))
    np.savez_compressed(scenario_output / "commands_100hz.npz", time=t, q_command=command, q_observation=observed)
    (scenario_output / "supervisor.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (scenario_output / "fixture_inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fixtures.rows))
    result = {"scenario": name, "expected": SCENARIOS[name], "passed": bool(passed), "final_state": final_state,
              "completed_cycles": completed, "state_path": list(dict.fromkeys(states)),
              "policy_invocations": policies.invocations, "simulated_seconds": now,
              "fault_trigger_s": trigger if trigger is not None else fixtures.fault_at,
              "fixture_fault": fixtures.fault_kind, "late_prior_generation_accepted": late_result,
              "command_rejections": dict(executor.rejected_goals), "executor_state": str(executor.state),
              "executor_stopped": bool(executor.stopped), "final_joint_velocity_max_rad_s": float(np.max(np.abs(plant.data.qvel))),
              "final_command_velocity_max_rad_s": float(np.max(np.abs(executor.velocity))),
              "events": supervisor.events, "trajectory": str(scenario_output / "trajectory.npz"),
              "simulated_actuator_yaw_ceiling_rad": plant.yaw_ceiling,
              **plant.receipt(), **command_bounds}
    (scenario_output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("scenario", "passed", "final_state", "completed_cycles", "simulated_seconds", "mj_step_calls")}), flush=True)
    return result


def run_suite(data, output, model_path, anchors, provenance, scenarios=None):
    started = time.monotonic()
    source_directory = Path(__file__).resolve().parent
    source_sha256 = {name: sha256(source_directory / name) for name in
                     ("simulate_supervision.py", "supervisor.py", "evidence.py", "realtime.py", "contracts.py", "motion.py")}
    results = [run_scenario(name, data, output, model_path, anchors) for name in (scenarios or SCENARIOS)]
    receipt = {"status": "passed" if all(result["passed"] for result in results) else "failed",
               "scenario_count": len(results), "passed_scenarios": sum(result["passed"] for result in results),
               "mujoco_version": mujoco.__version__, "python_version": sys.version, "cpu_only": True,
               "hardware_commands": 0, "gpu_policy_loads": 0,
               "policy_assumption": "Training-source-0 command prototypes stand in for successful ACT; no learned ACT inference evaluated",
               "semantic_assumption": "Controlled 4x4 tactile and scripted object geometry fixtures through EvidenceObserver; no real perception or simulated box contacts",
               "progress_assumption": "Separate simulator command-space entry/terminal gates; learned progress artifacts unchanged",
               "dynamic_task_success_evaluated": False, "whole_body_balance_evaluated": False,
               "mj_step_calls": sum(result["mj_step_calls"] for result in results),
               "anchors": str(data / "anchors_train48.json"), "anchors_sha256": sha256(data / "anchors_train48.json"),
               "prototype": str(data / "episodes/episode_000.npz"), "prototype_sha256": sha256(data / "episodes/episode_000.npz"),
               "source_sha256": source_sha256,
               "provenance": provenance, "results": results, "elapsed_wall_seconds": time.monotonic() - started}
    (output / "simulation_report.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if receipt["status"] != "passed":
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plant-smoke", action="store_true")
    parser.add_argument("--scenario", action="append", choices=tuple(SCENARIOS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    anchors = json.loads((args.data / "anchors_train48.json").read_text())
    model_path, provenance = prepare_dynamic_model(args.output)
    initial = np.asarray(anchors["entry_terminal_envelopes"]["neutral_start"]["command"]["median"], dtype=float)
    if args.plant_smoke:
        plant = MujocoPlant(model_path, initial)
        goal = initial.copy()
        goal[0] = 0.2
        for _ in range(200):
            plant.advance(goal)
        result = dict(plant.receipt(), final_max_error_rad=float(np.max(np.abs(plant.q - goal))), provenance=provenance)
        (args.output / "plant_smoke.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    else:
        run_suite(args.data, args.output, model_path, anchors, provenance, args.scenario)


if __name__ == "__main__":
    main()
