"""Slow-walk rewards with one consistent, unit-aware stand/move predicate.

Torch-only imports keep the actual reward functions testable without starting Kit.
"""

import torch


def standing_command(command: torch.Tensor) -> torch.Tensor:
    """Reserve standstill penalties for <=5 mm/s and <=0.01 rad/s commands."""
    return (torch.linalg.vector_norm(command[:, :2], dim=-1) <= 0.005) & (
        command[:, 2].abs() <= 0.01
    )


def stand_still_joint_deviation_l1(env, command_name, asset_cfg):
    data = env.scene[asset_cfg.name].data
    deviation = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    return deviation.abs().sum(dim=-1) * standing_command(env.command_manager.get_command(command_name))


def stand_still_joint_vel_l2(env, command_name, asset_cfg):
    data = env.scene[asset_cfg.name].data
    return data.joint_vel[:, asset_cfg.joint_ids].square().sum(dim=-1) * standing_command(
        env.command_manager.get_command(command_name)
    )


def stand_still_base_velocity_l2(env, command_name, asset_cfg):
    data = env.scene[asset_cfg.name].data
    velocity_cost = data.root_lin_vel_b.square().sum(dim=-1) + data.root_ang_vel_b.square().sum(dim=-1)
    return velocity_cost * standing_command(env.command_manager.get_command(command_name))


def feet_air_time_positive_biped(env, command_name, threshold, sensor_cfg):
    """IsaacLab's capped single-support reward, using the slow-move predicate.

    Unlike the vendor touchdown reward, a short swing is never a negative reward.
    Flight and double support earn zero; double support is not penalized.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    contact = contact_time > 0.0
    duration = torch.where(contact, contact_time, air_time)
    single_support = contact.sum(dim=-1) == 1
    reward = torch.where(single_support[:, None], duration, 0.0).min(dim=-1).values.clamp(max=threshold)
    return reward * ~standing_command(env.command_manager.get_command(command_name))


def knee_support_band(env, asset_cfg, sensor_cfg, minimum=0.15, stance_max=0.4, swing_max=0.7):
    """Soft knee limits: permit swing flexion, discourage crouching and knee locking.

    Joint and contact selectors must both be explicitly ordered left, right.
    """
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0
    upper = torch.where(contact, stance_max, swing_max)
    return ((minimum - q).clamp(min=0).square() + (q - upper).clamp(min=0).square()).sum(dim=-1)


def knee_stand_symmetry(env, command_name, asset_cfg, tolerance=0.06):
    """Only align the knees while commanded to stand; preserve alternating gait."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    return ((q[:, 0] - q[:, 1]).abs() - tolerance).clamp(min=0).square() * standing_command(
        env.command_manager.get_command(command_name)
    )


def foot_sagittal_span(env, command_name, asset_cfg, anchor_asset_cfg, maximum=0.08, scale=0.05):
    """Soft instantaneous fore-aft span cap in pelvis yaw frame, while moving.

    This is a training surrogate; touchdown spacing is measured separately.
    """
    data = env.scene[asset_cfg.name].data
    feet = data.body_pos_w[:, asset_cfg.body_ids]
    quat = data.body_quat_w[:, anchor_asset_cfg.body_ids[0]]
    w, x, y, z = quat.unbind(dim=-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    delta = feet[:, 0] - feet[:, 1]
    span = (yaw.cos() * delta[:, 0] + yaw.sin() * delta[:, 1]).abs()
    return ((span - maximum).clamp(min=0) / scale).square() * ~standing_command(
        env.command_manager.get_command(command_name)
    )


def lateral_separation_band(env, asset_cfg, anchor_asset_cfg, minimum, maximum, scale):
    """Signed left-minus-right link-origin separation in pelvis yaw; never COM spacing.

    Ordered left/right selectors also penalize crossing the legs. A band leaves
    room for weight transfer instead of pinning either knee or foot in place.
    """
    data = env.scene[asset_cfg.name].data
    points = data.body_pos_w[:, asset_cfg.body_ids]
    w, x, y, z = data.body_quat_w[:, anchor_asset_cfg.body_ids[0]].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    delta = points[:, 0] - points[:, 1]
    width = -yaw.sin() * delta[:, 0] + yaw.cos() * delta[:, 1]
    return (((minimum - width).clamp(min=0) + (width - maximum).clamp(min=0)) / scale).square()


def sole_clearance(env, asset_cfg):
    """Lowest corner of the rotated IGRIS collision sole, above the flat z=0 floor."""
    data = env.scene[asset_cfg.name].data
    w, x, y, z = data.body_quat_w[:, asset_cfg.body_ids].unbind(-1)
    zx, zy, zz = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x.square() + y.square())
    gap = data.body_pos_w[:, asset_cfg.body_ids, 2] + .048*zx - .0685*zz
    return gap - .1*zx.abs() - .035*zy.abs() - .0025*zz.abs()


def qualified_gait(env, command_name, asset_cfg, sensor_cfg, minimum_air=0.08,
                   minimum_clearance=0.008, maximum_interval=1.2, start_grace=0.4,
                   event_bonus=20.0, minimum_step_interval=0.30, target_step_interval=0.40):
    """Reward alternating sustained, clear swings; contact flicker cannot reset the clock.

    Reward-only per-environment state resets with an episode or a stand command.
    No clock/contact signal is added to the actor or vendor observation contract.
    """
    data = env.scene.sensors[sensor_cfg.name].data
    contact = data.current_contact_time[:, sensor_cfg.body_ids] > 0
    moving = ~standing_command(env.command_manager.get_command(command_name))
    clock = env.episode_length_buf.to(data.current_air_time.dtype) * env.step_dt
    state = getattr(env, "_wbc_qualified_gait", None)
    if state is None:
        state = {"last": clock[:, None].repeat(1, 2), "seen": torch.zeros_like(contact),
                 "foot": torch.full_like(env.episode_length_buf, -1)}
        env._wbc_qualified_gait = state
    reset = (env.episode_length_buf <= 1) | ~moving
    state["last"][reset] = clock[reset, None] - (maximum_interval - start_grace)
    state["seen"][reset] = False
    state["foot"][reset] = -1
    state["seen"][contact] = False
    valid = ((data.current_air_time[:, sensor_cfg.body_ids] >= minimum_air)
             & (sole_clearance(env, asset_cfg) >= minimum_clearance)
             & (contact.sum(-1) == 1)[:, None] & moving[:, None])
    event = valid & ~state["seen"]
    foot = event.to(torch.long).argmax(-1)
    alternate = event.any(-1) & (foot != state["foot"])
    elapsed = clock - state["last"].max(-1).values
    # Normalize event reward by elapsed time: faster cadence cannot increase reward/second.
    cadence = (elapsed / target_step_interval).clamp(0, 1)
    cadence *= elapsed + 1e-6 >= minimum_step_interval
    accepted = event & alternate[:, None]
    state["last"][:] = torch.where(accepted, clock[:, None], state["last"])
    state["foot"][alternate] = foot[alternate]
    state["seen"] |= valid
    overdue = ((clock[:, None] - state["last"] - maximum_interval) / maximum_interval).clamp(0, 1).sum(-1)
    flight = (contact.sum(-1) == 0).to(clock.dtype)
    return (event_bonus * alternate * cadence - overdue - 2 * flight) * moving


def swing_clearance(env, command_name, asset_cfg, sensor_cfg, target=0.025, std=0.015):
    """Reward a clear swinging sole during single support on the flat training floor.

    Lowest corner of the actual IGRIS sole box: center [.048, 0, -.0685],
    half extents [.1, .035, .0025]. Rotation matters: ankle z alone rewards toe drag.
    """
    gap = sole_clearance(env, asset_cfg)
    sensor = env.scene.sensors[sensor_cfg.name].data
    contact = sensor.current_contact_time[:, sensor_cfg.body_ids] > 0
    swing = ~contact & (sensor.current_air_time[:, sensor_cfg.body_ids] >= .04)
    # Zero reward for <5 mm toe skimming; a Gaussian alone pays even at zero gap.
    height_score = ((gap - .005) / (target - .005)).clamp(0, 1)
    height_score *= torch.exp(-((gap - target).clamp(min=0) / std).square())
    score = (height_score * swing).sum(-1)
    return score * (contact.sum(-1) == 1) * ~standing_command(env.command_manager.get_command(command_name))
