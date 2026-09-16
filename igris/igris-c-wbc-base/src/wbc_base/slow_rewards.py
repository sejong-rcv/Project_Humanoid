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
