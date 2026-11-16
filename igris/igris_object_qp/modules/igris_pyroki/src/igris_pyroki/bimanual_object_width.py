"""Command-free variable-width grasp adapter; width rate is a QP decision.

The auxiliary coordinate is width in metres (not a physical joint).
The core object's linear velocity is referenced to the right contact:
V_anchor = V_center - axis * width_rate / 2.
This leaves the right hand unchanged under a pure width change.
"""
from dataclasses import replace
import numpy as np
from igris_pyroki.bimanual_movel import VelocityBounds, LinearVelocityConstraints
from igris_pyroki.bimanual_object_qp import solve_bimanual_object_qp

def resize_attachments(attachments, delta_width):
    a = np.array(attachments, dtype=float, copy=True)
    if a.shape != (2,7) or not np.isfinite(a).all() or not np.isfinite(delta_width):
        raise ValueError("finite (2,7) attachments and delta width required")
    a[:,5] += np.array([.5,-.5]) * delta_width
    return a

def solve_variable_width_qp(
    left_jacobian, right_jacobian, left_object_map, right_object_map,
    left_relation_offset, right_relation_offset, desired_object_twist,
    previous_qdot, previous_object_twist, velocity_bounds, *,
    width_m, desired_width_rate, dt_s, width_axis_world,
    width_min_m=.08, width_max_m=.24, width_speed_m_s=.02,
    width_tracking_weight=1.,
    previous_width_rate=0., position_derived_bounds=None,
    width_braking_acceleration_m_s2=None,
    acceleration_derived_bounds=None, additional_bounds=(),
    linear_velocity_constraints=(), right_imu_angular_velocity=None, config=None,
    palm_horizontal=None,
    posture_tracking=None,
    center_anchored=False,
):
    axis = np.asarray(width_axis_world, dtype=float)
    values = [width_m,desired_width_rate,dt_s,width_min_m,width_max_m,
              width_speed_m_s,width_tracking_weight,previous_width_rate]
    if (axis.shape != (3,) or not np.isfinite(axis).all()
        or not np.isfinite(values).all() or dt_s <= 0
        or not 0 < width_min_m <= width_m <= width_max_m
        or width_speed_m_s <= 0 or width_tracking_weight <= 0
        or abs(np.linalg.norm(axis)-1.) > 1e-6):
        raise ValueError("invalid width state, bounds, timestep, or unit axis")
    requested = float(np.clip(desired_width_rate,-width_speed_m_s,width_speed_m_s))
    # No unsolicited expansion/contraction; neutral joystick fixes width.
    low = max(min(0.,requested), (width_min_m-width_m)/dt_s)
    high = min(max(0.,requested), (width_max_m-width_m)/dt_s)
    if width_braking_acceleration_m_s2 is not None:
        acceleration=float(width_braking_acceleration_m_s2)
        if not np.isfinite(acceleration) or acceleration<=0:
            raise ValueError("positive finite width braking acceleration required")
        step=acceleration*dt_s
        low=max(low,-(np.sqrt(step**2+2*acceleration*(width_m-width_min_m))-step))
        high=min(high,np.sqrt(step**2+2*acceleration*(width_max_m-width_m))-step)
    def extend(b):
        return None if b is None else VelocityBounds(
            np.r_[b.lower, low],np.r_[b.upper, high], b.label + "+width")
    n = len(previous_qdot)
    width_map = np.r_[axis,np.zeros(3)]
    left = np.column_stack((left_jacobian,-width_map*(.5 if center_anchored else 1.)))
    right = np.column_stack((right_jacobian,.5*width_map if center_anchored else np.zeros(6)))
    collision = tuple(LinearVelocityConstraints(
        np.column_stack((c.matrix,np.zeros(c.n_rows))),c.lower,c.upper,c.label
    ) for c in linear_velocity_constraints)
    width_scale=float(np.sqrt(width_tracking_weight))
    width_task = np.zeros((1,n+1+6)); width_task[0,n] = width_scale
    previous_anchor = np.array(previous_object_twist,copy=True)
    if not center_anchored:
        previous_anchor[:3] -= .5*axis*previous_width_rate
    r = solve_bimanual_object_qp(
        left,right,left_object_map,right_object_map,
        left_relation_offset,right_relation_offset,desired_object_twist,
        np.r_[previous_qdot,previous_width_rate],previous_anchor,extend(velocity_bounds),
        position_derived_bounds=extend(position_derived_bounds),
        acceleration_derived_bounds=extend(acceleration_derived_bounds),
        additional_bounds=tuple(extend(b) for b in additional_bounds),
        linear_velocity_constraints=collision,
        right_imu_angular_velocity=right_imu_angular_velocity,config=config,
        palm_horizontal=palm_horizontal,
        posture_tracking=(None if posture_tracking is None else
            (np.insert(posture_tracking[0],n,0.,axis=1),posture_tracking[1])),
        secondary_tracking=(width_task,np.array([width_scale*requested])),
    )
    if not r.success:
        return r, 0.
    rate = float(r.qdot[-1])
    center_twist = r.object_twist.copy()
    if not center_anchored:
        center_twist[:3] += .5*axis*rate
    return replace(r,qdot=r.qdot[:-1],object_twist=center_twist),rate
