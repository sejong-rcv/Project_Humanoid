"""Transport-independent live variable-width bimanual object QP.

The controller accepts neutral operator commands.  It has no knowledge of
TOW3 buttons, DDS, Viser, or a robot command backend.
"""
from dataclasses import dataclass
import time
import numpy as np
from igris_pyroki.object_command import ObjectOperatorCommand
from igris_pyroki.object_entry import ContactCapture, permitted_width_request
from igris_pyroki.bimanual_movel import VelocityBounds, LinearVelocityConstraints
from igris_pyroki.bimanual_movel_conditioning import (
    SE3Target,
    SE3TargetConditioner,
    SE3TargetConditionerConfig,
)
from igris_pyroki.bimanual_movel_pyroki import (
    BimanualMoveLPyroki,
    spatial_rotation_error,
)
from igris_pyroki.bimanual_object import (
    BimanualObjectQPConfig,
    MCP_FLEXION_DEG,
    advance_object_state,
    calibrate_box_contacts,
    compose_pose_wxyz_xyz,
    invert_pose_wxyz_xyz,
    object_goal_from_right_hand,
    palm_center_poses_wxyz_xyz,
    rcv_hand_q_with_mcp_flexion,
    resize_attachments,
    rotate_vector_wxyz,
    solve_variable_width_qp,
)
from igris_pyroki.bimanual_object_qp_pyroki import (
    linearize_bimanual_object_relations,
)
from igris_pyroki.palm_contact import rcv_friction_clamp_frames
from igris_pyroki.palm_horizontal import (
    PalmHorizontalConfig, linearize_palm_horizontal, horizontal_error_deg, unit_vector,
    palm_z_axis_in_object, virtual_palm_z_axis_in_object,
)


@dataclass(frozen=True)
class LiveObjectConfig:
    translation_gain: float = 4.0
    rotation_gain: float = 4.0
    attachment_translation_gain: float = 20.0
    attachment_rotation_gain: float = 20.0
    qdot_damping_weight: float = 1.0e-3
    qdot_continuity_weight: float = 0.1
    tracking_qdot_damping_weight: float = 0.001
    tracking_qdot_continuity_weight: float = 0.01
    velocity_limit_rad_s: float = 3.0
    acceleration_limit_rad_s2: float = 60.0
    translation_deadband_m: float = 5.0e-4
    rotation_deadband_rad: float = 5.0e-3
    smoothing_time_constant_s: float = 0.08
    collision_safety_distance_m: float = 0.005
    collision_influence_distance_m: float = 0.05
    collision_damper_gain: float = 5.0
    object_width_m: float = 0.12
    width_min_m: float = 0.08
    width_max_m: float = 0.30
    width_speed_m_s: float = 0.06
    object_reference_weight: float = 1.0
    object_damping_weight: float = 1.0e-3
    object_continuity_weight: float = 0.1
    object_qp_bound_tolerance: float = 1.0e-6
    object_qp_priority_tolerance: float = 1.0e-6

def smooth_width_rate(previous,requested,dt,width,lower,upper,acceleration=.20):
    """Live width-rate reference, 0.3 s to 6 cm/s; no post-QP pose filtering."""
    values=[previous,requested,dt,width,lower,upper,acceleration]
    if not np.isfinite(values).all() or dt<=0 or acceleration<=0 or not 0<lower<=width<=upper:
        raise ValueError("invalid width smoothing state")
    step=acceleration*dt
    # Keep the soft QP target independent from the stopping-distance cap:
    # shrinking the target itself can create an object-tracking equilibrium
    # short of the requested boundary. Brake the QP decision instead.
    rate=float(np.clip(requested,previous-step,previous+step))
    return permitted_width_request(width,rate,lower,upper)

class LiveObjectController:
    def __init__(
        self,
        *,
        joint_limits=None,
        downstream_managed_motion=False,
        mcp_flexion_deg=MCP_FLEXION_DEG,
        horizontal_config: PalmHorizontalConfig | None = None,
        elbow_clearance=False,
        object_input_mode='right_contact',
    ):
        if horizontal_config is not None and not isinstance(horizontal_config, PalmHorizontalConfig):
            raise TypeError("horizontal_config must be PalmHorizontalConfig or None")
        self.horizontal_config=horizontal_config
        if object_input_mode not in ('right_contact','ee_center'):
            raise ValueError('unknown object input mode')
        self.object_input_mode=object_input_mode
        self.gravity_qp=None
        self.horizontal_diagnostics={"enabled": horizontal_config is not None, "available": False}
        self.joint_limits=joint_limits
        self.downstream_managed_motion=bool(downstream_managed_motion)
        if not np.isfinite(mcp_flexion_deg):raise ValueError('MCP flexion must be finite')
        self.mcp_flexion_deg=float(mcp_flexion_deg)
        self.config=LiveObjectConfig(
            velocity_limit_rad_s=(
                3.0 if joint_limits is None else joint_limits.velocity_rad_s
            )
        )
        c=self.config
        self.adapter=BimanualMoveLPyroki(
            hand_q=rcv_hand_q_with_mcp_flexion(self.mcp_flexion_deg))
        self.default=self.adapter.ik.default_configuration().q_sdk.copy()
        self.adapter.warmup(self.default)
        self.elbow_clearance=None
        if elbow_clearance:
            from igris_pyroki.elbow_clearance import ElbowClearance
            self.elbow_clearance=ElbowClearance(self.adapter)
            self.elbow_clearance.task(self.default,self.adapter.linearize(self.default),.01)
            self.elbow_clearance.activation[:]=0.
        if horizontal_config is not None:
            # Physical normals include the configured MCP pose. They are NOT
            # the extra box/contact -Y calibration used for grasp attachments.
            physical=rcv_friction_clamp_frames(
                self.adapter.ik.robot,self.adapter.to_pyroki(self.default))
            self.physical_palm_offsets=np.stack([
                np.r_[v.pose.wxyz,v.pose.position] for v in (physical.left,physical.right)])
        self.lower,self.upper=(np.asarray(x)[15:29] for x in self.adapter.ik.sdk_limits)
        if joint_limits is not None:
            # Reserve numerical room inside strict downstream scalar checks.
            self.lower=np.maximum(self.lower,joint_limits.lower+1.e-7)
            self.upper=np.minimum(self.upper,joint_limits.upper-1.e-7)
            if np.any(self.lower>=self.upper):raise ValueError("empty model/core scalar limit intersection")
        self.q=self.default.copy()
        self.raw=self.q.copy()
        self.velocity=np.zeros(14)
        self.twist=np.zeros(6)
        self.width=c.object_width_m
        self.width_rate=0.
        self.width_reference_rate=0.
        self.object_pose=None
        self.contacts=None
        self.root_contacts=None
        self.mode="TOW3"
        self.reason="Waiting for live TOW3"
        self.accepted=False
        self.contact_errors=np.full(2,np.nan)
        self.qp_config=BimanualObjectQPConfig(
            tracking_qdot_damping_weight=c.tracking_qdot_damping_weight,
            tracking_qdot_continuity_weight=c.tracking_qdot_continuity_weight,
            object_reference_weight=c.object_reference_weight,
            object_damping_weight=c.object_damping_weight,
            object_continuity_weight=c.object_continuity_weight,
            qdot_damping_weight=c.qdot_damping_weight,
            qdot_continuity_weight=c.qdot_continuity_weight,
            # qdot tolerance must stay small after division by the live dt
            # in the acceleration post-check (same physical limit as replay).
            bound_tolerance=1.e-8,
            priority_tolerance=c.object_qp_priority_tolerance)
        self.conditioner=None
        self.ever_received=False
        self._timing_pause_since=None
        self._timing_action=None
        self.timing_pause_count=0
        # Compile the contact-frame/FK path before receiving live inputs.
        # First A must not spend its control budget on one-time JAX setup.
        self._capture(time.monotonic())
        self.mode="TOW3"
        self.object_pose=None
        self.contacts=None
        self.conditioner=None
        self.width=c.object_width_m

    def _capture(self,now):
        # Contact pivots are a fixed hand-root calibration. MCP flexion changes
        # the rendered/collision hand geometry, but must not redefine the axis
        # about which the already calibrated contact frame is tilted.
        physical=rcv_friction_clamp_frames(
            self.adapter.ik.robot,self.adapter.ik.to_pyroki(self.q))
        anatomical=np.stack([np.r_[v.pose.wxyz,v.pose.position] for v in (physical.left,physical.right)])
        self.root_contacts=calibrate_box_contacts(anatomical)
        hands=self.adapter.hand_poses(self.q)
        self.entry=ContactCapture(hands,self.root_contacts)
        self.width=self.entry.width
        self.session_width_min=min(self.config.width_min_m,self.width)
        self.session_width_max=max(self.config.width_max_m,self.width)
        self.object_pose=self.entry.object_pose.copy()
        self.alignment_progress=0.
        self.contacts,self.attachments=self.entry.at(0.,self.width)
        self.contact_errors=np.zeros(2)
        self.alignment_rotation_errors=np.zeros(2)
        raw_right=self.adapter.hand_poses(self.raw)[1]
        self.active_object_input_mode=self.object_input_mode
        self.captured_input_ee=raw_right.copy()
        self.captured_input_object=self.object_pose.copy()
        self.input_attachment=compose_pose_wxyz_xyz(invert_pose_wxyz_xyz(self.object_pose),raw_right)
        c=self.config
        self.conditioner=SE3TargetConditioner(SE3TargetConditionerConfig(
            translation_deadband=c.translation_deadband_m,
            rotation_deadband_rad=c.rotation_deadband_rad,
            smoothing_time_constant_s=c.smoothing_time_constant_s))
        self.velocity=np.zeros(14);self.twist=np.zeros(6);self.width_rate=0.
        self.width_reference_rate=0.
        self.mode="QP"

    def _hold(self,reason):
        self._timing_pause_since=None;self._timing_action=None
        self.mode="HOLD";self.reason=reason;self.accepted=False
        self.velocity=np.zeros(14);self.twist=np.zeros(6);self.width_rate=0.
        self.width_reference_rate=0.

    def state(self):
        targets=None if self.contacts is None else np.stack([
            compose_pose_wxyz_xyz(self.object_pose,p) for p in self.contacts])
        return dict(q=self.q.copy(),raw_q=self.raw.copy(),mode=self.mode,
                    timing_pause=False,timing_pause_count=self.timing_pause_count,
                    downstream_managed_motion=self.downstream_managed_motion,
                    reason=self.reason,accepted=self.accepted,width_m=self.width,
                    width_rate_m_s=self.width_rate,contact_error_mm=self.contact_errors.copy(),
                    object_pose=None if self.object_pose is None else self.object_pose.copy(),
                    contacts=targets,alignment_progress=self.alignment_progress,
                    horizontal=dict(self.horizontal_diagnostics),
                    alignment_rotation_error_deg=self.alignment_rotation_errors.copy())

    def measure_horizontal(self,q,gravity_qp,*,object_gravity_qp=None):
        """FK evidence for a supplied output pose; no sensor/hardware claim."""
        if getattr(self,'active_object_input_mode',None)=='ee_center':
            return {'enabled':False,'available':False,'reason':'object center: leveling disabled; box-local X input twist removed'}
        if self.horizontal_config is None or self.object_pose is None:
            return {"enabled": self.horizontal_config is not None, "available": False}
        gravity=unit_vector(gravity_qp,"gravity_qp")
        hands=self.adapter.hand_poses(q)
        physical=palm_center_poses_wxyz_xyz(hands,self.physical_palm_offsets)
        contacts=palm_center_poses_wxyz_xyz(hands,self.root_contacts)
        actual_relative=compose_pose_wxyz_xyz(invert_pose_wxyz_xyz(hands[0]),hands[1])
        target_relative=compose_pose_wxyz_xyz(
            invert_pose_wxyz_xyz(self.attachments[0]),self.attachments[1])
        def errors(poses,axis=(1.,0.,0.)):
            return [horizontal_error_deg(rotate_vector_wxyz(p[:4],axis),gravity)
                    for p in poses]
        object_gravity=gravity if object_gravity_qp is None else object_gravity_qp
        task=linearize_palm_horizontal(self.object_pose[:4],object_gravity,self.horizontal_config,
            finger_axis_object=virtual_palm_z_axis_in_object(self.attachments,self.physical_palm_offsets),
            forward_qp=(1.,0.,0.))
        fingers=[rotate_vector_wxyz(p[:4],[0.,0.,1.]) for p in physical]
        return dict(enabled=True,available=True,gravity_qp=gravity.tolist(),
                    control_quantity="virtual_palm_z_roll_about_grasp_axis",
                    virtual_z_box_z_dot=float(task.finger@rotate_vector_wxyz(self.object_pose[:4],[0.,0.,1.])),
                    virtual_z_projection_degenerate=bool(np.linalg.norm(palm_z_axis_in_object(self.attachments,self.physical_palm_offsets)[:2])<1e-6),
                    object_error=float(task.normal@unit_vector(object_gravity)),
                    object_error_deg=horizontal_error_deg(task.normal,object_gravity),
                    finger_error=task.error,
                    finger_forward_dot=float(task.finger[0]),
                    palm_z_forward_dot_left_right=[float(f[0]) for f in fingers],
                    finger_error_deg=horizontal_error_deg(task.finger,object_gravity),
                    palm_z_error_deg_left_right=errors(physical,(0.,0.,1.)),
                    palm_z_alignment_error_deg=float(np.degrees(np.arccos(np.clip(fingers[0]@fingers[1],-1.,1.)))),
                    reachable_by_roll=task.reachable_by_roll,
                    palm_error_deg_left_right=errors(physical),
                    contact_error_deg_left_right=errors(contacts),
                    degenerate=task.degenerate,
                    relative_position_error_m=float(np.linalg.norm(actual_relative[4:]-target_relative[4:])),
                    relative_rotation_error_deg=float(np.degrees(np.linalg.norm(
                        spatial_rotation_error(target_relative[:4],actual_relative[:4])))))

    def update(self,command,now,dt,*,gravity_qp=None):
        if not isinstance(command,ObjectOperatorCommand):
            raise TypeError("ObjectOperatorCommand required")
        # An early input/timing HOLD must not label old gravity/FK as current.
        self.horizontal_diagnostics={"enabled":self.horizontal_config is not None,"available":False}
        if not command.source_fresh or not np.isfinite(dt) or not 0<dt<.25:
            if self.ever_received:self._hold(
                f"Input HOLD: fresh={command.source_fresh} dt={dt:.4f} "
                f"q_age={command.q_age_s} controls_age={command.controls_age_s}; mode rearm")
            return self.state()
        if dt>.1:
            # Do not integrate a delayed frame or chase its target. Keep the
            # logical TOW3/QP mode so the next normal tick can resume it.
            # A true HOLD stays latched; timing recovery cannot rearm failures.
            if self.mode=="HOLD":return self.state()
            if self._timing_pause_since is None:self._timing_pause_since=now-dt
            if now-self._timing_pause_since>=.25:
                self._hold('Input HOLD: repeated slow ticks for >=250ms; A/B rearm')
                return self.state()
            if command.mode_request in ('OBJECT','RAW'):
                self._timing_action=(command.mode_request,now)
            self.velocity=np.zeros(14);self.twist=np.zeros(6)
            self.width_rate=0.;self.width_reference_rate=0.
            self.timing_pause_count+=1
            paused=self.state()
            paused.update(mode='PAUSED',accepted=True,timing_pause=True,
                reason=f'Timing pause: dt={dt*1000:.1f}ms; hold current command, resume on normal tick')
            return paused
        self._timing_pause_since=None
        if self._timing_action is not None:
            action,when=self._timing_action;self._timing_action=None
            if command.mode_request is None and 0<=now-when<=.25:
                command=ObjectOperatorCommand(
                    q=command.q,source_fresh=command.source_fresh,
                    controls_fresh=command.controls_fresh,mode_request=action,
                    width_axis=command.width_axis,q_age_s=command.q_age_s,
                    controls_age_s=command.controls_age_s)
        self.ever_received=True
        self.raw=self.default.copy();self.raw[15:29]=command.q[15:29]
        action=command.mode_request
        self.gravity_qp=None
        self.horizontal_diagnostics={"enabled":self.horizontal_config is not None,"available":False}
        input_mode=self.object_input_mode if action=='OBJECT' and self.mode!='QP' else self.active_object_input_mode
        leveling_enabled=self.horizontal_config is not None and input_mode!='ee_center'
        self.horizontal_diagnostics={'enabled':leveling_enabled,'available':False}
        if leveling_enabled and action!="RAW" and (self.mode=="QP" or action=="OBJECT"):
            try:self.gravity_qp=unit_vector(gravity_qp,"gravity_qp")
            except (TypeError,ValueError):
                self._hold("Horizontal task requires fresh IGRIS gravity in QP frame; mode rearm")
                return self.state()
        if action=="RAW":
            self.mode="TOW3";self.object_pose=None;self.contacts=None
            self.velocity=np.zeros(14);self.twist=np.zeros(6);self.width_rate=0.
            self.width_reference_rate=0.
            self.contact_errors=np.full(2,np.nan)
        if action=="OBJECT" and self.mode!="QP":
            if self.joint_limits is not None:
                try:self.joint_limits.validate(self.q)
                except ValueError as exc:
                    self._hold("QP entry rejected: "+str(exc)+"; return B to a valid pose, then A")
                    return self.state()
            self._capture(now)
            if self.gravity_qp is not None:
                self.horizontal_diagnostics=self.measure_horizontal(self.q,self.gravity_qp)
            self.accepted=True
            self.reason="QP captured current contacts; alignment starts next tick"
            return self.state()
        if self.mode=="HOLD":return self.state()
        if self.mode=="TOW3":
            self.q=self.raw.copy()
            self.q[15:29]=np.clip(self.q[15:29],self.lower,self.upper)
            self.reason="Raw TOW3 preview; right A enters QP"
            self.accepted=True
            return self.state()
        c=self.config
        progress=self.alignment_progress
        # An out-of-range capture may move inward, never farther outward.
        # Recompute each tick so crossing into the operator range restores bounds.
        self.session_width_min=min(c.width_min_m,self.width)
        self.session_width_max=max(c.width_max_m,self.width)
        if max(self.contact_errors)<5. and max(self.alignment_rotation_errors)<5.:
            progress=min(1.,progress+dt/self.entry.duration_s)
        candidate_contacts,candidate_attachments=self.entry.at(progress,self.width)
        lin=self.adapter.linearize(self.q)
        raw_right=self.adapter.hand_poses(self.raw)[1]
        conditioned=self.conditioner.update(SE3Target(raw_right[4:],raw_right[:4]),timestamp_s=now)
        if self.active_object_input_mode=='ee_center':
            from igris_pyroki.object_input import object_goal_from_ee_delta
            goal=object_goal_from_ee_delta(np.r_[conditioned.wxyz,conditioned.translation],
                                         self.captured_input_ee,self.captured_input_object,ignore_box_roll=True)
        else:
            goal=object_goal_from_right_hand(np.r_[conditioned.wxyz,conditioned.translation],self.input_attachment)
        desired=np.r_[c.translation_gain*(goal[4:]-self.object_pose[4:]),
                      c.rotation_gain*spatial_rotation_error(goal[:4],self.object_pose[:4])]
        horizontal_task=(None if not leveling_enabled else
                         linearize_palm_horizontal(self.object_pose[:4],self.gravity_qp,self.horizontal_config,
                             finger_axis_object=virtual_palm_z_axis_in_object(candidate_attachments,self.physical_palm_offsets),
                             reference_angular_velocity=desired[3:],forward_qp=(1.,0.,0.)))
        relation=linearize_bimanual_object_relations(
            lin,self.object_pose,candidate_attachments,c.attachment_translation_gain,c.attachment_rotation_gain)
        active=lin.distances<c.collision_influence_distance_m
        constraints=()
        if active.any():
            constraints=(LinearVelocityConstraints(lin.distance_gradients[active],
                -c.collision_damper_gain*(lin.distances[active]-c.collision_safety_distance_m),
                np.full(active.sum(),np.inf),"self_collision"),)
        qarm=self.q[15:29]
        if self.joint_limits is not None:
            try:
                constraints+=(self.joint_limits.velocity_constraint(
                    self.q,dt,None if self.downstream_managed_motion else c.acceleration_limit_rad_s2),)
            except ValueError as exc:
                self._hold("Core arm preflight rejected: "+str(exc))
                return self.state()
        position_bounds=VelocityBounds((self.lower-qarm)/dt,(self.upper-qarm)/dt,"joint_position")
        if self.downstream_managed_motion:
            # No independent qdot, acceleration, stopping-distance or step
            # cap. The finite box here expresses ONLY absolute joint ranges.
            # Do not fake 'disabled' by substituting a large arbitrary speed.
            velocity_bounds=position_bounds
            acceleration_bounds=None
            braking_bounds=()
        else:
            velocity_bounds=VelocityBounds.symmetric(np.full(14,c.velocity_limit_rad_s))
            acceleration_bounds=VelocityBounds(
                self.velocity-c.acceleration_limit_rad_s2*dt,
                self.velocity+c.acceleration_limit_rad_s2*dt)
            a=c.acceleration_limit_rad_s2
            braking_lower=-(np.sqrt((a*dt)**2+2*a*np.maximum(qarm-self.lower,0.))-a*dt)
            braking_upper=np.sqrt((a*dt)**2+2*a*np.maximum(self.upper-qarm,0.))-a*dt
            braking_bounds=(VelocityBounds(braking_lower,braking_upper,"stopping_distance"),)
        active_bounds=(velocity_bounds,position_bounds)+braking_bounds
        if acceleration_bounds is not None:active_bounds+=(acceleration_bounds,)
        width_ready=(progress>=1. and max(self.alignment_rotation_errors)<5.
                     and max(self.contact_errors)<5. and command.controls_fresh)
        width_request=(permitted_width_request(self.width,command.width_axis,c.width_min_m,c.width_max_m)
                       *c.width_speed_m_s)
        previous_reference=self.width_reference_rate
        # On release/reversal, brake from actual motion, not an unattained
        # reference left behind by QP constraints or the width boundary.
        if width_request*previous_reference<0. or abs(width_request)<abs(previous_reference):
            previous_reference=self.width_rate
        width_reference=(smooth_width_rate(previous_reference,width_request,dt,self.width,
                          self.session_width_min,self.session_width_max) if width_ready else 0.)
        result,rate=solve_variable_width_qp(
            relation.left_jacobian,relation.right_jacobian,
            relation.left_object_map,relation.right_object_map,
            relation.left_relation_offset,relation.right_relation_offset,
            desired,self.velocity,self.twist,
            velocity_bounds,
            position_derived_bounds=position_bounds,
            acceleration_derived_bounds=acceleration_bounds,
            additional_bounds=braking_bounds,
            linear_velocity_constraints=constraints,config=self.qp_config,
            palm_horizontal=horizontal_task,
            center_anchored=self.active_object_input_mode=='ee_center',
            posture_tracking=(None if self.elbow_clearance is None else
                              self.elbow_clearance.task(self.q,lin,dt)),
            width_m=self.width,desired_width_rate=width_reference,
            dt_s=dt,width_axis_world=rotate_vector_wxyz(self.object_pose[:4],np.array([0.,1.,0.])),
            width_min_m=self.session_width_min,width_max_m=self.session_width_max,width_speed_m_s=c.width_speed_m_s,
            width_tracking_weight=10.,
            width_braking_acceleration_m_s2=.20,
            previous_width_rate=self.width_rate)
        if not result.success:
            self.failure_evidence=dict(
                q=qarm.copy(),previous_velocity=self.velocity.copy(),dt=dt,
                lower=np.maximum.reduce([b.lower for b in active_bounds]),
                upper=np.minimum.reduce([b.upper for b in active_bounds]),
                distances=lin.distances.copy(),gradients=lin.distance_gradients.copy(),active=active.copy())
            self._hold("QP rejected: "+",".join(result.reasons)
                       +f"; hard_error={result.diagnostics.hard_max_violation}")
            return self.state()
        dq=result.qdot
        qnext=qarm+dt*dq
        violations=[np.max(self.lower-qnext),np.max(qnext-self.upper)]
        if not self.downstream_managed_motion:
            violations.extend([np.max(abs(dq)-c.velocity_limit_rad_s),
                               np.max(abs((dq-self.velocity)/dt)-c.acceleration_limit_rad_s2)])
        for con in constraints:
            violations.extend([np.max(con.lower-con.matrix@dq),np.max(con.matrix@dq-con.upper)])
        if max(violations)>c.object_qp_bound_tolerance:
            self._hold("Post-solve bound check failed: "+repr(violations))
            return self.state()
        if self.joint_limits is not None:
            candidate=self.q.copy();candidate[15:29]=qnext
            try:self.joint_limits.validate(candidate)
            except ValueError as exc:
                self._hold("Core arm post-solve rejected: "+str(exc))
                return self.state()
        self.q[15:29]=qnext
        self.velocity=dq.copy()
        self.object_pose,self.twist=advance_object_state(self.object_pose,result.object_twist,dt,accepted=True)
        width=float(np.clip(self.width+dt*rate,self.session_width_min,self.session_width_max))
        delta=width-self.width
        self.width_rate=delta/dt;self.width=width
        self.width_reference_rate=width_reference
        self.alignment_progress=progress
        self.attachments=resize_attachments(candidate_attachments,delta)
        self.contacts=resize_attachments(candidate_contacts,delta)
        if self.active_object_input_mode=='right_contact':
            self.input_attachment[5]-=delta/2.
        actual=palm_center_poses_wxyz_xyz(self.adapter.hand_poses(self.q),self.root_contacts)
        targets=np.stack([compose_pose_wxyz_xyz(self.object_pose,p) for p in self.contacts])
        self.contact_errors=np.linalg.norm(actual[:,4:]-targets[:,4:],axis=1)*1000.
        self.alignment_rotation_errors=np.array([
            np.rad2deg(np.linalg.norm(spatial_rotation_error(t[:4],a[:4]))) for t,a in zip(targets,actual)])
        if self.gravity_qp is not None:
            self.horizontal_diagnostics=self.measure_horizontal(self.q,self.gravity_qp)
            self.horizontal_diagnostics["rate_residual"]=result.diagnostics.horizontal_rate_residual
            self.horizontal_diagnostics["task_degenerate"]=result.diagnostics.horizontal_degenerate
        self.accepted=True
        self.reason=("QP tracking; width joystick active" if progress>=1.
                     and max(self.contact_errors)<5. and max(self.alignment_rotation_errors)<5.
                     else f"QP aligning {100*progress:.1f}%; width held")
        return self.state()
