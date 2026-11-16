"""Compose neutral TOW3 commands with the transport-independent object QP."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from igris_pyroki.object_live import LiveObjectController

from .tow3_adapter import AdaptedTow3Command
from .gravity import IgrisGravityAdapter


@dataclass(frozen=True)
class TeleopState:
    q: np.ndarray
    mode: str
    accepted: bool
    enabled: bool
    reason: str
    width_m: float
    waist_yaw_rad: float
    qp_state: dict


class ObjectTeleopController:
    def __init__(
        self,
        qp: LiveObjectController,
        *,
        initially_enabled: bool = False,
        transition_duration_s: float = 1.0,
        gravity_adapter: IgrisGravityAdapter | None = None,
    ):
        if not np.isfinite(transition_duration_s) or transition_duration_s <= 0.0:
            raise ValueError("transition_duration_s must be finite and positive")
        self.qp = qp
        self.gravity_adapter = gravity_adapter
        self.enabled = bool(initially_enabled)
        self.transition_duration_s = float(transition_duration_s)
        self.waist_yaw = float(qp.q[0])
        self._last: TeleopState | None = None
        self._transition_source_arm: np.ndarray | None = None
        self._transition_elapsed_s = 0.0
        self.arm_hold=False

    def _advance_waist(self,q,adapted,dt):
        if not (adapted.command.source_fresh and adapted.command.controls_fresh):
            return 'waist held: stale input'
        candidate=q.copy()
        candidate[0]=np.clip(self.waist_yaw+.4*float(adapted.waist_axis)*min(max(dt,0.),.05),-np.pi,np.pi)
        self.waist_yaw=float(candidate[0])
        return 'waist joystick active'

    def _start_transition(self) -> None:
        source = self.qp.q if self._last is None else self._last.q
        self._transition_source_arm = np.asarray(source[15:29], dtype=float).copy()
        self._transition_elapsed_s = 0.0

    def _blend_transition(self, q: np.ndarray, dt: float) -> tuple[np.ndarray, float | None]:
        if self._transition_source_arm is None:
            return q, None
        self._transition_elapsed_s += min(max(float(dt), 0.0), 0.05)
        progress = min(1.0, self._transition_elapsed_s / self.transition_duration_s)
        blend = progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))
        q[15:29] = (
            (1.0 - blend) * self._transition_source_arm + blend * q[15:29]
        )
        if progress >= 1.0:
            self._transition_source_arm = None
        return q, progress

    def update(self, adapted: AdaptedTow3Command, *, now: float, dt: float,
               igris_snapshot=None) -> TeleopState:
        enabled_before = self.enabled
        hold_before=self.arm_hold
        if adapted.enable_toggle:
            self.enabled = not self.enabled
        if not self.enabled:
            self._transition_source_arm = None
            if self._last is None:
                q = self.qp.q.copy()
                qp_state = self.qp.state()
            else:
                q = self._last.q.copy()
                qp_state = dict(self._last.qp_state)
            qp_state["horizontal"] = {"enabled": self.qp.horizontal_config is not None,
                                      "available": False, "reason": "paused; not evaluated"}
            qp_state.pop("output_horizontal", None)
            state = TeleopState(
                q=q, mode="PAUSED", accepted=True, enabled=False,
                reason="left A OFF: hold arms and waist",
                width_m=float(qp_state["width_m"]), waist_yaw_rad=self.waist_yaw,
                qp_state=qp_state,
            )
            self._last = state
            return state
        if adapted.arm_hold_toggle:
            self.arm_hold=not self.arm_hold
        if self.arm_hold:
            q=self.qp.q.copy() if self._last is None else self._last.q.copy()
            qp_state=dict(self.qp.state() if self._last is None else self._last.qp_state)
            reason=self._advance_waist(q,adapted,dt)
            q[0]=self.waist_yaw
            self._transition_source_arm=None
            self.qp.velocity[:]=0.;self.qp.twist[:]=0.
            self.qp.width_rate=0.;self.qp.width_reference_rate=0.
            qp_state.update(q=q.copy(),arm_hold=True)
            qp_state.pop('output_horizontal',None)
            qp_state['horizontal']={'enabled':False,'available':False,'reason':'arm HOLD'}
            state=TeleopState(q=q,mode='ARM_HOLD',accepted=True,enabled=True,
                reason='left B arm HOLD | '+reason,width_m=float(qp_state['width_m']),
                waist_yaw_rad=self.waist_yaw,qp_state=qp_state)
            self._last=state
            return state
        enable_transition = not enabled_before and self.enabled
        prior_mode = self.qp.mode
        gravity = None
        gravity_error = None
        input_mode=(getattr(self.qp,'object_input_mode','right_contact')
                    if adapted.command.mode_request=='OBJECT' and prior_mode!='QP' else
                    getattr(self.qp,'active_object_input_mode','right_contact'))
        if self.qp.horizontal_config is not None and input_mode!='ee_center':
            try:
                if self.gravity_adapter is None:
                    raise ValueError("explicit IGRIS IMU mounting adapter required")
                gravity = self.gravity_adapter.from_snapshot(igris_snapshot, qp_q31=self.qp.q)
            except (TypeError, ValueError) as exc:
                gravity_error = str(exc)
        qp_state = self.qp.update(adapted.command, now, dt, gravity_qp=gravity)
        if gravity_error is not None:
            qp_state["horizontal"]["input_error"] = gravity_error
        q = np.asarray(qp_state["q"], dtype=float).copy()
        q[0] = self.waist_yaw
        requested_mode = adapted.command.mode_request
        mode_transition = (
            requested_mode == "OBJECT" and prior_mode != "QP" and qp_state["mode"] == "QP"
        ) or (
            requested_mode == "RAW" and prior_mode != "TOW3" and qp_state["mode"] == "TOW3"
        )
        if enable_transition or mode_transition or hold_before:
            self._start_transition()
        q, transition_progress = self._blend_transition(q, dt)
        projector=getattr(getattr(self.qp,'joint_limits',None),'project_wrist_target',None)
        if qp_state['accepted'] and qp_state['mode']=='TOW3' and projector is not None:
            q,qp_state['tow3_wrist_projection']=projector(q)
            self.qp.q[[20,21,27,28]]=q[[20,21,27,28]]
            qp_state['q']=q.copy()
        if qp_state['accepted']:
            self._advance_waist(q,adapted,dt)
            q[0]=self.waist_yaw
        qp_state['arm_hold']=False
        if gravity is not None and self.qp.object_pose is not None:
            # Record the ACTUAL returned, blended target as well as QP-internal
            # FK. A joint-space transition can temporarily break attachment.
            output_gravity = self.gravity_adapter.from_snapshot(igris_snapshot, qp_q31=q)
            qp_state["output_horizontal"] = self.qp.measure_horizontal(
                q, output_gravity, object_gravity_qp=gravity)
        reason = str(qp_state["reason"])
        if qp_state.get('tow3_wrist_projection',{}).get('applied'):
            reason+=' | wrist PJS input corrected'
        if transition_progress is not None:
            reason = f"mode transition {100.0 * transition_progress:.1f}% | {reason}"
        state = TeleopState(
            q=q, mode=str(qp_state["mode"]), accepted=bool(qp_state["accepted"]),
            enabled=True, reason=reason,
            width_m=float(qp_state["width_m"]), waist_yaw_rad=self.waist_yaw,
            qp_state=qp_state,
        )
        self._last = state
        return state
