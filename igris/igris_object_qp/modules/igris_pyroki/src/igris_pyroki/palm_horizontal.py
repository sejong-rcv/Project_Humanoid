"""Gravity-only leveling of palm +Z by rolling about the shared grasp axis.

All vectors and spatial angular velocities are in the SAME QP base frame.
This module does not consume TOW3 orientation, infer heading, or own IO.
"""
from dataclasses import dataclass

import numpy as np

from .bimanual_virtual_object import (
    rotate_vector_wxyz, compose_pose_wxyz_xyz, normalize_hands_wxyz_xyz,
)


def unit_vector(value, name="vector"):
    value = np.array(value, dtype=float, copy=True)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite vector3")
    norm = np.linalg.norm(value)
    if norm < 1e-12:
        raise ValueError(f"{name} must be nonzero")
    return value / norm


@dataclass(frozen=True)
class PalmHorizontalConfig:
    weight: float = 4.0
    gain_s_inv: float = 4.0
    max_correction_rad_s: float = 0.5
    degeneracy_threshold: float = 0.05
    escape_rad_s: float = 0.2

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.degeneracy_threshold >= 1:
            raise ValueError("degeneracy_threshold must be less than one")
        if self.escape_rad_s > self.max_correction_rad_s:
            raise ValueError("escape speed must not exceed correction speed")


@dataclass(frozen=True)
class PalmHorizontalTask:
    normal: np.ndarray
    finger: np.ndarray
    gravity: np.ndarray
    error: float
    angular_row: np.ndarray
    target_rate: float
    reference_projector: np.ndarray
    correction_axis: np.ndarray
    degenerate: bool
    escape_rate: float
    weight: float
    reachable_by_roll: bool

    def rows(self, decision_size):
        """Decision is [qdot, (optional widthdot), v_object, omega_object]."""
        if decision_size < 6:
            raise ValueError("decision must include the six object twist entries")
        task = np.zeros((2 if self.escape_rate != 0. else 1, decision_size))
        task[0, -3:] = self.angular_row
        target = [self.target_rate]
        if self.escape_rate != 0.:
            task[1, -3:] = self.correction_axis
            target.append(self.escape_rate)
        scale = np.sqrt(self.weight)
        return scale * task, scale * np.asarray(target)


def palm_z_axis_in_object(attachments, root_to_palms):
    """Same-direction bisector of both physical palm +Z axes, in object axes.

    Existing contact calibration need not make physical palm +Z equal to
    object +X. Keep attachments unchanged and expose individual residuals.
    """
    hands=normalize_hands_wxyz_xyz(attachments,name="attachments")
    palms=normalize_hands_wxyz_xyz(root_to_palms,name="root_to_palms")
    directions=[rotate_vector_wxyz(compose_pose_wxyz_xyz(h,p)[:4],[0.,0.,1.])
                for h,p in zip(hands,palms,strict=True)]
    return unit_vector(directions[0]+directions[1],"common physical palm +Z")


def virtual_palm_z_axis_in_object(attachments, root_to_palms):
    """Project the common physical fingertip axis onto the box XY plane.

    If parallel to box Z, its projection has no direction: use box +X as
    an explicit deterministic virtual-axis convention, never normalize noise.
    Attachments and physical palm calibration are not modified.
    """
    z=palm_z_axis_in_object(attachments,root_to_palms).copy()
    z[2]=0.
    return np.array([1.,0.,0.]) if np.linalg.norm(z)<1e-6 else unit_vector(z)


def linearize_palm_horizontal(object_wxyz, gravity_qp, config=None, *,
                             finger_axis_object=(1.,0.,0.), reference_angular_velocity=None,
                             forward_qp=None):
    """Level common physical finger axis z; correct ONLY roll about normal n.

    n = object +Y, z = R_Q_O * calibrated common palm +Z.
    For delta_omega = n * phidot: edot = h * phidot,
    h = g dot (n cross z). The row is h*n, NOT the full unconstrained z cross g
    row which could tilt the grasp normal to satisfy this new task. Existing
    orientation tracking keeps its perpendicular components; their commanded
    derivative is feed-forward compensated, then gravity is refreshed per tick.
    """
    c = PalmHorizontalConfig() if config is None else config
    n = unit_vector(rotate_vector_wxyz(object_wxyz, [0., 1., 0.]))
    z = unit_vector(rotate_vector_wxyz(object_wxyz,unit_vector(finger_axis_object)))
    g = unit_vector(gravity_qp, "gravity_qp")
    error = float(g @ z)
    h = float(g @ np.cross(n,z))
    row = h*n
    # e(phi) = a*cos(phi) + b*sin(phi) + offset. Detect genuinely unobservable
    # or unreachable roll, e.g. n parallel to gravity. Never tilt n to escape.
    offset = float((g@n)*(z@n))
    a,b=error-offset,h
    amplitude=float(np.hypot(a,b))
    reachable=abs(offset)<=amplitude+1e-10
    degenerate=abs(h)<c.degeneracy_threshold
    projector=np.eye(3)-np.outer(n,n) if amplitude>1e-10 else np.eye(3)
    feedforward=0.
    if reference_angular_velocity is not None:
        reference=np.asarray(reference_angular_velocity,dtype=float)
        if reference.shape!=(3,) or not np.isfinite(reference).all():
            raise ValueError("finite reference angular velocity required")
        feedforward=float(np.cross(z,g) @ (projector@reference))
    target=float(np.clip(-c.gain_s_inv*error-feedforward,
                        -c.max_correction_rad_s*abs(h),c.max_correction_rad_s*abs(h)))
    escape=0.
    if degenerate and reachable and amplitude>1e-10 and abs(error)>1e-8:
        phase=np.arctan2(b,a)
        angle=np.arccos(np.clip(-offset/amplitude,-1.,1.))
        choices=(np.array([phase+angle,phase-angle])+np.pi)%(2*np.pi)-np.pi
        escape=float(np.sign(choices[np.argmin(abs(choices))])*c.escape_rad_s)
    if forward_qp is not None:
        forward=unit_vector(forward_qp,"forward_qp")
        if reachable and amplitude>1e-10:
            phase=np.arctan2(b,a)
            angle=np.arccos(np.clip(-offset/amplitude,-1.,1.))
            choices=(np.array([phase+angle,phase-angle])+np.pi)%(2*np.pi)-np.pi
            # The scalar horizontal condition has two roots. Select the root
            # facing the robot, not the world, forward direction. A directed
            # roll row also escapes an already-horizontal backward solution.
            axes=[z*np.cos(phi)+np.cross(n,z)*np.sin(phi)
                  +n*(n@z)*(1-np.cos(phi)) for phi in choices]
            scores=np.array([forward@axis for axis in axes])
            best=int(np.argmax(scores)) if abs(scores[0]-scores[1])>1e-8 else int(np.argmin(abs(choices)))
            rate=float(np.clip(c.gain_s_inv*choices[best],
                               -c.max_correction_rad_s,c.max_correction_rad_s))
            target=h*rate
            escape=rate
    return PalmHorizontalTask(n,z,g,error,row,target,projector,n,
                             degenerate,escape,c.weight,reachable)


def horizontal_error_deg(normal, gravity):
    """Signed angle from the horizontal plane, not Euler roll/pitch."""
    return float(np.degrees(np.arcsin(np.clip(
        unit_vector(normal) @ unit_vector(gravity), -1., 1.))))
