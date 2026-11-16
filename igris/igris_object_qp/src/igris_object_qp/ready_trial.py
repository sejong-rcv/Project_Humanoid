"""Bounded arms-only playback for a cleared-workspace READY trial."""
import numpy as np
import time
import logging
from igris_core import URDF_JOINT_NAMES
from .core_limits import CoreArmLimits


def plan_ready(recording, measured, velocity=.5):
    if recording.get('ready_execution_error'):
        raise ValueError(recording['ready_execution_error'])
    if not np.isfinite(velocity) or velocity <= 0:
        raise ValueError('velocity must be positive and finite')
    samples=recording['samples']
    q=np.asarray([s['q31'] for s in samples],float)
    t=np.asarray([s['t_s'] for s in samples],float)
    measured=np.asarray(measured,float)
    if q.ndim!=2 or q.shape[1]!=31 or len(q)<2 or measured.shape!=(31,) or not np.isfinite(q).all() or not np.isfinite(measured).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('invalid READY recording or measured pose')
    limits=CoreArmLimits()
    limits.validate(measured)
    for pose in q:limits.validate(pose)
    plan=[];previous=measured.copy()
    # Slow initial alignment, preserving all unowned coordinates.
    for step in range(1,151):
        u=step/150;s=u**3*(10+u*(-15+6*u))
        target=measured.copy();target[15:29]=measured[15:29]+s*(q[0,15:29]-measured[15:29])
        limits.validate(target)
        duration=max(.02,1.875*float(np.max(np.abs(target[15:29]-previous[15:29])))/velocity*1.01)
        plan.append((target[15:29].tolist(),duration));previous=target
    for i in range(1,len(q)):
        duration=max(.02,float(t[i]-t[i-1]),1.875*float(np.max(np.abs(q[i,15:29]-previous[15:29])))/velocity*1.01)
        plan.append((q[i,15:29].tolist(),duration));previous=q[i]
    return plan


class TimedReadyPlan(list):
    """Logging-compatible plan with a recorded-time arm trajectory."""
    pass


READY_REPLAY_VELOCITY_RAD_S = 1.5
READY_CONVERTED_VELOCITY_RAD_S = 1.0


def _connection_to_start(start_arms, current, velocity):
    """Slow quintic entry from the command origin actually owned by Core."""
    current = np.asarray(current, float)
    if current.shape != (31,) or not np.isfinite(current).all():
        raise ValueError('READY connection needs 31 finite current command positions')
    CoreArmLimits().validate(current)
    if np.max(np.abs(current[15:29]-start_arms)) <= 1e-8:
        return []
    endpoint = current.copy()
    endpoint[15:29] = start_arms
    prefix = dict(samples=[dict(t_s=0., q31=endpoint.tolist()),
                           dict(t_s=1., q31=endpoint.tolist())])
    return plan_ready(prefix, current, velocity)[:150]


def plan_operator_ready(recording, measured, velocity=.5, *, reverse=False):
    """Only recorded READY/GoTOHome playback gets the scoped velocity allowance."""
    replay_velocity=recording.get('replay_velocity_limit_rad_s',READY_REPLAY_VELOCITY_RAD_S)
    if not np.isfinite(replay_velocity) or not 0<replay_velocity<=READY_REPLAY_VELOCITY_RAD_S:
        raise ValueError('invalid READY replay velocity limit')
    plan=plan_timed_ready(recording,measured,replay_velocity,
                            reverse=reverse,connection_velocity=velocity)
    plan.use_ready_gains=True
    return plan


def plan_init_pose(recording, current, velocity=.5, *, already_operating=False):
    """First Init replays READY; later Init connects only to its final arm pose."""
    selected=recording
    if already_operating:
        endpoint=list(recording['samples'][-1]['q31'])
        selected={**recording,'samples':[dict(t_s=0.,q31=endpoint),
                                         dict(t_s=.01,q31=endpoint.copy())]}
    plan=plan_operator_ready(selected,current,velocity)
    plan.direction='endpoint' if already_operating else 'forward'
    return plan


def plan_timed_ready(recording, measured, velocity=.5, *, reverse=False, connection_velocity=None):
    connection_velocity=velocity if connection_velocity is None else connection_velocity
    if not np.isfinite(connection_velocity) or connection_velocity<=0:
        raise ValueError('connection_velocity must be positive and finite')
    # Reuse the existing position/PJS checks, but NOT its per-row timing.
    plan_ready(recording, measured, velocity)
    t=np.asarray([s['t_s'] for s in recording['samples']],float)
    q=np.asarray([s['q31'][15:29] for s in recording['samples']],float)
    if t[0]!=0:raise ValueError('READY timeline must start at zero')
    if reverse:t=t[-1]-t[::-1];q=q[::-1].copy()
    duration=float(t[-1])
    grid=np.r_[np.arange(0.,duration,.01),duration]
    poses=np.column_stack([np.interp(grid,t,q[:,j]) for j in range(14)])
    speeds=np.abs(np.diff(poses,axis=0))/np.diff(grid)[:,None]
    peak=float(speeds.max())
    if peak>velocity+1e-9:
        axis=int(np.unravel_index(np.argmax(speeds),speeds.shape)[1])+15
        raise ValueError(f'READY original timing requires {peak:.3f} rad/s at '
                         f'{URDF_JOINT_NAMES[axis]}; configured limit={velocity:g} rad/s. '
                         'Timing and limits were not changed.')
    # Connection to the selected endpoint is separate from recorded duration.
    connection=_connection_to_start(q[0],measured,connection_velocity)
    plan=TimedReadyPlan(connection+[(pose.tolist(),float(dt)) for pose,dt in zip(poses[1:],np.diff(grid))])
    plan.connection=connection;plan.times=t;plan.poses=q;plan.duration=duration
    plan.velocity=velocity;plan.reverse=reverse;plan.peak=peak
    plan.connection_velocity=connection_velocity
    plan.playback_times=grid
    plan.playback_poses=poses
    return plan


def execute_timed_ready(motion,plan,stopped,report,clock):
    if getattr(plan,'captured_arm_gains',None) is not None:
        from .ready_gains import enter_pose_gains
        report('SETTING_CAPTURED_LOWCMD_GAINS')
        if not enter_pose_gains(motion,plan.captured_arm_gains,stopped):return 'CANCELLED'
    elif getattr(plan,'use_ready_gains',False):
        from .ready_gains import enter_ready_gains
        report('SETTING_READY_GAINS')
        if not enter_ready_gains(motion,stopped):return 'CANCELLED'
    if stopped():return 'CANCELLED'
    # The worker plans before QP/FK warmup and Motion.__enter__. Core snapshots
    # its command origin again afterwards. Reusing the old first entry target
    # can jump back to that stale pose within 20ms even if replay itself is slow.
    # Rebuild only the entry; retain the recorded path and its timing verbatim.
    current=getattr(motion,'_current_q',None)
    if current is not None:
        velocity=min(plan.connection_velocity,getattr(motion,'_max_velocity_rad_s',plan.connection_velocity))
        plan.connection=_connection_to_start(plan.poses[0],current,velocity)
        plan.connection_origin_q31=list(current)
        plan.connection_velocity=velocity
        logging.getLogger(__name__).info(
            'READY entry rebased from Core current command: reverse=%s duration_s=%.6f velocity_rad_s=%.6f',
            plan.reverse,sum(dt for _,dt in plan.connection),velocity)
    report('CONNECTING_GOTOHOME' if plan.reverse else 'CONNECTING_READY')
    for arms,duration in plan.connection:
        if stopped():return 'CANCELLED'
        motion.servo(dict(zip(URDF_JOINT_NAMES[15:29],arms)),duration=duration)
    report('PLAYING_GOTOHOME' if plan.reverse else 'PLAYING_READY')
    start=clock()
    previous=plan.poses[0].copy()
    late_steps=0;max_lag=0.;next_warning=start
    # Advance the recorded timeline, not wall time. A delayed sender must not
    # skip ahead and compress the missing motion into a single 10ms command.
    for cursor,target in zip(plan.playback_times[1:],plan.playback_poses[1:]):
        if stopped():return 'CANCELLED'
        if np.max(np.abs(target-previous))/.01>plan.velocity+1e-8:
            raise RuntimeError('READY resampled trajectory exceeds velocity budget')
        before=clock()
        result=motion.servo(dict(zip(URDF_JOINT_NAMES[15:29],target)),duration=.01,interpolation='linear',
                           velocity_limits=dict.fromkeys(URDF_JOINT_NAMES[15:29],plan.velocity))
        if result and result.get('boundary_projected'):
            raise RuntimeError('READY target projected by core; timed playback stopped')
        previous=target
        now=clock();lag=max(0.,now-before-.01)
        max_lag=max(max_lag,lag)
        if lag>.01:
            late_steps+=1
            if now>=next_warning:
                logging.getLogger(__name__).warning(
                    'READY playback delayed %.1f ms at %.3f/%.3f s; '
                    'timeline extended, no catch-up jump',lag*1000,cursor,plan.duration)
                next_warning=now+1.
    logging.getLogger(__name__).info(
        'READY playback completed: reverse=%s recorded_s=%.6f elapsed_s=%.6f '
        'late_steps=%d max_step_lag_ms=%.3f',
        plan.reverse,plan.duration,clock()-start,late_steps,max_lag*1000)
    return 'ENDED'


def execute_ready(motion, plan, stopped, report, *, clock=time.monotonic):
    if isinstance(plan,TimedReadyPlan):
        return execute_timed_ready(motion,plan,stopped,report,clock)
    report('MOVING_READY')
    for arms,duration in plan:
        if stopped():return 'CANCELLED'
        motion.servo(dict(zip(URDF_JOINT_NAMES[15:29],arms)),duration=duration)
    return 'ENDED'
