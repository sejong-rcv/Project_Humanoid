"""TOW3 position-demand governor. Not a physical torque ceiling.

No force release: preserve accepted support reference. Only final TOW3 samples
are modified. PJS couples each wrist pair; rising/sustained wrist load also
slows both proximal arms. No target queue and no motor torque command writes.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
from collections import deque
import numpy as np
from .wrist_pjs_numpy import wrist_motor

WRISTS = np.array([19,20,21,26,27,28])
PROXIMAL = np.array([15,16,17,18,22,23,24,25])


@dataclass(frozen=True)
class LoadSettings:
    onset_nm: float
    full_nm: float
    release_nm: float
    max_state_age_s: float = .1
    rise_nm: float = .15
    rise_dwell_s: float = .1
    recovery_s: float = .5
    prediction_enabled: bool = False
    prediction_window_s: float = .060
    prediction_horizon_s: float = .080
    prediction_attack_s: float = .040
    prediction_recovery_s: float = .100
    prediction_scale_floor: float = .60
    prediction_uplift_fraction: float = .50
    prediction_noise_rise_nm: float = .05

    def __post_init__(self):
        if type(self.prediction_enabled) is not bool:
            raise ValueError('prediction_enabled must be boolean')
        numeric=(self.onset_nm,self.full_nm,self.release_nm,self.max_state_age_s,
                 self.rise_nm,self.rise_dwell_s,self.recovery_s,
                 self.prediction_window_s,self.prediction_horizon_s,
                 self.prediction_attack_s,self.prediction_recovery_s,
                 self.prediction_noise_rise_nm)
        number_types=(int,float,np.integer,np.floating)
        if not all(not isinstance(x,bool) and isinstance(x,number_types)
                   and np.isfinite(x) and x>0 for x in numeric):
            raise ValueError('finite positive load settings required')
        if not self.release_nm < self.onset_nm < self.full_nm <= 8.:
            raise ValueError('require release < onset < full <= user reference 8 Nm')
        for name,value in (('prediction_scale_floor',self.prediction_scale_floor),
                           ('prediction_uplift_fraction',self.prediction_uplift_fraction)):
            upper=.50 if name=='prediction_uplift_fraction' else 1.
            lower=.60 if name=='prediction_scale_floor' else 0.
            range_ok=(lower<=value<=upper if name=='prediction_scale_floor'
                      else lower<value<=upper) if isinstance(value,number_types) else False
            if (isinstance(value,bool) or not isinstance(value,number_types)
                    or not np.isfinite(value) or not range_ok):
                interval='[0.60, 1]' if name=='prediction_scale_floor' else '(0, 0.50]'
                raise ValueError(name+' must be finite in '+interval)


def _project_pair(desired, a, b, cap):
    """Nearest 2D increment in halfspaces and velocity box; zero is feasible."""
    a=np.vstack((a,np.eye(2),-np.eye(2)))
    b=np.r_[b,cap,cap]
    def feasible(x): return np.all(a@x<=b+1e-12)
    if feasible(desired): return desired.copy()
    candidates=[np.zeros(2)] if feasible(np.zeros(2)) else []
    for i in range(len(b)):
        norm=a[i]@a[i]
        if norm>1e-20:
            x=desired-a[i]*((a[i]@desired-b[i])/norm)
            if feasible(x): candidates.append(x)
        for j in range(i):
            matrix=a[[i,j]]
            if abs(np.linalg.det(matrix))>1e-12:
                x=np.linalg.solve(matrix,b[[i,j]])
                if feasible(x): candidates.append(x)
    if not candidates:
        raise ValueError('empty local motor increment projection')
    return min(candidates,key=lambda x:np.sum((x-desired)**2))


class TowLoadGovernor:
    def __init__(self, settings):
        self.settings=settings
        self.reset()

    def reset(self):
        # ``scales`` remains the legacy raw-load state. Prediction never writes it.
        self.scales=np.ones(6)
        self.predictive_scales=np.ones(6)
        self.prediction_history=deque(maxlen=32)
        self.prediction_key=None
        self.above=np.zeros(6)
        self.entry=np.zeros(6)
        self.common=1.
        self.escalated=False
        self.last_stamp=None
        self.last_command=None
        self.diagnostics={'active':False,'reason':'not_normal_tow3'}

    def _prediction_metadata(self, raw):
        """Return (sequence, source seconds, receive seconds), without mixing clocks."""
        header=raw.get('source_header')
        if not isinstance(header,dict): raise ValueError('prediction metadata missing header')
        sequence=header.get('sequence'); timestamp=header.get('timestamp')
        if (isinstance(sequence,bool) or not isinstance(sequence,(int,np.integer)) or sequence<0
                or not isinstance(timestamp,dict)):
            raise ValueError('prediction metadata invalid header')
        sec=timestamp.get('sec'); nanosec=timestamp.get('nanosec')
        if (isinstance(sec,bool) or isinstance(nanosec,bool)
                or not isinstance(sec,(int,np.integer)) or not isinstance(nanosec,(int,np.integer)) or sec<0
                or not 0<=nanosec<1_000_000_000):
            raise ValueError('prediction metadata invalid timestamp')
        receive=raw.get('receive_monotonic_s')
        try:
            source=float(sec)+float(nanosec)*1e-9
        except (OverflowError,ValueError,TypeError) as exc:
            raise ValueError('prediction metadata invalid timestamp') from exc
        if not np.isfinite(source) or not isinstance(receive,(int,float)) or isinstance(receive,bool) or not np.isfinite(receive):
            raise ValueError('prediction metadata invalid receive stamp')
        return int(sequence),source,float(receive)

    def _predict(self, raw, load):
        """Update a bounded causal fit once per unique, continuous raw packet."""
        cfg=self.settings
        if not cfg.prediction_enabled:
            return np.ones(6),np.zeros(6),load.copy(),False,'disabled',0
        try:
            sequence,source,receive=self._prediction_metadata(raw)
        except (ValueError,OverflowError,TypeError) as exc:
            self.prediction_history.clear(); self.prediction_key=None
            self.predictive_scales[:]=1.
            return self.predictive_scales.copy(),np.zeros(6),load.copy(),False,str(exc),0
        key=(sequence,source,receive)
        if key==self.prediction_key:
            count=len(self.prediction_history)
            return self.predictive_scales.copy(),np.zeros(6),load.copy(),False,'duplicate_snapshot',count
        if self.prediction_key is not None:
            old_sequence,old_source,old_receive=self.prediction_key
            source_dt=source-old_source; receive_dt=receive-old_receive
            if sequence<=old_sequence or source_dt<=0 or receive_dt<=0:
                self.prediction_history.clear(); self.predictive_scales[:]=1.
                reason='metadata_regression'
            elif source_dt>.050 or receive_dt>.050:
                self.prediction_history.clear(); self.predictive_scales[:]=1.
                reason='sample_gap'
            else:
                reason='reacquiring'
        else:
            source_dt=0.; reason='reacquiring'
        self.prediction_key=key
        self.prediction_history.append((source,load.copy()))
        while self.prediction_history and source-self.prediction_history[0][0]>cfg.prediction_window_s:
            self.prediction_history.popleft()
        count=len(self.prediction_history); trend=np.zeros(6); forecast=load.copy(); valid=False
        if count>=4 and source-self.prediction_history[0][0]>=.030:
            times=np.array([x[0]-source for x in self.prediction_history],float)
            values=np.stack([x[1] for x in self.prediction_history])
            denom=float(np.sum((times-times.mean())**2))
            if denom>1e-12:
                trend=np.maximum(0.,np.sum((times-times.mean())[:,None]
                    *(values-values.mean(axis=0)),axis=0)/denom)
                credible=trend*(source-self.prediction_history[0][0])>=cfg.prediction_noise_rise_nm
                fitted=values.mean(axis=0)+trend*(0.-times.mean())
                uplift=np.minimum(trend*cfg.prediction_horizon_s,
                    cfg.prediction_uplift_fraction*(cfg.full_nm-cfg.onset_nm))
                forecast=np.maximum(0.,fitted+np.where(credible,uplift,0.))
                desired=np.maximum(cfg.prediction_scale_floor,np.clip(
                    (cfg.full_nm-forecast)/(cfg.full_nm-cfg.onset_nm),0.,1.))
                desired=np.where(credible,desired,1.)
                valid=bool(np.any(credible)); reason='credible_rise' if valid else 'below_noise_band'
                # A catch-up burst cannot consume source-clock time faster than
                # packets were actually received; the clocks are never subtracted.
                elapsed=min(max(source_dt,0.),max(receive_dt,0.),.050)
                if elapsed>0:
                    attack=1.-np.exp(-elapsed/cfg.prediction_attack_s)
                    recovery=1.-np.exp(-elapsed/cfg.prediction_recovery_s)
                    rate=np.where(desired<self.predictive_scales,attack,recovery)
                    self.predictive_scales += rate*(desired-self.predictive_scales)
        return self.predictive_scales.copy(),trend,forecast,valid,reason,count

    def _hold(self, command, previous, reason):
        q=list(command['q']); q[15:29]=previous[15:29]
        self.diagnostics=dict(active=True,reason=reason,holding=True,
                              physical_torque_cap=False,automatic_release=False)
        return q,dict(self.diagnostics)

    def apply(self, command, state, previous, *, now, dt, context, velocity_caps):
        context=context or {}
        if not (context.get('source')=='send_handover_target'
                and context.get('source_mode')=='TOW3' and context.get('normal_tow3') is True
                and context.get('status')=='TRACKING' and context.get('input_fresh') is True):
            self.reset()
            return list(command['q']),dict(self.diagnostics)
        # No fail-open on missing load feedback. KeyboardInterrupt/SystemExit
        # propagate normally; ordinary numeric/schema failures hold arm targets.
        try:
            return self._apply(command,state,np.asarray(previous,float),now,dt,velocity_caps)
        except (ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError) as exc:
            return self._hold(command,previous,'load_unavailable: '+str(exc))

    def _apply(self, command, state, previous, now, dt, velocity_caps):
        cfg=self.settings
        if command.get('kinematic_modes',[None]*5)[3:] != [1,1]:
            raise ValueError('requires bilateral wrist PJS')
        raw=state.get('load_observation') or {}
        if raw.get('source')!='raw_dds_lowstate' or raw.get('capture_error'):
            raise ValueError('raw LowState missing')
        stamp=raw['receive_monotonic_s']; age=now-stamp
        if not np.isfinite(age) or not 0<=age<=cfg.max_state_age_s:
            raise ValueError('stale LowState')
        motors={s['index']:s for s in raw['motor_states']}
        joints={s['index']:s for s in raw['joint_states']}
        if any(motors[i].get('status_bits')!=0 or joints[i].get('status_bits')!=0 for i in WRISTS):
            raise ValueError('wrist motor/joint status nonzero or unknown')
        tau=np.array([motors[i]['tau_est'] for i in WRISTS],float)
        motor_q=np.array([motors[i]['q'] for i in WRISTS],float)
        candidate=np.asarray(command['q'],float)
        kp=np.asarray(command['kp'],float)[WRISTS]
        cap=np.asarray(velocity_caps,float)*min(dt,.01)
        if (candidate.shape!=(31,) or previous.shape!=(31,) or cap.shape!=(14,)
                or not all(np.isfinite(a).all() for a in [candidate,previous,tau,motor_q,kp,cap])
                or np.any(kp<=0) or np.any(cap<=0)):
            raise ValueError('invalid command/load/gains')
        terms=tuple(tuple(command[k][15:29]) for k in ('kp','kd','dq','tau'))
        if self.last_command is not None and terms!=self.last_command:
            self.last_command=terms
            raise ValueError('gain/velocity/feedforward changed; resync one sample')
        self.last_command=terms
        load=np.abs(tau)
        # Do not count repeated snapshots as new evidence of a growing load.
        if stamp!=self.last_stamp:
            elapsed=0. if self.last_stamp is None else min(max(stamp-self.last_stamp,0.),.05)
            high=load>=cfg.onset_nm
            self.entry=np.where(high & (self.above==0),load,self.entry)
            self.above=np.where(high,self.above+elapsed,0.)
            rising=high & (self.above>=cfg.rise_dwell_s) & (load>=self.entry+cfg.rise_nm)
            self.escalated=bool(self.escalated or rising.any() or (load>=cfg.full_nm).any())
            self.last_stamp=stamp
        wanted=np.clip((cfg.full_nm-load)/(cfg.full_nm-cfg.onset_nm),0.,1.)
        self.scales=np.where(load<=cfg.release_nm,
            np.minimum(1.,self.scales+min(dt,.01)/cfg.recovery_s),np.minimum(self.scales,wanted))
        predictive,trend,forecast,prediction_valid,prediction_reason,prediction_samples=self._predict(raw,load)
        if np.all(load<=cfg.release_nm):
            self.escalated=False
        common_target=float(self.scales.min()) if self.escalated else 1.
        self.common=min(common_target,self.common+min(dt,.01)/cfg.recovery_s)
        delta=np.clip(candidate-previous,-np.r_[np.full(15,np.inf),cap,np.full(2,np.inf)],
                      np.r_[np.full(15,np.inf),cap,np.full(2,np.inf)])
        delta[PROXIMAL]*=self.common
        effective=np.minimum(self.scales,predictive)
        prediction_direction=np.ones(6,dtype=bool)
        details=[]
        for side,ids,slots,yaw,yslot in [('left',[20,21],[1,2],19,0),('right',[27,28],[4,5],26,3)]:
            # Exact target mapping, not FK feedback and not a scalar joint tau cap.
            theta,jac=wrist_motor(side,previous[ids])
            desired=delta[ids].copy()
            # Zero observed torque still needs a nondegenerate constraint to
            # prevent the other motor's projection inventing a new movement.
            sign=np.where(tau[slots]<0,-1.,1.); gain=kp[slots]
            a=sign[:,None]*gain[:,None]*jac
            desired_motor,_=wrist_motor(side,previous[ids]+desired)
            requested=sign*gain*(desired_motor-theta)
            aligned=(theta-motor_q[slots])*tau[slots]>0
            if np.any((load[slots]>=cfg.onset_nm)&~aligned):
                raise ValueError(side+' torque/error sign unresolved')
            # Below onset, prediction is extra authority and requires an
            # unambiguous torque/error direction. Disable only that extra term.
            uncertain=(load[slots]<cfg.onset_nm)&~aligned
            prediction_direction[slots]=~uncertain
            effective[slots]=np.where(uncertain,self.scales[slots],effective[slots])
            bounds=np.maximum(requested,0.)*effective[slots]
            lower=np.minimum(requested,0.)
            corrected=desired.copy() if np.all(effective[slots]==1.) else _project_pair(
                desired,np.vstack((a,-a)),np.r_[bounds,-lower],cap[np.array(ids)-15])
            # Retraction onto the curved motor boundary, not repeated scaling
            # of a tangent vector (which can erase a feasible unloading move).
            for _ in range(8):
                if np.all(effective[slots]==1.): break
                final,final_j=wrist_motor(side,previous[ids]+corrected)
                exact=sign*gain*(final-theta)
                if np.all(exact<=bounds+1e-9) and np.all(exact>=lower-1e-9): break
                tangent=sign[:,None]*gain[:,None]*final_j
                linear_offset=-exact+tangent@corrected
                corrected=_project_pair(desired,np.vstack((tangent,-tangent)),
                    np.r_[bounds+linear_offset,-lower-linear_offset],cap[np.array(ids)-15])
            else: corrected[:]=0.
            delta[ids]=corrected
            yaw_loading=tau[yslot]*delta[yaw]>0
            if load[yslot]>=cfg.onset_nm and (previous[yaw]-motor_q[yslot])*tau[yslot]<=0:
                raise ValueError(side+' yaw torque/error sign unresolved')
            if load[yslot]<cfg.onset_nm and (previous[yaw]-motor_q[yslot])*tau[yslot]<=0:
                prediction_direction[yslot]=False
                effective[yslot]=self.scales[yslot]
            if yaw_loading: delta[yaw]*=effective[yslot]
            details.append(dict(side=side,motor_bound_proxy_nm=bounds.tolist(),
                                motor_lower_proxy_nm=lower.tolist(),
                                accepted_delta_rad=corrected.tolist()))
        result=candidate.copy(); result[15:29]=(previous+delta)[15:29]
        if self.common==1. and np.all(effective==1.):
            result=candidate.copy()
        self.diagnostics=dict(active=True,reason='load_governed',motor_raw_tau_nm=tau.tolist(),
            motor_abs_tau_nm=load.tolist(),
            motor_temperature_c=[_display_temperature(motors[i].get('temperature')) for i in WRISTS],
            motor_scales=effective.tolist(),raw_motor_scales=self.scales.tolist(),
            predictive_motor_scales=predictive.tolist(),effective_motor_scales=effective.tolist(),
            prediction_trend_nm_s=trend.tolist(),prediction_forecast_nm=forecast.tolist(),
            prediction_valid=prediction_valid,prediction_reason=prediction_reason,
            prediction_sample_count=prediction_samples,
            prediction_direction_enabled=prediction_direction.tolist(),
            prediction_direction_reason=['eligible' if value else 'torque_error_unresolved_below_onset'
                                         for value in prediction_direction],
            proximal_common_scale=self.common,raw_proximal_common_scale=self.common,
            raw_escalated=self.escalated,
            persistent_load=self.escalated,physical_torque_cap=False,automatic_release=False,
            state_age_s=age,pairs=details)
        return result.tolist(),dict(self.diagnostics)


def _display_temperature(value):
    # Optional diagnostics must never change the command or trip the governor.
    if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
        return float(value)
    return None


def validate_session_config(config):
    """Explicit per-session override, including OFF overriding inherited env."""
    if not isinstance(config, dict) or type(config.get('enabled')) is not bool:
        raise ValueError('load governor enabled must be boolean')
    if not config['enabled']:
        return {'enabled': False}
    return dict(enabled=True, settings=LoadSettings(**config['settings']).__dict__.copy())


def default_console_config():
    """Fresh GUI-session defaults; standalone CLI remains explicitly opt-in."""
    return dict(enabled=True, settings=LoadSettings(
        onset_nm=4.8, full_nm=5.6, release_nm=4.0,
        prediction_enabled=False).__dict__.copy())


def write_session_config(directory, config):
    # None preserves the standalone CLI environment-variable path.
    if config is not None:
        from .simulator_ipc import write_packet
        write_packet(Path(directory)/'tow_load_filter_config.json', validate_session_config(config))


def report_governor(motion, directory, now):
    from .simulator_ipc import write_packet
    governor=getattr(motion, '_tow_load_filter', None)
    packet=dict(at=now, enabled=governor is not None,
                settings=governor.settings.__dict__ if governor else None)
    packet.update(governor.diagnostics if governor else dict(active=False, reason='disabled'))
    write_packet(Path(directory)/'tow_load_filter_status.json', packet)


@contextmanager
def governor_from_environment(motion, directory=None):
    """Explicit JSON opt-in for a FUTURE session. No live reload/auto-enable."""
    session_path=Path(directory)/'tow_load_filter_config.json' if directory is not None else None
    if session_path is not None and session_path.exists():
        config=validate_session_config(json.loads(session_path.read_text()))
        settings=LoadSettings(**config['settings']) if config['enabled'] else None
    else:
        path=os.environ.get('IGRIS_TOW_LOAD_GOVERNOR_CONFIG')
        settings=LoadSettings(**json.loads(Path(path).read_text())) if path else None
    if settings is None:
        yield None
        return
    governor=TowLoadGovernor(settings)
    motion.set_tow_load_filter(governor)
    try:
        yield governor
    finally:
        motion.set_tow_load_filter(None)
