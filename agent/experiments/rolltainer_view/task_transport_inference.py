"""Causal operational cycle inference over immutable raw observer evidence."""
import math

RELEASE_STATES={'RELEASE_PENDING','RELEASE_PENDING_VISUAL','RELEASE_PENDING_TACTILE',
                'PARTIAL_RELEASE_CANDIDATE','RELEASED_CANDIDATE'}
STAGES={'CHECK_GRASP','TRANSPORT','CHECK_RELEASE','RETURN_HOME','APPROACH'}


class TaskTransportInference:
    def __init__(self,motion_dwell=.2,max_dt=.25):
        self.motion_dwell=motion_dwell;self.max_dt=max_dt;self.initial_pallet_points=None
        self.cycle_id=None;self.stage=None;self.grasp_history=False
        self.trigger_source=None;self.motion_since=None;self.motion_reference=None
        self.last_time=None;self.motion_dwell_value=0.;self.rolltainer_enrolled=False
        self.historical_target=None;self.release_source=None;self.release_history_source=None
        self.release_entry_frame=None;self.release_consumed=False
        self.visual_release_since=None;self.last_visual_release_time=None

    def reset_cycle(self,cycle):
        self.cycle_id=cycle;self.stage=None;self.grasp_history=False;self.trigger_source=None
        self.motion_since=None;self.motion_reference=None;self.motion_dwell_value=0.
        self.historical_target=None;self.release_source=None;self.release_history_source=None
        self.release_entry_frame=None;self.release_consumed=False
        self.visual_release_since=None;self.last_visual_release_time=None

    def step(self,row,motion,banks,fusion=None):
        fusion=fusion or {};motion=motion or {}
        now=row.get('image_receive_time_s');cycle=row.get('cycle_id');frame=row.get('frame')
        if cycle!=self.cycle_id:self.reset_cycle(cycle)
        pallet_banks=[b for b in banks or [] if b.get('zone')=='PALLET' and len(b.get('xy') or [])>0]
        roll_present=any(b.get('zone')=='ROLLTAINER' for b in banks or [])
        if roll_present:self.rolltainer_enrolled=True
        usable=max((sum(bool(x) for x in b.get('usable',[])) for b in pallet_banks),default=None)
        if self.initial_pallet_points is None and pallet_banks:self.initial_pallet_points=len(pallet_banks[0]['xy'])
        scores={}
        for bank in banks or []:
            if bank.get('zone') in ('PALLET','ROLLTAINER'):
                scores[bank['zone']]=max(len(bank.get('inlier_ids') or []),scores.get(bank['zone'],-1))
        pallet_score=scores.get('PALLET');roll_score=scores.get('ROLLTAINER')
        score_delta=None if pallet_score is None or roll_score is None else pallet_score-roll_score

        new_grasp=(row.get('fusion_event')=='FUSED_GRASP_CANDIDATE' or fusion.get('event')=='FUSED_GRASP_CANDIDATE')
        raw_confirmed=row.get('release_confirmed_candidate') is True
        explicit_source=None
        if raw_confirmed:explicit_source='RAW_RELEASE_CONFIRMED'
        elif row.get('phase')=='CHECK_RELEASE':explicit_source='RAW_CHECK_RELEASE'
        elif fusion.get('event')=='FUSED_RELEASE_CANDIDATE':explicit_source='FUSION_RELEASE_EVENT'
        elif fusion.get('state') in RELEASE_STATES:explicit_source='FUSION_RELEASE_STATE'

        candidate=next((c for c in (fusion.get('visual') or {}).get('candidates',[])
                        if c.get('id')==self.historical_target and c.get('fresh') is True),None)
        separated_current=False;recovered=False
        if candidate is not None and self.grasp_history:
            width=candidate.get('width');gaps=candidate.get('gaps');hands=candidate.get('hands')
            separated_current=(isinstance(width,(int,float)) and math.isfinite(width) and width>0
                and isinstance(gaps,list) and len(gaps)==2
                and all(isinstance(x,(int,float)) and math.isfinite(x) for x in gaps)
                and isinstance(hands,list) and len(set(hands))==2
                and min(gaps)>=max(6.,.05*width))
            contiguous=(isinstance(now,(int,float)) and isinstance(self.last_visual_release_time,(int,float))
                        and 0<now-self.last_visual_release_time<=self.max_dt)
            if separated_current:
                self.visual_release_since=(self.visual_release_since if contiguous and self.visual_release_since is not None else now)
                self.last_visual_release_time=now;recovered=now-self.visual_release_since>=.2-1e-9
            else:self.visual_release_since=None;self.last_visual_release_time=None
        else:self.visual_release_since=None;self.last_visual_release_time=None

        if new_grasp and explicit_source is None:
            target=fusion.get('target_id',row.get('target_id'))
            reconfirm=(self.stage=='TRANSPORT' and self.grasp_history and not self.release_consumed
                       and target==self.historical_target)
            if not reconfirm:
                self.stage='CHECK_GRASP';self.grasp_history=True;self.trigger_source=None
                self.motion_since=None;self.motion_reference=None;self.motion_dwell_value=0.
                self.historical_target=target
                self.release_source=None;self.release_history_source=None;self.release_entry_frame=None
                self.release_consumed=False;self.visual_release_since=None;self.last_visual_release_time=None
                recovered=False;separated_current=False

        if self.stage=='CHECK_RELEASE' and raw_confirmed:
            self.release_source='RAW_RELEASE_CONFIRMED'
            self.release_history_source='RAW_RELEASE_CONFIRMED'

        release_entered=False
        release_candidate=(explicit_source is not None or recovered)
        if release_candidate and self.grasp_history and not self.release_consumed and self.stage!='CHECK_RELEASE':
            self.stage='CHECK_RELEASE';self.release_source=explicit_source or 'RECOVERED_VISUAL_SEPARATION'
            self.release_history_source=self.release_source;self.release_entry_frame=frame;release_entered=True
            self.trigger_source=None;self.motion_since=None;self.motion_reference=None;self.motion_dwell_value=0.

        return_entered=False;approach_entered=False
        if self.stage=='CHECK_RELEASE' and not release_entered:
            empty=(fusion.get('state')=='NO_CONFIRMED_GRASP' and row.get('near_box') is not True
                   and row.get('hold_supported') is not True)
            moving=motion.get('valid') is True and motion.get('non_static') is True
            hand_clear=(self.release_history_source!='RECOVERED_VISUAL_SEPARATION' or separated_current)
            if empty and moving and hand_clear:
                self.stage='RETURN_HOME';self.release_consumed=True;self.grasp_history=False
                self.release_source=None;return_entered=True
        elif self.stage=='RETURN_HOME' and score_delta is not None and score_delta>=5:
            self.stage='APPROACH';approach_entered=True

        transport_trigger=False
        if self.stage=='CHECK_GRASP' and not release_candidate and not new_grasp:
            continuous=(isinstance(now,(int,float)) and isinstance(self.last_time,(int,float))
                        and 0<now-self.last_time<=self.max_dt)
            moving=motion.get('valid') is True and motion.get('non_static') is True and continuous
            reference=motion.get('reference_id')
            if not moving or reference!=self.motion_reference:self.motion_since=None;self.motion_dwell_value=0.
            self.motion_reference=reference if moving else None
            if moving:
                self.motion_since=now if self.motion_since is None else self.motion_since
                self.motion_dwell_value=max(0.,now-self.motion_since)
            motion_trigger=(self.motion_since is not None and now-self.motion_since>=self.motion_dwell-1e-9)
            fallback=(not self.rolltainer_enrolled and usable is not None and self.initial_pallet_points is not None
                      and self.initial_pallet_points>0 and usable<=.20*self.initial_pallet_points)
            raw_transport=row.get('phase') in ('TRANSPORT','TRANSPORT_PENDING_LIFT')
            if motion_trigger or fallback or raw_transport:
                self.stage='TRANSPORT';transport_trigger=True
                self.trigger_source=('BACKGROUND_NON_STATIC' if motion_trigger else
                                     'PALLET_VISIBLE_20_PERCENT' if fallback else 'RAW_TRANSPORT_PHASE')
        self.last_time=now
        return self.result(transport_trigger,release_entered,return_entered,approach_entered,
                           usable,motion,pallet_score,roll_score,score_delta,separated_current)

    def result(self,transport_trigger,release_entered,return_entered,approach_entered,usable,motion,pallet_score,roll_score,score_delta,separated_current):
        return dict(operational_stage=self.stage,inferred_transport=self.stage=='TRANSPORT',
            transport_trigger_now=transport_trigger,trigger_source=self.trigger_source,
            grasp_history=self.grasp_history,initial_pallet_points=self.initial_pallet_points,
            pallet_usable_points=usable,motion_dwell_seconds=self.motion_dwell_value,
            rolltainer_enrolled=self.rolltainer_enrolled,
            release_priority_active=self.stage=='CHECK_RELEASE',release_priority_source=self.release_source,
            release_history_source=self.release_history_source,release_entered_now=release_entered,
            return_entered_now=return_entered,approach_entered_now=approach_entered,
            release_consumed=self.release_consumed,current_historical_target_separated=separated_current,
            recovered_visual_seconds=(0. if self.visual_release_since is None or self.last_visual_release_time is None else max(0.,self.last_visual_release_time-self.visual_release_since)),
            historical_grasp_target=self.historical_target,pallet_score=pallet_score,
            rolltainer_score=roll_score,score_delta=score_delta,motion_evidence=motion)


def apply_effective_phase(row,inference):
    result=dict(row);raw=row.get('phase');result['raw_phase']=raw
    stage=inference.get('operational_stage')
    if stage in STAGES:result['phase']=stage
    result.update({k:v for k,v in inference.items() if k!='motion_evidence'})
    return result
