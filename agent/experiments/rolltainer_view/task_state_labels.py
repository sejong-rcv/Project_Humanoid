"""Task interpretation is separate from direct observations and physical verification."""
import math

LABELS=dict(MOVE_TO_PALLET='초기 · 팔레트로 이동',APPROACH='팔레트에서 박스로 접근',CHECK_GRASP='파지 확인',
            TRANSPORT='롤테이너로 이송',CHECK_RELEASE='릴리즈 판별',
            RETURN_HOME='팔레트로 복귀',UNRESOLVED='단계 확인 중')


def empty_hands_confirmed(row):
    """Conservative current-frame evidence; no detection alone never proves empty."""
    visual=row.get('visual') or {};tactile=row.get('tactile') or {}
    hands=visual.get('hands',[])
    if (row.get('state')!='NO_CONFIRMED_GRASP' or row.get('target_id') is not None
            or len(set(hands))!=2):return False
    if not all(tactile.get(s,{}).get('valid') is True and tactile[s].get('state')=='OFF'
               for s in ['left','right']):return False
    return not any(c.get('fresh') and c.get('between') and max(c.get('gaps',[0,0]))<=10
                   for c in visual.get('candidates',[]))


class TaskStateInference:
    def __init__(self,initial_empty_hands=False):
        self.cycle_id=None
        self.state='UNRESOLVED'
        self.declared_empty=initial_empty_hands
        self.initial_empty_source=None
        self.startup_finished=False
        self.initial_arrived=False
        self.initial_since=None
        self.initial_reference=None
        self.last_initial_time=None
        self.initial_stable_seconds=0.
        self.assigned_return_approach=False

    def startup_step(self,row):
        now=row.get('image_receive_time_s')
        finite=isinstance(now,(int,float)) and math.isfinite(now)
        self.last_initial_time=now if finite else None
        holding=(row.get('hold_supported') is True or row.get('phase')=='CHECK_GRASP'
                 or row.get('fusion_state') in ('GRASP_PENDING','GRASPED_CANDIDATE'))
        if holding:
            self.initial_since=None;self.initial_stable_seconds=0.
            self.declared_empty=False
            self.state='CHECK_GRASP'
            return 'observer_task_phase'
        if self.initial_empty_source is None:
            if row.get('empty_hands_confirmed') is True:self.initial_empty_source='sensor_evidence'
            elif self.declared_empty:self.initial_empty_source='declared_start_condition'
        if self.initial_empty_source is None:
            self.state='UNRESOLVED'
            return 'initial_empty_unconfirmed'
        if self.initial_arrived:
            self.state='APPROACH'
            return 'initial_pallet_reference_recognition_history'
        tracking=row.get('background_tracking') or {};reference=tracking.get('reference_id')
        self.initial_reference=reference
        recognized=(row.get('current_zone')=='PALLET' and
                    (row.get('zone_assignment_trusted') is True
                     or (reference is not None and tracking.get('valid') is True)))
        self.initial_since=now if recognized and finite else None
        self.initial_stable_seconds=0.
        self.initial_arrived=recognized
        self.state='APPROACH' if self.initial_arrived else 'MOVE_TO_PALLET'
        return 'initial_pallet_reference_recognized' if self.initial_arrived else 'initial_empty_route_prior'

    def step(self,row):
        cycle=row.get('cycle_id')
        if cycle is not None:self.startup_finished=True
        if cycle!=self.cycle_id:
            self.state='UNRESOLVED';self.cycle_id=cycle;self.assigned_return_approach=False
        phase=row.get('phase','UNKNOWN')
        operational_stage=row.get('operational_stage')
        holding=(row.get('hold_supported') is True or phase=='CHECK_GRASP'
                 or row.get('fusion_state') in ('GRASP_PENDING','GRASPED_CANDIDATE'))
        if not self.startup_finished and phase in ('APPROACH','UNKNOWN','CHECK_GRASP'):
            source=self.startup_step(row)
        elif operational_stage in LABELS and operational_stage!='UNRESOLVED':
            self.state=operational_stage
            self.assigned_return_approach=operational_stage=='APPROACH'
            source='operational_cycle_inference'
        elif (row.get('zone_assignment_trusted') is True and not holding
              and (self.assigned_return_approach or
                   (row.get('release_confirmed_candidate') is True
                    and row.get('fusion_state')=='NO_CONFIRMED_GRASP'
                    and not row.get('near_box',False) and row.get('current_zone')=='PALLET'))):
            self.assigned_return_approach=True;self.state='APPROACH'
            source=('assigned_pallet_return_recognized' if row.get('current_zone')=='PALLET'
                    else 'assigned_pallet_return_history')
        elif phase=='TRANSPORT_PENDING_LIFT':
            self.state='TRANSPORT';source='task_inference_lift_unverified'
        elif phase in LABELS and phase!='UNRESOLVED':
            self.state=phase
            source='history_inference' if row.get('evidence_status')=='UNKNOWN' else 'observer_task_phase'
        else:
            source='history_inference' if self.state!='UNRESOLVED' else 'insufficient_history'
        assessment=row.get('release_assessment','NOT_RELEASED')
        label=LABELS[self.state]
        if self.state=='CHECK_RELEASE':
            if assessment=='LOCATION_UNRESOLVED':label='릴리즈 · 위치 미확정'
            elif assessment=='WRONG_ZONE_FAILURE_CANDIDATE':label='릴리즈 · 구역 오류 확인 필요'
        return dict(task_state=self.state,task_label=label,task_state_source=source,
                    task_state_verified=False,observed_zone=row.get('current_zone','UNKNOWN'),
                    raw_observed_zone=row.get('raw_observed_zone',row.get('current_zone','UNKNOWN')),
                    observed_zone_source=row.get('zone_assignment_source'),
                    initial_empty_source=self.initial_empty_source,
                    initial_pallet_arrived_candidate=self.initial_arrived,
                    initial_pallet_stable_seconds=self.initial_stable_seconds,
                    release_assessment=assessment)
