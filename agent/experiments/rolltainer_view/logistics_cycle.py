"""Causal, observation-only logistics sequence. All outputs are review candidates."""
import numpy as np


def valid_poses(value):
    try:
        poses = np.asarray(value, dtype=float)
        if poses.shape != (2, 7) or not np.isfinite(poses).all():
            return None
        if np.any(np.linalg.norm(poses[:, 3:], axis=1) < 1e-6):
            return None
        return poses
    except (TypeError, ValueError):
        return None


def pose_home_evidence(reference, current, position_tolerance=.08, angle_tolerance_deg=25.):
    """Optional explicit reference adapter; position units must match the input."""
    reference, current = valid_poses(reference), valid_poses(current)
    if reference is None or current is None:
        return dict(inside=None)
    distance = np.linalg.norm(current[:, :3] - reference[:, :3], axis=1)
    qa = reference[:, 3:] / np.linalg.norm(reference[:, 3:], axis=1)[:, None]
    qb = current[:, 3:] / np.linalg.norm(current[:, 3:], axis=1)[:, None]
    angle = np.degrees(2*np.arccos(np.clip(np.abs(np.sum(qa*qb, axis=1)), 0, 1)))
    return dict(inside=bool(np.all(distance <= position_tolerance) and np.all(angle <= angle_tolerance_deg)),
                hand_distances=distance.tolist(), hand_angles_deg=angle.tolist())


def displacement(reference, current):
    if reference is None or current is None:
        return dict(valid=False, min_hand_displacement=None, common_direction=None)
    delta = current[:, :3] - reference[:, :3]
    lengths = np.linalg.norm(delta, axis=1)
    cosine = float(np.dot(delta[0], delta[1]) / max(float(np.prod(lengths)), 1e-12))
    return dict(valid=True, min_hand_displacement=float(min(lengths)), common_direction=cosine)


class CycleObserver:
    def __init__(self, movement_threshold=.05, movement_dwell=.2, home_dwell=.5):
        self.threshold, self.dwell, self.home_dwell = movement_threshold, movement_dwell, home_dwell
        self.archived = []
        self.cycle_id = 0
        self.active = None
        self.last_time = None
        self.phase = 'APPROACH'

    def archive(self):
        if self.active is not None:
            a = self.active
            outcome = ('HOME_CANDIDATE' if a['home'] else 'HOME_UNRESOLVED') if a['released'] else 'RELEASE_UNRESOLVED'
            self.archived.append(dict(cycle_id=self.cycle_id, target_id=a['target'], outcome=outcome,
                                      grasp_seconds=a['grasp_time'], release_seconds=a['release_time'],
                                      home_seconds=a['home_time'], reconfirmations=a['reconfirmations'],
                                      lift_status=a['lift_status'],transport_confirmed_candidate=a['transport_started'],
                                      release_assessment=a['release_assessment'],destination_arrived_candidate=a['arrived'],
                                      task_done=False, review_status='UNREVIEWED'))

    def step(self, row):
        now = float(row['seconds'])
        discontinuity = self.last_time is not None and (now <= self.last_time or now-self.last_time > .25)
        self.last_time = now
        poses = valid_poses(row.get('poses'))
        event, target = row.get('event'), row.get('target_id')
        transitions = []
        previous_phase = self.phase
        if event == 'FUSED_GRASP_CANDIDATE' and target is not None:
            if self.active is not None and not self.active['released'] and self.active['target'] == target:
                self.active['reconfirmations'] += 1
                self.active['grasp_resolved']=True
                transitions.append('GRASP_RECONFIRMED')
            else:
                self.archive()
                self.cycle_id += 1
                self.active = dict(target=target, anchor=poses, release_anchor=None, released=False, home=False,
                                   grasp_time=now, release_time=None, home_time=None, reconfirmations=0,
                                   lift_status='UNKNOWN',lift_confirmed=False,turn_observed=False,transport_started=False,grasp_resolved=True,
                                   move_reference=None,move_sign=None,arrived=False,arrival_since=None,arrival_reference=None,
                                   release_assessment='NOT_RELEASED',
                                   move_since=None, return_since=None, home_since=None, home_reference=None, release_zone='UNKNOWN')
                self.phase = 'CHECK_GRASP'
                transitions.append('GRASP_CONFIRMED_CANDIDATE')
        a = self.active
        reasons = ['draft_not_physical_success']
        status = 'CANDIDATE'
        motion = displacement(a['anchor'] if a else None, poses)
        if a:
            if discontinuity:
                a['move_since'] = a['return_since'] = a['home_since'] = None
                a['arrival_since']=None
            same_visible = target == a['target'] and row.get('target_visible', False)
            unknown = row.get('state', '').startswith(('UNKNOWN', 'TRACK_LOST')) or not same_visible
            if not a['released']:
                if row.get('state')=='TRACK_LOST_UNRESOLVED':a['grasp_resolved']=False
                if unknown or discontinuity:
                    status = 'UNKNOWN'
                    reasons.append('active_target_or_observation_unresolved')
                lift=row.get('lift_evidence') or {}
                observed=lift.get('observed_at_s')
                lift_valid=(lift.get('valid') is True and lift.get('target_id')==a['target']
                            and isinstance(observed,(int,float)) and np.isfinite(observed)
                            and a['grasp_time']<=observed<=now and now-observed<=.1)
                if lift_valid and lift.get('lifted') is True and not a['lift_confirmed']:
                    a['lift_confirmed']=True;a['lift_status']='LIFTED'
                    a['move_since']=None  # Require yaw evidence after lift, not a retroactive confirmation.
                elif lift_valid and lift.get('lifted') is False and not a['lift_confirmed']:
                    a['lift_status']='NOT_LIFTED'
                yaw=row.get('transport_motion') or {}
                move_reference=yaw.get('reference_id')
                vx=yaw.get('horizontal_speed_px_s')
                sign=int(np.sign(vx)) if isinstance(vx,(int,float)) and np.isfinite(vx) else None
                if move_reference!=a['move_reference'] or sign!=a['move_sign']:
                    a['move_since']=None
                a['move_reference'],a['move_sign']=move_reference,sign
                # Grasp is historical evidence until release, not a per-frame re-detection gate.
                # Current visual loss is still reported as UNKNOWN; it never proves release.
                moving=(not discontinuity and a['grasp_resolved']
                        and yaw.get('valid') is True and yaw.get('large_horizontal') is True
                        and move_reference is not None and sign not in (None,0))
                a['move_since'] = (now if a['move_since'] is None else a['move_since']) if moving else None
                if a['move_since'] is not None and now-a['move_since'] >= self.dwell-1e-9:
                    if not a['turn_observed']:
                        transitions.append('HORIZONTAL_TRANSPORT_START_CANDIDATE' if a['lift_status']!='NOT_LIFTED' else 'HORIZONTAL_MOTION_AFTER_GRASP')
                    a['turn_observed']=True
                    if a['lift_confirmed'] and not a['transport_started']:
                        a['transport_started']=True;transitions.append('TRANSPORT_CONFIRMED_CANDIDATE')
                    if self.phase in ('CHECK_GRASP','TRANSPORT_PENDING_LIFT'):
                        if a['transport_started']:self.phase='TRANSPORT'
                        elif a['lift_status']=='UNKNOWN':self.phase='TRANSPORT_PENDING_LIFT'
                if not a['lift_confirmed']:reasons.append('lift_tracker_unavailable' if a['lift_status']=='UNKNOWN' else 'lift_not_confirmed')
                if not a['grasp_resolved']:reasons.append('new_transport_start_requires_grasp_reconfirmation')
                destination=row.get('destination_tracking') or {}
                dest_ref=destination.get('reference_id')
                if dest_ref!=a['arrival_reference']:a['arrival_since']=None
                a['arrival_reference']=dest_ref
                dest_ok=(a['turn_observed'] and destination.get('zone')=='ROLLTAINER'
                         and destination.get('valid') is True and destination.get('stable') is True
                         and dest_ref is not None and not discontinuity)
                a['arrival_since']=(now if a['arrival_since'] is None else a['arrival_since']) if dest_ok else None
                if not a['arrived'] and a['arrival_since'] is not None and now-a['arrival_since']>=.5-1e-9:
                    a['arrived']=True;transitions.append('DESTINATION_ARRIVAL_CANDIDATE')
                if same_visible and row.get('state') in ('RELEASE_PENDING', 'RELEASE_PENDING_VISUAL',
                                                         'RELEASE_PENDING_TACTILE', 'PARTIAL_RELEASE_CANDIDATE'):
                    self.phase = 'CHECK_RELEASE'
                # Pending unloading can be reversed by an explicit renewed hold, not by a missing sample.
                if self.phase == 'CHECK_RELEASE' and row.get('state') == 'GRASPED_CANDIDATE' and moving and a['turn_observed']:
                    self.phase = 'TRANSPORT' if a['transport_started'] else 'TRANSPORT_PENDING_LIFT'
                if event == 'FUSED_RELEASE_CANDIDATE' and target == a['target'] and not discontinuity:
                    a.update(released=True, release_anchor=poses, release_time=now,
                             release_zone=row.get('current_zone', 'UNKNOWN'))
                    self.phase = 'CHECK_RELEASE'
                    a['release_assessment']={'ROLLTAINER':'DESTINATION_RELEASE_CANDIDATE',
                                             'PALLET':'WRONG_ZONE_FAILURE_CANDIDATE'}.get(a['release_zone'],'LOCATION_UNRESOLVED')
                    transitions.append('RELEASE_CONFIRMED_CANDIDATE')
                if not yaw.get('valid'):reasons.append('yaw_tracking_unavailable')
            if a['released']:
                empty = row.get('state') == 'NO_CONFIRMED_GRASP' and not row.get('near_box', False)
                # Task phase after release, not a claim that EE motion proves travel direction.
                if empty and not a['home'] and not discontinuity:
                    self.phase = 'RETURN_HOME'
                tracking = row.get('background_tracking') or {}
                reference = tracking.get('reference_id')
                track_valid = tracking.get('valid') is True and reference is not None
                if not track_valid or row.get('current_zone') == 'UNKNOWN':
                    reasons.append('pallet_tracking_unavailable')
                    status = 'UNKNOWN'
                a['home_reference'] = reference
                home_ok = row.get('current_zone') == 'PALLET' and track_valid and empty
                if not a['home'] and home_ok:
                    a['home'], a['home_time'] = True, now
                    transitions.append('HOME_CONFIRMED_CANDIDATE')
                    reasons.append('pallet_reference_recognized_immediate_approach')
                if a['home']:
                    # Latch until a new grasp. Moving hands must not restart return.
                    self.phase = 'APPROACH'
                if a['release_zone'] != 'ROLLTAINER':
                    reasons.append('release_destination_unverified' if a['release_zone'] == 'UNKNOWN' else 'release_wrong_zone')
                    reasons.append('review_possible_early_release_or_grasp_slip_not_proven')
        else:
            if row.get('state') == 'GRASP_PENDING':
                self.phase = 'CHECK_GRASP'
            else:
                self.phase = 'APPROACH'
            reasons.append('approach_is_task_intent_not_measured_progress')
        if previous_phase != self.phase:
            transitions.append('PHASE_' + self.phase)
        labels = dict(APPROACH='팔레트에서 박스로 접근', CHECK_GRASP='파지 여부 확인', TRANSPORT='롤테이너로 이송',
                      TRANSPORT_PENDING_LIFT='이송 후보 · 들어올림 미확정',
                      CHECK_RELEASE='릴리즈 판별', RETURN_HOME='빈손으로 팔레트 복귀')
        return dict(phase=self.phase, label=labels[self.phase], cycle_id=self.cycle_id or None,
                    target_id=a['target'] if a else None, motion=motion, evidence_status=status,
                    release_confirmed_candidate=bool(a and a['released']), home_confirmed_candidate=bool(a and a['home']),
                    reconfirmations=a['reconfirmations'] if a else 0, transitions=transitions, review_reasons=reasons,
                    current_zone=row.get('current_zone', 'UNKNOWN'), destination_zone='ROLLTAINER',
                    destination_source='task_intent_not_measured_direction',
                    release_zone=a['release_zone'] if a else 'UNKNOWN',
                    lift_status=a['lift_status'] if a else 'UNKNOWN',lift_confirmed=bool(a and a['lift_confirmed']),
                    grasp_history_resolved=bool(a and a['grasp_resolved']),
                    transport_start_candidate=bool(a and a['turn_observed'] and a['lift_status']!='NOT_LIFTED'),transport_confirmed_candidate=bool(a and a['transport_started']),
                    destination_arrived_candidate=bool(a and a['arrived']),release_assessment=a['release_assessment'] if a else 'NOT_RELEASED',
                    home_stable_seconds=0.,
                    task_done=False, authority='NONE', review_status='UNREVIEWED', training_eligible=False)
