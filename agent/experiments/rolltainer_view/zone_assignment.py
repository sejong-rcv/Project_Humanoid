"""Causal binary task-zone assignment using task order then matched-point scores."""

POLICY=('Before learning: PALLET initially; TRANSPORT or TRANSPORT_PENDING_LIFT assigns ROLLTAINER; '
        'after outbound, release/RETURN_HOME assigns PALLET. Learn on first such return with both zone banks '
        'present and PALLET matched-point score >= ROLLTAINER + 5. After learning: delta P-R >= 5 assigns '
        'PALLET; delta <= -5 assigns ROLLTAINER; ties, abs(delta) < 5, or missing scores retain previous.')


def point_scores(banks):
    scores={}
    for bank in banks or []:
        zone=bank.get('zone')
        if zone in ('PALLET','ROLLTAINER'):
            score=len(bank.get('inlier_ids') or [])
            scores[zone]=max(score,scores.get(zone,-1))
    return scores.get('PALLET'),scores.get('ROLLTAINER')


class ZoneAssignment:
    def __init__(self):
        self.assigned_zone='PALLET';self.learned=False;self.saw_outbound=False

    def step(self,row,banks):
        phase=row.get('phase')
        outbound=phase in ('TRANSPORT','TRANSPORT_PENDING_LIFT')
        if outbound:self.saw_outbound=True
        returning=self.saw_outbound and (row.get('release_confirmed_candidate') is True or phase=='RETURN_HOME')
        pallet,rolltainer=point_scores(banks);delta=None
        if pallet is not None and rolltainer is not None:delta=pallet-rolltainer
        learned_now=False
        if not self.learned:
            if outbound:self.assigned_zone='ROLLTAINER'
            elif returning:self.assigned_zone='PALLET'
            source='TASK_ORDER'
            if returning and delta is not None and delta>=5:
                self.learned=True;learned_now=True;source='SCORE_COMPARISON'
        else:
            source='SCORE_COMPARISON'
            if delta is not None and delta>=5:self.assigned_zone='PALLET'
            elif delta is not None and delta<=-5:self.assigned_zone='ROLLTAINER'
        return dict(assigned_zone=self.assigned_zone,assignment_source=source,
                    pallet_score=pallet,rolltainer_score=rolltainer,score_delta=delta,
                    learned_mode=self.learned,learned_now=learned_now,saw_outbound=self.saw_outbound,
                    zone_assignment_policy=POLICY)
