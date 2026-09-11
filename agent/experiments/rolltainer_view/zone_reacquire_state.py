"""Observer state for independent reference reacquisition after track retirement."""


class ZoneState:
    def __init__(self, retire_after=10):
        self.active = None
        self.last_confirmed = None
        self.pending = None
        self.streak = 0
        self.weak = 0
        self.retire_after = retire_after
        self.generation = 0

    def step(self, reference=None, tracking_ok=False):
        action=None
        if self.active is not None:
            self.weak=0 if tracking_ok else self.weak+1
            # Contradictory direct evidence is not overridden by an old track.
            conflict=reference not in (None,'UNKNOWN',self.active)
            if self.weak>=self.retire_after or conflict:
                self.active=None
                self.pending=None
                self.streak=0
                action='RETIRE'
        if reference is not None:
            self.streak=self.streak+1 if reference!='UNKNOWN' and reference==self.pending else (1 if reference!='UNKNOWN' else 0)
            self.pending=reference
        if self.active is None and self.streak>=2 and reference not in (None,'UNKNOWN'):
            self.active=reference
            self.weak=0
            action='REACQUIRE' if self.generation else 'ACQUIRE'
            self.generation+=1
        zone=self.active if self.active is not None and (tracking_ok or action in ('ACQUIRE','REACQUIRE')) else 'UNKNOWN'
        if zone!='UNKNOWN':
            self.last_confirmed=zone
        return dict(zone=zone,action=action,active=self.active,last_confirmed=self.last_confirmed,
                    generation=self.generation,weak_streak=self.weak,reference_streak=self.streak)
