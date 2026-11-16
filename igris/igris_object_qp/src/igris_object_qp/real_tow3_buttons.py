"""Physical button edges at DDS ingress, independent of preview state."""
import threading
from queue import SimpleQueue
from .workflow import AButtonGate

BUTTON_ROLES={0:'mapped_ready',1:'mapped_arm_hold',2:'manufacturer_waist_imu_reset',
              3:'unmapped',4:'mapped_enable_pause',5:'mapped_tow3',
              6:'unmapped_right_a',7:'unmapped'}
CONTROL_INDICES=(0,1,4,5)


class RealTow3Buttons:
    def __init__(self, observer=None):
        self.lock=threading.Lock();self.gate=AButtonGate();self.events=SimpleQueue()
        self.active=False;self.enabled=False;self.last=None
        self.actions=SimpleQueue()
        self.observer=observer;self.raw=None;self.last_reason='initializing'
        self._reset_reason=None
        # Right A is intentionally unassigned in the operator flow. Object-QP
        # remains available only to standalone preview and offline analysis.
        self.extra={i:AButtonGate() for i in (0,1,5)}

    def _observe(self,event,**fields):
        self.last_reason=str(fields.get('reason',fields.get('result',event)))
        if self.observer is not None:
            try:self.observer(event,**fields)
            except Exception:pass

    def diagnostic_snapshot(self):
        with self.lock:
            raw=self.raw
            return dict(active=self.active,enabled=self.enabled,last_received_ns=self.last,
                buttons=None if raw is None else {str(i):raw[i] for i in range(8)},
                reason=self.last_reason)

    def set_active(self, active):
        with self.lock:
            if self.active!=active:
                self.active=active;self.enabled=False;self.last=None
                self.gate.reset(0,True)
                self._reset_reason=None
                self._observe('context',reason='active_changed',active=active,enabled=False)

    def set_enabled(self, enabled):
        with self.lock:
            changed=self.enabled!=enabled;self.enabled=enabled
            if changed:self._observe('context',reason='enabled_changed',active=self.active,enabled=enabled)

    def _gate_update(self,index,gate,pressed,stamp,action,*,rose=False,fell=False,immediate=False):
        armed=gate.armed;press_since=gate.press_since
        result=gate.update(pressed,stamp,action,immediate=immediate)
        context=dict(received_ns=stamp,index=index,action=action,active=self.active,enabled=self.enabled)
        if result:
            self._observe('gate_accepted',result='accepted',**context)
        elif rose:
            self._observe('gate_pending' if armed else 'gate_rejected',
                reason='debounce' if armed else 'unarmed',**context)
        elif fell and press_since is not None:
            delay=0 if immediate else 50_000_000
            if stamp-press_since<delay:
                self._observe('gate_rejected',reason='short_pulse',duration_ns=stamp-press_since,**context)
        return result

    def consume(self, sample):
        with self.lock:
            # Left A (buttons[2]) is TOW3 waist-IMU reset; it is not an app toggle.
            # Right C (buttons[4]) owns application enable/pause/resume.
            stamp=sample.received_ns;pressed=bool(sample.buttons[4])
            raw=tuple(bool(value) for value in sample.buttons)
            previous=self.raw;self.raw=raw
            changed=[] if previous is None else [i for i in range(8) if previous[i]!=raw[i]]
            if changed:
                rising=[i for i in changed if raw[i]]
                self._observe('raw_edge',received_ns=stamp,changed=changed,
                    rising=rising,rising_roles={str(i):BUTTON_ROLES[i] for i in rising},
                    buttons={str(i):raw[i] for i in range(8)},active=self.active,enabled=self.enabled)
            if self.last is not None and stamp<=self.last:
                self._observe('sample_rejected',received_ns=stamp,reason='non_monotonic',
                    previous_ns=self.last,active=self.active,enabled=self.enabled)
                return
            previous_last=self.last
            continuous=previous_last is not None and stamp-previous_last<500_000_000
            self.last=stamp
            if not self.active or not continuous:
                for i,gate in self.extra.items():gate.reset(stamp,bool(sample.buttons[i]))
                self.gate.reset(stamp,pressed)
                reason='inactive' if not self.active else 'initial_sample' if previous_last is None else 'sample_gap'
                if reason!=self._reset_reason:
                    self._observe('gate_reset',received_ns=stamp,reason=reason,active=self.active,
                        enabled=self.enabled,gap_ns=None if previous_last is None else stamp-previous_last)
                    self._reset_reason=reason
                for index in changed:
                    if index in CONTROL_INDICES and raw[index]:self._observe('gate_rejected',received_ns=stamp,index=index,
                        reason=reason,active=self.active,enabled=self.enabled)
                return
            self._reset_reason=None
            for i,gate in self.extra.items():
                action=self._gate_update(i,gate,bool(sample.buttons[i]),stamp,
                    {0:'ready',1:'arm_hold',5:'tow3'}[i],
                    rose=i in changed and raw[i],fell=i in changed and not raw[i])
                if action:self.actions.put((action,stamp))
            intent='pause' if self.enabled else 'enable'
            event=self._gate_update(4,self.gate,pressed,stamp,intent,
                rose=4 in changed and raw[4],fell=4 in changed and not raw[4],immediate=self.enabled)
            if event:
                self.enabled=event=='enable'
                self.events.put((self.enabled,stamp))
