"""Recorder-only rising-edge controls; independent of QP button bindings."""


class SkillButtons:
    def __init__(self, left_c_index=None, gap_s=0.5):
        if left_c_index is not None and left_c_index not in (0, 3):
            raise ValueError('Left C must be a verified unused left button (0 or 3)')
        self.mapping = {2: 'live', 1: 'record_toggle', 6: 'replay_saved'}
        if left_c_index is not None:
            self.mapping[left_c_index] = 'save'
        self.previous = None
        self.received_ns = None
        self.gap_s = gap_s

    def consume(self, sample):
        buttons = tuple(sample.buttons)
        if self.received_ns is not None and sample.received_ns <= self.received_ns:
            return []
        contiguous = self.received_ns is not None and (sample.received_ns-self.received_ns)/1e9 <= self.gap_s
        actions = []
        if contiguous and self.previous is not None:
            actions = [action for i, action in self.mapping.items() if buttons[i] and not self.previous[i]]
        self.previous, self.received_ns = buttons, sample.received_ns
        return actions


def can_replay_saved(capture, loaded):
    with capture.lock:
        return loaded is not None and not capture.active and not capture.rows
