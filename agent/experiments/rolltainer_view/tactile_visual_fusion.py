"""Causal receive-time fusion of visual identity and relative tactile unloading."""
from collections import deque
import numpy as np


def align_tactile(rows, image_receive_time_s):
    result = {}
    for side in ['left', 'right']:
        times = np.asarray([r[side]['receive_time_s'] for r in rows])
        index = int(np.searchsorted(times, image_receive_time_s, side='right') - 1)
        if index < 0:
            result[side] = dict(valid=False, sample_index=None, state='UNKNOWN', clipped_energy=None)
            continue
        sample = rows[index][side]
        age = image_receive_time_s - sample['receive_time_s']
        value = sample.get('clipped_energy')
        valid = bool(0 <= age <= .1 and value is not None and np.isfinite(value)
                     and sample['state'] not in ('UNKNOWN', 'CALIBRATION'))
        result[side] = dict(**sample, valid=valid, sample_index=index, age_s=float(age))
    return result


class FusionObserver:
    def __init__(self, drop_ratio=.4):
        self.drop_ratio = drop_ratio
        self.target = self.hand_ids = None
        self.pending = None
        self.acquire = deque(maxlen=3)
        self.reference_history = deque(maxlen=5)
        self.reference = None
        self.drop_since = self.separation_since = None
        self.last_visual = self.previous_time = None

    def clear(self):
        self.target = self.hand_ids = self.pending = self.reference = None
        self.acquire.clear(); self.reference_history.clear()
        self.drop_since = self.separation_since = self.last_visual = None

    def step(self, time_s, candidates, tactile):
        result = dict(state='NO_CONFIRMED_GRASP', event=None, target_id=self.target,
                      hand_ids=self.hand_ids, ratios=None, reference=None, drop_since_s=None,
                      visual_separation_since_s=None, confirmed_at_s=None,
                      task_done=False, authority='NONE', review_status='UNREVIEWED', training_eligible=False)
        if self.previous_time is not None and (time_s <= self.previous_time or time_s - self.previous_time > .25):
            self.clear()
        self.previous_time = time_s
        valid = all(tactile[s]['valid'] for s in ['left', 'right'])
        energy = np.array([tactile[s]['clipped_energy'] for s in ['left', 'right']], float) if valid else None
        strong = valid and all(tactile[s]['state'] == 'ON' for s in ['left', 'right'])
        if self.target is None:
            eligible = [c for c in candidates if c['fresh'] and c['between'] and max(c['gaps']) <= 10]
            best = max(eligible, key=lambda c: c['rank']) if eligible and strong else None
            key = (best['id'], tuple(best['hands'])) if best else None
            if key is None or key != self.pending:
                self.acquire.clear()
            self.pending = key
            if best:
                self.acquire.append(energy)
                result['state'] = 'GRASP_PENDING'
            if len(self.acquire) == 3:
                self.target, self.hand_ids = key
                self.reference = np.maximum(np.median(np.stack(self.acquire), axis=0), .025)
                self.reference_history.extend(self.acquire)
                self.last_visual = time_s
                result.update(state='GRASPED_CANDIDATE', event='FUSED_GRASP_CANDIDATE',
                              confirmed_at_s=time_s)
            result.update(target_id=self.target, hand_ids=self.hand_ids,
                          reference=None if self.reference is None else self.reference.tolist())
            return result
        current = next((c for c in candidates if c['id'] == self.target and
                        tuple(c['hands']) == self.hand_ids and c['fresh']), None)
        if current is not None:
            self.last_visual = time_s
        elif self.last_visual is None or time_s - self.last_visual > 1.:
            self.clear()
            result.update(state='TRACK_LOST_UNRESOLVED', target_id=None, hand_ids=None)
            return result
        if valid and current is not None and current['between'] and max(current['gaps']) <= 10 and strong:
            self.reference_history.append(energy)
            if len(self.reference_history) == 5:
                self.reference = np.maximum(self.reference, np.median(np.stack(self.reference_history), axis=0))
        ratios = energy / self.reference if valid else None
        drop = valid and bool(np.all(ratios <= self.drop_ratio))
        self.drop_since = (time_s if self.drop_since is None else self.drop_since) if drop else None
        separated = current is not None and min(current['gaps']) >= max(6., .05 * current['width'])
        self.separation_since = (time_s if self.separation_since is None else self.separation_since) if separated else None
        result.update(reference=self.reference.tolist(), ratios=None if ratios is None else ratios.tolist(),
                      drop_since_s=self.drop_since, visual_separation_since_s=self.separation_since)
        drop_ready = self.drop_since is not None and time_s - self.drop_since >= .2 - 1e-8
        visual_ready = self.separation_since is not None and time_s - self.separation_since >= .2 - 1e-8
        if current is None:
            result['state'] = 'UNKNOWN_VISUAL'
        elif not valid:
            result['state'] = 'UNKNOWN_TACTILE'
        elif drop_ready and visual_ready:
            result.update(state='RELEASED_CANDIDATE', event='FUSED_RELEASE_CANDIDATE', confirmed_at_s=time_s)
            self.clear()
        elif drop:
            result['state'] = 'RELEASE_PENDING_VISUAL' if drop_ready else 'RELEASE_PENDING'
        elif valid and np.any(ratios <= self.drop_ratio):
            result['state'] = 'PARTIAL_RELEASE_CANDIDATE'
        elif visual_ready:
            result['state'] = 'RELEASE_PENDING_TACTILE'
        elif current['between'] and strong:
            result['state'] = 'GRASPED_CANDIDATE'
        else:
            result['state'] = 'HOLD_OR_RELEASE_UNCERTAIN'
        return result
