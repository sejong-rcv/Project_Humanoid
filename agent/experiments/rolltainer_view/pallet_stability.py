"""Continuously visible background tracks, not missing tracks, prove stability."""
import numpy as np


class BackgroundStability:
    def __init__(self, step_px=4., window_px=8., window_s=.5):
        self.step_px, self.window_px, self.window_s = step_px, window_px, window_s
        self.history = []

    def step(self, time_s, bank):
        result=dict(valid=False,stable=False,reference_id=None,common_points=0,
                    step_displacement_px=None,window_excursion_px=None)
        if bank is None:
            self.history=[]
            return result
        xy=np.asarray(bank['xy'],float)
        usable=np.asarray(bank['usable'],bool)&np.isfinite(xy).all(axis=1)
        reference=bank['reference_id'];result['reference_id']=reference
        if self.history and (time_s<=self.history[-1][0] or time_s-self.history[-1][0]>.25
                             or self.history[-1][1]!=reference or len(xy)!=len(self.history[-1][2])):
            self.history=[]
        self.history=[h for h in self.history if h[0]>=time_s-self.window_s-1e-9]
        previous=self.history[-1] if self.history else None
        self.history.append((time_s,reference,xy,usable))
        if previous is None:
            return result
        common=np.logical_and.reduce([h[3] for h in self.history])
        n=int(common.sum());result['common_points']=n
        if n<3 or n/max(max(int(h[3].sum()) for h in self.history),1)<.1:
            # Start a new continuity window rather than treating loss as zero motion.
            self.history=self.history[-1:]
            return result
        step=float(np.quantile(np.linalg.norm(xy[common]-previous[2][common],axis=1),.9))
        tracks=np.stack([h[2][common] for h in self.history])
        excursion=float(np.quantile(np.linalg.norm(np.ptp(tracks,axis=0),axis=1),.9))
        result.update(valid=True,stable=bool(step<=self.step_px and excursion<=self.window_px),
                      step_displacement_px=step,window_excursion_px=excursion)
        return result


def join_zone_evidence(fusion,zone_report):
    if any(fusion[k]!=zone_report.get(k) for k in ['dataset','revision']):
        raise ValueError('Zone evidence must belong to the same dataset revision')
    source={f['frame']:f for f in fusion['frames']};joined={}
    for row in zone_report['frames']:
        if row['frame'] in joined:
            raise ValueError('Duplicate zone frame')
        original=source.get(row['frame'])
        if original is None or abs(original['image_receive_time_s']-row['image_receive_time_s'])>1e-6:
            raise ValueError('Zone frame/image receive timestamp mismatch')
        joined[row['frame']]=row
    return joined
