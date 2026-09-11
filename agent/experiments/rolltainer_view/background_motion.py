"""Adjacent-frame background point-motion evidence without direction cancellation."""
import numpy as np


class BackgroundMotion:
    def __init__(self,min_common=6,speed_threshold=20.,fraction_threshold=.60,max_dt=.25):
        self.min_common=min_common;self.speed_threshold=speed_threshold
        self.fraction_threshold=fraction_threshold;self.max_dt=max_dt;self.previous={}

    def step(self,seconds,banks):
        candidates=[];current={}
        for bank in banks or []:
            zone,reference=bank.get('zone'),bank.get('reference_id')
            try:xy=np.asarray(bank.get('xy'),float);usable=np.asarray(bank.get('usable'),bool)
            except (TypeError,ValueError):continue
            if xy.ndim!=2 or xy.shape[1]!=2 or usable.shape!=(len(xy),):continue
            key=(zone,reference);current[key]=(seconds,xy,usable)
            prior=self.previous.get(key)
            if prior is None:continue
            old_time,old_xy,old_usable=prior;dt=seconds-old_time
            if old_xy.shape!=xy.shape or not (0<dt<=self.max_dt):
                candidates.append(dict(zone=zone,reference_id=reference,common_points=0,valid=False));continue
            common=usable&old_usable&np.isfinite(xy).all(axis=1)&np.isfinite(old_xy).all(axis=1)
            count=int(common.sum());item=dict(zone=zone,reference_id=reference,common_points=count,valid=count>=self.min_common)
            if item['valid']:
                speeds=np.linalg.norm(xy[common]-old_xy[common],axis=1)/dt
                median=float(np.median(speeds));fraction=float(np.mean(speeds>self.speed_threshold))
                item.update(median_speed_px_s=median,moving_fraction=fraction,
                            non_static=median>self.speed_threshold and fraction>=self.fraction_threshold)
            candidates.append(item)
        self.previous=current
        supported=[x for x in candidates if x['valid']]
        if not supported:return dict(valid=False,non_static=None,zone=None,reference_id=None,common_points=max([x['common_points'] for x in candidates],default=0),median_speed_px_s=None,moving_fraction=None,status='UNAVAILABLE')
        result=max(supported,key=lambda x:x['common_points'])
        return dict(result,status='MOVING' if result['non_static'] else 'STATIC')
