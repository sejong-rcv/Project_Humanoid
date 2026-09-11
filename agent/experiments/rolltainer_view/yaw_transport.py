"""Image-motion heuristic for the planned fixed-head, torso-yaw workflow.

Not yaw odometry: an ego camera can move for other reasons in the current recording.
"""
import cv2
import numpy as np
from pallet_stability import BackgroundStability


class YawMotion:
    def __init__(self, speed_px_s=50., horizontal_ratio=2., coherence=.75):
        self.speed, self.ratio, self.coherence = speed_px_s, horizontal_ratio, coherence
        self.previous={}

    def step(self,time_s,banks):
        results=[];current={}
        for bank in banks:
            ref=bank['reference_id'];xy=np.asarray(bank['xy'],float)
            valid=np.zeros(len(xy),bool);valid[bank['inlier_ids']]=True
            valid &= np.isfinite(xy).all(axis=1)
            if not bank['quality']['accepted']:continue
            current[ref]=(time_s,xy,valid)
            previous=self.previous.get(ref)
            if previous is None:continue
            old_time,old_xy,old_valid=previous;dt=time_s-old_time
            if dt<=0 or dt>.25 or len(xy)!=len(old_xy):continue
            common=valid&old_valid;n=int(common.sum())
            if n<3 or n/max(int(valid.sum()),int(old_valid.sum()),1)<.1:continue
            points=xy[common].astype(np.float32)
            if min(np.ptp(points,axis=0))<45 or cv2.contourArea(cv2.convexHull(points))<1800:continue
            velocity=(xy[common]-old_xy[common])/dt
            vx=float(np.median(velocity[:,0]));vy=float(np.median(np.abs(velocity[:,1])))
            sign_fraction=float(np.mean(velocity[:,0]*np.sign(vx)>0)) if vx else 0.
            large=abs(vx)>=self.speed and abs(vx)>=self.ratio*max(vy,1.) and sign_fraction>=self.coherence
            results.append(dict(valid=True,large_horizontal=bool(large),reference_id=ref,common_points=n,
                                horizontal_speed_px_s=vx,vertical_speed_px_s=vy,sign_coherence=sign_fraction))
        self.previous=current
        if not results:
            return dict(valid=False,large_horizontal=False,reference_id=None,common_points=0,
                        horizontal_speed_px_s=None,vertical_speed_px_s=None,sign_coherence=None)
        # Select by support, not by which bank happens to exceed the movement threshold.
        return max(results,key=lambda r:r['common_points'])


class DestinationTracking:
    """Expected-destination evidence independent of intermediate zone classification."""
    def __init__(self):
        self.stability=BackgroundStability()

    def step(self,time_s,banks):
        matches=[b for b in banks if b['zone']=='ROLLTAINER' and b['quality']['accepted'] and b['quality']['count']>=10]
        bank=max(matches,key=lambda b:b['quality']['count']) if matches else None
        inp=None
        if bank:
            valid=np.zeros(len(bank['xy']),bool);valid[bank['inlier_ids']]=True
            inp=dict(reference_id=bank['reference_id'],xy=bank['xy'],usable=valid.tolist())
        return dict(zone='ROLLTAINER',**self.stability.step(time_s,inp))
