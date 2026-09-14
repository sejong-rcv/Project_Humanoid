"""RGB-D research baseline plus an observation-only temporal monitor.

No MuJoCo dependency or scene labels: measurements enter as RGB, depth,
calibrated intrinsics, root-from-camera transform and measured pad FK.
Color segmentation is deliberately specific to the synthetic target/support.
"""
import cv2
import numpy as np


class RGBDTracker:
    def __init__(self, k):
        self.k=np.asarray(k)
        self.previous=None

    def points(self, mask, depth, transform):
        y,x=np.where(mask & np.isfinite(depth) & (depth>.1) & (depth<3.))
        x,y=x[::3],y[::3]
        z=depth[y,x]
        xyz=np.column_stack(((x-self.k[0,2])*z/self.k[0,0],
                             (y-self.k[1,2])*z/self.k[1,1],z))
        return xyz@transform[:3,:3].T+transform[:3,3]

    def update(self, t, rgb, depth, transform, pads):
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        target=(hsv[:,:,0]<10)&(hsv[:,:,1]>120)&(hsv[:,:,2]>55)
        support=(hsv[:,:,0]>=10)&(hsv[:,:,0]<29)&(hsv[:,:,1]>65)&(hsv[:,:,2]>45)
        kernel=np.ones((5,5),np.uint8)
        count,labels,stats,_=cv2.connectedComponentsWithStats(target.astype(np.uint8))
        candidates=[]
        for idx in range(1,count):
            if stats[idx,cv2.CC_STAT_AREA]<150:
                continue
            mask=cv2.erode((labels==idx).astype(np.uint8),kernel)>0
            valid_depth=np.isfinite(depth)&(depth>.1)&(depth<3.)
            fraction=float(np.count_nonzero(mask&valid_depth)/max(1,np.count_nonzero(mask)))
            if fraction<.7:
                continue
            pts=self.points(mask,depth,transform)
            if len(pts)<100:
                continue
            top_z=float(np.percentile(pts[:,2],85))
            top=pts[np.abs(pts[:,2]-top_z)<.004]
            if len(top)<80:
                continue
            lo,hi=np.percentile(top[:,:2],[1,99],axis=0)
            if np.any(np.abs((hi-lo)-[.151,.230])>.025):
                continue
            center=np.r_[(hi+lo)/2, np.median(top[:,2])-.03]
            distance=0. if self.previous is None else float(np.linalg.norm(center-self.previous))
            if distance>.065:
                continue
            x,y,w,h=stats[idx,:4]
            candidates.append((distance,center,[int(x),int(y),int(w),int(h)],fraction))
        out={'t':float(t),'valid':False,'reason':'TARGET_MISSING_OR_DEPTH_OR_EXTENT_INVALID'}
        if not candidates:
            return out
        _,center,bbox,fraction=min(candidates,key=lambda c:c[0])
        support=cv2.erode(support.astype(np.uint8),kernel)>0
        pts=self.points(support,depth,transform)
        if len(pts)<100:
            return dict(out,reason='SUPPORT_MISSING')
        # Fixed upright root; support is horizontal in this bounded experiment.
        support_z=float(np.percentile(pts[:,2],80))
        plane=pts[np.abs(pts[:,2]-support_z)<.005]
        if len(plane)<100:
            return dict(out,reason='SUPPORT_PLANE_UNCERTAIN')
        support_z=float(np.median(plane[:,2]))
        clear=[]
        for pad in pads:
            pad=np.asarray(pad)
            half=np.abs(pad[:3,:3])@np.array([.045,.012,.04])
            separation=np.maximum(np.abs(pad[:3,3]-center)-half-[.0755,.115,.03],0)
            clear.append(float(np.linalg.norm(separation)))
        self.previous=center
        return {'t':float(t),'valid':True,'reason':'','center_m':center.tolist(),
                'support_z_m':support_z,'bottom_gap_m':float(center[2]-.03-support_z),
                'clearance_m':clear,'bbox_xywh':bbox,'target_depth_fraction':fraction}


class TemporalMonitor:
    def __init__(self):
        self.last_t=None
        self.last_center=None
        self.support_since=None
        self.clear_since=None
        self.anchor=None
        self.failure=None

    def update(self, observation):
        t=float(observation['t'])
        out={'t':t,'decision':'UNCERTAIN','visual_stop_candidate':False,
             'visual_completion_candidate':False,'task_done':False,'authority':'NONE'}
        valid=observation.get('valid',False) and np.isfinite(t)
        if valid:
            values=np.r_[observation['center_m'],observation['bottom_gap_m'],observation['clearance_m']]
            valid=bool(np.all(np.isfinite(values))) and len(observation['clearance_m'])==2
        dt=None if self.last_t is None else t-self.last_t
        if not valid or (dt is not None and (dt<=0 or dt>.25)):
            self.support_since=self.clear_since=None
            self.last_center=None
            if np.isfinite(t) and (self.last_t is None or t>self.last_t):
                self.last_t=t
            return dict(out,reason=observation.get('reason') or 'MISSING_OR_DISCONTINUOUS_OBSERVATION')
        self.last_t=t
        center=np.asarray(observation['center_m'])
        step=0. if self.last_center is None else np.linalg.norm(center-self.last_center)
        self.last_center=center.copy()
        gap=abs(observation['bottom_gap_m'])
        if self.anchor is not None:
            if np.linalg.norm(center-self.anchor)>.015:
                self.failure='PLACEMENT_MOVED'
            if gap>.02:
                self.failure='SUPPORT_LOST'
        if self.failure:
            return dict(out,decision=self.failure,reason='REOBSERVATION_REQUIRED')
        if gap<=.008 and step<=.006:
            if self.support_since is None:
                self.support_since=t
        else:
            self.support_since=self.clear_since=None
        supported=self.support_since is not None and t-self.support_since>=.4-1e-8
        if supported and self.anchor is None:
            self.anchor=center.copy()
        clear=supported and min(observation['clearance_m'])>=.015 and step<=.006
        if clear:
            if self.clear_since is None:
                self.clear_since=t
        else:
            self.clear_since=None
        done=clear and t-self.clear_since>=.8-1e-8
        decision='VISUAL_COMPLETION_CANDIDATE' if done else ('WAIT_HAND_CLEAR_OR_DWELL' if supported else 'OBSERVING_PLACEMENT')
        return dict(out,decision=decision,visual_stop_candidate=bool(supported),
                    visual_completion_candidate=bool(done),reason='PHYSICAL_LOAD_RELEASE_UNVERIFIED',
                    clear_dwell_s=0. if self.clear_since is None else float(t-self.clear_since))
