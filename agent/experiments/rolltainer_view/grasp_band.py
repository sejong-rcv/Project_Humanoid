"""Experimental RGB geometry and release event observer."""
import numpy as np

def facing_band(hand_a,hand_b,box):
    empty=dict(between=False,good_fraction=0.,valid_rows=0,lines=[])
    if not hand_a.any() or not hand_b.any() or not box.any(): return empty
    pa=np.argwhere(hand_a)[:,::-1]; pb=np.argwhere(hand_b)[:,::-1]
    a=pa.mean(axis=0); b=pb.mean(axis=0)
    span=float(np.linalg.norm(b-a))
    if span<5: return empty
    u=(b-a)/span; v=np.array([-u[1],u[0]])
    sa=(pa-a)@u; na=(pa-a)@v
    sb=(pb-a)@u; nb=(pb-a)@v
    lower=max(np.quantile(na,.1),np.quantile(nb,.1))
    upper=min(np.quantile(na,.9),np.quantile(nb,.9))
    if upper-lower<4: return empty
    lines=[]; good=0; valid=0
    for n in np.linspace(lower,upper,21):
        wa=abs(na-n)<=2; wb=abs(nb-n)<=2
        if not wa.any() or not wb.any(): continue
        left=float(np.quantile(sa[wa],.95)); right=float(np.quantile(sb[wb],.05))
        if right-left<5: continue
        start=a+u*left+v*n; end=a+u*right+v*n
        points=start[None,:]+np.linspace(.05,.95,64)[:,None]*(end-start)[None,:]
        xy=np.rint(points).astype(int)
        inside=(xy[:,0]>=0)&(xy[:,0]<box.shape[1])&(xy[:,1]>=0)&(xy[:,1]<box.shape[0])
        if not inside.all(): continue
        coverage=float(box[xy[:,1],xy[:,0]].mean())
        row_ok=coverage>=.7
        valid+=1; good+=row_ok
        lines.append(dict(start=start.tolist(),end=end.tolist(),coverage=coverage))
    fraction=good/max(valid,1)
    return dict(between=bool(valid>=7 and fraction>=.30),good_fraction=fraction,valid_rows=valid,lines=lines)

class ReleaseObserver:
    def __init__(self):
        self.target=None
        self.separated=0
        self.unknown=0

    def step(self,target,fresh,gaps,held_id=None):
        if held_id is not None:
            self.target=held_id; self.separated=0; self.unknown=0
            return dict(event=None,state='HELD_CANDIDATE',target=self.target)
        if self.target is None: return dict(event=None,state='NO_ACTIVE_TARGET',target=None)
        if target!=self.target or not fresh or len(gaps)!=2:
            self.separated=0; self.unknown+=1
            old=self.target
            if self.unknown>10: self.target=None
            return dict(event=None,state='UNKNOWN',target=old)
        self.unknown=0
        self.separated=self.separated+1 if min(gaps)>18 else 0
        if self.separated>=3:
            old=self.target; self.target=None; self.separated=0
            return dict(event='VISUAL_RELEASE_CANDIDATE',state='SEPARATED',target=old)
        return dict(event=None,state='SEPARATION_PENDING' if self.separated else 'PARTIAL_OR_AMBIGUOUS',target=self.target)
