"""Whole-camera-view point sampling and exact segmentation exclusions."""
import numpy as np
import cv2


def sample_points(bgr, excluded, count=70):
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    valid=(gray>8)&~excluded  # Omit black camera padding, not a working-area crop.
    yy,xx=np.mgrid[0:gray.shape[0]:12,0:gray.shape[1]:12]
    grid=np.column_stack([xx.ravel(),yy.ravel()])
    grid=grid[valid[grid[:,1],grid[:,0]]]
    corners=cv2.goodFeaturesToTrack(gray,500,.01,8,mask=valid.astype(np.uint8)*255)
    candidates=grid.astype(np.float32)
    if corners is not None:
        candidates=np.vstack([candidates,corners[:,0]])
    candidates=np.unique(candidates,axis=0)
    if not len(candidates):
        return np.empty((0,2),np.float32)
    # Farthest-point sampling prevents concentration in a textured local patch.
    index=int(np.argmin(np.linalg.norm(candidates-np.array([gray.shape[1]/2,gray.shape[0]/2]),axis=1)))
    chosen=[]; distance=np.full(len(candidates),np.inf)
    for _ in range(min(count,len(candidates))):
        chosen.append(index)
        distance=np.minimum(distance,((candidates-candidates[index])**2).sum(axis=1))
        distance[chosen]=-1
        index=int(np.argmax(distance))
    return candidates[chosen]


def usable_points(xy, visible, excluded):
    xy=np.asarray(xy)
    h,w=excluded.shape
    inside=np.isfinite(xy).all(axis=1)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    ids=np.flatnonzero(inside&visible)
    result=np.zeros(len(xy),bool)
    pixels=np.rint(xy[ids]).astype(int)
    pixels[:,0]=np.clip(pixels[:,0],0,w-1); pixels[:,1]=np.clip(pixels[:,1],0,h-1)
    result[ids]=~excluded[pixels[:,1],pixels[:,0]]
    return result
