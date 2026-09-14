"""DART box ByteTrack + hand mask-IoU continuity + bilateral band gate."""
import importlib.util
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from grasp_band import facing_band

ROOT = Path(__file__).resolve().parent


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    area = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    return float(area / max(np.maximum(a[2:]-a[:2],0).prod() + np.maximum(b[2:]-b[:2],0).prod() - area, 1))


class HandMaskTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = -1

    def step(self, det, masks):
        for track in self.tracks.values(): track['age'] += 1
        indices = [i for i,name in enumerate(det['names']) if name=='gloved hand' and det['scores'][i]>=.5 and masks[i].any()]
        keep = []
        for i in sorted(indices,key=lambda i:det['scores'][i],reverse=True):
            if all(iou(det['boxes'][i],det['boxes'][j])<.4 for j in keep): keep.append(i)
        ids = list(self.tracks)
        matched = {}
        if ids and keep:
            overlaps = np.asarray([[float((self.tracks[k]['mask'] & masks[i]).sum() /
                                   max((self.tracks[k]['mask'] | masks[i]).sum(),1)) for i in keep] for k in ids])
            old_centers=np.asarray([np.argwhere(self.tracks[k]['mask']).mean(0) for k in ids])
            new_centers=np.asarray([np.argwhere(masks[i]).mean(0) for i in keep])
            distances=np.linalg.norm(old_centers[:,None]-new_centers[None,:],axis=-1)
            cost=np.where(overlaps>=.15,1-overlaps,1e6)
            for r,k in enumerate(ids):
                for c,i in enumerate(keep):
                    old_box=np.asarray(self.tracks[k]['box']);new_box=np.asarray(det['boxes'][i])
                    diagonal=max(np.linalg.norm(old_box[2:]-old_box[:2]),np.linalg.norm(new_box[2:]-new_box[:2]))
                    alternatives=np.concatenate([np.delete(distances[r],c),np.delete(distances[:,c],r)])
                    unique=len(alternatives)==0 or alternatives.min()-distances[r,c]>=30
                    if unique and distances[r,c]<=min(80.,.8*diagonal) and cost[r,c]>1:
                        cost[r,c]=1+distances[r,c]/80
            rows,cols = linear_sum_assignment(cost)
            matched = {keep[c]:ids[r] for r,c in zip(rows,cols) if cost[r,c]<1e6}
        for i in keep:
            k = matched.get(i)
            if k is None:
                k=self.next_id; self.next_id-=1
            self.tracks[k] = dict(cls='gloved hand',mask=masks[i],box=det['boxes'][i],age=0,score=det['scores'][i])
        self.tracks={k:t for k,t in self.tracks.items() if t['age']<=2}
        return self.tracks


class VisualTracker:
    def __init__(self):
        spec = importlib.util.spec_from_file_location('fusion_byte_tracker', ROOT / 'DART/sam3/tracking/byte_tracker.py')
        byte = importlib.util.module_from_spec(spec); spec.loader.exec_module(byte)
        original_init, original_update = byte.STrack.__init__, byte.STrack.apply_update
        def init_observed(track, box, score, cls):
            original_init(track, box, score, cls); track.observed_box = box.copy()
        def update_observed(track, box, score, cls, frame):
            original_update(track, box, score, cls, frame); track.observed_box = box.copy()
        byte.STrack.__init__, byte.STrack.apply_update = init_observed, update_observed
        self.trackers = {'cardboard box': byte.BYTETracker(track_thresh=.5, match_thresh=.5, max_time_lost=2, min_hits=0)}
        self.hand_tracker = HandMaskTracker()
        self.tracks = {}

    def step(self, det, masks):
        self.tracks = {k:t for k,t in self.tracks.items() if t['cls']=='cardboard box'}
        for track in self.tracks.values(): track['age'] += 1
        self.tracks.update(self.hand_tracker.step(det,masks))
        for cls, tracker in self.trackers.items():
            ids = [i for i, name in enumerate(det['names']) if name == cls and masks[i].any()
                   and det['scores'][i] >= (.5 if cls == 'gloved hand' else .3)]
            if cls == 'gloved hand':
                keep = []
                for i in sorted(ids, key=lambda i: det['scores'][i], reverse=True):
                    if all(iou(det['boxes'][i], det['boxes'][j]) < .4 for j in keep): keep.append(i)
                ids = keep
            outputs = tracker.update(np.asarray([det['boxes'][i] for i in ids],np.float32).reshape(-1,4),
                                     np.asarray([det['scores'][i] for i in ids],np.float32),np.zeros(len(ids),int))
            for track in outputs:
                matches = [i for i in ids if np.allclose(det['boxes'][i], track.observed_box, atol=1e-4)]
                assert matches, 'Tracked mask association missing'
                i = matches[0]
                self.tracks[track.track_id] = dict(cls=cls, mask=masks[i], box=det['boxes'][i],
                                                  age=0, score=det['scores'][i])
        self.tracks = {k: t for k,t in self.tracks.items() if t['age'] <= 2}
        hands = sorted(sorted([k for k,t in self.tracks.items() if t['cls']=='gloved hand'],
                              key=lambda k:(self.tracks[k]['age'],-self.tracks[k]['score']))[:2])
        candidates = []
        if len(hands) == 2:
            centers = [np.argwhere(self.tracks[k]['mask']).mean(0)[::-1] for k in hands]
            a,b = centers; span = max(float(np.linalg.norm(b-a)),1.)
            distances = [cv2.distanceTransform((~self.tracks[k]['mask']).astype(np.uint8), cv2.DIST_L2,
                                               cv2.DIST_MASK_PRECISE) for k in hands]
            for k,t in self.tracks.items():
                if t['cls'] != 'cardboard box': continue
                center = np.argwhere(t['mask']).mean(0)[::-1]
                gaps = [float(d[t['mask']].min()) for d in distances]
                offset = float(np.linalg.norm(center-(a+b)/2)/span)
                projection = float(np.dot(center-a,b-a)/span**2)
                band = None
                if 0 <= projection <= 1 and offset <= .65 and max(gaps) <= 18:
                    band = facing_band(self.tracks[hands[0]]['mask'], self.tracks[hands[1]]['mask'],t['mask'])
                candidates.append(dict(id=k, hands=hands.copy(), gaps=gaps, width=float(t['box'][2]-t['box'][0]),
                                       between=bool(band is not None and band['between']),
                                       rank=t['score']-2*max(gaps)/span-offset,
                                       fresh=all(self.tracks[j]['age']==0 for j in [k]+hands)))
        return dict(hands=hands, candidates=candidates)
