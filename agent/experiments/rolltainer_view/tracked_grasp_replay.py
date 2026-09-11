"""Experimental bbox-IoU identity tracker + tracked-mask grasp gate; not ByteTrack."""
import json
import sys
import importlib.util
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw
from grasp_band import facing_band, ReleaseObserver

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'dart_reacquire_v1'
OUT=ROOT/'tracked_grasp_v1'
BYTE='--bytetrack' in sys.argv
if BYTE: OUT=ROOT/'byte_grasp_v1'
STRICT='--strict-between' in sys.argv
if STRICT: OUT=ROOT/'byte_strict_between_v1'
BAND='--band-between' in sys.argv
if BAND: OUT=ROOT/'byte_band_release_v1'
EXPORT='--export-point-masks' in sys.argv
if EXPORT:
    assert BYTE and BAND
    OUT=ROOT/'byte_band_point_masks_v1'
OUT.mkdir(exist_ok=True)

def iou(a,b):
    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:])
    inter=np.maximum(hi-lo,0).prod()
    return float(inter/max(np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter,1))

tracks={}; next_id=1
if BYTE:
    spec=importlib.util.spec_from_file_location('dart_byte_tracker',ROOT/'DART/sam3/tracking/byte_tracker.py')
    byte=importlib.util.module_from_spec(spec); spec.loader.exec_module(byte)
    # Record exact observed boxes to attach original segmentation masks.
    init=byte.STrack.__init__; apply=byte.STrack.apply_update
    def init_observed(self,box,score,cls):
        init(self,box,score,cls); self.observed_box=box.copy()
    def update_observed(self,box,score,cls,frame):
        apply(self,box,score,cls,frame); self.observed_box=box.copy()
    byte.STrack.__init__=init_observed; byte.STrack.apply_update=update_observed
    byte_trackers={c:byte.BYTETracker(track_thresh=.5,match_thresh=.5,max_time_lost=2,min_hits=0) for c in ('gloved hand','cardboard box')}
def update(det,masks):
    global next_id,tracks
    for t in tracks.values():
        t['age']+=1
    for cls in ('gloved hand','cardboard box'):
        inds=[i for i,n in enumerate(det['names']) if n==cls and det['scores'][i]>=(.5 if cls=='gloved hand' else .3) and masks[i].any()]
        # Remove overlapping hand duplicates before identity association.
        if cls=='gloved hand':
            keep=[]
            for i in sorted(inds,key=lambda i:det['scores'][i],reverse=True):
                if all(iou(np.array(det['boxes'][i]),np.array(det['boxes'][j]))<.4 for j in keep): keep.append(i)
            inds=keep
        if BYTE:
            outputs=byte_trackers[cls].update(np.array([det['boxes'][i] for i in inds],dtype=np.float32).reshape(-1,4),np.array([det['scores'][i] for i in inds],dtype=np.float32),np.zeros(len(inds),dtype=int))
            for t in outputs:
                matches=[i for i in inds if np.allclose(det['boxes'][i],t.observed_box,atol=1e-4)]
                assert matches, 'Missing mask association'
                i=matches[0]
                tracks[t.track_id]=dict(cls=cls,box=t.box_xyxy,mask=masks[i],score=det['scores'][i],age=0)
            continue
        ids=[k for k,t in tracks.items() if t['cls']==cls]
        cost=np.array([[1-iou(tracks[k]['box'],np.array(det['boxes'][i])) for i in inds] for k in ids])
        matched=set()
        if ids and inds:
            rows,cols=linear_sum_assignment(cost)
            for r,c in zip(rows,cols):
                if cost[r,c]>.85: continue
                k=ids[r]; i=inds[c]; matched.add(i)
                tracks[k].update(box=np.array(det['boxes'][i]),mask=masks[i],score=det['scores'][i],age=0)
        for i in inds:
            if i not in matched:
                tracks[next_id]=dict(cls=cls,box=np.array(det['boxes'][i]),mask=masks[i],score=det['scores'][i],age=0)
                next_id+=1
    tracks={k:t for k,t in tracks.items() if t['age']<=2}

cap=cv2.VideoCapture(str(ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'))
writer=None if EXPORT else cv2.VideoWriter(str(OUT/'tracked_grasp.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480))
records=[]; active=None; pending=None; streak=0; far=0
release_observer=ReleaseObserver(); release_hands=None
for old in json.loads((SRC/'report.json').read_text())['frames']:
    frame=old['frame']
    det=json.loads((SRC/f'{frame:05d}_detections.json').read_text())
    masks=np.load(SRC/f'{frame:05d}_masks.npz')['masks'].astype(bool)
    update(det,masks)
    hands=sorted(sorted([k for k,t in tracks.items() if t['cls']=='gloved hand'],key=lambda k:(tracks[k]['age'],-tracks[k]['score']))[:2])
    candidates=[]
    if len(hands)==2:
        centers=[np.argwhere(tracks[k]['mask']).mean(axis=0)[::-1] for k in hands]
        a,b=centers; span=max(float(np.linalg.norm(b-a)),1.)
        # Sample the central 60% of the hand-to-hand axis, excluding wrist ends.
        axis_points=a[None,:]+np.linspace(.2,.8,101)[:,None]*(b-a)[None,:]
        axis_x=np.clip(np.rint(axis_points[:,0]).astype(int),0,639)
        axis_y=np.clip(np.rint(axis_points[:,1]).astype(int),0,479)
        dts=[cv2.distanceTransform((~tracks[k]['mask']).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) for k in hands]
        for k,t in tracks.items():
            if t['cls']!='cardboard box': continue
            ds=[float(dt[t['mask']].min()) for dt in dts]
            center=np.argwhere(t['mask']).mean(axis=0)[::-1]
            offset=float(np.linalg.norm(center-(a+b)/2)/span)
            projection=float(np.dot(center-a,b-a)/span**2)
            axis_coverage=float(t['mask'][axis_y,axis_x].mean())
            between=bool(0<=projection<=1 and offset<=.65)
            if STRICT: between=between and axis_coverage>=.70
            band=None
            if BAND:
                # Distant boxes cannot pass the existing gate; no need to scan them.
                if between and max(ds)<=18:
                    band=facing_band(tracks[hands[0]]['mask'],tracks[hands[1]]['mask'],t['mask'])
                between=bool(between and band is not None and band['between'])
            candidates.append(dict(id=k,hands=hands.copy(),gaps=ds,axis_coverage=axis_coverage,band=band,between=between,rank=t['score']-2*max(ds)/span-offset,fresh=all(tracks[j]['age']==0 for j in [k]+hands)))
    current=next((c for c in candidates if active is not None and c['id']==active['id'] and c['hands']==active['hands']),None)
    if active is not None:
        if current is None:
            active=None; far=0
        elif current['fresh']:
            far=far+1 if max(current['gaps'])>18 or not current['between'] else 0
            if far>=2: active=None; far=0
    if active is None:
        eligible=sorted([c for c in candidates if c['fresh'] and c['between'] and max(c['gaps'])<=10],key=lambda c:c['rank'],reverse=True)
        best=eligible[0] if eligible else None
        key=(best['id'],tuple(best['hands'])) if best else None
        streak=streak+1 if key is not None and key==pending else (1 if key else 0)
        pending=key
        if streak>=3: active=best; streak=0; pending=None
    release=dict(event=None,state='DISABLED',target=None)
    if BAND:
        if active is not None: release_hands=active['hands'].copy()
        remembered=next((c for c in candidates if c['id']==release_observer.target and c['hands']==release_hands),None)
        release=release_observer.step(remembered['id'] if remembered else None,remembered['fresh'] if remembered else False,remembered['gaps'] if remembered else [],held_id=active['id'] if active else None)
    if EXPORT:
        if 655 <= frame <= 1768:
            held_mask=tracks[active['id']]['mask'] if active else np.zeros((480,640),bool)
            hand_mask=np.logical_or.reduce([tracks[k]['mask'] for k in hands]) if hands else np.zeros((480,640),bool)
            remembered_track=tracks.get(release_observer.target)
            exclude_box=held_mask if active else (remembered_track['mask'] if remembered_track else np.zeros((480,640),bool))
            np.savez_compressed(OUT/f'{frame:05d}.npz',held=held_mask,hands=hand_mask,exclude_box=exclude_box)
        records.append(dict(frame=frame,seconds=frame/30,held_id=active['id'] if active else None,target_age=tracks[active['id']]['age'] if active else None,release=release))
        continue
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame); ok,bgr=cap.read(); assert ok
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    for k in hands:
        m=tracks[k]['mask']; rgb[m]=(.6*rgb[m]+.4*np.array([255,70,130])).astype(np.uint8)
    if active:
        m=tracks[active['id']]['mask']; rgb[m]=(.55*rgb[m]+.45*np.array([0,255,80])).astype(np.uint8)
    im=Image.fromarray(rgb); draw=ImageDraw.Draw(im)
    if STRICT and len(hands)==2:
        draw.line([tuple(axis_points[0]),tuple(axis_points[-1])],fill='cyan',width=2)
    if BAND and active:
        display_candidate=next((c for c in candidates if c['id']==active['id']),None)
        if display_candidate and display_candidate['band']:
            for line in display_candidate['band']['lines'][::3]:
                draw.line([tuple(line['start']),tuple(line['end'])],fill='cyan' if line['coverage']>=.7 else 'orange',width=1)
    for k in hands:
        x,y=tracks[k]['box'][:2]; draw.text((max(x,0),max(y,28)),f"H{k} {'observed' if tracks[k]['age']==0 else 'stale'}",fill='yellow')
    draw.rectangle((0,0,640,26),fill='black')
    draw.text((5,7),f"{frame/30:.2f}s | held candidate ID: {active['id'] if active else '-'}",fill='white')
    if BAND:
        draw.rectangle((0,454,640,480),fill='black')
        draw.text((5,462),f"{release['state']} | {release['event'] or '-'} | observer only",fill='white')
    im.save(OUT/f'{frame:05d}.jpg'); writer.write(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR))
    records.append(dict(frame=frame,seconds=frame/30,held_id=active['id'] if active else None,hands=[dict(id=k,age=tracks[k]['age']) for k in hands],target_age=tracks[active['id']]['age'] if active else None,candidates=candidates,release=release,task_done=False))
cap.release()
if writer is not None: writer.release()
transitions=[]; prev=None
for r in records:
    if r['held_id']!=prev: transitions.append((r['seconds'],r['held_id']))
    prev=r['held_id']
(OUT/'report.json').write_text(json.dumps(dict(authority='NONE',task_done=False,strict_between=STRICT,band_between=BAND,band_parameters=dict(rows=21,hand_normal_quantiles=[.1,.9],min_row_coverage=.7,min_good_row_fraction=.3),axis_coverage_threshold=.70 if STRICT else None,method=('DART BYTETracker classwise, high=.5 match=.5 lost=2 min_hits=0; exact detection mask association' if BYTE else 'classwise Hungarian bbox IoU')+'; stale mask hold <=2 samples; on10px/3samples off18px/2samples; release requires same target + same hand IDs, both observed gaps >18px for 3 samples; no geometry failure alone counts as release',frames=records,transitions=transitions),indent=2))
print(json.dumps(dict(frames=len(records),transitions=transitions),indent=2))
