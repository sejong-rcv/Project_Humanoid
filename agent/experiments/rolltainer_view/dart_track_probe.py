"""Offline 10 Hz identity probe, initialized by previously automatic selection."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'DART'))
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast

OUT = ROOT/'dart_track_v1'
OUT.mkdir(exist_ok=True)
source = ROOT/'dart_umi_gloved_v1'
selection = json.loads((ROOT/'dart_between_hands_v1/selection.json').read_text())['records'][0]
assert selection['name'] == 'head_00655' and selection['selected'] is not None
previous = np.load(source/'head_00655_masks.npz')['masks'][selection['selected']].astype(np.uint8)
prev_gray = cv2.imread(str(source/'head_00655.png'), cv2.IMREAD_GRAYSCALE)
checkpoint = '/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt'
model = build_sam3_image_model(device='cuda',checkpoint_path=checkpoint,eval_mode=True)
predictor = Sam3MultiClassPredictorFast(model,device='cuda',resolution=1008,use_fp16=True,presence_threshold=.05)
predictor.set_classes(['gloved hand','cardboard box'])
cap = cv2.VideoCapture(str(ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'))
writer = cv2.VideoWriter(str(OUT/'tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480))
records=[]
misses=0
for frame in range(655,1001,3):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,bgr=cap.read()
    assert ok
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    predicted=previous.copy()
    flow_points=0
    if frame != 655 and previous.any():
        pts=cv2.goodFeaturesToTrack(prev_gray,100,.01,5,mask=previous*255)
        if pts is not None:
            nxt,status,_=cv2.calcOpticalFlowPyrLK(prev_gray,gray,pts,None)
            valid=status.ravel().astype(bool)
            flow_points=int(valid.sum())
            if flow_points>=4:
                matrix,inliers=cv2.estimateAffinePartial2D(pts[valid],nxt[valid],method=cv2.RANSAC)
                if matrix is not None:
                    predicted=cv2.warpAffine(previous,matrix,(640,480),flags=cv2.INTER_NEAREST)
    result=predictor.predict(predictor.set_image(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))),confidence_threshold=.3,nms_threshold=.7)
    masks=result['masks'].detach().cpu().numpy().astype(bool)
    scores=result['scores'].detach().cpu().tolist()
    names=result['class_names']
    candidates=[]
    for i,name in enumerate(names):
        if name=='cardboard box':
            intersection=np.logical_and(predicted,masks[i]).sum()
            union=np.logical_or(predicted,masks[i]).sum()
            candidates.append((float(intersection/max(union,1)),i))
    candidates.sort(reverse=True)
    chosen=None
    margin=candidates[0][0]-candidates[1][0] if len(candidates)>1 else 1.
    if misses<=5 and candidates and candidates[0][0]>=.2 and margin>=.05:
        chosen=candidates[0][1]
        previous=masks[chosen].astype(np.uint8)
        misses=0
    else:
        previous=predicted
        misses+=1
    hands=[i for i,n in enumerate(names) if n=='gloved hand' and scores[i]>=.5]
    distances=[]
    if chosen is not None:
        for i in hands:
            dt=cv2.distanceTransform((~masks[i]).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            distances.append(float(dt[masks[chosen]].min()))
    record=dict(frame=frame,seconds=frame/30,selected=chosen,mask_iou=candidates[0][0] if candidates else 0,margin=margin,flow_points=flow_points,misses=misses,hand_count=len(hands),hand_distances_px=distances,task_done=False)
    records.append(record)
    np.savez_compressed(OUT/f'{frame:05d}_masks.npz',target=previous,observed=chosen is not None)
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    for i in hands:
        rgb[masks[i]]=(.65*rgb[masks[i]]+.35*np.array([255,60,100])).astype(np.uint8)
    if chosen is not None:
        rgb[masks[chosen]]=(.55*rgb[masks[chosen]]+.45*np.array([0,255,80])).astype(np.uint8)
    im=Image.fromarray(rgb)
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,640,26),fill='black')
    draw.text((5,7),f"{frame/30:.2f}s | {'TRACKED' if chosen is not None else 'UNCERTAIN'} | hands={len(hands)} gap={str([round(d,1) for d in distances])}",fill='white')
    im.save(OUT/f'{frame:05d}.jpg')
    writer.write(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR))
    prev_gray=gray
    if len(records)%20==0: print(record,flush=True)
cap.release()
writer.release()
(OUT/'report.json').write_text(json.dumps(dict(authority='NONE',task_done=False,initialization=selection,method='flow-warped mask IoU; no hand-based reselection; 10Hz offline replay',frames=records),indent=2))
print('COMPLETE',len(records),'observed',sum(r['selected'] is not None for r in records),flush=True)
