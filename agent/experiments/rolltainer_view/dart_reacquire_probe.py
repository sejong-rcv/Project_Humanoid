"""10Hz offline held-candidate selection with fresh acquisition and hand overlay."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'DART'))
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast
OUT=ROOT/'dart_reacquire_v1'
OUT.mkdir(exist_ok=True)
checkpoint='/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt'
model=build_sam3_image_model(device='cuda',checkpoint_path=checkpoint,eval_mode=True)
predictor=Sam3MultiClassPredictorFast(model,device='cuda',resolution=1008,use_fp16=True,presence_threshold=.05)
predictor.set_classes(['gloved hand','cardboard box'])
cap=cv2.VideoCapture(str(ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'))
writer=cv2.VideoWriter(str(OUT/'reacquire.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480))
assert cap.isOpened() and writer.isOpened()
records=[]
previous=None
streak=0
segment=0
was_active=False
for frame in range(655,1801,3):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,bgr=cap.read()
    assert ok
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    result=predictor.predict(predictor.set_image(Image.fromarray(rgb)),confidence_threshold=.3,nms_threshold=.7)
    masks=result['masks'].detach().cpu().numpy().astype(bool)
    scores=result['scores'].detach().cpu().tolist()
    names=result['class_names']
    hands=[i for i,n in enumerate(names) if n=='gloved hand' and scores[i]>=.5 and masks[i].any()]
    candidates=[]
    if len(hands)==2:
        a,b=[np.argwhere(masks[i]).mean(axis=0)[::-1] for i in hands]
        span=max(float(np.linalg.norm(b-a)),1.)
        distances=[cv2.distanceTransform((~masks[i]).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) for i in hands]
        for i,n in enumerate(names):
            if n!='cardboard box' or not masks[i].any(): continue
            center=np.argwhere(masks[i]).mean(axis=0)[::-1]
            ds=[float(d[masks[i]].min()) for d in distances]
            offset=float(np.linalg.norm(center-(a+b)/2)/span)
            projection=float(np.dot(center-a,b-a)/span**2)
            if max(ds)<=10 and 0<=projection<=1 and offset<=.65:
                candidates.append(dict(index=i,rank=scores[i]-2*max(ds)/span-offset,gaps=ds))
    candidates.sort(key=lambda c:c['rank'],reverse=True)
    chosen=candidates[0]['index'] if candidates else None
    if chosen is not None:
        iou=float(np.logical_and(previous,masks[chosen]).sum()/max(np.logical_or(previous,masks[chosen]).sum(),1)) if previous is not None else 0.
        streak=streak+1 if iou>=.2 else 1
        previous=masks[chosen]
    else:
        previous=None
        streak=0
    active=streak>=3
    if active and not was_active: segment+=1
    status='HELD_CANDIDATE' if active else ('CONFIRMING' if chosen is not None else ('UNKNOWN_HANDS' if len(hands)!=2 else 'NO_HELD_CANDIDATE'))
    r=dict(frame=frame,seconds=frame/30,status=status,hand_count=len(hands),selected=chosen if active else None,segment=segment if active else None,candidates=candidates)
    records.append(r)
    np.savez_compressed(OUT/f'{frame:05d}_masks.npz',masks=masks)
    (OUT/f'{frame:05d}_detections.json').write_text(json.dumps(dict(names=names,scores=scores,boxes=result['boxes'].detach().cpu().tolist())))
    for i in hands:
        rgb[masks[i]]=(.6*rgb[masks[i]]+.4*np.array([255,70,130])).astype(np.uint8)
    if active: rgb[masks[chosen]]=(.55*rgb[masks[chosen]]+.45*np.array([0,255,80])).astype(np.uint8)
    im=Image.fromarray(rgb)
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,640,26),fill='black')
    draw.text((5,7),f'{frame/30:.2f}s | {status} | hands={len(hands)} | segment={segment if active else "-"}',fill='white')
    im.save(OUT/f'{frame:05d}.jpg')
    writer.write(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR))
    was_active=active
    if len(records)%50==0: print(frame, status, 'segments',segment,flush=True)
cap.release()
writer.release()
(OUT/'report.json').write_text(json.dumps(dict(authority='NONE',task_done=False,gap_px=10,on_samples=3,off_immediate=True,segment_semantics='display intervals, NOT physical object identities',frames=records),indent=2))
print('COMPLETE',len(records),'segments',segment,flush=True)
