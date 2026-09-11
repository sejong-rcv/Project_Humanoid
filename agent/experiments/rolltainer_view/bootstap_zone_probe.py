"""Causal BootsTAPIR probe on manually seeded fixed support points, episode 0."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tapnet'))
from tapnet.torch import tapir_model
OUT=ROOT/'bootstap_zone_v1'
OUT.mkdir(exist_ok=True)
VIDEO=ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'
CKPT=ROOT/'causal_bootstapir_checkpoint.pt'
# Manually chosen on the green support rim, NOT on movable boxes.
POINTS=np.array([[277,354],[306,378],[356,383],[405,374],[452,360],[488,345]],np.float32)
COLORS=[(255,70,70),(255,180,20),(255,255,40),(40,255,100),(40,210,255),(230,90,255)]
cap=cv2.VideoCapture(str(VIDEO)); assert cap.isOpened()
ok,bgr=cap.read(); assert ok and bgr.shape[:2]==(480,640)
reference=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)); draw=ImageDraw.Draw(reference)
for i,(x,y) in enumerate(POINTS):
    draw.ellipse((x-4,y-4,x+4,y+4),fill=COLORS[i]); draw.text((x+5,y-10),str(i+1),fill=COLORS[i])
reference.save(OUT/'manual_reference.jpg')
model=tapir_model.TAPIR(pyramid_level=1,use_casual_conv=True)
model.load_state_dict(torch.load(CKPT,map_location='cpu',weights_only=True),strict=True)
model=model.cuda().eval()
torch.set_grad_enabled(False)
def tensor(frame):
    rgb=cv2.cvtColor(cv2.resize(frame,(256,256)),cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.copy()).cuda().float()[None,None]/255*2-1
first=tensor(bgr)
query=np.zeros((1,len(POINTS),3),np.float32)
query[0,:,1]=POINTS[:,1]*256/480; query[0,:,2]=POINTS[:,0]*256/640
query=torch.from_numpy(query).cuda()
features=model.get_feature_grids(first,is_training=False)
queries=model.get_query_features(first,is_training=False,query_points=query,feature_grids=features)
context=model.construct_initial_causal_state(len(POINTS),len(queries.resolutions)-1)
for layer in context:
    for k,v in layer.items(): layer[k]=v.cuda()
writer=cv2.VideoWriter(str(OUT/'zone_tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480)); assert writer.isOpened()
records=[]
for frame in range(0,1351,3):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame); ok,bgr=cap.read(); assert ok
    inp=tensor(bgr)
    torch.cuda.synchronize(); started=time.perf_counter()
    features=model.get_feature_grids(inp,is_training=False)
    pred=model.estimate_trajectories(inp.shape[-3:-1],is_training=False,feature_grids=features,query_features=queries,query_points_in_video=None,query_chunk_size=64,causal_context=context,get_causal_context=True)
    context=pred['causal_context']
    xy=pred['tracks'][-1][0,:,0].cpu().numpy()*np.array([640/256,480/256])
    score=((1-torch.sigmoid(pred['occlusion'][-1]))*(1-torch.sigmoid(pred['expected_dist'][-1])))[0,:,0].cpu().numpy()
    torch.cuda.synchronize(); ms=(time.perf_counter()-started)*1000
    visible=(score>.5)&(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<480)
    records.append(dict(frame=frame,seconds=frame/30,xy=xy.tolist(),visible=visible.tolist(),visibility_score=score.tolist(),inference_ms=ms))
    im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)); draw=ImageDraw.Draw(im)
    for i,((x,y),vis) in enumerate(zip(xy,visible)):
        if not vis: continue
        draw.ellipse((x-4,y-4,x+4,y+4),fill=COLORS[i]); draw.text((x+5,y-10),str(i+1),fill=COLORS[i])
    draw.rectangle((0,0,640,26),fill='black')
    draw.text((5,7),f"{frame/30:.1f}s | model-visible {int(visible.sum())}/6 | manual seeds; not region proof",fill='white')
    if frame%30==0: im.save(OUT/f'{frame:05d}.jpg')
    writer.write(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR))
    if len(records)%50==0: print(frame/30,'visible',int(visible.sum()),'ms',round(ms,1),flush=True)
cap.release(); writer.release()
manifest=dict(authority='NONE',task_done=False,model='Online BootsTAPIR',resolution=[256,256],seed_source='ASSISTANT_MANUAL',seed_frame=0,seed_xy=POINTS.tolist(),query_uses_future_frames=False,sequence='episode 0 only, 0-45s sampled at 10Hz',source_video=str(VIDEO),video_sha256=hashlib.sha256(VIDEO.read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest(),tapnet_commit=subprocess.check_output(['git','-C',str(ROOT/'tapnet'),'rev-parse','HEAD'],text=True).strip(),frames=records)
(OUT/'report.json').write_text(json.dumps(manifest,indent=2))
print('COMPLETE',len(records),flush=True)
