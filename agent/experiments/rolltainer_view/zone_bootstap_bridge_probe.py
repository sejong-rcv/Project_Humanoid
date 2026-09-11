"""Bounded causal bridge from an already verified reference match, not a new zone oracle."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from zone_reference_probe import verify_geometry

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'zone_bootstap_bridge_v1'
OUT.mkdir(exist_ok=True)
BASE=ROOT/'zone_reference_multi_v1'
START,END=1600,1690  # 53.33--56.33 s; first verified rolltainer view in cycle 2.
record=next(r for r in json.loads((BASE/'report.json').read_text())['frames'] if r['frame']==START)
assert record['zone']=='ROLLTAINER'
points=np.array([p['current'] for p in record['matching']['ROLLTAINER']['pairs']],np.float32)
sys.path.insert(0,str(ROOT/'tapnet'))
from tapnet.torch import tapir_model
model=tapir_model.TAPIR(pyramid_level=1,use_casual_conv=True)
model.load_state_dict(torch.load(ROOT/'causal_bootstapir_checkpoint.pt',map_location='cpu',weights_only=True),strict=True)
model=model.cuda().eval()
torch.set_grad_enabled(False)
cap=cv2.VideoCapture(str(ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'))


def get_frame(frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,bgr=cap.read()
    assert ok
    return bgr


def tensor(bgr):
    rgb=cv2.cvtColor(cv2.resize(bgr,(256,256)),cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.copy()).cuda().float()[None,None]/255*2-1


first=tensor(get_frame(START))
query=np.zeros((1,len(points),3),np.float32)
query[0,:,1]=points[:,1]*256/480
query[0,:,2]=points[:,0]*256/640
features=model.get_feature_grids(first,is_training=False)
queries=model.get_query_features(first,is_training=False,query_points=torch.from_numpy(query).cuda(),feature_grids=features)
context=model.construct_initial_causal_state(len(points),len(queries.resolutions)-1)
for layer in context:
    for key,value in layer.items():
        layer[key]=value.cuda()
records=[]
writer=cv2.VideoWriter(str(OUT/'bridge_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480))
for frame in range(START,END+1,3):
    bgr=get_frame(frame)
    inp=tensor(bgr)
    features=model.get_feature_grids(inp,is_training=False)
    pred=model.estimate_trajectories(inp.shape[-3:-1],is_training=False,feature_grids=features,query_features=queries,
                                     query_points_in_video=None,query_chunk_size=64,causal_context=context,get_causal_context=True)
    context=pred['causal_context']
    xy=pred['tracks'][-1][0,:,0].cpu().numpy()*[640/256,480/256]
    score=((1-torch.sigmoid(pred['occlusion'][-1]))*(1-torch.sigmoid(pred['expected_dist'][-1])))[0,:,0].cpu().numpy()
    visible=(score>.5)&(xy[:,0]>=180)&(xy[:,0]<500)&(xy[:,1]>=60)&(xy[:,1]<380)
    pixel=np.rint(xy).astype(int)
    pixel[:,0]=np.clip(pixel[:,0],0,639); pixel[:,1]=np.clip(pixel[:,1],0,479)
    body_path=ROOT/'zone_reference_v1'/f'{frame:05d}_body.npz'
    # Only evaluate the gate on frames with a fresh arm/hand mask; others are visualization only.
    gate='NOT_EVALUATED_NO_FRESH_BODY_MASK'
    geometry=None
    if body_path.exists():
        excluded=np.load(body_path)['body'] | np.load(ROOT/'byte_band_point_masks_v1'/f'{frame:05d}.npz')['exclude_box']
        excluded=cv2.dilate(excluded.astype(np.uint8),np.ones((21,21),np.uint8)).astype(bool)
        visible &= ~excluded[pixel[:,1],pixel[:,0]]
        geometry=verify_geometry(points[visible],xy[visible])
        gate='ROLLTAINER_TRACK_SUPPORTED' if geometry['accepted'] else 'UNKNOWN'
    for p,vis in zip(pixel,visible):
        if vis:
            cv2.circle(bgr,tuple(p),4,(0,230,100),-1)
    cv2.rectangle(bgr,(0,0),(640,49),(0,0,0),-1)
    cv2.putText(bgr,f'{frame/30:.2f}s | {gate}',(7,18),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1)
    cv2.putText(bgr,f'BootsTAP {int(visible.sum())}/{len(points)} points; source: confirmed 53.33s view',(7,39),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1)
    if frame==1672:
        cv2.putText(bgr,'VISUAL RELEASE CANDIDATE; NOT TASK SUCCESS',(7,452),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,255,255),1)
    writer.write(bgr)
    cv2.imwrite(str(OUT/f'{frame:05d}.jpg'),bgr)
    records.append(dict(frame=frame,seconds=frame/30,xy=xy.tolist(),visible=visible.tolist(),scores=score.tolist(),gate=gate,geometry=geometry))
cap.release(); writer.release()
(OUT/'report.json').write_text(json.dumps(dict(authority='NONE',task_done=False,source_frame=START,seed_xy=points.tolist(),
    source_zone='ROLLTAINER',source_reference_frame=record['matching']['ROLLTAINER']['reference_frame'],
    causal=True,scope='Single three-second bridge; not autonomous reacquisition or full-episode classifier',frames=records),indent=2))
print([(r['seconds'],r['gate'],sum(r['visible']),r['geometry']) for r in records if r['geometry'] is not None],flush=True)
