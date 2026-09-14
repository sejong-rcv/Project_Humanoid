"""Same-recording 70-point BootsTAP reference banks, with exact DART exclusions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

from dart_tactile_recording import ROOT, VIDEO, CHECKPOINT
from zone_dense_points import sample_points, usable_points
from zone_reference_probe import verify_geometry, classify, read_frame
from pallet_stability import BackgroundStability

FUSION=ROOT/'tactile_visual_fusion_v3'
BODY=ROOT/'zone_tactile_body_v1'
REFERENCES=[dict(zone='PALLET',frame=210,box_pixel=[360,210]),
            dict(zone='ROLLTAINER',frame=510,box_pixel=[315,245])]


def prepare_body(source):
    import torch
    from PIL import Image
    sys.path.insert(0,str(ROOT/'DART'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast
    BODY.mkdir(exist_ok=False)
    torch.set_grad_enabled(False)
    model=build_sam3_image_model(device='cuda',checkpoint_path=str(CHECKPOINT),eval_mode=True)
    predictor=Sam3MultiClassPredictorFast(model,device='cuda',resolution=1008,use_fp16=True,presence_threshold=.05)
    predictor.set_classes(['gloved hand','arm'])
    cap=cv2.VideoCapture(str(VIDEO));start=time.monotonic()
    for index,row in enumerate(source['frames']):
        frame=row['frame'];bgr=read_frame(cap,frame)
        result=predictor.predict(predictor.set_image(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))),confidence_threshold=.3,nms_threshold=.7)
        masks=result['masks'].detach().cpu().numpy().astype(bool)
        scores=result['scores'].detach().cpu().numpy()
        body=np.zeros((480,640),bool)
        for mask,score in zip(masks,scores):
            if score>=.5:body|=mask
        np.savez_compressed(BODY/f'{frame:05d}.npz',body=body)
        if (index+1)%100==0:print('BODY',index+1,'elapsed',round(time.monotonic()-start,1),flush=True)
    cap.release()
    (BODY/'report.json').write_text(json.dumps(dict(dataset=source['dataset'],revision=source['revision'],
        frames=[r['frame'] for r in source['frames']],classes=['gloved hand','arm'],score=.5),indent=2))


def exclusion(row,reference=None):
    frame=row['frame']
    with np.load(BODY/f'{frame:05d}.npz') as data: excluded=data['body'].copy()
    with np.load(FUSION/'masks'/f'{frame:05d}.npz') as data: excluded|=data['target']|data['hands']
    if reference:
        cache=ROOT/'dart_tactile_recording_v1'
        det=json.loads((cache/f'{frame:05d}_detections.json').read_text())
        with np.load(cache/f'{frame:05d}_masks.npz') as data:masks=data['masks']
        x,y=reference['box_pixel']
        choices=[i for i,name in enumerate(det['names']) if name=='cardboard box' and masks[i,y,x]]
        if not choices:raise ValueError(f'No DART box at reference selection pixel: {reference}')
        chosen=max(choices,key=lambda i:det['scores'][i]);excluded|=masks[chosen]
    return excluded


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-body',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    source=json.loads((FUSION/'report.json').read_text())
    if args.prepare_body:
        prepare_body(source);return
    if args.out is None:parser.error('--out is required for tracking')
    out=args.out.resolve();out.mkdir(exist_ok=False)
    body_meta=json.loads((BODY/'report.json').read_text())
    assert all(source[k]==body_meta[k] for k in ['dataset','revision'])
    import torch
    sys.path.insert(0,str(ROOT/'tapnet'))
    from tapnet.torch import tapir_model
    cap=cv2.VideoCapture(str(VIDEO));lookup={r['frame']:r for r in source['frames']}
    banks=[];reference_images=[]
    for ref in REFERENCES:
        bgr=read_frame(cap,ref['frame']);excluded=exclusion(lookup[ref['frame']],ref)
        points=sample_points(bgr,excluded,count=70);assert len(points)==70
        banks.append(dict(**ref,points=points,queries=None,context=None))
        rendered=bgr.copy();rendered[excluded]=(.6*rendered[excluded]+.4*np.array([150,40,255])).astype(np.uint8)
        for p in points:cv2.circle(rendered,tuple(np.rint(p).astype(int)),3,(0,255,255),-1)
        cv2.putText(rendered,f'{ref["zone"]} ref {ref["frame"]/30}s / 70 points / PROVISIONAL',(5,25),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
        cv2.imwrite(str(out/f'reference_{ref["frame"]:05d}.jpg'),rendered);reference_images.append(rendered)
    cv2.imwrite(str(out/'references.jpg'),np.hstack(reference_images))
    model=tapir_model.TAPIR(pyramid_level=1,use_casual_conv=True)
    checkpoint=ROOT/'causal_bootstapir_checkpoint.pt'
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval();torch.set_grad_enabled(False)
    stability=BackgroundStability();records=[];pending=None;streak=0;started=time.monotonic()
    for index,row in enumerate(source['frames']):
        frame=row['frame'];outputs=[]
        if frame>=min(r['frame'] for r in REFERENCES):
            bgr=read_frame(cap,frame);excluded=exclusion(row)
            rgb=cv2.cvtColor(cv2.resize(bgr,(256,256)),cv2.COLOR_BGR2RGB)
            inp=torch.from_numpy(rgb.copy()).cuda().float()[None,None]/255*2-1
            features=model.get_feature_grids(inp,is_training=False)
            for bank in banks:
                if frame<bank['frame']:continue
                if frame==bank['frame']:
                    query=np.zeros((1,70,3),np.float32)
                    query[0,:,1]=bank['points'][:,1]*256/480;query[0,:,2]=bank['points'][:,0]*256/640
                    bank['queries']=model.get_query_features(inp,is_training=False,query_points=torch.from_numpy(query).cuda(),feature_grids=features)
                    bank['context']=model.construct_initial_causal_state(70,len(bank['queries'].resolutions)-1)
                    for layer in bank['context']:
                        for key,value in layer.items():layer[key]=value.cuda()
                pred=model.estimate_trajectories(inp.shape[-3:-1],is_training=False,feature_grids=features,query_features=bank['queries'],
                    query_points_in_video=None,query_chunk_size=128,causal_context=bank['context'],get_causal_context=True)
                bank['context']=pred['causal_context']
                xy=pred['tracks'][-1][0,:,0].cpu().numpy()*[640/256,480/256]
                score=((1-torch.sigmoid(pred['occlusion'][-1]))*(1-torch.sigmoid(pred['expected_dist'][-1])))[0,:,0].cpu().numpy()
                usable=usable_points(xy,score>.5,excluded);ids=np.flatnonzero(usable)
                quality=verify_geometry(bank['points'][usable],xy[usable],min_inliers=3,min_ratio=.1)
                inliers=ids[quality['indices']].tolist()
                outputs.append(dict(zone=bank['zone'],reference_id=bank['frame'],xy=xy.tolist(),usable=usable.tolist(),
                                    inlier_ids=inliers,visibility_score=score.tolist(),quality=quality))
        scores={z:max([o['quality']['count'] if o['quality']['accepted'] else 0 for o in outputs if o['zone']==z] or [0]) for z in ['PALLET','ROLLTAINER']}
        # Do not assert a winning zone before both reference banks have been enrolled.
        raw=classify(scores) if len(outputs)==len(banks) else 'UNKNOWN'
        streak=streak+1 if raw!='UNKNOWN' and raw==pending else (1 if raw!='UNKNOWN' else 0);pending=raw
        zone=raw if streak>=2 else 'UNKNOWN'
        pallet=next((o for o in outputs if o['zone']=='PALLET' and o['quality']['accepted']),None)
        stable_input=None
        if zone=='PALLET' and pallet:
            valid=np.zeros(70,bool);valid[pallet['inlier_ids']]=True
            stable_input=dict(reference_id=pallet['reference_id'],xy=pallet['xy'],usable=valid.tolist())
        bg=stability.step(row['image_receive_time_s'],stable_input)
        records.append(dict(frame=frame,image_receive_time_s=row['image_receive_time_s'],video_seconds=row['video_seconds'],
                            zone=zone,raw_zone=raw,scores=scores,banks=outputs,background_tracking=bg))
        if (index+1)%100==0:print('TAPIR',index+1,'zone',zone,'scores',scores,'elapsed',round(time.monotonic()-started,1),flush=True)
    cap.release()
    report=dict(dataset=source['dataset'],revision=source['revision'],frames=records,
                references=[dict(**r,seed_xy=b['points'].tolist()) for r,b in zip(REFERENCES,banks)],
                reference_status='ASSISTANT_PROVISIONAL_NOT_USER_VERIFIED',zone_counts=dict(Counter(r['zone'] for r in records)),
                causal=True,all_queries_retained=70,geometry=dict(min_inliers=3,min_ratio=.1),
                zone_confirmation=dict(min_inliers=10,margin=1.8,consecutive_samples=2),
                stability=dict(step_p90_px=4,window_excursion_p90_px=8,window_s=.5,min_common_points=3,min_common_ratio=.1),
                review_status='UNREVIEWED',authority='NONE',task_done=False,
                limitations=['Reference zone labels are provisional, based on source pickup and destination release scenes.',
                             'No zone output before both banks are enrolled at 17 seconds.',
                             'Whole-view banks can share background; matching does not prove physical location or placement.',
                             'Pixel stability thresholds are an initial experiment, not ground-truth-calibrated.',
                             'Body and manipulated box masks can be imperfect during occlusion.'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    paths=[Path(__file__),ROOT/'pallet_stability.py',ROOT/'zone_dense_points.py',ROOT/'zone_reference_probe.py',
           FUSION/'report.json',BODY/'report.json',checkpoint,VIDEO]
    provenance=[]
    for path in paths:
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        provenance.append(dict(path=str(path),sha256=digest))
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print('COMPLETE',len(records),report['zone_counts'],flush=True)


if __name__=='__main__':main()
