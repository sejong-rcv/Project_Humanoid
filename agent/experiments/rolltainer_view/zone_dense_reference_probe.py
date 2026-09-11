"""Track all 70 whole-view points per reference; filter evidence after tracking.

No SIFT preselection, central crop, reference-zone polygon, or mask dilation.
"""
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from zone_dense_points import sample_points,usable_points
from zone_reference_probe import verify_geometry,classify,read_frame

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'zone_dense_reference_v1'
VIDEO=ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'
START,END=955,1768


def reference_exclusion(ref):
    body=np.load(ROOT/'zone_reference_v1'/f'{ref["frame"]:05d}_body.npz')['body']
    path=ROOT/'byte_band_point_masks_v1'/f'{ref["frame"]:05d}.npz'
    if path.exists():
        box=np.load(path)['exclude_box']
        if box.any():
            return body|box,dict(source='tracked_DART_target_mask')
    # For enrollment frames before grasp confirmation, use the already registered
    # target ROI solely to identify a real DART instance; do not exclude the ROI.
    if ref['frame']==0:
        report=json.loads((ROOT/'dart_umi_sample_v1/report.json').read_text())
        det=next(r for r in report['samples'] if r['name']=='head_00000')['detections']
        names=det['class_names']
        masks=np.load(ROOT/'dart_umi_sample_v1/head_00000_masks.npz')['masks'].astype(bool)
    else:
        det=json.loads((ROOT/'dart_reacquire_v1'/f'{ref["frame"]:05d}_detections.json').read_text())
        names=det['names']
        masks=np.load(ROOT/'dart_reacquire_v1'/f'{ref["frame"]:05d}_masks.npz')['masks'].astype(bool)
    polygon=np.zeros(body.shape,np.uint8)
    cv2.fillPoly(polygon,[np.array(ref['box_polygon'])],1)
    roi=polygon.astype(bool)
    choices=[i for i,n in enumerate(names) if n=='cardboard box' and masks[i].any()]
    overlap=lambda i:float((masks[i]&roi).sum()/max((masks[i]|roi).sum(),1))
    index=max(choices,key=overlap)
    return body|masks[index],dict(source='registered_target_selects_DART_instance_only',index=index,iou=overlap(index))


def main():
    import torch
    sys.path.insert(0,str(ROOT/'tapnet'))
    from tapnet.torch import tapir_model
    OUT.mkdir(exist_ok=True)
    previous=json.loads((ROOT/'zone_reference_multi_v1/report.json').read_text())
    refs=previous['references']
    cap=cv2.VideoCapture(str(VIDEO))
    banks=[]; initialization=[]; refs_images=[]
    for ref in refs:
        bgr=read_frame(cap,ref['frame'])
        excluded,provenance=reference_exclusion(ref)
        points=sample_points(bgr,excluded,count=70)
        assert len(points)==70 and usable_points(points,np.ones(70,bool),excluded).all()
        banks.append(dict(zone=ref['zone'],frame=ref['frame'],points=points,queries=None,context=None))
        initialization.append(dict(zone=ref['zone'],frame=ref['frame'],seed_xy=points.tolist(),exclusion=provenance))
        image=bgr.copy()
        image[excluded]=(.5*image[excluded]+.5*np.array([150,40,255])).astype(np.uint8)
        for p in points:
            cv2.circle(image,tuple(np.rint(p).astype(int)),3,(0,240,255),-1)
        cv2.putText(image,f'{ref["zone"]} ref {ref["frame"]/30:.2f}s | ALL 70 seeds',(6,29),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
        cv2.imwrite(str(OUT/f'reference_{ref["frame"]:05d}.jpg'),image)
        refs_images.append(image)
    cv2.imwrite(str(OUT/'references.jpg'),np.hstack(refs_images))
    (OUT/'initialization.json').write_text(json.dumps(initialization,indent=2))
    checkpoint=ROOT/'causal_bootstapir_checkpoint.pt'
    model=tapir_model.TAPIR(pyramid_level=1,use_casual_conv=True)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval();torch.set_grad_enabled(False)
    release={r['frame']:r['release'] for r in json.loads((ROOT/'byte_band_release_v1/report.json').read_text())['frames']}
    writer=cv2.VideoWriter(str(OUT/'dense_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,480))
    assert writer.isOpened()
    records=[]; pending=None; streak=0
    for frame in [0]+list(range(1,END+1,3)):
        bgr=read_frame(cap,frame)
        rgb=cv2.cvtColor(cv2.resize(bgr,(256,256)),cv2.COLOR_BGR2RGB)
        inp=torch.from_numpy(rgb.copy()).cuda().float()[None,None]/255*2-1
        features=model.get_feature_grids(inp,is_training=False)
        excluded=None
        if frame>=START:
            excluded=np.load(ROOT/'zone_reference_v1'/f'{frame:05d}_body.npz')['body']
            excluded=excluded|np.load(ROOT/'byte_band_point_masks_v1'/f'{frame:05d}.npz')['exclude_box']
        outputs=[]
        for bank in banks:
            if frame<bank['frame']:
                continue
            if frame==bank['frame']:
                query=np.zeros((1,70,3),np.float32)
                query[0,:,1]=bank['points'][:,1]*256/480;query[0,:,2]=bank['points'][:,0]*256/640
                bank['queries']=model.get_query_features(inp,is_training=False,query_points=torch.from_numpy(query).cuda(),feature_grids=features)
                bank['context']=model.construct_initial_causal_state(70,len(bank['queries'].resolutions)-1)
                for layer in bank['context']:
                    for key,value in layer.items():
                        layer[key]=value.cuda()
            assert bank['queries'] is not None
            pred=model.estimate_trajectories(inp.shape[-3:-1],is_training=False,feature_grids=features,query_features=bank['queries'],
                query_points_in_video=None,query_chunk_size=128,causal_context=bank['context'],get_causal_context=True)
            bank['context']=pred['causal_context']
            if frame<START:
                continue
            xy=pred['tracks'][-1][0,:,0].cpu().numpy()*[640/256,480/256]
            score=((1-torch.sigmoid(pred['occlusion'][-1]))*(1-torch.sigmoid(pred['expected_dist'][-1])))[0,:,0].cpu().numpy()
            assert len(xy)==70
            usable=usable_points(xy,score>.5,excluded)
            ids=np.flatnonzero(usable)
            quality=verify_geometry(bank['points'][usable],xy[usable],min_inliers=3,min_ratio=.1)
            inlier_ids=ids[quality['indices']].tolist()
            outputs.append(dict(zone=bank['zone'],reference_frame=bank['frame'],xy=xy.tolist(),visibility_score=score.tolist(),
                usable=usable.tolist(),quality=quality,inlier_ids=inlier_ids,tracked_queries=70))
        if frame<START:
            if frame%150==1:
                print('WARMUP',round(frame/30,2),flush=True)
            continue
        best={z:max([o for o in outputs if o['zone']==z],key=lambda o:(o['quality']['accepted'],o['quality']['count'])) for z in ['PALLET','ROLLTAINER']}
        scores={z:o['quality']['count'] if o['quality']['accepted'] else 0 for z,o in best.items()}
        raw=classify(scores)  # Reference confirmation floor 10 and margin 1.8 unchanged.
        streak=streak+1 if raw!='UNKNOWN' and raw==pending else (1 if raw!='UNKNOWN' else 0)
        pending=raw
        zone=raw if streak>=2 else 'UNKNOWN'
        record=dict(frame=frame,seconds=frame/30,zone=zone,raw_zone=raw,scores=scores,banks=outputs,release=release[frame])
        records.append(record)
        panels=[]
        for z in ['PALLET','ROLLTAINER']:
            o=best[z]; image=bgr.copy()
            hand=np.load(ROOT/'byte_band_point_masks_v1'/f'{frame:05d}.npz')['hands']
            image[hand]=(.7*image[hand]+.3*np.array([150,40,255])).astype(np.uint8)
            inlier_set=set(o['inlier_ids'])
            for i,(p,valid) in enumerate(zip(o['xy'],o['usable'])):
                if valid:
                    color=((255,210,0) if z=='PALLET' else (0,230,100)) if i in inlier_set else (150,150,150)
                    cv2.circle(image,tuple(np.rint(p).astype(int)),3,color,-1)
            cv2.rectangle(image,(0,0),(640,58),(0,0,0),-1)
            cv2.putText(image,f'{frame/30:.2f}s | CURRENT: {zone}',(6,17),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),1)
            cv2.putText(image,f'{z} reference {o["reference_frame"]/30:.2f}s | tracked 70',(6,35),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
            cv2.putText(image,f'visible outside masks: {sum(o["usable"])} | geometric inliers: {o["quality"]["count"]}',(6,52),cv2.FONT_HERSHEY_SIMPLEX,.41,(220,220,220),1)
            if release[frame]['event']:
                cv2.putText(image,'VISUAL RELEASE; NOT TASK SUCCESS',(6,453),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),1)
            panels.append(image)
        combined=np.hstack(panels);writer.write(combined)
        if (frame-START)%30==0 or release[frame]['event']:
            cv2.imwrite(str(OUT/f'{frame:05d}.jpg'),combined)
        if len(records)%50==0:
            print('FRAME',round(frame/30,2),'zone',zone,'scores',scores,flush=True)
    cap.release();writer.release()
    report=dict(authority='NONE',task_done=False,prototype=True,seed_count_per_reference=70,initialization=initialization,
        causal=True,warmup='Each reference bank tracked forward from its own registered frame, no skipped intermediate eval interval',
        query_count_is_never_pruned=True,segmentation_dilation_px=0,central_crop=False,reference_zone_polygon_filter=False,SIFT_preselection=False,
        tracking_geometry=dict(min_inliers=3,min_ratio=.1,min_hull_area=1800,min_axis_span=45),
        reference_confirmation=dict(min_inliers=10,margin=1.8,consecutive_frames=2),
        visualization='Both zone banks; for rolltainer the stronger of its two references is shown; all three banks are always processed. Colored = geometry inlier, gray = other usable tracked point. Invisible/masked points not drawn.',
        limitations='Full-view references contain some of the same background; a matched point is not automatically exclusive to one zone. Same inspected video, not held-out accuracy. No placement verification.',
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),frames=records)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',len(records),'release',[(r['seconds'],r['zone'],r['scores']) for r in records if r['release']['event']],flush=True)


if __name__=='__main__':
    main()
