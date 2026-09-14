"""Research-only reference-view zone recognition; not placement verification."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'zone_reference_v1'
BODY_ROOT = OUT
if '--multi-reference' in sys.argv:
    OUT = ROOT/'zone_reference_multi_v1'
VIDEO = ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'
# Assistant provisional enrollment from the user's right-pallet/left-rolltainer layout.
# Polygons define the region belonging to each enrolled zone, not detector output.
REFERENCES = [
    dict(zone='PALLET', frame=0, polygon=[[270,70],[535,70],[585,360],[260,410]],
         box_polygon=[[276,187],[427,183],[442,322],[271,333]]),
    dict(zone='ROLLTAINER', frame=655, polygon=[[55,65],[492,65],[490,360],[70,400]],
         box_polygon=[[262,138],[405,120],[448,225],[285,274]]),
]
if '--multi-reference' in sys.argv:
    REFERENCES.append(dict(zone='ROLLTAINER',frame=775,polygon=[[55,65],[492,65],[490,360],[70,400]],
                           box_polygon=[[273,164],[393,165],[424,261],[282,280]]))
FRAMES = sorted(set(range(655, 1769, 15)) | {832, 1672})


def read_frame(cap, frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, bgr = cap.read()
    assert ok
    return bgr


def classify(scores):
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked or ranked[0][1] < 10:
        return 'UNKNOWN'
    if len(ranked) > 1 and ranked[0][1] < 1.8*ranked[1][1]:
        return 'UNKNOWN'
    return ranked[0][0]


def select_reference(results):
    return max(results,key=lambda r:(r['accepted'],r['count']))


def verify_geometry(reference_xy, current_xy, *, min_inliers=10, min_ratio=.45):
    a, b = np.asarray(reference_xy, np.float32), np.asarray(current_xy, np.float32)
    result = dict(accepted=False, count=0, ratio=0., area=0., indices=[])
    if len(a) < max(3,min_inliers):
        return result
    cv2.setRNGSeed(0)
    if len(a)==3:
        # A homography requires four pairs. Similarity (rotation/scale/translation)
        # uses fewer degrees of freedom, so the third pair can disagree.
        H,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=4.,maxIters=2000,confidence=.995)
        result['model']='similarity_3point'
    else:
        H, inliers = cv2.findHomography(a, b, cv2.RANSAC, 4., maxIters=2000, confidence=.995)
        result['model']='homography'
    if H is None or inliers is None:
        return result
    ids = np.flatnonzero(inliers.ravel())
    count = len(ids)
    area = float(cv2.contourArea(cv2.convexHull(b[ids]))) if count >= 3 else 0.
    span = np.ptp(b[ids], axis=0) if count else [0, 0]
    ratio = count/len(a)
    result.update(count=count, ratio=ratio, area=area, indices=ids.tolist(),
                  accepted=bool(count >= min_inliers and ratio >= min_ratio and area >= 1800 and min(span) >= 45))
    return result


def prepare():
    """Run genuine DART hand/arm masking on the small sampled sequence."""
    from PIL import Image
    sys.path.insert(0, str(ROOT/'DART'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast
    ckpt='/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt'
    model=build_sam3_image_model(device='cuda',checkpoint_path=ckpt,eval_mode=True)
    predictor=Sam3MultiClassPredictorFast(model,device='cuda',resolution=1008,use_fp16=True,presence_threshold=.05)
    predictor.set_classes(['gloved hand','arm'])
    cap=cv2.VideoCapture(str(VIDEO))
    frames=sorted(set(FRAMES) | {r['frame'] for r in REFERENCES})
    for index, frame in enumerate(frames):
        path=OUT/f'{frame:05d}_body.npz'
        if path.exists():
            continue
        bgr=read_frame(cap,frame)
        result=predictor.predict(predictor.set_image(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))),confidence_threshold=.3,nms_threshold=.7)
        masks=result['masks'].detach().cpu().numpy().astype(bool)
        scores=result['scores'].detach().cpu().numpy()
        body=np.zeros((480,640),bool)
        for mask,score in zip(masks,scores):
            if score>=.5:
                body |= mask
        np.savez_compressed(path,body=body)
        if index%15==0:
            print('DART MASK',index+1,'/',len(frames),flush=True)
    cap.release()


def features(bgr, frame, reference=None):
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    valid=cv2.erode((gray>15).astype(np.uint8)*255,np.ones((15,15),np.uint8))
    body=np.load(BODY_ROOT/f'{frame:05d}_body.npz')['body']
    excluded=body.copy()
    cached=ROOT/'byte_band_point_masks_v1'/f'{frame:05d}.npz'
    if cached.exists():
        excluded |= np.load(cached)['exclude_box']
    if reference:
        manual_box=np.zeros_like(valid)
        cv2.fillPoly(manual_box,[np.array(reference['box_polygon'])],255)
        excluded |= manual_box.astype(bool)
    valid[cv2.dilate(excluded.astype(np.uint8),np.ones((21,21),np.uint8))>0]=0
    region=np.zeros_like(valid)
    if reference:
        cv2.fillPoly(region,[np.array(reference['polygon'])],255)
    else:
        # Both zones can be visible at once: score only the central viewing region.
        region[60:380,180:500]=255
    valid &= region
    keypoints,desc=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.025).detectAndCompute(gray,valid)
    return keypoints,desc,valid


def compare(reference,current):
    ka,da=reference
    kb,db=current
    if da is None or db is None or min(len(da),len(db))<2:
        return dict(accepted=False,count=0,ratio=0.,area=0.,indices=[],pairs=[])
    matcher=cv2.BFMatcher()
    ab=matcher.knnMatch(da,db,k=2)
    ba=matcher.knnMatch(db,da,k=2)
    reverse={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.75*n.distance}
    pairs=[(m.queryIdx,m.trainIdx) for m,n in ab if m.distance<.75*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
    # Different SIFT orientations at one location are not independent evidence.
    unique=[]; seen_a=set(); seen_b=set()
    for i,j in pairs:
        pa=tuple(np.rint(ka[i].pt).astype(int)); pb=tuple(np.rint(kb[j].pt).astype(int))
        if pa not in seen_a and pb not in seen_b:
            unique.append((i,j)); seen_a.add(pa); seen_b.add(pb)
    a=[ka[i].pt for i,j in unique]; b=[kb[j].pt for i,j in unique]
    result=verify_geometry(a,b)
    result['pairs']=[dict(reference=list(a[i]),current=list(b[i])) for i in result['indices']]
    result['tentative_count']=len(unique)
    return result


def run():
    cap=cv2.VideoCapture(str(VIDEO))
    references=[]; panels=[]
    for ref in REFERENCES:
        image=read_frame(cap,ref['frame'])
        kp,desc,mask=features(image,ref['frame'],ref)
        references.append((ref,kp,desc))
        image[mask==0]=(image[mask==0]*.25).astype(np.uint8)
        for point in kp:
            cv2.circle(image,tuple(np.rint(point.pt).astype(int)),2,(0,255,255),-1)
        cv2.putText(image,f'{ref["zone"]} reference {ref["frame"]/30:.2f}s; provisional manual label',(8,30),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
        cv2.imwrite(str(OUT/f'reference_{ref["zone"].lower()}_{ref["frame"]:05d}.jpg'),image)
        panels.append(image)
    cv2.imwrite(str(OUT/'references.jpg'),np.hstack(panels))
    release={r['frame']:r['release'] for r in json.loads((ROOT/'byte_band_release_v1/report.json').read_text())['frames']}
    records=[]; pending=None; streak=0
    for frame in FRAMES:
        bgr=read_frame(cap,frame)
        kp,desc,mask=features(bgr,frame)
        per_reference=[]
        for ref,ka,da in references:
            match=compare((ka,da),(kp,desc))
            match.update(reference_frame=ref['frame'],zone=ref['zone'])
            per_reference.append(match)
        results={zone:select_reference([m for m in per_reference if m['zone']==zone]) for zone in ['PALLET','ROLLTAINER']}
        scores={zone:r['count'] if r['accepted'] else 0 for zone,r in results.items()}
        raw=classify(scores)
        streak=streak+1 if raw!='UNKNOWN' and raw==pending else (1 if raw!='UNKNOWN' else 0)
        pending=raw
        zone=raw if streak>=2 else 'UNKNOWN'
        # No last-zone persistence on a frame lacking evidence.
        r=dict(frame=frame,seconds=frame/30,raw_zone=raw,zone=zone,scores=scores,matching=results,
               release=release.get(frame),reference_frame=frame in [x['frame'] for x in REFERENCES],per_reference=per_reference)
        records.append(r)
        image=bgr.copy()
        cv2.rectangle(image,(180,60),(500,380),(100,100,100),1)
        for name,result in results.items():
            if not result['accepted']:
                continue
            color=(255,210,0) if name=='PALLET' else (0,230,100)
            for pair in result['pairs']:
                cv2.circle(image,tuple(np.rint(pair['current']).astype(int)),3,color,-1)
        cv2.rectangle(image,(0,0),(640,48),(0,0,0),-1)
        cv2.putText(image,f'{frame/30:.2f}s | ZONE: {zone}',(7,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        cv2.putText(image,f'Pallet {scores["PALLET"]} | Rolltainer {scores["ROLLTAINER"]} | geometric inliers',(7,39),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
        if r['release'] and r['release']['event']:
            cv2.putText(image,'VISUAL RELEASE CANDIDATE; NOT TASK SUCCESS',(8,453),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,255,255),1)
        cv2.imwrite(str(OUT/f'{frame:05d}.jpg'),image)
    cap.release()
    # Fixed 10Hz preview, hold each 2Hz classification; no look-ahead smoothing.
    writer=cv2.VideoWriter(str(OUT/'zone_preview_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480))
    index=0
    for frame in range(FRAMES[0],FRAMES[-1]+1,3):
        while index+1<len(records) and records[index+1]['frame']<=frame:
            index+=1
        writer.write(cv2.imread(str(OUT/f'{records[index]["frame"]:05d}.jpg')))
    writer.release()
    report=dict(authority='NONE',task_done=False,prototype=True,references=REFERENCES,
                label_status='ASSISTANT_PROVISIONAL_NOT_USER_VERIFIED',method='Masked SIFT mutual ratio .75 + RANSAC homography as local correspondence check only; not calibrated pose',
                thresholds=dict(min_inliers=10,min_ratio=.45,min_hull_area=1800,min_axis_span=45,zone_margin=1.8,consecutive_samples=2),
                limitation='Same episode references; first release near enrollment. Second cycle only a temporal holdout, not independent validation. Boxes other than manipulated target may contribute. No BootsTAP persistence in this baseline.',
                frames=records)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print('COUNTS', {z:sum(r['zone']==z for r in records) for z in ['PALLET','ROLLTAINER','UNKNOWN']})
    print('RELEASES',[(r['seconds'],r['zone'],r['scores']) for r in records if r['release'] and r['release']['event']])


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if '--prepare' in sys.argv:
        prepare()
    elif '--run' in sys.argv:
        run()
    else:
        raise SystemExit('Choose --prepare or --run')
