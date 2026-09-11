"""Real RGB appearance probe; manually initialized visible surface, not a detector.

Two separate recordings are evaluated against one reference patch. No temporal
continuity, physical motion, target identity or task completion is inferred.
"""
import csv
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'rgb_only_results'
# Printed lower cardboard face, manually selected from the saved live RGB.
ROI=(80,258,448,322)


def load_frames(directory):
    rows=list(csv.DictReader((directory/'frames.tsv').open(),delimiter='\t'))
    return [(r,cv2.imdecode(np.fromfile(directory/r['file'],dtype=np.uint8),cv2.IMREAD_COLOR))
            for r in rows if r['stream']=='color']


def main():
    OUT.mkdir(exist_ok=True)
    positive=load_frames(ROOT/'live_rgbd_20260909')
    negative=load_frames(ROOT/'live_rgbd_20260910_0048')
    reference=positive[0][1]
    x1,y1,x2,y2=ROI
    mask=np.zeros(reference.shape[:2],np.uint8); mask[y1:y2,x1:x2]=255
    sift=cv2.SIFT_create(nfeatures=1800)
    keys,descriptors=sift.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),mask)
    if descriptors is None or len(keys)<12:
        raise RuntimeError('Insufficient features in reference patch')
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    corners=np.float32([[x1,y1],[x2,y1],[x2,y2],[x1,y2]]).reshape(-1,1,2)
    result={'authority':'NONE','reference_roi_xyxy':list(ROI),'reference_keypoints':len(keys),
            'reference_source':str(ROOT/'live_rgbd_20260909'/positive[0][0]['file']),
            'initialization':'MANUALLY_SELECTED_PRINTED_SURFACE_NOT_TASK_TARGET',
            'limitations':['Appearance matching of one textured visible surface, not generic box detection.',
                           'Partially cropped boxes and textureless faces are not resolved.',
                           'Independent recordings; not a continuous disappearance/occlusion trajectory.',
                           'No metric position, ego-motion compensation, physical stability or completion claim.',
                           'Reference is drawn from the positive recording; this is an in-sample sanity check.'],
            'recordings':{}}
    for name,frames in [('box_recording',positive),('floor_recording',negative)]:
        outcomes=[]
        for idx,(meta,frame) in enumerate(frames):
            kp,desc=sift.detectAndCompute(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),None)
            matches=[] if desc is None else [pair[0] for pair in matcher.knnMatch(descriptors,desc,k=2)
                                             if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
            accepted=False; inliers=0; poly=None; error=None
            if len(matches)>=12:
                src=np.float32([keys[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
                dst=np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
                homography,inlier_mask=cv2.findHomography(src,dst,cv2.RANSAC,2.5)
                if homography is not None and inlier_mask is not None:
                    selected=inlier_mask.ravel().astype(bool)
                    inliers=int(selected.sum())
                    projected=cv2.perspectiveTransform(src,homography)
                    error=float(np.median(np.linalg.norm((projected-dst)[selected],axis=2))) if inliers else None
                    poly=cv2.perspectiveTransform(corners,homography).reshape(-1,2)
                    area=abs(cv2.contourArea(poly))
                    coverage=abs(cv2.contourArea(cv2.convexHull(src[selected]))) / ((x2-x1)*(y2-y1)) if inliers>=3 else 0.
                    accepted=bool(inliers>=12 and inliers/len(matches)>=.6 and coverage>=.1
                                  and error<=2. and cv2.isContourConvex(poly)
                                  and .5<=area/((x2-x1)*(y2-y1))<=2.
                                  and np.all(poly[:,0]>=0) and np.all(poly[:,0]<640)
                                  and np.all(poly[:,1]>=0) and np.all(poly[:,1]<480))
            status='REFERENCE_PATCH_VISIBLE' if accepted else 'REFERENCE_NOT_CONFIRMED'
            outcomes.append({'source_seq':int(meta['seq']),'source_stamp_s':int(meta['sec'])+int(meta['nanosec'])*1e-9,
                             'status':status,'ratio_matches':len(matches),'inliers':inliers,
                             'median_reprojection_error_px':error,
                             'polygon_xy':poly.tolist() if accepted else None,
                             'task_done':False,'stop_vla':False})
            if idx==10:
                preview=frame.copy()
                if accepted: cv2.polylines(preview,[poly.astype(np.int32)],True,(0,255,255),2)
                banner=np.full((75,640,3),25,np.uint8)
                cv2.putText(banner,name+' | '+status,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,230,230),1)
                cv2.putText(banner,f'manual surface seed | matches={len(matches)}, inliers={inliers}',(8,45),cv2.FONT_HERSHEY_SIMPLEX,.5,(230,230,230),1)
                cv2.putText(banner,'RGB only: no metric pose / no completion judgment',(8,66),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,230,230),1)
                cv2.imwrite(str(OUT/(name+'.jpg')),np.vstack([banner,preview]))
        result['recordings'][name]={'frames':len(outcomes),'confirmed_frames':sum(o['status']=='REFERENCE_PATCH_VISIBLE' for o in outcomes),'trace':outcomes}
    result['sanity_check_passed']=(result['recordings']['box_recording']['confirmed_frames']>=18 and
                                    result['recordings']['floor_recording']['confirmed_frames']==0)
    (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='trace'} for k,v in result['recordings'].items()},indent=2))
    if not result['sanity_check_passed']: raise SystemExit(2)


if __name__=='__main__':
    main()
