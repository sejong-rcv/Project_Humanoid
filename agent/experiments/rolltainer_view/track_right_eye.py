"""Manual clipped-surface tracking sanity check on a fresh right-eye capture."""
import json
import re
import sys
from pathlib import Path
import cv2
import numpy as np

folder=Path(sys.argv[1])
manifest=json.loads((folder/'manifest.json').read_text())
roi=(0,85,48,126)  # Visible printed face at left boundary; not task target ID.
frames=[cv2.imread(str(folder/f['right_eye'])) for f in manifest['frames']]
mask=np.zeros(frames[0].shape[:2],np.uint8)
x1,y1,x2,y2=roi; mask[y1:y2,x1:x2]=255
sift=cv2.SIFT_create(nfeatures=1000)
k0,d0=sift.detectAndCompute(cv2.cvtColor(frames[0],cv2.COLOR_BGR2GRAY),mask)
if d0 is None or len(k0)<12: raise RuntimeError('Reference lacks features')
matcher=cv2.BFMatcher()
corners=np.float32([[x1,y1],[x2,y1],[x2,y2],[x1,y2]]).reshape(-1,1,2)
trace=[]
for i,img in enumerate(frames):
    keys,desc=sift.detectAndCompute(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),None)
    matches=[] if desc is None else [p[0] for p in matcher.knnMatch(d0,desc,k=2) if len(p)==2 and p[0].distance<.7*p[1].distance]
    visible=False; count=0; polygon=None; err=None
    if len(matches)>=12:
        src=np.float32([k0[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
        dst=np.float32([keys[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
        h,inliers=cv2.findHomography(src,dst,cv2.RANSAC,2.)
        if h is not None:
            keep=inliers.ravel().astype(bool);count=int(keep.sum())
            polygon=cv2.perspectiveTransform(corners,h).reshape(-1,2)
            error=np.linalg.norm(cv2.perspectiveTransform(src,h)-dst,axis=2).ravel()
            err=float(np.median(error[keep])) if count else None
            coverage=abs(cv2.contourArea(cv2.convexHull(src[keep])))/((x2-x1)*(y2-y1)) if count>=3 else 0.
            area=abs(cv2.contourArea(polygon))/((x2-x1)*(y2-y1))
            visible=bool(count>=12 and count/len(matches)>=.6 and coverage>=.1 and err<2.
                         and .5<area<2. and cv2.isContourConvex(polygon)
                         and np.all(polygon[:,0]>=-2) and np.all(polygon[:,0]<322)
                         and np.all(polygon[:,1]>=-2) and np.all(polygon[:,1]<242))
    md=manifest['frames'][i]['dds_metadata']
    row={'index':i,'source_sequence':int(re.search(r'seq=(\d+)',md)[1]),
         'source_timestamp':re.search(r'stamp=(\S+)',md)[1],
         'status':'PARTIAL_SURFACE_TRACKED' if visible else 'UNCERTAIN',
         'inliers':count,'median_reprojection_error_px':err,
         'box_full_extent_observed':False,'task_target_confirmed':False,
         'task_done':False,'stop_vla':False,'polygon':polygon.tolist() if visible else None}
    trace.append(row)
    if i in [0,len(frames)-1]:
        annotated=img.copy()
        if visible: cv2.polylines(annotated,[polygon.astype(np.int32)],True,(0,255,255),1)
        banner=np.full((60,320,3),25,np.uint8)
        for y,text in [(17,'RIGHT EYE | '+row['status']),(35,'Manual printed surface; box cropped'),(53,'RGB only / no completion or commands')]:
            cv2.putText(banner,text,(5,y),cv2.FONT_HERSHEY_SIMPLEX,.35,(240,240,240),1)
        cv2.imwrite(str(folder/f'tracked_{i:02d}.jpg'),np.vstack([banner,annotated]))
report={'authority':'NONE','eye_mapping':'user-confirmed physical right = left half',
        'reference_roi_xyxy':list(roi),'reference_keypoints':len(k0),'frames':len(trace),
        'tracked_frames':sum(t['status']=='PARTIAL_SURFACE_TRACKED' for t in trace),
        'limitations':['Manually selected printed face; actual transfer target not identified.',
                       'Target at image edge; full box geometry not observed.',
                       'Short near-static in-sample check, not motion/occlusion robustness validation.'],
        'trace':trace}
(folder/'tracking_report.json').write_text(json.dumps(report,indent=2)+'\n')
assert len({t['source_sequence'] for t in trace})==len(trace),'Repeated source frames'
print(json.dumps({k:v for k,v in report.items() if k!='trace'},indent=2))
