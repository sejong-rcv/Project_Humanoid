"""Capture physical right-eye RGB using the user-confirmed packing.

User identified the output right half as the left eye. No command output.
"""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime
import cv2
import numpy as np

root=Path(__file__).resolve().parent
out=root/('stereo_physical_right_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
out.mkdir(exist_ok=False)
env=dict(os.environ,CYCLONEDDS_URI='file://'+str(root/'capture_dds.xml'))
records=[]
for i in range(30):
    full=out/f'stereo_{i:02d}.jpg'
    result=subprocess.run([str(root/'capture_rgb'),str(full),'eyes_stereo'],env=env,capture_output=True,text=True,check=True)
    im=cv2.imread(str(full)); h,w=im.shape[:2]
    if w%2: raise ValueError('Odd stereo width')
    right=im[:,:w//2].copy()
    cv2.imwrite(str(out/f'right_{i:02d}.png'),right)
    records.append({'frame':i,'dds_metadata':result.stdout.strip(),'full_shape':list(im.shape),
                    'crop_xyxy':[0,0,w//2,h],'right_eye':f'right_{i:02d}.png'})
    time.sleep(.1)
(out/'manifest.json').write_text(json.dumps({'authority':'NONE','eye_order_evidence':'USER_CONFIRMED',
    'interpretation':'Physical right eye = output left half; physical left eye = output right half',
    'frames':records},indent=2)+'\n')
print(json.dumps({'frames':len(records),'right_candidate_shape':list(right.shape),'output':str(out)}))
