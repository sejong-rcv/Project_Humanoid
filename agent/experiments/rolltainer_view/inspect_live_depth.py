"""Summarize received raw depth without assuming an unverified metric scale."""
import csv
import json
import sys
from pathlib import Path
import cv2
import numpy as np

folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'live_rgbd_20260909'
rows=list(csv.DictReader((folder/'frames.tsv').open(),delimiter='\t'))
color={int(r['seq']):r for r in rows if r['stream']=='color'}
depth={int(r['seq']):r for r in rows if r['stream']=='depth'}
paired=sorted(color.keys()&depth.keys())
arrays=[]; offsets=[]
for seq in paired:
    c,d=color[seq],depth[seq]
    assert d['format']=='16UC1;raw;640x480'
    raw=np.fromfile(folder/d['file'],dtype='<u2')
    assert raw.size==640*480
    arrays.append(raw.reshape(480,640))
    offsets.append(abs((int(c['sec'])-int(d['sec']))*1e9+int(c['nanosec'])-int(d['nanosec']))/1e6)
stack=np.stack(arrays)
rois={'left_box_patch':[80,45,270,145],'right_box_patch':[390,40,580,175],
      'lower_box_patch':[130,205,275,240]}
stats={}
for name,(x1,y1,x2,y2) in rois.items():
    a=stack[:,y1:y2,x1:x2]; valid=a[a>0]
    stats[name]={'roi_xyxy':[x1,y1,x2,y2],'valid_fraction':float(np.mean(a>0)),
                 'raw_depth_p10_p50_p90':np.percentile(valid,[10,50,90]).tolist() if len(valid) else None}
idx=len(paired)//2
rgb=cv2.imdecode(np.fromfile(folder/color[paired[idx]]['file'],dtype=np.uint8),cv2.IMREAD_COLOR)
raw=arrays[idx]; valid=raw[raw>0]
lo,hi=np.percentile(valid,[2,98]) if len(valid) else (0.,1.)
scaled=np.uint8(np.clip((raw.astype(float)-lo)/max(hi-lo,1.),0,1)*255)
heat=cv2.applyColorMap(255-scaled,cv2.COLORMAP_TURBO)
heat[raw==0]=0
for i,(name,(x1,y1,x2,y2)) in enumerate(rois.items(),1):
    for img in [rgb,heat]:
        cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,255),2)
        cv2.putText(img,str(i),(x1+4,y1+20),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
banner=np.full((55,1280,3),30,np.uint8)
cv2.putText(banner,'REAL D435i RGB | numbered patches',(12,23),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1)
cv2.putText(banner,'RAW DEPTH | black = invalid | near warm / far cool',(650,23),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1)
cv2.putText(banner,'Depth scale not verified: colors and values are raw sensor units, not metric distance.',(12,46),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1)
cv2.imwrite(str(folder/'rgb_depth_preview.jpg'),np.vstack([banner,np.hstack([rgb,heat])]))
cv2.imwrite(str(folder/'rgb.jpg'),cv2.imdecode(np.fromfile(folder/color[paired[idx]]['file'],dtype=np.uint8),cv2.IMREAD_COLOR))
cv2.imwrite(str(folder/'depth_raw.png'),raw)
dur=(int(color[paired[-1]]['sec'])-int(color[paired[0]]['sec']))+(int(color[paired[-1]]['nanosec'])-int(color[paired[0]]['nanosec']))/1e9
report={'source':'live DDS igris_c_IG17/sensor/d435_color and d435_depth','authority':'NONE',
        'paired_frames':len(paired),'shape':[480,640],'source_sequence_range':[paired[0],paired[-1]],
        'depth_nonzero_per_frame':[int(np.count_nonzero(a)) for a in arrays],
        'header_span_s':dur,'effective_paired_fps':(len(paired)-1)/dur,
        'color_depth_header_offset_ms_max':max(offsets),'whole_frame_valid_depth_fraction':float(np.mean(stack>0)),
        'patches':stats,'depth_scale_m_per_unit':None,'intrinsics':None,
        'limitations':['ROIs manually chosen on visible box patches, not a segmentation result.',
                       'Header pairing does not prove exposure synchronization.',
                       'Sensor metadata query while streaming failed: failed to set power state.',
                       'Metric scale and intrinsics are not verified; do not infer metric XYZ.',
                       'Some boxes extend beyond the image; full footprints are not observed.']}
(folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
