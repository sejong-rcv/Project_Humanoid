"""Gate previously tracked box by bilateral proximity, offline experiment only."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'dart_track_v1'
OUT=ROOT/'dart_held_only_v1'
OUT.mkdir(exist_ok=True)
records=json.loads((SRC/'report.json').read_text())['frames']
cap=cv2.VideoCapture(str(ROOT/'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'))
writer=cv2.VideoWriter(str(OUT/'held_only.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480))
assert cap.isOpened() and writer.isOpened()
streak=0
for r in records:
    d=r['hand_distances_px']
    known=r['selected'] is not None and r['hand_count']==2 and len(d)==2
    close=known and max(d)<=10.
    streak=streak+1 if close else 0
    active=streak>=3
    status='HELD_CANDIDATE' if active else ('CONFIRMING' if close else ('NOT_BILATERAL_CLOSE' if known else 'UNKNOWN'))
    r.update(held_candidate=active,status=status,displayed_target=r['selected'] if active else None)
    cap.set(cv2.CAP_PROP_POS_FRAMES,r['frame'])
    ok,bgr=cap.read()
    assert ok
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    if active:
        mask=np.load(SRC/f"{r['frame']:05d}_masks.npz")['target'].astype(bool)
        rgb[mask]=(.55*rgb[mask]+.45*np.array([0,255,80])).astype(np.uint8)
    im=Image.fromarray(rgb)
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,640,26),fill='black')
    draw.text((5,7),f"{r['seconds']:.2f}s | {status} | gap={str([round(x,1) for x in d])}",fill='white')
    im.save(OUT/f"{r['frame']:05d}.jpg")
    writer.write(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR))
cap.release()
writer.release()
transitions=[]
previous=None
for r in records:
    if r['status']!=previous:
        transitions.append(dict(seconds=r['seconds'],status=r['status']))
    previous=r['status']
assert all(not r['held_candidate'] or (r['hand_count']==2 and max(r['hand_distances_px'])<=10) for r in records)
(OUT/'report.json').write_text(json.dumps(dict(authority='NONE',task_done=False,source=str(SRC/'report.json'),scope='gating original automatically selected target; no new target acquisition tested',gap_threshold_pixels=10,on_consecutive_samples=3,off_immediate=True,frames=records,transitions=transitions),indent=2))
print(json.dumps(dict(frames=len(records),displayed=sum(r['held_candidate'] for r in records),transitions=transitions),indent=2))
