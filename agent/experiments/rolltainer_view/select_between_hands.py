"""Experimental 2D candidate selection; no contact or completion authority."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'dart_umi_gloved_v1'
OUT = ROOT / 'dart_between_hands_v1'
OUT.mkdir(exist_ok=True)
report = json.loads((SRC / 'report.json').read_text())
records = []
for sample in report['samples']:
    if sample['camera'] != 'head':
        continue
    det = sample['detections']
    masks = np.load(SRC / (sample['name'] + '_masks.npz'))['masks'].astype(bool)
    hands = [i for i,c in enumerate(det['class_names']) if c == 'gloved hand' and det['scores'][i] >= .5 and masks[i].any()]
    record = dict(name=sample['name'], seconds=sample['seconds'], selected=None, candidates=[])
    image = np.array(Image.open(SRC / (sample['name'] + '.png')).convert('RGB'))
    if len(hands) == 2:
        centers = [np.argwhere(masks[i]).mean(axis=0)[::-1] for i in hands]
        a,b = centers
        span = np.linalg.norm(b-a)
        midpoint = (a+b)/2
        distances = [cv2.distanceTransform((~masks[i]).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for i in hands]
        for i,c in enumerate(det['class_names']):
            if c != 'cardboard box' or not masks[i].any():
                continue
            center = np.argwhere(masks[i]).mean(axis=0)[::-1]
            ds = [float(d[masks[i]].min()) for d in distances]
            offset = float(np.linalg.norm(center-midpoint)/max(span,1))
            projection = float(np.dot(center-a,b-a)/max(span**2,1))
            eligible = bool(max(ds) <= .10*span and 0 <= projection <= 1 and offset <= .65)
            score = float(det['scores'][i] - 2*max(ds)/max(span,1) - offset)
            record['candidates'].append(dict(index=i, hand_distance_px=ds, midpoint_offset_in_hand_spans=offset, eligible=eligible, rank_score=score, detector_score=det['scores'][i]))
        record['candidates'].sort(key=lambda x:x['rank_score'], reverse=True)
        eligible = [c for c in record['candidates'] if c['eligible']]
        if eligible:
            record['selected'] = eligible[0]['index']
        for i in hands:
            image[masks[i]] = (.65*image[masks[i]]+.35*np.array([255,60,100])).astype(np.uint8)
    selected = record['selected']
    if selected is not None:
        image[masks[selected]] = (.55*image[masks[selected]]+.45*np.array([0,255,80])).astype(np.uint8)
    im = Image.fromarray(image)
    draw = ImageDraw.Draw(im)
    label = 'ABSTAIN: no bilateral-close candidate' if selected is None else f'SELECTED box candidate {selected}'
    if selected is not None:
        draw.rectangle(det['boxes'][selected], outline='#00ff50', width=3)
    draw.rectangle((0,0,640,26),fill='black')
    draw.text((8,7), f"{sample['seconds']:.1f}s | {label}",fill='white')
    im.save(OUT/(sample['name']+'_selected.jpg'))
    records.append(record)
    print(sample['name'], 'selected=',selected, 'top=',record['candidates'][:3])
(OUT/'selection.json').write_text(json.dumps(dict(authority='NONE',task_done=False, source=str(SRC/'report.json'), method='two hand mask distances + midpoint ranking; experimental thresholds', records=records),indent=2))
