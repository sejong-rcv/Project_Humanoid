"""Offline text-only DART probe on uniformly sampled UMI camera videos."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'DART'))
OUT = ROOT / 'dart_umi_sample_v1'
if '--gloved' in sys.argv:
    OUT = ROOT / 'dart_umi_gloved_v1'

def main():
    OUT.mkdir(exist_ok=True)
    samples = []
    for camera in ('head', 'left', 'right'):
        path = ROOT / f'umi_dataset/videos/observation.images.{camera}_cam/chunk-000/file-000.mp4'
        cap = cv2.VideoCapture(str(path))
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        assert count > 0 and fps > 0
        indices = [655, 983, 1639] if '--gloved' in sys.argv else np.linspace(0, count - 1, 12, dtype=int)
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            assert ok, (camera, index)
            name = f'{camera}_{index:05d}'
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(OUT / f'{name}.png')
            samples.append(dict(camera=camera, frame=int(index), seconds=float(index/fps), name=name))
        cap.release()
    if '--extract-only' in sys.argv:
        print(json.dumps(samples, indent=2))
        return
    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast
    from demo_multiclass import annotate_image
    checkpoint = '/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt'
    model = build_sam3_image_model(device='cuda', checkpoint_path=checkpoint, eval_mode=True)
    predictor = Sam3MultiClassPredictorFast(model, device='cuda', resolution=1008, use_fp16=True, presence_threshold=0.05)
    classes = ['gloved hand', 'cardboard box'] if '--gloved' in sys.argv else ['hand', 'cardboard box']
    predictor.set_classes(classes)
    for n, sample in enumerate(samples):
        im = Image.open(OUT / (sample['name'] + '.png')).convert('RGB')
        torch.cuda.synchronize()
        start = time.perf_counter()
        state = predictor.set_image(im)
        result = predictor.predict(state, confidence_threshold=0.3, nms_threshold=0.7)
        torch.cuda.synchronize()
        sample['inference_ms'] = (time.perf_counter() - start) * 1000
        sample['detections'] = {k: result[k].detach().cpu().tolist() if hasattr(result[k], 'detach') else result[k] for k in ('boxes', 'scores', 'class_names')}
        sample['sha256'] = hashlib.sha256((OUT / (sample['name'] + '.png')).read_bytes()).hexdigest()
        np.savez_compressed(OUT / (sample['name'] + '_masks.npz'), masks=result['masks'].detach().cpu().numpy())
        annotate_image(im, result, classes).save(OUT / (sample['name'] + '_annotated.jpg'))
        print(n, sample['name'], {c: result['class_names'].count(c) for c in classes}, flush=True)
    report = dict(authority='NONE', task_done=False, manual_object_roi=None, classes=classes, confidence_threshold=0.3, nms_threshold=0.7, checkpoint=checkpoint,
                  dart_commit=subprocess.check_output(['git', '-C', str(ROOT/'DART'), 'rev-parse', 'HEAD'], text=True).strip(), samples=samples)
    (OUT/'report.json').write_text(json.dumps(report, indent=2))
    for camera in ('head','left','right'):
        sheet = Image.new('RGB', (1280, 3*264), 'white')
        for j, sample in enumerate(s for s in samples if s['camera'] == camera):
            thumb = Image.open(OUT/(sample['name']+'_annotated.jpg')).resize((320,240))
            x, y = (j%4)*320, (j//4)*264
            sheet.paste(thumb,(x,y+24))
            ImageDraw.Draw(sheet).text((x+4,y+4), f"{camera} {sample['seconds']:.1f}s",fill='black')
        sheet.save(OUT/f'{camera}_sheet.jpg')
    print('REPORT', OUT/'report.json', flush=True)

if __name__ == '__main__':
    main()
