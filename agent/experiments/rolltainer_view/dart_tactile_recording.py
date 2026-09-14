"""Cache 10Hz DART masks for the pinned tactile recording; no robot access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / 'umi_tactile_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'
CHECKPOINT = Path('/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / 'DART'))
    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast
    torch.set_grad_enabled(False)
    model = build_sam3_image_model(device='cuda', checkpoint_path=str(CHECKPOINT), eval_mode=True)
    predictor = Sam3MultiClassPredictorFast(model, device='cuda', resolution=1008,
                                           use_fp16=True, presence_threshold=.05)
    predictor.set_classes(['gloved hand', 'cardboard box'])
    cap = cv2.VideoCapture(str(VIDEO)); assert cap.isOpened()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []; started = time.monotonic()
    for frame in range(count):
        ok, bgr = cap.read(); assert ok, frame
        if frame % 3:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = predictor.predict(predictor.set_image(Image.fromarray(rgb)), confidence_threshold=.3, nms_threshold=.7)
        masks = result['masks'].detach().cpu().numpy().astype(bool)
        np.savez_compressed(args.out / f'{frame:05d}_masks.npz', masks=masks)
        det = dict(names=result['class_names'], scores=result['scores'].detach().cpu().tolist(),
                   boxes=result['boxes'].detach().cpu().tolist())
        (args.out / f'{frame:05d}_detections.json').write_text(json.dumps(det))
        frames.append(frame)
        if len(frames) % 50 == 0:
            print('DART', len(frames), '/', (count + 2)//3, 'video_s', frame / 30,
                  'elapsed_s', round(time.monotonic() - started, 1), flush=True)
    cap.release()
    with VIDEO.open('rb') as f:
        video_sha = hashlib.file_digest(f, 'sha256').hexdigest()
    with CHECKPOINT.open('rb') as f:
        checkpoint_sha = hashlib.file_digest(f, 'sha256').hexdigest()
    report = dict(video=str(VIDEO), video_sha256=video_sha, checkpoint_sha256=checkpoint_sha,
                  dataset_revision='a93878fbd7f3f4ca2c7028da88be51a10b49ffba',
                  source_fps=30, stride=3, frames=frames, authority='NONE', task_done=False,
                  detector='DART Sam3MultiClassPredictorFast', resolution=1008,
                  classes=['gloved hand', 'cardboard box'], confidence_threshold=.3, nms_threshold=.7)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2))
    print('COMPLETE', len(frames), flush=True)


if __name__ == '__main__':
    main()
