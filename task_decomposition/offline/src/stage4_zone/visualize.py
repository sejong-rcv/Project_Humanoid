"""Stage 4 결과 확인용 그림: 이벤트마다 잡은 박스(초록)와 롤테이너 영역(노랑), 판정 결과를 한 장에 모은다.

실행: python visualize.py
설정: configs/data.yaml (데이터셋, GPU 번호), 결과는 output/<데이터셋 이름>/zone_events.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

# zone_probe를 불러올 때 configs/data.yaml의 GPU 번호가 지정됨
from zone_probe import ROOT, RUN, CONFIG, VIDEO, CHECKPOINT, build_sam3_image_model, Sam3MultiClassPredictorFast, container_region, torch

COLORS = {'ROLLTAINER': (0, 220, 255), 'OTHER': (200, 200, 200), 'UNKNOWN': (60, 60, 230)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config).zone
    dataset = ROOT / RUN.data
    fusion = ROOT / 'src/stage3_fusion/output' / dataset.name
    result = Path(__file__).resolve().parent / 'output' / dataset.name
    out = result / 'zone_events.jpg'

    torch.set_grad_enabled(False)
    model = build_sam3_image_model(device='cuda', checkpoint_path=str(CHECKPOINT), eval_mode=True)
    predictor = Sam3MultiClassPredictorFast(model, device='cuda', resolution=1008, use_fp16=True, presence_threshold=.05)
    predictor.set_classes([cfg.container_class])

    cap = cv2.VideoCapture(str(dataset / VIDEO))
    tiles = []
    for event in tqdm(json.loads((result / 'report.json').read_text())['events'], desc=f'zone image {dataset.name}', unit='event'):
        frame = event['mask_frame'] if event['mask_frame'] is not None else event['frame']
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = cap.read()
        with np.load(fusion / 'masks' / f'{frame:05d}.npz') as data:
            target = data['target']
        image = cv2.resize(bgr, target.shape[::-1])
        # 롤테이너 영역(노랑)과 잡은 박스(초록)를 반투명으로
        region = container_region(predictor, bgr, cfg, target.shape)
        overlay = image.copy()
        overlay[region], overlay[target] = (0, 220, 255), (60, 200, 60)
        image = cv2.addWeighted(overlay, .45, image, .55, 0)
        inside = '-' if event['inside'] is None else f'{event["inside"]:.2f}'
        cv2.putText(image, f'{event["time_s"]:.1f}s {event["event"].split("_")[1]} box {event["target_id"]}', (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.putText(image, f'{event["location"]}  inside {inside}', (8, 48), cv2.FONT_HERSHEY_SIMPLEX, .6,
                    COLORS[event['location']], 2)
        tiles.append(image)
    cap.release()
    cv2.imwrite(str(out), np.hstack(tiles))
    print(out)


if __name__ == '__main__':
    main()
