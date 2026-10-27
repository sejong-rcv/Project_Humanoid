"""Stage 4: 잡는 순간·놓는 순간 박스가 롤테이너 안에 있는지 판정 (오프라인 실행).

3단계 결과의 잡음/놓음 이벤트마다, 그 순간의 잡은 박스 마스크(3단계 masks/의 target)와
같은 프레임에서 DART로 검출한 롤테이너의 외곽선 영역을 비교한다.
롤테이너 마스크는 철망 막대만 잡히므로 마스크 대신 외곽선(convex hull)으로 둘러싼 영역을 쓴다.
팔레트는 박스 더미에 가려 검출되지 않아서 집은 위치는 ROLLTAINER가 아닌지(OTHER)만 알 수 있다.

출력 (output/<데이터셋 이름>/):
    report.json   events[] = {frame, time_s, event, target_id, location, inside, container_area, mask_frame}
                  location: ROLLTAINER / OTHER / UNKNOWN(박스 마스크 없음)

실행: python zone_probe.py (입력은 같은 데이터셋 이름의 3단계 결과)
설정: configs/data.yaml (데이터셋, GPU 번호), configs/zone.yaml (--config로 변경 가능)
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
# 데이터셋과 결과 폴더, GPU 번호는 configs/data.yaml에서 정함
RUN = OmegaConf.load(ROOT / 'configs/data.yaml')
# GPU는 torch를 불러오기 전에 지정해야 적용됨
os.environ['CUDA_VISIBLE_DEVICES'] = str(RUN.gpu)
# sam3는 설치된 패키지가 아니라 DART 폴더 안의 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT / 'third_party/DART'))
import torch  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402
from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast  # noqa: E402

CONFIG = ROOT / 'configs/zone.yaml'
VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
CHECKPOINT = Path('/data7/hf_cache/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt')


def container_region(predictor, bgr, cfg, shape):
    # 가장 큰 롤테이너 마스크의 외곽선 영역 (3단계 마스크와 같은 크기로)
    result = predictor.predict(predictor.set_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))),
                               confidence_threshold=cfg.min_score, nms_threshold=.7)
    masks = result['masks'].cpu().numpy().astype(bool)
    if not len(masks):
        return np.zeros(shape, bool)
    mask = cv2.resize(masks[np.argmax(masks.sum((1, 2)))].astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST)
    region = np.zeros(shape, np.uint8)
    if mask.any():
        cv2.fillConvexPoly(region, cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32)), 1)
    return region.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config).zone
    dataset = ROOT / RUN.data
    fusion = ROOT / 'src/stage3_fusion/output' / dataset.name
    out = Path(__file__).resolve().parent / 'output' / dataset.name
    # 이미 결과 폴더가 있으면 지우기 전에 확인 (1: 지우고 다시 만듦, 그 외: 멈춤)
    if out.exists():
        print(f'{out} 폴더가 이미 있음 (진행하면 지우고 다시 만듦)')
        if input('1) 진행  2) 보류 : ').strip() != '1':
            return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    torch.set_grad_enabled(False)
    model = build_sam3_image_model(device='cuda', checkpoint_path=str(CHECKPOINT), eval_mode=True)
    predictor = Sam3MultiClassPredictorFast(model, device='cuda', resolution=1008, use_fp16=True, presence_threshold=.05)
    predictor.set_classes([cfg.container_class])

    records = json.loads((fusion / 'report.json').read_text())['frames']
    cap = cv2.VideoCapture(str(dataset / VIDEO))
    events = []
    for i, record in enumerate(tqdm(records, desc=f'zone {dataset.name}', unit='frame')):
        if not record['event']:
            continue
        # 이벤트 프레임부터 lookback_s 이전까지, 잡은 박스 마스크가 있는 가장 가까운 프레임
        source = None
        for previous in reversed(records[:i + 1]):
            if record['time_s'] - previous['time_s'] > cfg.lookback_s:
                break
            with np.load(fusion / 'masks' / f'{previous["frame"]:05d}.npz') as data:
                if previous['target_id'] == record['target_id'] and data['target'].any():
                    source, target = previous, data['target']
                    break
        event = dict(frame=record['frame'], time_s=record['time_s'], event=record['event'], target_id=record['target_id'])
        if source is None:
            events.append(dict(event, location='UNKNOWN', inside=None, container_area=None, mask_frame=None))
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, source['frame'])
        ok, bgr = cap.read()
        assert ok, source['frame']
        region = container_region(predictor, bgr, cfg, target.shape)
        # 롤테이너가 충분히 크고 박스 마스크의 min_inside 이상이 그 영역 안이면 ROLLTAINER
        area, inside = float(region.mean()), float(region[target].mean())
        location = 'ROLLTAINER' if area >= cfg.min_area and inside >= cfg.min_inside else 'OTHER'
        events.append(dict(event, location=location, inside=inside, container_area=area, mask_frame=source['frame']))
    cap.release()
    (out / 'report.json').write_text(json.dumps(dict(events=events), indent=2))


if __name__ == '__main__':
    main()
