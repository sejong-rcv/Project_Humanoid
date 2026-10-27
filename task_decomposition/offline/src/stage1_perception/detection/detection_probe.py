"""Stage 2: 머리 카메라 영상에서 손·박스·롤테이너 검출 (DART / SAM3).

영상을 3프레임마다 읽어 'gloved hand', 'cardboard box', 'wire cage cart'(롤테이너)를 검출하고
프레임마다 마스크(npz)와 검출 결과(json)를 저장한다.

출력 (output/<데이터셋 이름>/):
    report.json                      video (영상 경로), frames (처리한 프레임 번호)
    frames/{프레임}_masks.npz        검출된 물체별 마스크 (H x W bool)
    frames/{프레임}_detections.json  names, scores, boxes

실행: python detection_probe.py
설정: configs/data.yaml (데이터셋, GPU 번호)
"""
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

ROOT = Path(__file__).resolve().parents[3]
# 데이터셋과 결과 폴더, GPU 번호는 configs/data.yaml에서 정함
RUN = OmegaConf.load(ROOT / 'configs/data.yaml')
# GPU는 torch를 불러오기 전에 지정해야 적용됨
os.environ['CUDA_VISIBLE_DEVICES'] = str(RUN.gpu)
# sam3는 설치된 패키지가 아니라 DART 폴더 안의 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT / 'third_party/DART'))
import torch  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402
from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast  # noqa: E402

VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
CHECKPOINT = Path('/data7/hf_cache/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt')


def main():
    dataset = ROOT / RUN.data
    out = Path(__file__).resolve().parent / 'output' / dataset.name
    video = dataset / VIDEO

    # 이미 결과 폴더가 있으면 지우기 전에 확인 (1: 지우고 다시 만듦, 그 외: 멈춤)
    if out.exists():
        print(f'{out} 폴더가 이미 있음 (진행하면 지우고 다시 만드니까 조심하시길) - wjson - ')
        if input('1) 진행  2) 보류 : ').strip() != '1':
            return 
    shutil.rmtree(out, ignore_errors=True)
    (out / 'frames').mkdir(parents=True)
    torch.set_grad_enabled(False)
    # SAM3 모델 + DART 다중 클래스 검출기 (해상도 1008, FP16)
    model = build_sam3_image_model(device='cuda', checkpoint_path=str(CHECKPOINT), eval_mode=True)
    predictor = Sam3MultiClassPredictorFast(model, device='cuda', resolution=1008,
                                           use_fp16=True, presence_threshold=.05)
    
    # 물체 클래스 이름 설정 (손장갑 / 박스 / 롤테이너)
    predictor.set_classes(['gloved hand', 'cardboard box', 'wire cage cart'])
    
    cap = cv2.VideoCapture(str(video)); assert cap.isOpened()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for frame in tqdm(range(count), desc=f'DART {dataset.name}', unit='frame'):
        ok, bgr = cap.read(); assert ok, frame
        # 3프레임마다 처리 (30fps면 10Hz, 15fps면 5Hz)
        if frame % 3:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # 신뢰도 0.8 이상, NMS(Non-Maximum Suppression) 0.7 이상인 물체만 검출
        result = predictor.predict(predictor.set_image(Image.fromarray(rgb)), confidence_threshold=.8, nms_threshold=.7)
        # 물체별 마스크와 검출 결과(클래스 이름, 점수, 박스)를 프레임마다 저장
        masks = result['masks'].detach().cpu().numpy().astype(bool)
        np.savez_compressed(out / 'frames' / f'{frame:05d}_masks.npz', masks=masks)
        det = dict(names=result['class_names'], scores=result['scores'].detach().cpu().tolist(),
                   boxes=result['boxes'].detach().cpu().tolist())
        (out / 'frames' / f'{frame:05d}_detections.json').write_text(json.dumps(det))
        frames.append(frame)
    cap.release()
    # 3단계가 읽는 값: 영상 경로와 처리한 프레임 번호
    report = dict(video=str(video), frames=frames)
    (out / 'report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
