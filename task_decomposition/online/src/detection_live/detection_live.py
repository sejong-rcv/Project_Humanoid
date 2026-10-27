"""Stage 1 검출 실시간 (4090): GoPro 영상에서 손·박스·롤테이너를 검출 (DART / SAM3)하고 결과 화면을 발행.

서버 stage1_perception/detection/detection_probe.py와 같은 모델·기준, 입력만 녹화 영상 대신 GoPro 실시간 토픽.
매 반복 가장 최근 GoPro 프레임 1장만 검출 (검출하는 동안 밀린 프레임은 버림)하고,
마스크를 클래스별 색으로 칠한 화면 (너비 640 JPEG)을 publish_topic으로 발행한다.
터미널: 1초마다 검출 속도(Hz)와 물체 수

실행: IGRIS_DDS_INTERFACE=enp3s0 ../../.venv/bin/python detection_live.py
보기: Mac에서 src/viewer/viewer.py
설정: configs/detection_live.yaml
"""
import os
from pathlib import Path
import sys
import time

from cyclonedds.core import Policy, Qos
from cyclonedds.domain import DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast

ROOT = Path(__file__).resolve().parents[2]
# igris_io(DDS 설정)와 ros_msgs는 다른 폴더의 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT / 'third_party'))
sys.path.insert(0, str(ROOT / 'src/joint_live'))
import igris_io  # noqa: E402
from ros_msgs import CompressedImage  # noqa: E402

WIDTH = 640


def draw(bgr, result, colors):
    # 너비 640으로 줄이고 마스크를 클래스별 색으로 반투명하게 칠함 (서버 visualize.py와 같은 방식)
    height = round(bgr.shape[0] * WIDTH / bgr.shape[1])
    image = cv2.resize(bgr, (WIDTH, height))
    overlay = image.copy()
    names = result['class_names']
    for name, mask in zip(names, result['masks'].detach().cpu().numpy()):
        mask = cv2.resize(mask.astype(np.uint8), (WIDTH, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        overlay[mask] = colors[name]
    image = cv2.addWeighted(overlay, .45, image, .55, 0)
    counts = '  '.join(f'{name} {names.count(name)}' for name in colors)
    cv2.putText(image, counts, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    return image, counts


def main():
    cfg = OmegaConf.load(ROOT / 'configs/detection_live.yaml')
    colors = {name: tuple(color) for name, color in cfg.classes.items()}
    # GoPro 발행 노드를 찾도록 NUC Wi-Fi 주소를 DDS 설정에 추가 (랜카드는 IGRIS_DDS_INTERFACE)
    os.environ['CYCLONEDDS_URI'] = igris_io.URI.replace(
        '</General>', f'</General><Discovery><Peers><Peer address="{cfg.sensor_host}"/></Peers></Discovery>')
    participant = DomainParticipant(igris_io.DOMAIN)
    qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(1))
    camera = DataReader(participant, Topic(participant, cfg.camera_topic, CompressedImage), qos=qos)
    writer = DataWriter(participant, Topic(participant, cfg.publish_topic, CompressedImage), qos=qos)

    torch.set_grad_enabled(False)
    # SAM3 모델 + DART 다중 클래스 검출기 (FP16)
    model = build_sam3_image_model(device='cuda', checkpoint_path=str(ROOT / cfg.checkpoint), eval_mode=True)
    predictor = Sam3MultiClassPredictorFast(model, device='cuda', resolution=cfg.resolution,
                                           use_fp16=True, presence_threshold=cfg.presence_threshold)
    predictor.set_classes(list(colors))
    print('모델 준비됨. Ctrl+C로 종료')

    done, start = 0, time.monotonic()
    while True:
        # 가장 최근 GoPro 프레임 (아직 없으면 잠깐 기다림)
        messages = camera.take(N=10)
        if not messages:
            time.sleep(.002)
            continue
        bgr = cv2.imdecode(np.frombuffer(bytes(messages[-1].data), np.uint8), cv2.IMREAD_COLOR)
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        result = predictor.predict(predictor.set_image(rgb), confidence_threshold=cfg.confidence, nms_threshold=cfg.nms)
        image, counts = draw(bgr, result, colors)
        # 원본 프레임의 시각(header)을 그대로 달아 발행
        jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        writer.write(CompressedImage(header=messages[-1].header, format='jpeg', data=list(jpeg)))
        done += 1
        if time.monotonic() - start >= 1:
            print(f'{done / (time.monotonic() - start):5.1f} Hz  {counts}')
            done, start = 0, time.monotonic()


if __name__ == '__main__':
    main()
