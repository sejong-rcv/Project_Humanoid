"""4090이 발행하는 실시간 검출 화면을 Mac에서 받아 띄움.

detection_live.py가 publish_topic으로 보내는 JPEG(ROS2 sensor_msgs/CompressedImage)를 받아 창에 표시한다.
글자 맨 위 줄: 받은 화면의 초당 수(Hz)와 GoPro 촬영 후 Mac에 도착까지 걸린 시간 (두 PC 시계가 맞을 때만 정확)

실행: IGRIS_DDS_INTERFACE=<랜카드 이름, Wi-Fi en0> python viewer.py  (창에서 q로 종료)
설정: configs/detection_live.yaml (publish_topic, publisher_host)
"""
import os
from pathlib import Path
import sys
import time

from cyclonedds.core import Policy, Qos
from cyclonedds.domain import DomainParticipant
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
import cv2
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
# igris_io(DDS 설정)와 ros_msgs는 다른 폴더의 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT / 'third_party'))
sys.path.insert(0, str(ROOT / 'src/joint_live'))
import igris_io  # noqa: E402
from ros_msgs import CompressedImage  # noqa: E402


def main():
    cfg = OmegaConf.load(ROOT / 'configs/detection_live.yaml')
    # 발행하는 4090 주소로 직접 찾아감 (랜카드는 IGRIS_DDS_INTERFACE)
    os.environ['CYCLONEDDS_URI'] = igris_io.URI.replace(
        '</General>', f'</General><Discovery><Peers><Peer address="{cfg.publisher_host}"/></Peers></Discovery>')
    participant = DomainParticipant(igris_io.DOMAIN)
    reader = DataReader(participant, Topic(participant, cfg.publish_topic, CompressedImage),
                        qos=Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(1)))
    print('4090 화면 기다리는 중. 창에서 q로 종료')
    arrivals = []
    while cv2.waitKey(1) != ord('q'):
        messages = reader.take(N=10)
        if not messages:
            time.sleep(.005)
            continue
        message = messages[-1]
        now = time.time()
        # 최근 2초 동안 받은 화면 수로 Hz 계산
        arrivals = [t for t in arrivals if now - t < 2] + [now]
        delay = now - (message.header.stamp.sec + message.header.stamp.nanosec / 1e9)
        image = cv2.imdecode(np.frombuffer(bytes(message.data), np.uint8), cv2.IMREAD_COLOR)
        cv2.putText(image, f'{len(arrivals) / 2:4.1f} Hz  delay {delay * 1000:5.0f} ms', (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        cv2.imshow('detection_live (4090)', image)


if __name__ == '__main__':
    main()
