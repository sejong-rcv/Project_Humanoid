"""Mac 실시간: 로봇(IGRIS-C)에서 관절 값을 받아 박스를 잡고 있는지(GRASP/FREE)와 손에서 빠짐(SUDDEN_SLIP)을 판정.

서버 stage1_perception/joint/joint_probe.py와 같은 규칙 (events/grasp.py, sudden_slip.py 그대로), 입력만 녹화 파일 대신 DDS.
공통 igris-lerobot/igris_io.py가 rt/lowstate를 백그라운드로 받아 최신값을 보관하고, 여기서 rate Hz마다 최신값을 읽는다.

출력: 매 프레임 터미널에 한 줄, Ctrl+C로 끝내면 output/<시작 시각>/report.json
    rows[] = {time_s, squeeze_raw, squeeze, state, angle, event} (joint_probe와 같은 형식)
             + left, right (손별 tactile 평균 압력 0~1, 아직 안 왔으면 None)
화면: 서버 joint/visualize.py 영상과 같은 구성
    위: GoPro egoview (현재 시각, 상태, 조임 점수 표시), NUC 센서 스택이 ROS2로 발행하는 토픽을 같은 DDS로 구독
    아래: 최근 graph_s초 조임 점수 그래프 (회색 = 원래 값, 검은 선 = 평활화, 초록/빨강 선 = on/off 기준,
          배경색 = GRASP/FREE, 빨간 세로선 = SUDDEN_SLIP), 오른쪽 끝이 현재
    맨 아래: 같은 시간축의 손별 tactile 평균 압력 (주황 = 왼손, 파랑 = 오른손)

실행: IGRIS_DDS_INTERFACE=<랜카드 이름, USB LAN en8 / Wi-Fi en0> python joint_live.py
설정: configs/joint_live.yaml
"""
from datetime import datetime
import json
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

from events.grasp import squeeze_score, SqueezeObserver
from events.sudden_slip import SuddenSlipObserver
from ros_msgs import CompressedImage, Image

ROOT = Path(__file__).resolve().parents[2]
# igris_io와 messages는 설치된 패키지가 아니라 상위 igris-lerobot 폴더의 공통 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT.parent.parent))
import igris_io  # noqa: E402

# BGR, 서버 visualize.py와 같은 색 (배경은 alpha .3 섞은 연한 색)
COLORS = {'GRASP': (44, 160, 44), 'FREE': (127, 127, 127)}
BACKGROUND = {'GRASP': (192, 227, 192), 'FREE': (216, 216, 216)}
RED = (40, 39, 214)
TACTILE_COLORS = {'left': (14, 127, 255), 'right': (180, 119, 31)}
WIDTH, GRAPH_HEIGHT, TACTILE_HEIGHT = 640, 240, 160


def camera_frame(jpeg, row):
    # 최신 JPEG을 풀어 너비 WIDTH로 맞추고 시각·상태·조임 점수 표시 (아직 안 왔으면 검은 화면)
    frame = np.zeros((360, WIDTH, 3), np.uint8) if jpeg is None else cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    frame = cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])))
    cv2.putText(frame, f"{row['time_s']:6.2f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
    cv2.putText(frame, f"{row['state']}  squeeze {row['squeeze']:5.2f} Nm", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, .7, COLORS[row['state']], 2)
    return frame


def draw_graph(rows, joint, seconds, rate):
    # 최근 seconds초 행만 (오른쪽 끝 = 현재), y 범위는 보이는 값과 on/off 기준이 다 들어가게
    recent = rows[-round(seconds * rate):]
    now = recent[-1]['time_s']
    values = [r[key] for r in recent for key in ('squeeze_raw', 'squeeze')] + [joint.on_nm, joint.off_nm]
    lo, hi = min(values) - 1, max(values) + 1

    def xy(t, v):
        return int((t - now + seconds) / seconds * WIDTH), int((hi - v) / (hi - lo) * GRAPH_HEIGHT)

    panel = np.full((GRAPH_HEIGHT, WIDTH, 3), 255, np.uint8)
    # 배경색 = 그 프레임의 상태
    for a, b in zip(recent, recent[1:]):
        cv2.rectangle(panel, (xy(a['time_s'], 0)[0], 0), (xy(b['time_s'], 0)[0], GRAPH_HEIGHT), BACKGROUND[a['state']], -1)
    cv2.line(panel, xy(now - seconds, joint.on_nm), xy(now, joint.on_nm), COLORS['GRASP'], 1)
    cv2.line(panel, xy(now - seconds, joint.off_nm), xy(now, joint.off_nm), RED, 1)
    for key, color in (('squeeze_raw', (153, 153, 153)), ('squeeze', (0, 0, 0))):
        cv2.polylines(panel, [np.array([xy(r['time_s'], r[key]) for r in recent], np.int32)], False, color, 1)
    # SUDDEN_SLIP 난 시각에 빨간 세로선
    for r in recent:
        if r['event']:
            x = xy(r['time_s'], 0)[0]
            cv2.line(panel, (x, 0), (x, GRAPH_HEIGHT), RED, 2)
    cv2.putText(panel, f'squeeze (Nm) {lo:.1f} ~ {hi:.1f}, last {seconds}s', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
    return panel


def draw_tactile(rows, seconds, rate):
    # 최근 seconds초 손별 평균 압력, y는 0 ~ 보이는 최댓값 (최소 0.1)
    recent = rows[-round(seconds * rate):]
    now = recent[-1]['time_s']
    hi = max([r[name] for r in recent for name in TACTILE_COLORS if r[name] is not None] + [.1])
    panel = np.full((TACTILE_HEIGHT, WIDTH, 3), 255, np.uint8)
    for name, color in TACTILE_COLORS.items():
        points = [(int((r['time_s'] - now + seconds) / seconds * WIDTH), int((1 - r[name] / hi) * (TACTILE_HEIGHT - 1)))
                  for r in recent if r[name] is not None]
        if points:
            cv2.polylines(panel, [np.array(points, np.int32)], False, color, 1)
    cv2.putText(panel, f'tactile mean pressure 0 ~ {hi:.2f}  (orange left, blue right)', (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
    return panel


def main():
    cfg = OmegaConf.load(ROOT / 'configs/joint_live.yaml')
    joint = cfg.joint
    # 조임 점수·어깨 안쪽 각도에 쓰는 관절의 위치(31개 배열 안 순서)와 부호
    names = list(cfg.joint_names)
    indices = [names.index(name) for name in joint.squeeze_joints]
    signs = np.asarray(list(joint.squeeze_joints.values()), float)
    position_indices = [names.index(name) for name in joint.position_joints]
    position_signs = np.asarray(list(joint.position_joints.values()), float)
    observer = SqueezeObserver(joint)
    slip = SuddenSlipObserver(joint.sudden_slip, cfg.rate)

    # 로봇 호기 네임스페이스, 관절만 받음 (카메라·tactile 끔), connect_s초 안에 관절 값이 안 오면 에러
    igris_io.NS = cfg.namespace
    # GoPro 발행 노드를 찾도록 NUC Wi-Fi 주소를 DDS 설정에 추가 (igris_io.py는 그대로)
    igris_io.URI = igris_io.URI.replace(
        '</General>', f'</General><Discovery><Peers><Peer address="{cfg.sensor_host}"/></Peers></Discovery>')
    rx = igris_io.IgrisReceiver(want_cameras=False, want_tactile=False).start(wait=cfg.connect_s)
    # GoPro: ROS2 토픽을 같은 DDS 도메인에서 직접 구독, 최신 1장만 보관
    participant = DomainParticipant(igris_io.DOMAIN)
    camera = DataReader(participant, Topic(participant, cfg.camera_topic, CompressedImage),
                        qos=Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(1)))
    jpeg = None
    # tactile: 같은 방식으로 손마다 구독, 최신 평균 압력만 보관
    tactiles = {name: DataReader(participant, Topic(participant, topic, Image),
                                 qos=Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(1)))
                for name, topic in cfg.tactile_topics.items()}
    pressure = dict.fromkeys(tactiles)
    out = Path(__file__).resolve().parent / 'output' / datetime.now().strftime('%Y%m%d_%H%M%S')
    print('연결됨. Ctrl+C로 종료')
    rows, start = [], time.monotonic()
    try:
        while True:
            tick = time.monotonic()
            obs = rx.get()
            # squeeze_raw: 이번 프레임 조임 점수, squeeze: 평활화 값, state: GRASP/FREE
            raw = squeeze_score(obs['joint_tau_est'], indices, signs)
            result = observer.step(raw)
            angle = float(np.degrees(squeeze_score(obs['joint_pos'], position_indices, position_signs)))
            event = slip.step(result['state'], result['squeeze'], angle)
            # 새 tactile 값이 왔으면 손별 평균 압력으로 교체 (안 왔으면 직전 값 유지)
            for name, reader in tactiles.items():
                for message in reader.take():
                    pressure[name] = float(np.frombuffer(bytes(message.data), np.float32).mean())
            rows.append(dict(time_s=tick - start, squeeze_raw=raw, squeeze=result['squeeze'], state=result['state'],
                             angle=angle, event=event, **pressure))
            # 매 프레임 출력, rx: 마지막 관절 값 수신 후 지난 시간 (계속 커지면 연결 끊김)
            tactile = '  '.join(f'{name} {"-" if value is None else f"{value:.3f}"}' for name, value in pressure.items())
            print(f"{tick - start:8.2f}s  {event or result['state']:12s} "
                  f"squeeze {result['squeeze']:+6.2f} Nm  angle {angle:+6.1f} deg  {tactile}  "
                  f"rx {(tick - obs['lowstate_receive_monotonic_s']) * 1000:4.0f}ms")
            # 새 GoPro 프레임이 왔으면 교체 (안 왔으면 직전 프레임 유지)
            for message in camera.take():
                jpeg = bytes(message.data)
            # 위 카메라 + 조임 점수 그래프 + tactile 그래프를 창에 표시
            cv2.imshow('joint_live', np.vstack([camera_frame(jpeg, rows[-1]),
                                                draw_graph(rows, joint, cfg.graph_s, cfg.rate),
                                                draw_tactile(rows, cfg.graph_s, cfg.rate)]))
            cv2.waitKey(1)
            # rate Hz 주기를 맞춤
            time.sleep(max(0., 1 / cfg.rate - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        rx.stop()
        out.mkdir(parents=True)
        (out / 'report.json').write_text(json.dumps(dict(rows=rows)))
        print(out)


if __name__ == '__main__':
    main()
