"""Stage 3: 관절 조임 + 영상으로 잡은 박스 판정·추적 (오프라인 실행).

1단계 관절 결과(프레임별 GRASP/FREE)와 검출 결과를 읽어, 검출한 프레임마다 손·박스를 추적하고
(fusion_visual_tracks) 잡은 박스를 정한다(grasp_fusion).

출력 (output/<데이터셋 이름>/):
    report.json         frames[] = {frame, time_s, state, event, target_id, joint_state,
                                    visual: {hands, candidates: [{id, fresh, between, red, gaps}]}}
    masks/{프레임}.npz  hands, target (640 폭, 구역 판정에서 배경 추적 제외용)

실행: python fusion_probe.py (입력은 같은 데이터셋 이름의 1단계 joint, detection 결과)
설정: configs/data.yaml (데이터셋), configs/fusion.yaml (--config로 변경 가능)
"""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

from fusion_visual_tracks import VisualTracker
from grasp_fusion import GraspObserver

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/fusion.yaml'
# 추적·후보 계산의 픽셀 기준(10px, 80px 등)이 640 폭 기준이라 마스크와 박스를 640 폭으로 줄여서 넣음
WIDTH = 640


def resize(det, masks):
    scale = WIDTH / masks.shape[2]
    height = round(masks.shape[1] * scale)
    small = np.zeros((len(masks), height, WIDTH), bool)
    for i, mask in enumerate(masks):
        small[i] = cv2.resize(mask.astype(np.uint8), (WIDTH, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    return dict(det, boxes=[[v * scale for v in box] for box in det['boxes']]), small


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config).fusion
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    joint = ROOT / 'src/stage1_perception/joint/output' / dataset.name
    detection_dir = ROOT / 'src/stage1_perception/detection/output' / dataset.name
    out = Path(__file__).resolve().parent / 'output' / dataset.name
    # 이미 결과 폴더가 있으면 지우기 전에 확인 (1: 지우고 다시 만듦, 그 외: 멈춤)
    if out.exists():
        print(f'{out} 폴더가 이미 있음 (진행하면 지우고 다시 만듦)')
        if input('1) 진행  2) 보류 : ').strip() != '1':
            return
    shutil.rmtree(out, ignore_errors=True)
    (out / 'masks').mkdir(parents=True)

    joint_rows = json.loads((joint / 'report.json').read_text())['rows']
    detection = json.loads((detection_dir / 'report.json').read_text())
    tracker = VisualTracker()
    observer = GraspObserver(cfg)
    records = []
    for frame in tqdm(detection['frames'], desc=f'fusion {dataset.name}', unit='frame'):
        det = json.loads((detection_dir / 'frames' / f'{frame:05d}_detections.json').read_text())
        with np.load(detection_dir / 'frames' / f'{frame:05d}_masks.npz') as data:
            det, masks = resize(det, data['masks'].astype(bool))
        # 손·박스 추적 -> 두 손 사이 박스 후보
        observation = tracker.step(det, masks)
        # 같은 프레임 번호의 관절 조임 상태로 잡음/놓음, 영상 후보로 어느 박스인지
        joint_state = joint_rows[frame]['state']
        fused = observer.step(joint_rows[frame]['time_s'], joint_state, observation['candidates'])
        records.append(dict(frame=frame, time_s=joint_rows[frame]['time_s'], state=fused['state'], event=fused['event'],
                            target_id=fused['target_id'], joint_state=joint_state,
                            visual=dict(hands=observation['hands'],
                                        candidates=[{k: c[k] for k in ('id', 'fresh', 'between', 'red', 'gaps')}
                                                    for c in observation['candidates']])))
        # 구역 판정용 마스크: 이번 프레임에 보이는 손과 잡은 박스
        hand_mask = np.zeros(masks.shape[1:], bool)
        for hand in observation['hands']:
            track = tracker.tracks[hand]
            if track['age'] == 0:
                hand_mask |= track['mask']
        target = tracker.tracks.get(fused['target_id'])
        target_mask = target['mask'] if target is not None and target['age'] == 0 else np.zeros(masks.shape[1:], bool)
        np.savez_compressed(out / 'masks' / f'{frame:05d}.npz', hands=hand_mask, target=target_mask)
    (out / 'report.json').write_text(json.dumps(dict(frames=records)))


if __name__ == '__main__':
    main()
