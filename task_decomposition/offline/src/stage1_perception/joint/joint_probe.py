"""Stage 1: 관절 토크 조임 판정 (오프라인 실행).

관절 토크(31개 관절, Nm)를 프레임마다 읽어 양팔 조임 점수와 GRASP/FREE 상태를 판정하고,
어깨 위치로 이벤트(SUDDEN_SLIP: 꽉 쥔 채 박스가 빠짐), 팔 자세로 이벤트(LIFT: 들어올림, RELEASE_START: 놓기 시작)를
찾아 report.json으로 저장한다.
판정 규칙은 events/(grasp.py, sudden_slip.py, transport.py)에 있고, 이 파일은 데이터 읽기·반복 실행·저장만 한다.

출력 output/<데이터셋 이름>/report.json:
    rows[프레임] = {time_s, squeeze_raw, squeeze, state, angle, event}
        angle: 어깨 안쪽 각도 (도, 양팔이 안으로 모이면 +), event: SUDDEN_SLIP / LIFT / RELEASE_START 또는 None

실행: python joint_probe.py
설정: configs/data.yaml (데이터셋, 관절 설정 파일 joint.yaml / joint_act.yaml)
"""
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm

from events.grasp import squeeze_score, SqueezeObserver
from events.sudden_slip import SuddenSlipObserver
from events.transport import TransportObserver

ROOT = Path(__file__).resolve().parents[3]


def analyze(data, names, cfg, columns, fps):
    # 조임 점수에 쓰는 관절의 위치(토크 배열 안 순서)와 부호
    indices = [names['torque'].index(name) for name in cfg.squeeze_joints]
    signs = np.asarray(list(cfg.squeeze_joints.values()), float)
    # 어깨 안쪽 각도에 쓰는 관절의 위치(위치 배열 안 순서)와 부호 (조임 점수와 같은 방향이 +)
    position_indices = [names['position'].index(name) for name in cfg.position_joints]
    position_signs = np.asarray(list(cfg.position_joints.values()), float)
    # 들어올림 판정에 쓰는 팔 관절(어깨·팔꿈치 pitch)의 위치
    arm_indices = [names['position'].index(name) for name in cfg.arm_joints]
    # 관절 토크 (행 수 x 31, Nm), 관절 위치 (rad)
    torque = np.stack(data[columns.torque])
    position = np.stack(data[columns.position])
    # 프레임 시각 (초)
    times = np.asarray(data[columns.frame_time].tolist()).ravel()
    
    # event 판정 호출 
    observer = SqueezeObserver(cfg)
    slip = SuddenSlipObserver(cfg.sudden_slip, fps)
    transport = TransportObserver(cfg.transport, fps)
    
    rows = []
    for i in tqdm(range(len(data)), desc='joint', unit='frame'):
        # squeeze_raw: 이번 프레임 조임 점수, squeeze: 평활화 값, state: GRASP/FREE
        raw = squeeze_score(torque[i], indices, signs)
        result = observer.step(raw)
        angle = float(np.degrees(squeeze_score(position[i], position_indices, position_signs)))
        event = slip.step(result['state'], result['squeeze'], angle)
        rows.append(dict(time_s=float(times[i]), squeeze_raw=raw, squeeze=result['squeeze'], state=result['state'],
                         angle=angle, event=event))
        # LIFT는 이번 프레임, RELEASE_START는 몇 프레임 전에 표시
        hit = transport.step(result['state'], result['squeeze'], np.degrees(position[i, arm_indices]))
        if hit:
            rows[i - hit[1]]['event'] = hit[0]
    return rows


def main():
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    cfg = OmegaConf.load(ROOT / run.joint)
    out = Path(__file__).resolve().parent / 'output' / dataset.name
    # 이미 결과 폴더가 있으면 지우기 전에 확인 (1: 지우고 다시 만듦, 그 외: 멈춤)
    if out.exists():
        print(f'{out} 폴더가 이미 있음 (진행하면 지우고 다시 만듦)')
        if input('1) 진행  2) 보류 : ').strip() != '1':
            return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    data = pd.read_parquet(dataset / 'data/chunk-000/file-000.parquet')  # 한 행 = 한 프레임
    assert data['episode_index'].nunique() == 1  # 에피소드 하나만 있는 파일이어야 함
    assert np.array_equal(data['frame_index'].to_numpy(), np.arange(len(data)))
    # 토크·위치 배열의 관절 이름 (예: l_shoulder_roll, l_shoulder_roll.pos)
    info = json.loads((dataset / 'meta/info.json').read_text())
    names = {k: info['features'][cfg.dataset.columns[k]]['names'] for k in ('torque', 'position')}

    report = dict(rows=analyze(data, names, cfg.joint, cfg.dataset.columns, info['fps']))
    (out / 'report.json').write_text(json.dumps(report))


if __name__ == '__main__':
    main()
