"""Stage 5: 작업 사이클과 프레임별 작업 단계 판정 (오프라인 실행).

3단계 잡음/놓음 이벤트(잡은 박스 ID)와 4단계 집은·놓은 위치를 합쳐, 모든 프레임에 작업 단계를 붙이고
사이클(잡음 -> 놓음)마다 성공 여부를 낸다. 판정 규칙은 cycle.py에 있다.

출력 (output/<데이터셋 이름>/):
    report.json   frames[] = {time_s, phase, cycle}     (모든 프레임, 리스트 순서 = 프레임 번호)
                  cycles[] = {cycle, approach_s, grasp_s, grasp_box, pick_location,
                              release_s, release_box, place_location, issues, success}

실행: python cycle_probe.py (입력은 같은 데이터셋 이름의 1단계 joint, 3단계, 4단계 결과)
설정: configs/data.yaml (데이터셋)
"""
import json
from pathlib import Path
import shutil

from omegaconf import OmegaConf

from cycle import CycleObserver

ROOT = Path(__file__).resolve().parents[2]


def main():
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    out = Path(__file__).resolve().parent / 'output' / dataset.name
    # 이미 결과 폴더가 있으면 지우기 전에 확인 (1: 지우고 다시 만듦, 그 외: 멈춤)
    if out.exists():
        print(f'{out} 폴더가 이미 있음 (진행하면 지우고 다시 만듦)')
        if input('1) 진행  2) 보류 : ').strip() != '1':
            return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    # 관절 결과는 모든 프레임의 시각
    rows = json.loads((ROOT / 'src/stage1_perception/joint/output' / dataset.name / 'report.json').read_text())['rows']
    zone = ROOT / 'src/stage4_zone/output' / dataset.name
    locations = {e['frame']: e['location'] for e in json.loads((zone / 'report.json').read_text())['events']}
    # 이벤트가 난 프레임 -> 종류, 박스 ID, 위치
    fusion = json.loads((ROOT / 'src/stage3_fusion/output' / dataset.name / 'report.json').read_text())['frames']
    events = {r['frame']: dict(kind=r['event'].split('_')[1], box=r['target_id'], location=locations.get(r['frame']))
              for r in fusion if r['event']}
    # 3단계가 잡은 박스를 불안정하게 들고 있다고 본 프레임
    unstable = {r['frame'] for r in fusion if r['state'] == 'GRASP_UNSTABLE'}

    observer = CycleObserver(rows[0]['time_s'])
    frames = []
    for i, row in enumerate(rows):
        result = observer.step(row['time_s'], events.get(i), i in unstable)
        frames.append(dict(time_s=row['time_s'], phase=result['phase'], cycle=result['cycle']))
    observer.finish()
    (out / 'report.json').write_text(json.dumps(dict(frames=frames, cycles=observer.cycles), indent=2))


if __name__ == '__main__':
    main()
