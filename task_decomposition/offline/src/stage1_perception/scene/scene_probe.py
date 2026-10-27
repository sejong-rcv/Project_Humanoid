"""Stage 1: 배경 점 추적으로 머리 카메라가 지금 어느 장소(기준 화면)를 보는지 판정 (오프라인 실행).

원본 Project_Humanoid/agent/experiments/rolltainer_view/zone_dense_reference_probe.py의 규칙을 옮김.
references/<장소>/ 폴더의 기준 이미지마다 점을 고르게 찍고 BootsTAPIR(과거 프레임만 쓰는 점 추적기)로 매 프레임 찾는다.
장소 이름 = 폴더 이름, 한 장소에 여러 장(거리·방향별)을 넣을 수 있고 그중 가장 잘 맞는 이미지를 그 장소의 점수로 쓴다.
지금 보이는 점들이 기준 화면과 같은 배치(하나의 homography)로 맞으면 그 장소를 보고 있는 것.
맞는 점이 가장 많은 장소를 고르고, 근거가 약하면 UNKNOWN.
손·박스 위 점은 쓰지 않는다 (로봇과 같이 움직이거나 옮겨져서 장소의 근거가 안 됨). 마스크는 detection 결과.

출력 output/<데이터셋 이름>/report.json:
    rows[] = {frame, time_s, zone, scores{장소: 맞는 점 수}, banks{장소/이미지 이름: {xy, usable, inliers}}}
        zone: confirm번 연속 같은 판정일 때만 장소 (아니면 UNKNOWN)

실행: python scene_probe.py (입력은 같은 데이터셋 이름의 detection 결과, detection이 처리한 프레임만 판정)
기준 이미지: references/<장소>/*.jpg|png (머리 카메라 화면, 영상 크기로 맞춰 씀)
설정: configs/data.yaml (데이터셋, GPU 번호), configs/scene.yaml (판정 기준)
"""
import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
# 데이터셋과 결과 폴더, GPU 번호는 configs/data.yaml에서 정함
RUN = OmegaConf.load(ROOT / 'configs/data.yaml')
# GPU는 torch를 불러오기 전에 지정해야 적용됨
os.environ['CUDA_VISIBLE_DEVICES'] = str(RUN.gpu)
# tapnet은 설치된 패키지가 아니라 third_party 폴더 안의 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT / 'third_party/tapnet'))
import torch  # noqa: E402
from tapnet.torch import tapir_model  # noqa: E402

VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
REFERENCES = Path(__file__).resolve().parent / 'references'
# BootsTAPIR 입력 해상도
SIZE = 256


def encode(model, bgr):
    # BootsTAPIR 입력 (-1~1, SIZE x SIZE)과 특징 지도
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB)
    inp = torch.from_numpy(rgb).cuda().float()[None, None] / 255 * 2 - 1
    return inp, model.get_feature_grids(inp, is_training=False)


def sample_points(gray, count):
    # 격자 + 모서리 후보 중 이미 고른 점에서 가장 먼 점을 차례로 골라 화면 전체에 고르게 퍼뜨림
    valid = gray > 8  # 검은 여백 제외
    yy, xx = np.mgrid[0:gray.shape[0]:12, 0:gray.shape[1]:12]
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    candidates = grid[valid[grid[:, 1], grid[:, 0]]].astype(np.float32)
    corners = cv2.goodFeaturesToTrack(gray, 500, .01, 8, mask=valid.astype(np.uint8) * 255)
    if corners is not None:
        candidates = np.vstack([candidates, corners[:, 0]])
    candidates = np.unique(candidates, axis=0)
    # 화면 중앙에 가장 가까운 점부터 시작
    index = int(np.argmin(np.linalg.norm(candidates - [gray.shape[1] / 2, gray.shape[0] / 2], axis=1)))
    chosen, distance = [], np.full(len(candidates), np.inf)
    for _ in range(count):
        chosen.append(index)
        distance = np.minimum(distance, ((candidates - candidates[index]) ** 2).sum(1))
        distance[chosen] = -1
        index = int(np.argmax(distance))
    return candidates[chosen]


def verify(reference, current, cfg):
    # 기준 위치와 지금 위치가 하나의 homography로 맞는지 RANSAC, 기준을 넘으면 맞는 점 번호 (아니면 빈 목록)
    if len(reference) < 4:
        return []
    cv2.setRNGSeed(0)
    H, mask = cv2.findHomography(reference, current, cv2.RANSAC, cfg.ransac_px, maxIters=2000, confidence=.995)
    if H is None:
        return []
    ids = np.flatnonzero(mask.ravel())
    if len(ids) < max(3, cfg.min_inliers) or len(ids) / len(reference) < cfg.min_ratio:
        return []
    inliers = current[ids]
    if cv2.contourArea(cv2.convexHull(inliers)) < cfg.min_area or np.ptp(inliers, axis=0).min() < cfg.min_span:
        return []
    return ids.tolist()


def classify(scores, cfg):
    # 맞는 점이 가장 많은 장소가 floor 이상이고 두 번째의 margin배 이상이면 그 장소
    ranked = sorted(scores.values(), reverse=True)
    if not ranked or ranked[0] < cfg.floor or (len(ranked) > 1 and ranked[0] < cfg.margin * ranked[1]):
        return 'UNKNOWN'
    return max(scores, key=scores.get)


def main():
    dataset = ROOT / RUN.data
    scene = OmegaConf.load(ROOT / 'configs/scene.yaml')
    cfg = scene.scene
    detection = ROOT / 'src/stage1_perception/detection/output' / dataset.name
    out = Path(__file__).resolve().parent / 'output' / dataset.name
    # 이미 결과 폴더가 있으면 지우기 전에 확인 (1: 지우고 다시 만듦, 그 외: 멈춤)
    if out.exists():
        print(f'{out} 폴더가 이미 있음 (진행하면 지우고 다시 만듦)')
        if input('1) 진행  2) 보류 : ').strip() != '1':
            return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    torch.set_grad_enabled(False)
    # 과거 프레임만 쓰는(causal) BootsTAPIR
    model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
    model.load_state_dict(torch.load(ROOT / scene.checkpoint, map_location='cpu', weights_only=True))
    model = model.cuda().eval()

    cap = cv2.VideoCapture(str(dataset / VIDEO)); assert cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # detection이 처리한 프레임 (손·박스 마스크가 있는 프레임)만 판정
    frames = set(json.loads((detection / 'report.json').read_text())['frames'])
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # 기준 이미지 한 장마다 점 묶음(bank) 하나: 점을 찍고 점마다 생김새(특징)를 저장, 이후 바꾸지 않음
    banks = []
    for path in sorted(p for p in REFERENCES.glob('*/*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')):
        image = cv2.resize(cv2.imread(str(path)), (w, h))
        points = sample_points(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cfg.points)
        inp, features = encode(model, image)
        query = np.zeros((1, cfg.points, 3), np.float32)  # (t, y, x), SIZE 기준 좌표
        query[0, :, 1] = points[:, 1] * SIZE / h
        query[0, :, 2] = points[:, 0] * SIZE / w
        queries = model.get_query_features(inp, is_training=False, feature_grids=features,
                                           query_points=torch.from_numpy(query).cuda())
        state = model.construct_initial_causal_state(cfg.points, len(queries.resolutions) - 1)
        banks.append(dict(zone=path.parent.name, name=path.name, points=points, queries=queries,
                          context=[{k: v.cuda() for k, v in layer.items()} for layer in state]))
    assert banks, f'{REFERENCES}/<장소>/ 에 기준 이미지가 없음'
    rows, pending, streak = [], None, 0
    for frame in tqdm(range(count), desc=f'scene {dataset.name}', unit='frame'):
        ok, bgr = cap.read(); assert ok, frame
        if frame not in frames:
            continue
        # 손·박스 마스크 (exclude에 적힌 detection 클래스)
        names = json.loads((detection / 'frames' / f'{frame:05d}_detections.json').read_text())['names']
        masks = np.load(detection / 'frames' / f'{frame:05d}_masks.npz')['masks'].reshape(-1, h, w)
        excluded = masks[[n in cfg.exclude for n in names]].any(0)
        inp, features = encode(model, bgr)
        scores, outputs = {}, {}
        for bank in banks:
            # 저장한 생김새를 지금 화면 전체에서 찾음 (직전 프레임까지의 정보 causal_context도 이어서 씀)
            pred = model.estimate_trajectories(inp.shape[-3:-1], is_training=False, feature_grids=features,
                                               query_features=bank['queries'], query_points_in_video=None,
                                               query_chunk_size=128, causal_context=bank['context'],
                                               get_causal_context=True)
            bank['context'] = pred['causal_context']
            xy = pred['tracks'][-1][0, :, 0].cpu().numpy() * [w / SIZE, h / SIZE]
            # 보임 점수 = 가려지지 않았을 확률 x 위치가 정확할 확률
            visible = ((1 - torch.sigmoid(pred['occlusion'][-1])) *
                       (1 - torch.sigmoid(pred['expected_dist'][-1])))[0, :, 0].cpu().numpy()
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            # 화면 안에 보이고 지금 손·박스 위에 있지 않은 점만 사용
            pixel = np.clip(np.rint(xy).astype(int), 0, [w - 1, h - 1])
            usable = np.flatnonzero((visible > cfg.visible) & inside & ~excluded[pixel[:, 1], pixel[:, 0]])
            inliers = usable[verify(bank['points'][usable], xy[usable].astype(np.float32), cfg)].tolist()
            # 장소 점수 = 그 장소 기준 이미지 중 가장 많이 맞는 이미지의 맞는 점 수
            scores[bank['zone']] = max(scores.get(bank['zone'], 0), len(inliers))
            outputs[f"{bank['zone']}/{bank['name']}"] = dict(xy=np.round(xy, 1).tolist(), usable=usable.tolist(),
                                                             inliers=inliers)
        raw = classify(scores, cfg)
        # 같은 판정이 confirm번 연속이어야 확정
        streak = streak + 1 if raw != 'UNKNOWN' and raw == pending else int(raw != 'UNKNOWN')
        pending = raw
        rows.append(dict(frame=frame, time_s=frame / fps, zone=raw if streak >= cfg.confirm else 'UNKNOWN',
                         scores=scores, banks=outputs))
    cap.release()
    (out / 'report.json').write_text(json.dumps(dict(rows=rows)))


if __name__ == '__main__':
    main()
