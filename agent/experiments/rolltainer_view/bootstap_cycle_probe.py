"""Offline one-cycle research probe: static scene assumption, causal point grouping.

No robot authority, camera pose, contact proof, or zone classification.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'bootstap_cycle_v1'
OUT.mkdir(exist_ok=True)
VIDEO = ROOT / 'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'
CKPT = ROOT / 'causal_bootstapir_checkpoint.pt'
MASKS = ROOT / 'byte_band_point_masks_v1'
START, END = 1081, 1768


def read_frame(cap, frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, bgr = cap.read()
    assert ok and bgr.shape[:2] == (480, 640)
    return bgr


def initialize():
    """Detect initial hands/arms once; no manual point or box selection."""
    sys.path.insert(0, str(ROOT / 'DART'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast
    checkpoint = '/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt'
    model = build_sam3_image_model(device='cuda', checkpoint_path=checkpoint, eval_mode=True)
    predictor = Sam3MultiClassPredictorFast(model, device='cuda', resolution=1008,
                                          use_fp16=True, presence_threshold=.05)
    predictor.set_classes(['gloved hand', 'arm'])
    cap = cv2.VideoCapture(str(VIDEO))
    bgr = read_frame(cap, START)
    cap.release()
    result = predictor.predict(predictor.set_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))),
                               confidence_threshold=.3, nms_threshold=.7)
    masks = result['masks'].detach().cpu().numpy().astype(bool)
    scores = result['scores'].detach().cpu().numpy()
    exclusion = np.zeros((480, 640), np.uint8)
    for mask, score in zip(masks, scores):
        if score >= .5:
            exclusion[mask] = 255
    exclusion = cv2.dilate(exclusion, np.ones((15, 15), np.uint8))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    valid = cv2.erode((gray > 15).astype(np.uint8)*255, np.ones((15, 15), np.uint8))
    valid[exclusion > 0] = 0
    valid[:40] = 0
    valid[440:] = 0
    points = []
    # Spatially balanced texture corners plus cell centers on textureless surfaces.
    for y in range(40, 440, 64):
        for x in range(0, 640, 64):
            tile = np.zeros_like(valid)
            tile[y:min(y+64, 440), x:x+64] = valid[y:min(y+64, 440), x:x+64]
            corner = cv2.goodFeaturesToTrack(gray, 1, .01, 12, mask=tile)
            if corner is not None:
                points.append(corner[0, 0].tolist())
            center = [x+32, min(y+32, 439)]
            if valid[center[1], center[0]] and all(np.linalg.norm(np.array(center)-p) >= 20 for p in points):
                points.append(center)
    np.savez_compressed(OUT/'initialization.npz', points=np.array(points, np.float32), exclusion=exclusion, valid=valid)
    (OUT/'initial_detections.json').write_text(json.dumps(dict(names=result['class_names'], scores=scores.tolist(), boxes=result['boxes'].detach().cpu().tolist()), indent=2))
    image = bgr.copy()
    image[exclusion > 0] = (.5*image[exclusion > 0] + .5*np.array([150, 40, 255])).astype(np.uint8)
    for i, (x, y) in enumerate(points):
        cv2.circle(image, (int(x), int(y)), 3, (255, 230, 0), -1)
    cv2.imwrite(str(OUT/'initialization.jpg'), image)
    print('INITIALIZED', len(points), 'points', result['class_names'], scores.tolist(), flush=True)


def track():
    import torch
    sys.path.insert(0, str(ROOT/'tapnet'))
    from tapnet.torch import tapir_model
    seeds = np.load(OUT/'initialization.npz')['points']
    grasp = {r['frame']: r for r in json.loads((MASKS/'report.json').read_text())['frames']}
    cap = cv2.VideoCapture(str(VIDEO))
    bgr = read_frame(cap, START)
    model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
    model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True), strict=True)
    model = model.cuda().eval()
    torch.set_grad_enabled(False)

    def tensor(frame):
        rgb = cv2.cvtColor(cv2.resize(frame, (256, 256)), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb.copy()).cuda().float()[None, None]/255*2-1

    first = tensor(bgr)
    query = np.zeros((1, len(seeds), 3), np.float32)
    query[0, :, 1] = seeds[:, 1]*256/480
    query[0, :, 2] = seeds[:, 0]*256/640
    features = model.get_feature_grids(first, is_training=False)
    queries = model.get_query_features(first, is_training=False, query_points=torch.from_numpy(query).cuda(), feature_grids=features)
    context = model.construct_initial_causal_state(len(seeds), len(queries.resolutions)-1)
    for layer in context:
        for key, value in layer.items():
            layer[key] = value.cuda()
    writer = cv2.VideoWriter(str(OUT/'cycle_tracking.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    assert writer.isOpened()
    records = []
    target = np.zeros(len(seeds), bool)
    votes = np.zeros(len(seeds), int)
    samples = 0
    target_id = None
    assigned_frame = None
    for frame in range(START, END+1, 3):
        bgr = read_frame(cap, frame)
        inp = tensor(bgr)
        torch.cuda.synchronize()
        started = time.perf_counter()
        features = model.get_feature_grids(inp, is_training=False)
        pred = model.estimate_trajectories(inp.shape[-3:-1], is_training=False, feature_grids=features,
                                         query_features=queries, query_points_in_video=None, query_chunk_size=64,
                                         causal_context=context, get_causal_context=True)
        context = pred['causal_context']
        xy = pred['tracks'][-1][0, :, 0].cpu().numpy()*[640/256, 480/256]
        score = ((1-torch.sigmoid(pred['occlusion'][-1]))*(1-torch.sigmoid(pred['expected_dist'][-1])))[0, :, 0].cpu().numpy()
        torch.cuda.synchronize()
        ms = (time.perf_counter()-started)*1000
        visible = (score > .5) & (xy[:, 0] >= 0) & (xy[:, 0] < 640) & (xy[:, 1] >= 0) & (xy[:, 1] < 480)
        pixels = np.rint(xy).astype(int)
        pixels[:, 0] = np.clip(pixels[:, 0], 0, 639)
        pixels[:, 1] = np.clip(pixels[:, 1], 0, 479)
        masks = np.load(MASKS/f'{frame:05d}.npz')
        held, hands = masks['held'], masks['hands']
        inside = cv2.erode(held.astype(np.uint8), np.ones((11, 11), np.uint8))[pixels[:, 1], pixels[:, 0]].astype(bool)
        r = grasp[frame]
        if assigned_frame is None and r['held_id'] is not None and r['target_age'] == 0:
            if target_id != r['held_id']:
                target_id = r['held_id']
                samples = 0
                votes[:] = 0
            votes += (visible & inside).astype(int)
            samples += 1
            if samples == 3:
                target = votes >= 2
                assigned_frame = frame
                print('ASSIGNED', frame/30, 'target ID', target_id, 'points', np.flatnonzero(target).tolist(), flush=True)
        elif assigned_frame is None:
            samples = 0
            votes[:] = 0
            target_id = None
        image = bgr.copy()
        image[hands] = (.65*image[hands]+.35*np.array([150, 40, 255])).astype(np.uint8)
        if held.any():
            cv2.drawContours(image, cv2.findContours(held.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 220, 100), 1)
        for i, (pixel, vis) in enumerate(zip(pixels, visible)):
            if not vis:
                continue
            # Target identities stay internal after release; held-only display is preserved.
            if target[i] and r['held_id'] != target_id:
                continue
            color = (0, 230, 80) if target[i] else (255, 230, 0)
            cv2.circle(image, tuple(pixel), 4 if target[i] else 3, color, -1)
        cv2.rectangle(image, (0, 0), (640, 39), (0, 0, 0), -1)
        cv2.putText(image, f'{frame/30:.2f}s | scene {int((visible & ~target).sum())} | target {int((visible & target).sum())} | held {r["held_id"]}', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
        cv2.putText(image, 'CYAN: assumed static | GREEN: held target | PINK: hands', (5, 32), cv2.FONT_HERSHEY_SIMPLEX, .40, (255, 255, 255), 1)
        writer.write(image)
        if (frame-START) % 30 == 0 or frame == assigned_frame or r['release']['event']:
            cv2.imwrite(str(OUT/f'{frame:05d}.jpg'), image)
        records.append(dict(frame=frame, seconds=frame/30, xy=xy.tolist(), visible=visible.tolist(), visibility_score=score.tolist(),
                            target_labels=target.tolist(), held_id=r['held_id'], release=r['release'],
                            target_visible=int((visible & target).sum()), background_visible=int((visible & ~target).sum()),
                            target_in_held_mask=int((visible & target & inside).sum()), inference_ms=ms))
        if len(records) % 50 == 0:
            print('FRAME', frame/30, 'visible', int(visible.sum()), 'ms', round(ms, 1), flush=True)
    cap.release()
    writer.release()
    report = dict(authority='NONE', task_done=False, prototype=True, seed_frame=START, seed_xy=seeds.tolist(),
                  seed_source='AUTO_GRID_CORNERS_AND_CENTERS_DART_HAND_ARM_EXCLUSION', assumption='All scene objects static except held target during this cycle',
                  query_uses_future_frames=False, assignment='First 3 fresh held frames, visible and 5px-eroded mask inclusion in 2/3; freeze identities for cycle',
                  assigned_frame=assigned_frame, target_id=target_id, target_point_ids=np.flatnonzero(target).tolist(),
                  checkpoint_sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest(), resolution=[256, 256], frames=records)
    (OUT/'report.json').write_text(json.dumps(report, indent=2))
    print('COMPLETE', len(records), 'frames', flush=True)


if __name__ == '__main__':
    if '--initialize' in sys.argv:
        initialize()
    elif '--track' in sys.argv:
        track()
    else:
        raise SystemExit('Choose --initialize or --track')
