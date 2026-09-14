"""Two-case representation comparison, isolated from user labels and web app."""
import argparse
import base64
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import pandas as pd

from eval_spark_vlm import MODEL, ROOT

OUT = ROOT / 'outputs/spark_vlm_eval_v2'
CAMS = ('head_cam', 'left_cam', 'right_cam')
CASE_IDS = ('V01-C03', 'V02-C03')
PROMPT = """Label visual approach completion for bimanual box manipulation, NOT grasp/lift/task success. Three reference images show one user-approved ready instant (Video 1 at 6.0 s), not a pixel template. Judge whether BOTH hands are near opposing sides of the SAME target box before transport. Box height, position and viewpoint may differ. Large box pixels and occlusion alone are insufficient. Future lifting is NOT required. Do not infer metric depth, physical contact, force, safety, or calibrated stereo geometry.
Analyze EACH candidate timestamp separately, comparing all three cameras. Do not assign a whole sequence the state of its last frame. Identify visible left-hand and right-hand positions and changes. The labels are NOT_YET (visibly still approaching, including a hand still away), READY (both hands visually in approach-completed positions), OTHER_PHASE (already transporting, placing or withdrawing), UNKNOWN (not enough evidence).
Return one JSON object, no markdown: {"case_id":string,"per_time":[{"t_s":number,"left_hand":string,"right_hand":string,"state":"NOT_YET|READY|OTHER_PHASE|UNKNOWN","evidence":string}],"decision":"READY|NOT_YET|OTHER_PHASE|UNKNOWN","boundary_interval_s":[number,number] or null,"reason":string,"limitations":string}. Use the enumerated labels, not the literal pipe-separated string. Include exactly one per_time row per supplied timestamp, in order. Use brief visible descriptions, not hidden reasoning. If a new transition into READY is supported, bracket the FIRST READY sample with the immediately preceding sample, not the entire clip. If the first sample is already READY, use null boundary because onset was not observed. If no READY transition is supported, use null boundary. Missing or uncertain evidence must remain UNKNOWN, not automatically READY. Do not claim precision between sampled frames. No prior candidate labels or scores are provided."""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def prepare():
    if (OUT / 'manifest.json').exists():
        raise RuntimeError('Existing v2 manifest will not be overwritten')
    details = json.loads((ROOT / 'outputs/candidate_review_v1/detail_evidence.json').read_text())
    meta = pd.read_parquet(ROOT / 'data/meta/episodes/chunk-000/file-000.parquet')
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    for case_id in CASE_IDS:
        detail = next(d for d in details if d['parent_id'] == case_id)
        row = meta[meta.episode_index == detail['episode']].iloc[0]
        frames = []
        for t_s in detail['sheet_times_s']:
            local_frame = round(t_s * 30)
            for cam in CAMS:
                video = ROOT / f'data/videos/observation.images.{cam}/chunk-000/file-000.mp4'
                offset = round(float(row[f'videos/observation.images.{cam}/from_timestamp']) * 30)
                cap = cv2.VideoCapture(str(video))
                assert cap.set(cv2.CAP_PROP_POS_FRAMES, offset + local_frame)
                ok, frame = cap.read()
                assert ok and frame.shape == (480, 640, 3)
                assert abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - (offset + local_frame + 1)) < .1
                cap.release()
                path = OUT / f'{case_id}_{local_frame:05d}_{cam}.png'
                assert not path.exists()
                assert cv2.imwrite(str(path), frame)
                decoded = cv2.imread(str(path))
                assert (decoded == frame).all()
                frames.append({'path': str(path), 'sha256': digest(path), 'camera': cam, 't_s': t_s, 'episode_frame': local_frame, 'source_frame': offset + local_frame, 'source_video': str(video), 'width': 640, 'height': 480})
        sheet = ROOT / f'outputs/candidate_review_v1/{detail["contact_sheet"]}'
        cases.append({'case_id': case_id, 'times_s': detail['sheet_times_s'], 'frames': frames, 'sheet': str(sheet), 'sheet_sha256': digest(sheet)})
    protected = [ROOT / 'review_annotations.json', ROOT / 'outputs/progress.csv', ROOT / 'outputs/candidate_review_v1/assistant_review.json']
    manifest = {'model': MODEL, 'prompt': PROMPT, 'cases': cases, 'protected_sha256': {str(p): digest(p) for p in protected}, 'comparison': 'Both new arms share rubric, temporal output schema, model and generation settings; only image representation/layout labels differ. Older v1 also differs in output prompt and token cap, so it is not an isolated representation ablation.', 'reference_paths': [str(ROOT / f'outputs/reference_{cam}.jpg') for cam in CAMS]}
    write_new(OUT / 'manifest.json', manifest)
    print('Prepared 36 lossless 640x480 source frames; episode indices and PNG pixel equality verified.')


def infer(mode):
    manifest = json.loads((OUT / 'manifest.json').read_text())
    for case in manifest['cases']:
        dest = OUT / f'{mode}_{case["case_id"]}.json'
        if dest.exists():
            raise RuntimeError(f'Refusing to overwrite {dest}')
        content = [{'type': 'text', 'text': PROMPT + '\ncase_id=' + case['case_id'] + '\nCandidate timestamps in seconds: ' + json.dumps(case['times_s'])}]
        images = []
        def add(path, label):
            path = Path(path)
            data = path.read_bytes()
            mime = 'image/png' if path.suffix == '.png' else 'image/jpeg'
            content.append({'type': 'text', 'text': label})
            content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,' + base64.b64encode(data).decode()}})
            images.append({'path': str(path), 'sha256': digest(path), 'label': label, 'bytes': len(data)})
        for cam, path in zip(CAMS, manifest['reference_paths']):
            add(path, f'APPROVED REFERENCE, camera={cam}, Video 1 time=6.0 s')
        if mode == 'sheet':
            add(case['sheet'], 'CANDIDATE: rows head_cam, left_cam, right_cam; columns increasing timestamp; printed times label each cell.')
        else:
            for frame in case['frames']:
                add(frame['path'], f'CANDIDATE camera={frame["camera"]}, time={frame["t_s"]} s, episode frame={frame["episode_frame"]}')
        request = {'model': MODEL, 'messages': [{'role': 'user', 'content': content}], 'temperature': 0, 'max_tokens': 1800, 'chat_template_kwargs': {'enable_thinking': False}}
        encoded = json.dumps(request).encode()
        started = time.perf_counter()
        process = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'Spark', "curl --silent --show-error --fail-with-body --max-time 180 -H 'Content-Type: application/json' --data-binary @- http://172.19.0.3:8000/v1/chat/completions"], input=encoded, capture_output=True, timeout=195)
        record = {'case_id': case['case_id'], 'mode': mode, 'model': MODEL, 'prompt': PROMPT, 'images': images, 'image_count': len(images), 'settings': {k:v for k,v in request.items() if k != 'messages'}, 'request_sha256': hashlib.sha256(encoded).hexdigest(), 'request_bytes': len(encoded), 'wall_s': time.perf_counter()-started, 'exit_code': process.returncode, 'stderr': process.stderr.decode(errors='replace'), 'raw_response': process.stdout.decode(errors='replace')}
        try:
            response = json.loads(record['raw_response'])
            record['response'] = response
            raw = response['choices'][0]['message']['content'].strip()
            if raw.startswith('```'):
                raw = raw.split('\n', 1)[1].rsplit('```', 1)[0].strip()
            record['prediction'] = json.loads(raw)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            record['parse_error'] = str(exc)
        write_new(dest, record)
        print(json.dumps({'path': str(dest), 'wall_s': record['wall_s'], 'exit_code': process.returncode, 'prediction': record.get('prediction'), 'parse_error': record.get('parse_error'), 'usage': record.get('response',{}).get('usage')}, ensure_ascii=False), flush=True)
        if process.returncode or 'prediction' not in record:
            raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'sheet', 'frames'])
    mode = parser.parse_args().mode
    prepare() if mode == 'prepare' else infer(mode)
