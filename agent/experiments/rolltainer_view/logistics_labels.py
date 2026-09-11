"""Destination-aware, observer-only draft labels from cached perception.

Run from any cwd: python logistics_labels.py --out /absolute/new/run
No human annotations are read or changed. Outputs are never training eligible.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
ZONE_NAMES = {'PALLET': '팔레트', 'ROLLTAINER': '롤테이너'}
FPS, STRIDE = 30, 3


def relative_motion(anchor, current, anchor_center, center):
    """2D similarity-compensated mask centroid shift; not metric motion/lift."""
    ids = sorted(set(anchor['inlier_ids']) & set(current['inlier_ids']))
    result = dict(distance_px=None, shared_points=len(ids), fit_inliers=0)
    if len(ids) < 4 or anchor_center is None or center is None:
        return result
    a = np.asarray(anchor['xy'], float)[ids]
    b = np.asarray(current['xy'], float)[ids]
    matrix, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                 ransacReprojThreshold=4)
    if matrix is None or inliers is None:
        return result
    result['fit_inliers'] = int(inliers.sum())
    if inliers.sum() < 4 or inliers.mean() < .5:
        return result
    for points in (a[inliers.ravel().astype(bool)], b[inliers.ravel().astype(bool)]):
        if cv2.contourArea(cv2.convexHull(points.astype(np.float32))) < 1800 or np.ptp(points, axis=0).min() < 45:
            return result
    expected = matrix[:, :2] @ np.asarray(anchor_center) + matrix[:, 2]
    result['distance_px'] = float(np.linalg.norm(np.asarray(center) - expected))
    return result


class DraftObserver:
    def __init__(self, source, destination):
        if source not in ZONE_NAMES or destination not in ZONE_NAMES or source == destination:
            raise ValueError('Expected different PALLET/ROLLTAINER task zones')
        self.source, self.destination = source, destination
        self.target = None
        self.moving = self.placing = False
        self.motion_streak = self.destination_streak = 0
        self.last_frame = None

    def step(self, row):
        if self.last_frame is not None and row['frame'] != self.last_frame + STRIDE:
            self.target = None
            self.moving = self.placing = False
            self.motion_streak = self.destination_streak = 0
        self.last_frame = row['frame']
        zone, held = row['zone'], row['held_id']
        release = row['release']
        phase, reasons = 'UNKNOWN', []
        event = release.get('event')
        zone_check = None
        if event == 'VISUAL_RELEASE_CANDIDATE':
            phase = 'RELEASE'
            zone_check = ('DESTINATION_VIEW_ONLY' if zone == self.destination else
                          'WRONG_ZONE_CANDIDATE' if zone == self.source else 'UNKNOWN')
            reasons = ['visual_separation_not_support_or_task_success']
            self.target = None
            self.moving = self.placing = False
            self.motion_streak = self.destination_streak = 0
        elif held is not None and row.get('target_age') == 0:
            if held != self.target:
                self.target = held
                self.moving = self.placing = False
                self.motion_streak = self.destination_streak = 0
            distance = row.get('relative_motion_px')
            self.motion_streak = self.motion_streak + 1 if distance is not None and distance >= 20 else 0
            self.moving = self.moving or self.motion_streak >= 3
            self.destination_streak = self.destination_streak + 1 if zone == self.destination else 0
            self.placing = self.placing or (self.moving and self.destination_streak >= 5)
            if self.placing:
                phase = 'PLACE' if zone != self.source else 'UNKNOWN'
                reasons = ['zone_only_place_proxy', 'support_and_downward_motion_unverified']
                if zone == 'UNKNOWN':
                    reasons.append('current_zone_unknown_previous_destination_gate_retained')
                elif zone == self.source:
                    reasons.append('source_view_conflicts_with_placing')
            elif self.moving:
                phase = 'TRANSPORT'
                reasons = ['destination_from_task_config_not_observed_arrival',
                           '2d_motion_not_lift_proof']
            else:
                phase = 'GRASP'
                reasons = ['bilateral_visual_geometry_not_physical_grasp',
                           'transport_onset_requires_2d_relative_motion']
                if distance is None:
                    reasons.append('motion_evidence_unavailable')
        elif held is None and release['state'] == 'SEPARATION_PENDING' and release['target'] is not None:
            phase, reasons = 'RELEASE', ['bilateral_separation_pending_not_confirmed']
            self.motion_streak = self.destination_streak = 0
        elif held is None and release['state'] == 'NO_ACTIVE_TARGET' and zone == self.source:
            phase, reasons = 'APPROACH', ['source_view_without_held_target_approach_proxy']
            self.target = None
            self.moving = self.placing = False
            self.motion_streak = self.destination_streak = 0
        else:
            reasons = ['missing_stale_or_ambiguous_target_not_release']
            self.motion_streak = self.destination_streak = 0
        label = {'UNKNOWN': '판별 보류', 'APPROACH': '접근', 'GRASP': '파지',
                 'TRANSPORT': f'{ZONE_NAMES[self.destination]}로 이송',
                 'PLACE': '내려놓기', 'RELEASE': '릴리즈'}[phase]
        return dict(**row, phase=phase, label=label, source_zone=self.source,
                    destination_zone=self.destination, event=event,
                    release_zone_check=zone_check, review_reasons=reasons,
                    review_status='UNREVIEWED', training_eligible=False,
                    authority='NONE', task_done=False)


def label_samples(rows, episode_length, source='PALLET', destination='ROLLTAINER'):
    observer = DraftObserver(source, destination)
    samples, segments, unobserved = [], [], []
    cursor = 0
    for row in rows:
        frame = row['frame']
        if not 0 <= frame < episode_length:
            continue
        if frame < cursor:
            raise ValueError('Input frames must be ordered, unique and nonoverlapping')
        gap = frame > cursor
        if gap:
            unobserved.append([cursor, frame])
        sample = observer.step(row)
        samples.append(sample)
        end = min(frame + STRIDE, episode_length)
        key = (sample['phase'], sample['destination_zone'], sample['held_id'])
        previous_key = None if not segments else tuple(segments[-1][k] for k in ['phase', 'destination_zone', 'held_id'])
        if gap or key != previous_key:
            segments.append(dict(start_frame=frame, end_frame_exclusive=end,
                                 start_seconds=frame / FPS, end_seconds_exclusive=end / FPS,
                                 phase=sample['phase'], label=sample['label'],
                                 held_id=sample['held_id'], destination_zone=destination,
                                 review_status='UNREVIEWED', training_eligible=False,
                                 boundary_kind='heuristic_candidate_not_ground_truth',
                                 review_reasons=sample['review_reasons'].copy()))
        else:
            segment = segments[-1]
            segment['end_frame_exclusive'] = end
            segment['end_seconds_exclusive'] = end / FPS
            segment['review_reasons'] = sorted(set(segment['review_reasons'] + sample['review_reasons']))
        cursor = end
    if cursor < episode_length:
        unobserved.append([cursor, episode_length])
    return dict(schema='logistics_draft_v1', task=dict(source_zone=source, destination_zone=destination),
                episode_index=0, episode_length=episode_length, source_fps=FPS,
                analysis_stride_frames=STRIDE, analysis_hz=10,
                interval_semantics='[start,end); zero-order sample bins, not 30Hz observations',
                review_status='UNREVIEWED', training_eligible=False, authority='NONE', task_done=False,
                unobserved_spans=unobserved, samples=samples, segments=segments,
                rules=dict(transport_displacement_px=20, transport_consecutive_samples=3,
                           place_destination_consecutive_samples=5,
                           motion_model='2D similarity RANSAC 4px, >=4 shared fit inliers, ratio >=0.5, hull >=1800px2 and spans >=45px'),
                limitations=['Drafts on one previously inspected clip, not validated accuracy.',
                             'Task destination is configured, never inferred from current view.',
                             'Place onset is a destination-view proxy, not observed contact or lowering.',
                             '2D centroid residual can contain parallax, deformation and mask noise.',
                             'Release does not prove shelf support, correct shelf, stability, or success.'])


def create_output(path):
    path.mkdir(parents=True, exist_ok=False)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New directory; refuses existing runs')
    parser.add_argument('--destination', choices=list(ZONE_NAMES), default='ROLLTAINER')
    args = parser.parse_args()
    out = args.out.resolve()
    create_output(out)
    source = 'PALLET' if args.destination == 'ROLLTAINER' else 'ROLLTAINER'
    zone_path = ROOT / 'zone_dense_reference_v1/report.json'
    grasp_path = ROOT / 'byte_band_release_v1/report.json'
    zone_report = json.loads(zone_path.read_text())
    grasp = {r['frame']: r for r in json.loads(grasp_path.read_text())['frames']}
    rows, mask_paths = [], []
    anchor_bank = anchor_center = anchor_target = None
    for z in zone_report['frames']:
        g = grasp.get(z['frame'])
        if g is None:
            raise ValueError(f'Missing grasp observation at frame {z["frame"]}')
        path = ROOT / 'byte_band_point_masks_v1' / f'{z["frame"]:05d}.npz'
        mask_paths.append(path)
        with np.load(path) as data:
            mask = data['held']
            center = np.argwhere(mask)[:, ::-1].mean(axis=0) if mask.any() else None
        motion = dict(distance_px=None, shared_points=0, fit_inliers=0)
        held = g['held_id']
        if held is not None and g['target_age'] == 0:
            banks = [b for b in z['banks'] if b['zone'] == source]
            bank = max(banks, key=lambda b: len(b['inlier_ids']))
            if held != anchor_target:
                anchor_target, anchor_bank, anchor_center = held, bank, center
            current = next(b for b in banks if b['reference_frame'] == anchor_bank['reference_frame'])
            motion = relative_motion(anchor_bank, current, anchor_center, center)
        if g['release'].get('event') or g['release']['state'] == 'NO_ACTIVE_TARGET':
            anchor_target = anchor_bank = anchor_center = None
        rows.append(dict(frame=z['frame'], seconds=z['seconds'], zone=z['zone'],
                         zone_scores=z['scores'], held_id=held, target_age=g['target_age'],
                         release=g['release'], relative_motion_px=motion['distance_px'],
                         motion_evidence=motion))
    # This saved probe covers episode 0 only; never consume frame 1771+ as episode 0.
    report = label_samples(rows, episode_length=1771, source=source, destination=args.destination)
    (out / 'draft_labels.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (out / 'draft_segments.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        fields = list(report['segments'][0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for segment in report['segments']:
            writer.writerow({**segment, 'review_reasons': ';'.join(segment['review_reasons'])})
    # Freeze the accepted perception artifacts and code, not unrelated worktree edits.
    snapshot = out / 'baseline_snapshot'
    files = [zone_path, grasp_path, Path(__file__), Path(__file__).with_name('test_logistics_labels.py')]
    files += [ROOT / name for name in ['zone_dense_reference_probe.py', 'zone_dense_points.py',
              'zone_reference_probe.py', 'grasp_band.py', 'tracked_grasp_replay.py',
              'test_grasp_band.py', 'test_zone_dense_points.py', 'test_zone_reference.py',
              'zone_reference_multi_v1/report.json']]
    files += [ROOT / 'zone_dense_reference_v1' / name for name in
              ['initialization.json', 'references.jpg', 'reference_00000.jpg',
               'reference_00655.jpg', 'reference_00775.jpg', 'dense_preview.mp4']]
    manifest_files = []
    for path in files + mask_paths:
        relative = path.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest_files.append(dict(path=str(relative), sha256=sha256(target), bytes=target.stat().st_size))
    video = ROOT / 'umi_dataset/videos/observation.images.head_cam/chunk-000/file-000.mp4'
    manifest = dict(baseline='zone_dense_reference_v1', files=manifest_files,
                    checkpoint_sha256=zone_report['checkpoint_sha256'],
                    video=dict(path=str(video), sha256=sha256(video)),
                    source_zone=source, destination_zone=args.destination,
                    baseline_notes='70 queries per reference; 3 references; geometry >=3 and >=10%; reference gate >=10.',
                    external_assets_not_copied=['model checkpoints', 'raw source video', 'vendor repositories'],
                    snapshot_scope='Exact cached labeling inputs and selected perception source/output; not a self-contained model installation.',
                    no_human_annotations_modified=True)
    (out / 'baseline_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    render_preview(video, out, report)
    print(json.dumps(dict(out=str(out), samples=len(report['samples']),
                          segments=[{k:s[k] for k in ['start_seconds', 'end_seconds_exclusive', 'label']}
                                    for s in report['segments']]), ensure_ascii=False, indent=2))


def render_preview(video, out, report):
    from PIL import Image, ImageDraw, ImageFont
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 16)
    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(out / 'labels_raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 600))
    if not cap.isOpened() or not writer.isOpened():
        raise RuntimeError('Could not open preview video')
    previous_phase = None
    for row in report['samples']:
        cap.set(cv2.CAP_PROP_POS_FRAMES, row['frame'])
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f'Could not read source frame {row["frame"]}')
        with np.load(out / 'baseline_snapshot/byte_band_point_masks_v1' / f'{row["frame"]:05d}.npz') as data:
            for mask, color in [(data['hands'], (230, 80, 200)), (data['held'], (70, 220, 70))]:
                bgr[mask] = (.65 * bgr[mask] + .35 * np.array(color)).astype(np.uint8)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(bgr, contours, -1, color, 1)
        canvas = Image.new('RGB', (640, 600), (15, 20, 28))
        canvas.paste(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), (0, 120))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 5), f'{row["seconds"]:.2f}s  |  {row["label"]} [검수 전 후보]', font=font, fill=(255, 220, 100))
        draw.text((10, 38), f'현재 구역: {row["zone"]}  /  이송 목적지: {ZONE_NAMES[row["destination_zone"]]}', font=small, fill='white')
        motion = row['relative_motion_px']
        motion_text = '-' if motion is None else f'{motion:.1f}px'
        draw.text((10, 63), f'박스 ID: {row["held_id"]}  /  배경 보정 상대 이동: {motion_text}', font=small, fill='white')
        draw.text((10, 88), 'UNREVIEWED · 물리적 성공 미판정 · 내려놓기 경계는 구역 기반 후보', font=small, fill=(210, 170, 170))
        rendered = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        writer.write(rendered)
        if row['phase'] != previous_phase or row['event']:
            cv2.imwrite(str(out / f'label_{row["frame"]:05d}.jpg'), rendered)
        previous_phase = row['phase']
    cap.release()
    writer.release()
    subprocess.run(['ffmpeg', '-v', 'error', '-n', '-i', str(out / 'labels_raw.mp4'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(out / 'labels_preview.mp4')], check=True)


if __name__ == '__main__':
    main()
