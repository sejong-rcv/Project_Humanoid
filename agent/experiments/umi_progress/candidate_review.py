"""Mine frozen PROGRESSOR scores and render short offline review candidates.

Candidate selection is not a frame label. No models, weights or scores change.
User-facing video numbers start at 1; dataset episode indices start at 0.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / 'candidate_review_v1'
CAMS = ['head_cam', 'left_cam', 'right_cam']


def camera_seeds(times, scores, threshold, smooth=5, distance=20, prominence=.06):
    values = pd.Series(scores).rolling(smooth, center=True, min_periods=1).median().to_numpy()
    indices, _ = find_peaks(values, height=threshold, distance=distance, prominence=prominence)
    indices = list(indices)
    for i, region in [(0, values[:min(6,len(values))]),
                      (len(values)-1, values[max(0,len(values)-6):])]:
        if values[i] >= threshold and values[i] >= max(region):
            if all(abs(i-j) >= distance for j in indices):
                indices.append(i)
    return [{'t_s':float(times[i]), 'smoothed_mu':float(values[i]),
             'raw_mu':float(scores[i]), 'threshold':float(threshold)} for i in sorted(set(indices))]


def merge_seeds(seeds, durations, merge_s=2., before_s=2.5, after_s=1.5):
    groups = []
    for seed in sorted(seeds, key=lambda s:(s['episode'],s['t_s'],s['camera'])):
        if not groups or groups[-1]['episode'] != seed['episode'] or seed['t_s']-groups[-1]['triggers'][0]['t_s'] > merge_s:
            groups.append({'episode':seed['episode'],'triggers':[]})
        groups[-1]['triggers'].append(seed)
    for group in groups:
        group['start_s'] = round(max(0., min(x['t_s'] for x in group['triggers'])-before_s), 3)
        group['end_s'] = round(min(durations[group['episode']], max(x['t_s'] for x in group['triggers'])+after_s), 3)
    return groups


def unseen_intervals(intervals, duration):
    unseen, cursor = [], 0.
    for start,end in sorted(intervals):
        if start > cursor:
            unseen.append((cursor,start))
        cursor = max(cursor,end)
    if cursor < duration:
        unseen.append((cursor,duration))
    return unseen


def render(group, meta, scores, refs):
    name = group['id']
    ep = group['episode']
    start = round(group['start_s']*30)
    end = min(int(meta.length), round(group['end_s']*30))
    caps = {}
    for cam in CAMS:
        cap = cv2.VideoCapture(str(ROOT/f'data/videos/observation.images.{cam}/chunk-000/file-000.mp4'))
        offset = round(meta[f'videos/observation.images.{cam}/from_timestamp']*30)
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,offset+start)
        caps[cam] = cap
    sheet_indices = np.array([round(t*30) for t in group['requested_sheet_times_s']],dtype=int) if 'requested_sheet_times_s' in group else np.linspace(start, end-1, 5).round().astype(int)
    assert all(start <= f < end for f in sheet_indices)
    sheet = np.full((3*244,len(sheet_indices)*288,3),245,dtype=np.uint8)
    group['sheet_times_s'] = [round(int(f)/30,3) for f in sheet_indices]
    path = OUT/f'{name}.mp4'
    proc = subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y',
                             '-f','rawvideo','-pix_fmt','bgr24','-s','960x600','-r','10',
                             '-i','-','-an','-c:v','libx264','-preset','fast','-crf','23',
                             '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    count = 0
    for frame in range(start,end):
        frames = {}
        for cam,cap in caps.items():
            ok,bgr = cap.read()
            assert ok,(ep,cam,frame)
            frames[cam] = bgr
        for col in np.flatnonzero(sheet_indices == frame):
            for ci,cam in enumerate(CAMS):
                x,y = int(col)*288, ci*244
                sheet[y+24:y+240,x:x+288] = cv2.resize(frames[cam],(288,216))
                cv2.putText(sheet,f'{name} {cam} {frame/30:.2f}s',(x+3,y+17),cv2.FONT_HERSHEY_SIMPLEX,.39,(20,20,20),1)
        if (frame-start)%3:
            continue
        canvas = np.full((600,960,3),245,dtype=np.uint8)
        nearest_score = min((int(meta.length)-1)//3*3, round(frame/3)*3)
        for ci,cam in enumerate(CAMS):
            row = scores.loc[(ep,cam,nearest_score)]
            canvas[50:290,ci*320:(ci+1)*320] = cv2.resize(frames[cam],(320,240))
            canvas[355:595,ci*320:(ci+1)*320] = cv2.resize(refs[cam],(320,240))
            cv2.putText(canvas,cam,(ci*320+8,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1)
            cv2.putText(canvas,f'raw mu={row.mu:.3f}',(ci*320+8,312),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1)
        cv2.putText(canvas,f'{name} t={frame/30:.2f}s | lower: Video 1 / 6s reference | REVIEW ONLY',(10,341),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1)
        proc.stdin.write(canvas.tobytes())
        count += 1
    proc.stdin.close()
    assert proc.wait() == 0
    for cap in caps.values():
        cap.release()
    cv2.imwrite(str(OUT/f'{name}.jpg'),sheet)
    verify = cv2.VideoCapture(str(path))
    decoded = 0
    while verify.read()[0]:
        decoded += 1
    verify.release()
    assert decoded == count and count > 0,(name,decoded,count)
    group.update({'clip':f'{name}.mp4','contact_sheet':f'{name}.jpg','verified_frames':count,
                  'review_status':'PENDING_ASSISTANT_REVIEW', 'user_verified':False,
                  'training_eligible':False})


def main():
    OUT.mkdir(exist_ok=True)
    source = ROOT/'outputs/progress.csv'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    df = pd.read_csv(source)
    meta = pd.read_parquet(ROOT/'data/meta/episodes/chunk-000/file-000.parquet')
    durations = {int(row.episode_index):int(row.length)/30 for _,row in meta.iterrows()}
    thresholds = {cam:float(df[df.camera==cam].mu.quantile(.75)) for cam in CAMS}
    seeds=[]
    for (ep,cam),part in df.groupby(['episode','camera']):
        for seed in camera_seeds(part.t_s.to_list(),part.mu.to_list(),thresholds[cam]):
            seeds.append({'episode':int(ep),'camera':cam,**seed})
    groups = merge_seeds(seeds,durations)
    counts={ep:0 for ep in durations}
    refs={cam:cv2.imread(str(ROOT/f'outputs/reference_{cam}.jpg')) for cam in CAMS}
    scores=df.set_index(['episode','camera','frame'])
    for group in groups:
        ep = group['episode']
        counts[ep] += 1
        group['id'] = f'V{ep+1:02d}-C{counts[ep]:02d}'
        group['video_number'] = ep+1
        render(group,meta[meta.episode_index==ep].iloc[0],scores,refs)
        print(group['id'],group['start_s'],group['end_s'],[(s['camera'],s['t_s']) for s in group['triggers']],flush=True)
    coverage=[]
    for ep,duration in durations.items():
        intervals=[(g['start_s'],g['end_s']) for g in groups if g['episode']==ep]
        unseen=unseen_intervals(intervals,duration)
        coverage.append({'episode':ep,'video_number':ep+1,'duration_s':duration,
                         'candidate_coverage_s':duration-sum(b-a for a,b in unseen),
                         'outside_candidate_windows': [{'start_s':a,'end_s':b,'label':'UNREVIEWED'} for a,b in unseen]})
    result={'source':str(source),'source_sha256':digest,
            'baseline':'original fixed video-1 initial and 6s goal; local-initial ablation NOT mixed in',
            'selection':{'per_camera_global_quantile':.75,'thresholds':thresholds,'centered_median_samples':5,
                         'peak_min_distance_s':2.,'peak_min_prominence':.06,'merge_span_s':2.,'context_before_s':2.5,'context_after_s':1.5,
                         'purpose':'offline candidate mining, not a causal stop rule or confidence threshold'},
            'coverage':coverage,'candidates':groups,
            'limitations':['Scores select candidates only; no negative labels from unselected frames',
                           'Sparse visual review is provisional; user audits full recordings for missed candidates',
                           'All new labels require user verification before training; no physical-stop labels or actuation']}
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
    (OUT/'candidates.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print('candidates',len(groups),'coverage',coverage,flush=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--details',action='store_true')
    args=parser.parse_args()
    if args.details:
        requests=json.loads((ROOT/'detail_requests.json').read_text())
        meta=pd.read_parquet(ROOT/'data/meta/episodes/chunk-000/file-000.parquet')
        scores=pd.read_csv(ROOT/'outputs/progress.csv').set_index(['episode','camera','frame'])
        refs={cam:cv2.imread(str(ROOT/f'outputs/reference_{cam}.jpg')) for cam in CAMS}
        for group in requests:
            render(group,meta[meta.episode_index==group['episode']].iloc[0],scores,refs)
            print(group['id'],'detail rendered',flush=True)
        (OUT/'detail_evidence.json').write_text(json.dumps(requests,indent=2))
    else:
        main()
