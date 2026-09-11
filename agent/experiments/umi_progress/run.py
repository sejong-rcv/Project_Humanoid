"""Frozen PROGRESSOR inference on camera-only LeRobot v3 recordings.

Reference episode 0 is exploratory/retrospective. Later episodes reuse its
fixed anchors. No stop labels, progress calibration, or actuation are implied.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'upstream'))
from reward_model import Model

CAMS = ['head_cam', 'left_cam', 'right_cam']
PREPROCESS = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406],[.229,.224,.225]),
])

def video_path(cam):
    return ROOT/f'data/videos/observation.images.{cam}/chunk-000/file-000.mp4'

def read_at(cam, frame):
    cap = cv2.VideoCapture(str(video_path(cam)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError((cam,frame))
    return image

def tensor(bgr, device):
    return PREPROCESS(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)

def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()

def head(model, initial, current, goal):
    feature = torch.cat([initial,current,goal],dim=-1)*16
    pred = model.proj(feature)
    mu = model.fc_mu(pred)
    scale = torch.log(1+torch.exp(.693*model.fc_log_var(pred)))/.693
    reward = mu - .4*(torch.log(scale)+.5*np.log(2*np.pi*np.e))
    return mu, scale, reward

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--goal-time',type=float,default=6.0)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = parser.parse_args()
    out = ROOT/'outputs'
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = Model().to(args.device).eval()
    checkpoint = torch.load(ROOT/'weights/PROGRESSOR_EPIC_KITCHENS_pretrained_weight.pth',map_location='cpu',weights_only=True)
    match = model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    episodes = pd.read_parquet(ROOT/'data/meta/episodes/chunk-000/file-000.parquet')
    records, checks = [], []
    refs = {}
    sensitivity = []
    with torch.inference_mode():
        for cam in CAMS:
            init_image, goal_image = read_at(cam,0),read_at(cam,round(args.goal_time*30))
            cv2.imwrite(str(out/f'reference_{cam}.jpg'),goal_image)
            init, goal = tensor(init_image,args.device),tensor(goal_image,args.device)
            fi,fg = F.normalize(model.model(init),dim=-1),F.normalize(model.model(goal),dim=-1)
            # Check that cached-feature inference exactly reproduces official forward.
            full = model([init,goal,goal])
            mu,scale,_ = head(model,fi,fg,fg)
            torch.testing.assert_close(mu,full.mean,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(scale,full.stddev,rtol=1e-5,atol=1e-6)
            checks.append({'camera':cam,'cached_official_parity':'passed'})
            for _ in range(10):
                head(model,fi,F.normalize(model.model(init),dim=-1),fg)
            alternate_goals = {t:F.normalize(model.model(tensor(read_at(cam,round(t*30)),args.device)),dim=-1) for t in [5.5,6.,6.5,7.]}
            refs[cam] = goal_image
            cap = cv2.VideoCapture(str(video_path(cam)))
            global_index = 0
            for _, ep in episodes.iterrows():
                count = int(ep.length)
                expected_offset = round(ep[f'videos/observation.images.{cam}/from_timestamp']*30)
                assert global_index == expected_offset
                for frame in range(count):
                    started = time.perf_counter()
                    ok, bgr = cap.read()
                    if not ok:
                        raise RuntimeError((cam,global_index))
                    global_index += 1
                    if frame % 3:
                        continue
                    im = tensor(bgr,args.device)
                    sync(args.device)
                    network_started = time.perf_counter()
                    current = F.normalize(model.model(im),dim=-1)
                    mu,scale,reward = head(model,fi,current,fg)
                    values = [x.item() for x in (mu,scale,reward)]
                    sync(args.device)
                    ended = time.perf_counter()
                    records.append({'episode':int(ep.episode_index),'camera':cam,'frame':frame,'t_s':frame/30,
                        'mu':values[0],'std':values[1],'reward_alpha_0_4':values[2],
                        'model_ms':1000*(ended-network_started),'decode_preprocess_model_ms':1000*(ended-started)})
                    if int(ep.episode_index)==0 and frame<=300:
                        for t, feature in alternate_goals.items():
                            m,s,_ = head(model,fi,current,feature)
                            sensitivity.append({'camera':cam,'t_s':frame/30,'goal_t_s':t,'mu':m.item(),'std':s.item()})
                print(f'{cam} episode {int(ep.episode_index)} done',flush=True)
            cap.release()
    df = pd.DataFrame(records)
    assert np.isfinite(df.select_dtypes('number')).all().all()
    expected = sum((int(ep.length)+2)//3 for _,ep in episodes.iterrows())*len(CAMS)
    assert len(df)==expected,(len(df),expected)
    df.to_csv(out/'progress.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'reference_sensitivity.csv',index=False)
    summaries=[]
    fig,axes=plt.subplots(3,1,figsize=(13,10),layout='constrained')
    for episode,ax in enumerate(axes):
        for cam in CAMS:
            part=df[(df.episode==episode)&(df.camera==cam)]
            line,=ax.plot(part.t_s,part.mu,label=cam,linewidth=1.2)
            ax.fill_between(part.t_s,part.mu-part['std'],part.mu+part['std'],color=line.get_color(),alpha=.1)
            peak=part.loc[part.mu.idxmax()]
            summaries.append({'episode':episode,'camera':cam,'n':len(part), 'mu_min':float(part.mu.min()),'mu_max':float(part.mu.max()),'peak_t_s':float(peak.t_s), 'model_p50_ms':float(part.model_ms.median()),'model_p95_ms':float(part.model_ms.quantile(.95)), 'local_pipeline_p95_ms':float(part.decode_preprocess_model_ms.quantile(.95))})
        ax.set(title=f'Episode {episode}: fixed episode-0 initial and {args.goal_time:.1f}s reference',xlabel='Episode time (s)',ylabel='Raw predicted progress (mu)')
        ax.axhline(1,color='gray',ls=':',lw=.8)
        ax.legend(loc='upper right')
        ax.grid(alpha=.2)
    fig.suptitle('Frozen PROGRESSOR EPIC-KITCHENS | no fine-tuning | 10 Hz per camera\nShading: model +/-1 std (not calibrated confidence); no stop ground truth',fontsize=12)
    fig.savefig(out/'progress.png',dpi=150)
    plt.close(fig)
    sdf=pd.DataFrame(sensitivity)
    fig,axes=plt.subplots(3,1,figsize=(12,9),layout='constrained')
    for cam,ax in zip(CAMS,axes):
        for goal_t,part in sdf[sdf.camera==cam].groupby('goal_t_s'):
            ax.plot(part.t_s,part.mu,label=f'reference {goal_t:.1f}s')
        ax.set(title=cam,xlabel='Episode 0 time (s)',ylabel='Raw progress (mu)')
        ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('Reference sensitivity: manually selected candidates, not validated pre-grasp targets')
    fig.savefig(out/'reference_sensitivity.png',dpi=150)
    plt.close(fig)
    # Three-view replay with unmodified raw model values, at sampled 10 Hz.
    caps={cam:cv2.VideoCapture(str(video_path(cam))) for cam in CAMS}
    writer=cv2.VideoWriter(str(out/'episode_000_progress.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(960,600))
    if not writer.isOpened():
        raise RuntimeError('Cannot open output video')
    ep0=df[df.episode==0].set_index(['camera','frame'])
    for frame in range(int(episodes.iloc[0].length)):
        frames={cam:cap.read() for cam,cap in caps.items()}
        if frame%3:
            continue
        canvas=np.full((600,960,3),245,dtype=np.uint8)
        for i,cam in enumerate(CAMS):
            ok,bgr=frames[cam]
            if not ok: raise RuntimeError('Decode failed during rendering')
            row=ep0.loc[(cam,frame)]
            canvas[50:290,i*320:(i+1)*320]=cv2.resize(bgr,(320,240))
            canvas[355:595,i*320:(i+1)*320]=cv2.resize(refs[cam],(320,240))
            cv2.putText(canvas,cam,(i*320+8,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1)
            cv2.putText(canvas,f'mu={row.mu:.3f} std={row["std"]:.3f}',(i*320+8,315),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1)
        cv2.putText(canvas,f't={frame/30:.1f}s | lower: ep0 {args.goal_time:.1f}s goal candidate | NOT a stop decision',(10,344),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1)
        writer.write(canvas)
    writer.release()
    for cap in caps.values():cap.release()
    summary={'model':'PROGRESSOR EPIC-KITCHENS','epoch':checkpoint['epoch'],'strict_load':str(match), 'device':torch.cuda.get_device_name() if args.device=='cuda' else 'cpu', 'torch':torch.__version__, 'goal_episode':0,'goal_t_s':args.goal_time,'goal_status':'manual visual candidate; retrospective on ep0; fixed on ep1/2', 'sampling_hz':10,'rows':len(df),'checks':checks,'metrics':summaries,'limitations':['No marker/reference registration or stop event labels in dataset','Episode contains repeated approach/lift/return cycles','No fine tuning or accuracy validation','Timing excludes live capture/transport/queue; cameras processed sequentially, not synchronized live inference','Dataset timestamps do not establish physical inter-camera synchronization','Uncertainty is uncalibrated; progress is raw/unclipped']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    main()
