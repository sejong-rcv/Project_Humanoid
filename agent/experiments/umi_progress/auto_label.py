"""HF LeRobot v3 RGB -> frozen progress candidates -> advisory Spark drafts.

No dataset code execution, remote writes, training, or robot interfaces.
All reference anchors come from the original approved dataset, never a new 6s frame.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parent
CAMS=('head_cam','left_cam','right_cam')
MODEL='Intel/Qwen3.5-122B-A10B-int4-AutoRound'


def utc_now():return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def parse_repo(value):
    if not isinstance(value,str):raise ValueError('HF 데이터셋 URL 또는 owner/name이 필요합니다.')
    value=value.strip()
    if value.startswith('https://'):
        url=urlsplit(value)
        if url.netloc!='huggingface.co' or url.query or url.fragment or not url.path.startswith('/datasets/'):
            raise ValueError('huggingface.co/datasets/owner/name 주소만 지원합니다.')
        value=url.path[len('/datasets/'):].rstrip('/')
    parts=value.split('/')
    if len(parts)!=2 or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',p) or '..' in p for p in parts):
        raise ValueError('데이터셋 이름은 owner/name 형식이어야 합니다.')
    return value


def episode_record(row):
    ep=int(row['episode_index']); count=int(row['length'])
    if ep<0 or count<2:raise ValueError('에피소드 번호 또는 길이가 잘못됐습니다.')
    cameras={}
    for cam in CAMS:
        prefix=f'videos/observation.images.{cam}'
        chunk=int(row[prefix+'/chunk_index']); file=int(row[prefix+'/file_index'])
        start=float(row[prefix+'/from_timestamp']); end=float(row[prefix+'/to_timestamp'])
        if min(chunk,file,start)<0 or not math.isfinite(start+end) or abs((end-start)*30-count)>.51:
            raise ValueError(f'{ep}/{cam}: 영상 시간과 에피소드 길이가 일치하지 않습니다.')
        cameras[cam]={'path':f'{prefix}/chunk-{chunk:03d}/file-{file:03d}.mp4','offset':round(start*30)}
    return {'episode':ep,'number':ep+1,'frames':count,'fps':30,'duration_s':count/30,'last_time_s':(count-1)/30,'cameras':cameras}


def validate_draft(pred,times):
    states=pred.get('per_time',[]); allowed={'READY','NOT_YET','OTHER_PHASE','UNKNOWN'}
    if pred.get('decision') not in allowed or len(states)!=len(times):raise ValueError('모델 판정 또는 시점 수 불일치')
    for row,t in zip(states,times):
        if type(row.get('t_s')) not in [int,float] or not math.isfinite(row['t_s']) or abs(row['t_s']-t)>.011 or row.get('state') not in allowed:
            raise ValueError('모델이 제시한 시각/상태가 입력과 다릅니다.')
    ready=next((i for i,r in enumerate(states) if r['state']=='READY'),None)
    bracket=times[ready-1:ready+1] if ready is not None and ready>0 and states[ready-1]['state']=='NOT_YET' else None
    warnings=[]
    if pred.get('boundary_interval_s')!=bracket:warnings.append('모델 종료 구간과 시점별 상태가 불일치합니다. 원본 구간은 채택하지 않았습니다.')
    if ready==0:warnings.append('첫 샘플부터 완료 판정: 실제 접근 종료 경계는 관찰되지 않았습니다.')
    return {'decision':pred['decision'],'per_time':states,'suggested_interval_s':bracket,
            'reason':str(pred.get('reason','')),'limitations':str(pred.get('limitations','')),
            'model_boundary_interval_s':pred.get('boundary_interval_s'),'warnings':warnings,
            'review_status':'UNREVIEWED','user_verified':False,'training_eligible':False}


class Pipeline:
    def __init__(self,path):
        self.path=Path(path); self.job=json.loads((self.path/'job.json').read_text())
        self.data=self.path/'data'; self.key=self.job['id']

    def status(self,stage,message,**fields):
        self.job.update(status='RUNNING',stage=stage,message=message,updated_at=utc_now(),worker_pid=os.getpid(),**fields)
        atomic_json(self.path/'job.json',self.job)
        print(stage,message,flush=True)

    def download(self):
        from huggingface_hub import HfApi,snapshot_download
        self.status('DOWNLOAD','HF 버전 확인 및 RGB 영상·메타데이터 다운로드')
        repo=parse_repo(self.job['repo_id'])
        if not self.job.get('revision'):
            self.job['revision']=HfApi(token=False).dataset_info(repo).sha
            atomic_json(self.path/'job.json',self.job)
        revision=self.job['revision']
        if not re.fullmatch(r'[a-f0-9]{40}',revision):raise ValueError('고정된 HF commit SHA가 필요합니다.')
        if not (self.path/'download_complete.json').exists():
            snapshot_download(repo,repo_type='dataset',revision=revision,token=False,local_dir=self.data,
                cache_dir=self.path/'hf_cache',allow_patterns=['meta/info.json','meta/episodes/**/*.parquet',*[f'videos/observation.images.{cam}/**/*.mp4' for cam in CAMS]],max_workers=3)
            files=[p for p in self.data.rglob('*') if p.is_file() and '.cache' not in p.parts]
            atomic_json(self.path/'download_complete.json',{'repo_id':repo,'revision':revision,'files':[{'path':str(p.relative_to(self.data)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]})

    def metadata(self):
        import cv2
        import pandas as pd
        info=json.loads((self.data/'meta/info.json').read_text())
        if info.get('codebase_version')!='v3.0' or info.get('fps')!=30:
            raise ValueError('이번 버전은 LeRobot v3.0 / 30 FPS RGB 데이터만 지원합니다.')
        for cam in CAMS:
            feature=info.get('features',{}).get('observation.images.'+cam,{})
            if feature.get('dtype')!='video' or feature.get('shape')!=[480,640,3]:
                raise ValueError(f'{cam}: 640×480 RGB video가 필요합니다.')
        files=sorted((self.data/'meta/episodes').glob('chunk-*/file-*.parquet'))
        if not files:raise ValueError('에피소드 메타데이터가 없습니다.')
        df=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True).sort_values('episode_index')
        self.episodes=[episode_record(row) for _,row in df.iterrows()]
        if len({e['episode'] for e in self.episodes})!=len(self.episodes) or len(self.episodes)!=info.get('total_episodes'):
            raise ValueError('에피소드 중복 또는 누락')
        for ep in self.episodes:
            for cam,source in ep['cameras'].items():
                path=self.data/source['path']; cap=cv2.VideoCapture(str(path))
                valid=cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-30)<.01 and cap.get(cv2.CAP_PROP_FRAME_COUNT)>=source['offset']+ep['frames']
                cap.release()
                if not valid:raise ValueError(f'{ep["number"]}/{cam}: 영상 프레임 수 또는 FPS 검증 실패')
        atomic_json(self.path/'episodes.json',self.episodes)

    def anchors(self):
        import cv2
        from run import read_at
        dest=self.path/'reference'; dest.mkdir(exist_ok=True)
        for cam in CAMS:
            for kind,frame in [('initial',0),('goal',180)]:
                path=dest/f'{kind}_{cam}.png'
                if not path.exists():
                    assert cv2.imwrite(str(path),read_at(cam,frame))
        origin=json.loads((ROOT/'provenance.json').read_text())
        atomic_json(self.path/'reference.json',{'dataset':origin['dataset'],'revision':origin['dataset_revision'],'initial_frame':0,'goal_frame':180,'fps':30,'user_approved_goal':True,
                    'files':{p.name:sha(p) for p in dest.glob('*.png')}})

    def scores(self):
        import cv2
        import pandas as pd
        import torch
        import torch.nn.functional as F
        from run import Model,tensor,head
        path=self.path/'progress.csv'
        if path.exists():return pd.read_csv(path)
        device='cuda' if torch.cuda.is_available() else 'cpu'
        self.status('PROGRESSOR',f'고정된 PROGRESSOR로 후보 점수 계산 ({device})')
        torch.set_num_threads(4); torch.manual_seed(0)
        model=Model().to(device).eval()
        weight=ROOT/'weights/PROGRESSOR_EPIC_KITCHENS_pretrained_weight.pth'
        checkpoint=torch.load(weight,map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        records=[]
        with torch.inference_mode():
            for cam in CAMS:
                fi=F.normalize(model.model(tensor(cv2.imread(str(self.path/f'reference/initial_{cam}.png')),device)),dim=-1)
                fg=F.normalize(model.model(tensor(cv2.imread(str(self.path/f'reference/goal_{cam}.png')),device)),dim=-1)
                for ep in self.episodes:
                    self.status('PROGRESSOR',f'{ep["number"]}번째 영상 / {cam} 점수 계산')
                    source=ep['cameras'][cam]; cap=cv2.VideoCapture(str(self.data/source['path']))
                    cap.set(cv2.CAP_PROP_POS_FRAMES,source['offset'])
                    for frame in range(ep['frames']):
                        ok,bgr=cap.read()
                        if not ok:raise ValueError('영상 디코딩 중 프레임 누락')
                        if frame%3:continue
                        current=F.normalize(model.model(tensor(bgr,device)),dim=-1)
                        mu,scale,_=head(model,fi,current,fg)
                        records.append({'episode':ep['episode'],'camera':cam,'frame':frame,'t_s':frame/30,'mu':float(mu.item()),'std':float(scale.item())})
                    cap.release()
        del model
        if device=='cuda':torch.cuda.empty_cache()
        df=pd.DataFrame(records); temp=path.with_suffix('.tmp'); df.to_csv(temp,index=False); temp.replace(path)
        atomic_json(self.path/'progress_provenance.json',{'weights_sha256':sha(weight),'source_reference':str(self.path/'reference.json'),'sampling_hz':10,'scores_sha256':sha(path),'model_training':False})
        return df

    def media(self):
        self.status('MEDIA','검수용 전체 영상 준비')
        dest=self.path/'media'; dest.mkdir(exist_ok=True); videos=[]
        for ep in self.episodes:
            path=dest/f'video-{ep["number"]}.mp4'
            if not path.exists():
                command=['ffmpeg','-hide_banner','-loglevel','error','-y']; filters=[]
                for i,cam in enumerate(CAMS):
                    source=ep['cameras'][cam]; command+=['-i',str(self.data/source['path'])]
                    filters.append(f'[{i}:v]trim=start_frame={source["offset"]}:end_frame={source["offset"]+ep["frames"]},setpts=PTS-STARTPTS,scale=480:360[v{i}]')
                filters.append('[v0][v1][v2]hstack=inputs=3[out]')
                temp=path.with_name(path.stem+'.partial.mp4')
                subprocess.run(command+['-filter_complex',';'.join(filters),'-map','[out]','-an','-r','30','-frames:v',str(ep['frames']),'-c:v','libx264','-threads','4','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],check=True)
                probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=nb_read_frames,r_frame_rate','-of','json',str(temp)]))['streams'][0]
                if int(probe['nb_read_frames'])!=ep['frames'] or probe['r_frame_rate']!='30/1':raise ValueError('검수 영상의 FPS 또는 길이가 원본과 다릅니다.')
                temp.replace(path)
            videos.append({**{k:v for k,v in ep.items() if k!='cameras'},'url':f'/datasets/{self.key}/media/video-{ep["number"]}.mp4','width':1440,'height':360})
        atomic_json(self.path/'videos.json',videos)

    def candidates(self,df):
        import cv2
        import numpy as np
        from candidate_review import camera_seeds,merge_seeds,unseen_intervals
        dest=self.path/'sheets'; dest.mkdir(exist_ok=True)
        path=self.path/'manifest.json'
        if path.exists():return json.loads(path.read_text())
        thresholds={cam:float(df[df.camera==cam].mu.quantile(.75)) for cam in CAMS}; seeds=[]
        for (ep,cam),part in df.groupby(['episode','camera']):
            for seed in camera_seeds(part.t_s.tolist(),part.mu.tolist(),thresholds[cam]):seeds.append({'episode':int(ep),'camera':cam,**seed})
        durations={e['episode']:e['duration_s'] for e in self.episodes}
        groups=merge_seeds(seeds,durations); counts={ep:0 for ep in durations}
        for c in groups:
            ep=next(e for e in self.episodes if e['episode']==c['episode']); counts[c['episode']]+=1
            key=f'V{ep["number"]:02d}-C{counts[c["episode"]]:02d}'
            start=round(c['start_s']*30); end=min(ep['frames']-1,max(start,round(c['end_s']*30)-1))
            indices=sorted(set(np.linspace(start,end,6).round().astype(int).tolist()))
            times=[round(i/30,6) for i in indices]; sheet=np.full((732,len(indices)*288,3),245,dtype=np.uint8)
            for col,frame in enumerate(indices):
                for i,cam in enumerate(CAMS):
                    source=ep['cameras'][cam]; cap=cv2.VideoCapture(str(self.data/source['path']))
                    cap.set(cv2.CAP_PROP_POS_FRAMES,source['offset']+frame); ok,bgr=cap.read(); cap.release()
                    if not ok:raise ValueError('후보 이미지 프레임 누락')
                    y=i*244; x=col*288; sheet[y+24:y+240,x:x+288]=cv2.resize(bgr,(288,216))
                    cv2.putText(sheet,f'{cam} {frame/30:.2f}s',(x+3,y+17),cv2.FONT_HERSHEY_SIMPLEX,.4,(20,20,20),1)
            assert cv2.imwrite(str(dest/f'{key}.jpg'),sheet)
            c.update(id=key,video_number=ep['number'],sheet_times_s=times,decision='UNCERTAIN',representative_t_s=c['triggers'][0]['t_s'],
                     reason_ko='PROGRESSOR가 추출한 미검수 후보입니다. Spark 판정은 별도 초안으로 표시됩니다.',
                     limitation_ko='접근 완료 여부와 종료 시각은 사용자 검수가 필요합니다. 후보 밖 구간은 미검수 상태입니다.',
                     evidence_url=f'/datasets/{self.key}/sheets/{key}.jpg',review_status='UNREVIEWED',user_verified=False,training_eligible=False)
        manifest={'dataset_id':self.key,'repo_id':self.job['repo_id'],'revision':self.job['revision'],'label_scope':'visual_approach_only','candidates':groups,
                  'reference':json.loads((self.path/'reference.json').read_text()),'selection':{'quantile':.75,'thresholds':thresholds,'sampling_hz':10},
                  'unreviewed_intervals':{str(ep):unseen_intervals([(c['start_s'],c['end_s']) for c in groups if c['episode']==ep],duration) for ep,duration in durations.items()}}
        atomic_json(path,manifest); return manifest

    def spark(self,manifest):
        from eval_spark_temporal import PROMPT
        raw_dir=self.path/'spark_raw'; raw_dir.mkdir(exist_ok=True)
        candidates=manifest['candidates']; total=len(candidates)
        completed=sum('spark' in c for c in candidates)
        for c in candidates:
            if 'spark' in c:continue
            self.status('SPARK',f'{c["id"]} 임시 판정 ({completed}/{total})',completed_candidates=completed,total_candidates=total)
            content=[{'type':'text','text':PROMPT+'\ncase_id='+c['id']+'\nCandidate times: '+json.dumps(c['sheet_times_s'])}]; images=[]
            paths=[self.path/f'reference/goal_{cam}.png' for cam in CAMS]+[self.path/f'sheets/{c["id"]}.jpg']
            for index,path in enumerate(paths):
                mime='image/png' if index<3 else 'image/jpeg'
                label=f'APPROVED REFERENCE {CAMS[index]}' if index<3 else 'CANDIDATE sheet: rows head/left/right, columns increasing timestamp.'
                content += [{'type':'text','text':label},{'type':'image_url','image_url':{'url':f'data:{mime};base64,'+base64.b64encode(path.read_bytes()).decode()}}]
                images.append({'path':str(path),'sha256':sha(path)})
            request={'model':MODEL,'messages':[{'role':'user','content':content}],'temperature':0,'max_tokens':1800,'chat_template_kwargs':{'enable_thinking':False}}
            payload=json.dumps(request).encode(); started=time.perf_counter()
            result=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','Spark',"curl --silent --show-error --fail-with-body --max-time 180 -H 'Content-Type: application/json' --data-binary @- http://172.19.0.3:8000/v1/chat/completions"],input=payload,capture_output=True,timeout=195)
            raw={'model':MODEL,'prompt':PROMPT,'case_id':c['id'],'images':images,'request_sha256':hashlib.sha256(payload).hexdigest(),'settings':{k:v for k,v in request.items() if k!='messages'},'wall_s':time.perf_counter()-started,'response_text':result.stdout.decode(errors='replace'),'stderr':result.stderr.decode(errors='replace'),'exit_code':result.returncode,'created_at':utc_now()}
            attempt=len(list(raw_dir.glob(c['id']+'-*.json')))+1; filename=f'{c["id"]}-{attempt:03d}.json'
            atomic_json(raw_dir/filename,raw)
            if result.returncode:raise RuntimeError(f'Spark 연결 실패: {c["id"]}. 완료된 초안은 보존됐습니다. 재개 버튼을 이용하세요.')
            response=json.loads(raw['response_text'])
            if response.get('model')!=MODEL or response['choices'][0]['finish_reason']!='stop':raise ValueError('Spark 모델 불일치 또는 응답 잘림')
            text=response['choices'][0]['message']['content'].strip()
            if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
            pred=json.loads(text)
            if pred.get('case_id')!=c['id']:raise ValueError('Spark 후보 ID 불일치')
            draft=validate_draft(pred,c['sheet_times_s']); draft.update(model=MODEL,wall_s=raw['wall_s'],created_at=raw['created_at'],raw_file=filename,raw_url=f'/datasets/{self.key}/raw/{filename}')
            c['spark']=draft
            # Never replace base candidate or user labels with a model response.
            atomic_json(self.path/'manifest.json',manifest); completed+=1
            self.status('SPARK',f'Spark 초안 저장 ({completed}/{total})',completed_candidates=completed,total_candidates=total)
        self.job.update(status='DONE',stage='DONE',message=f'임시 라벨 {completed}개 준비 · 사용자 검수 필요',completed_candidates=completed,total_candidates=total,updated_at=utc_now())
        atomic_json(self.path/'job.json',self.job)

    def run(self):
        try:
            self.download(); self.status('VALIDATE','UMI RGB 형식과 카메라별 프레임 검증'); self.metadata()
            self.anchors(); df=self.scores(); self.media(); self.status('CANDIDATES','고점 후보와 검수 이미지 추출')
            manifest=self.candidates(df); self.spark(manifest)
        except Exception as error:
            self.job.update(status='FAILED',message=f'{type(error).__name__}: {error}'[:1600],updated_at=utc_now())
            atomic_json(self.path/'job.json',self.job)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--job',type=Path,required=True)
    Pipeline(parser.parse_args().job).run()
