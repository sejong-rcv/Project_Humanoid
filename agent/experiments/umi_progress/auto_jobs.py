"""Local, serialized dataset jobs. Worker results and human reviews are separate."""
import copy
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from auto_label import ROOT, atomic_json, parse_repo, utc_now

JOBS=ROOT/'outputs/auto_label/jobs'


class JobManager:
    def __init__(self, root=JOBS):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock(); self.pool=ThreadPoolExecutor(max_workers=1)
        self.bundles={}
        for path in self.root.glob('*/job.json'):
            job=json.loads(path.read_text())
            if job['status'] in ['QUEUED','RUNNING']:
                try:os.kill(job.get('worker_pid',-1) if job.get('worker_pid',0)>0 else 999999999,0)
                except ProcessLookupError:
                    job.update(status='INTERRUPTED',message='서버 종료로 중단됨. 재개하면 저장된 단계부터 계속합니다.')
                    atomic_json(path,job)

    def close(self):self.pool.shutdown(wait=True)

    def path(self,key):
        if not isinstance(key,str) or not re.fullmatch(r'[a-f0-9]{16}',key):raise ValueError('알 수 없는 데이터셋 ID')
        path=self.root/key
        if not (path/'job.json').is_file():raise ValueError('등록되지 않은 데이터셋')
        return path

    def get(self,key):return json.loads((self.path(key)/'job.json').read_text())

    def listing(self):
        with self.lock:
            jobs=[json.loads(p.read_text()) for p in self.root.glob('*/job.json')]
            for j in jobs:j['review_available']=(self.root/j['id']/'manifest.json').is_file()
            return sorted(jobs,key=lambda j:j['created_at'])

    def add(self,url,launch=True):
        repo=parse_repo(url)
        with self.lock:
            for job in self.listing():
                if job['repo_id']==repo:return job
            key=uuid.uuid4().hex[:16]; path=self.root/key; path.mkdir()
            job={'id':key,'repo_id':repo,'revision':None,'status':'QUEUED','stage':'QUEUED','message':'자동 분석 대기',
                 'created_at':utc_now(),'updated_at':utc_now(),'completed_candidates':0,'total_candidates':0,
                 'scope':'visual_approach_only','reference':'original Video 1 / 6.0 s','model':'Intel/Qwen3.5-122B-A10B-int4-AutoRound'}
            atomic_json(path/'job.json',job)
            if launch:self.pool.submit(self._run,key)
            return copy.deepcopy(job)

    def retry(self,key,launch=True):
        with self.lock:
            job=self.get(key)
            if job['status'] not in ['FAILED','INTERRUPTED']:raise ValueError('실패·중단된 작업만 재개할 수 있습니다.')
            job.update(status='QUEUED',stage='QUEUED',message='저장된 단계부터 재개 대기',updated_at=utc_now())
            atomic_json(self.path(key)/'job.json',job)
            if launch:self.pool.submit(self._run,key)
            return job

    def _run(self,key):
        path=self.path(key)
        try:
            with (path/'worker.log').open('a') as log:
                process=subprocess.Popen([sys.executable,str(ROOT/'auto_label.py'),'--job',str(path)],stdout=log,stderr=subprocess.STDOUT)
                # Worker owns job.json once launched; do not race its status writes.
                code=process.wait()
            if code and self.get(key)['status'] not in ['FAILED','INTERRUPTED']:
                job=self.get(key); job.update(status='FAILED',message=f'분석 프로세스 종료 ({code}); 작업 로그를 확인해 주세요.')
                atomic_json(path/'job.json',job)
        except Exception as error:
            job=self.get(key); job.update(status='FAILED',message=str(error)[:1000]); atomic_json(path/'job.json',job)

    def bundle(self,key):
        from review_web import ReviewStore
        path=self.path(key)
        if not (path/'manifest.json').exists():raise ValueError('아직 후보 준비 중입니다. 잠시 후 검수를 열어 주세요.')
        with self.lock:
            manifest=json.loads((path/'manifest.json').read_text())
            videos=json.loads((path/'videos.json').read_text())
            if key not in self.bundles:self.bundles[key]=ReviewStore(manifest,videos,path/'user_events.jsonl')
            store=self.bundles[key]
            with store.lock:
                store.manifest=manifest; store.candidates={c['id']:c for c in manifest['candidates']}
            assets={v['url']:path/'media'/f'video-{v["number"]}.mp4' for v in videos}
            for c in manifest['candidates']:
                assets[c['evidence_url']]=path/'sheets'/f'{c["id"]}.jpg'
                if c.get('spark') and c['spark'].get('raw_file'):
                    assets[c['spark']['raw_url']]=path/'spark_raw'/c['spark']['raw_file']
            return store,assets
