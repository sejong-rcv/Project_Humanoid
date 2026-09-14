"""Explicit-interface annotation UI; assistant drafts are immutable, user edits append.

Run after prepare_review_media.py. No robot interfaces or training imports.
"""
import argparse
import copy
import csv
import io
import ipaddress
import json
import math
import mimetypes
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

ROOT=Path(__file__).resolve().parent
REVIEW=ROOT/'outputs/candidate_review_v1'
WEB=ROOT/'review_web'


class ConflictError(ValueError):pass


def author_name(value):
    if not isinstance(value,str) or not 1<=len(value.strip())<=80 or any(ord(c)<32 or ord(c)==127 for c in value):
        raise ValueError('작성자 이름을 1~80자로 입력해 주세요. 줄바꿈은 사용할 수 없습니다.')
    return value.strip()


class ReviewStore:
    def __init__(self, manifest, videos, path):
        self.manifest=copy.deepcopy(manifest)
        self.videos=copy.deepcopy(videos)
        self.path=Path(path)
        self.lock=threading.Lock()
        self.candidates={c['id']:c for c in self.manifest['candidates']}
        self.video_map={v['number']:v for v in videos}
        self.events=[]
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                event=json.loads(line)
                if event['revision']!=len(self.events)+1:
                    raise ValueError('Review event history is not sequential; refusing to overwrite it')
                self.events.append(event)

    def _state(self):
        return {'revision':len(self.events),
                'records':{e['record']['id']:e['record'] for e in self.events},'history':self.events}

    def snapshot(self):
        with self.lock:return copy.deepcopy(self._state())

    def save(self, data, request_id=None):
        with self.lock:
            author=author_name(data.get('author_name'))
            if type(data.get('revision')) is not int or data['revision']!=len(self.events):
                raise ConflictError('다른 검수 내용이 먼저 저장됐습니다. 새로 불러온 뒤 다시 저장해 주세요.')
            latest=self._state()['records']
            key=data.get('id')
            candidate=self.candidates.get(key)
            previous=latest.get(key)
            if key is not None and candidate is None and previous is None:
                raise ValueError('알 수 없는 후보 ID입니다.')
            number=data.get('video_number')
            if type(number) is not int or number not in self.video_map:
                raise ValueError('영상 번호를 확인해 주세요.')
            if (candidate and candidate['video_number']!=number) or (previous and previous['video_number']!=number):
                raise ValueError('후보의 영상 번호를 변경할 수 없습니다.')
            decision=data.get('decision')
            if decision not in ['APPROVE','ADJUST','EXCLUDE','HOLD']:
                raise ValueError('검수 판정을 선택해 주세요.')
            frame=data.get('frame')
            if frame is None:
                if decision in ['APPROVE','ADJUST']:
                    raise ValueError('승인·수정할 시각이 필요합니다.')
            elif type(frame) is not int or not 0<=frame<self.video_map[number]['frames']:
                raise ValueError('프레임이 영상 범위를 벗어났습니다.')
            note=data.get('note','')
            if not isinstance(note,str) or len(note)>4000:
                raise ValueError('메모는 4000자 이내여야 합니다.')
            key=key or f'U-{uuid.uuid4().hex[:12]}'
            record={'id':key,'video_number':number,'source_candidate_id':candidate['id'] if candidate else None,
                    'decision':decision,'frame':frame,
                    'time_s':round(frame/self.video_map[number]['fps'],6) if frame is not None else None,
                    'note':note,'actor':'user','author_name':author,'visual_ready_confirmed':decision in ['APPROVE','ADJUST'],
                    'training_eligible':False}
            event={'revision':len(self.events)+1,'saved_at':datetime.now(timezone.utc).isoformat(),'record':record}
            if request_id is not None:event['request_id']=request_id
            encoded=json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n'
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with self.path.open('a',encoding='utf-8') as stream:
                stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
            self.events.append(event)
            return copy.deepcopy(event)


def parse_range(header,size):
    if not header:return 0,size-1
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
    if not match or not any(match.groups()):raise ValueError('Invalid byte range')
    first,last=match.groups()
    if first:
        start=int(first); end=min(int(last),size-1) if last else size-1
    else:
        if int(last)<=0:raise ValueError('Invalid suffix')
        start=max(0,size-int(last)); end=size-1
    if not 0<=start<=end<size:raise ValueError('Unsatisfiable byte range')
    return start,end


def create_server(store, assets, port=0, manager=None, host='127.0.0.1', access_log=None):
    host=str(ipaddress.IPv4Address(host))
    if host=='0.0.0.0':raise ValueError('전체 인터페이스 대신 접속할 IPv4 주소를 지정해 주세요.')
    audit_path=Path(access_log) if access_log is not None else store.path.parent/'access.jsonl'
    audit_path.parent.mkdir(parents=True,exist_ok=True)
    audit_lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass

        def _request_id(self):
            if not hasattr(self,'audit_id'):self.audit_id=uuid.uuid4().hex
            return self.audit_id

        def send_response(self,code,message=None):
            # Record the socket peer, never a client-supplied forwarding header.
            # This is an audit trail, not authentication or verified identity.
            row={'time':datetime.now(timezone.utc).isoformat(),'request_id':self._request_id(),
                 'peer_ip':self.client_address[0],'method':self.command,
                 'path':getattr(self,'path','').split('?',1)[0][:2048],'status':code,
                 **getattr(self,'audit_context',{})}
            with audit_lock:
                with audit_path.open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                    stream.flush(); os.fsync(stream.fileno())
            super().send_response(code,message)

        def _allowed_host(self):
            hosts={f'{host}:{self.server.server_port}'}
            if host=='127.0.0.1':hosts.add(f'localhost:{self.server.server_port}')
            return self.headers.get('Host') in hosts

        def _json(self,value,status=200):
            payload=json.dumps(value,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            if self.command!='HEAD':self.wfile.write(payload)

        def _dataset(self):
            key=parse_qs(urlsplit(self.path).query).get('dataset',['legacy'])[0]
            self.audit_context={**getattr(self,'audit_context',{}),'dataset_id':key[:80]}
            if key=='legacy':return key,store
            if manager is None:raise ValueError('데이터셋 자동 분석 기능이 비활성화됐습니다.')
            return key,manager.bundle(key)[0]

        def do_GET(self):
            if not self._allowed_host():return self._json({'error':'Configured host only'},403)
            path=urlsplit(self.path).path
            if path=='/api/jobs':
                return self._json({'jobs':manager.listing() if manager else []})
            if path in ['/api/session','/api/export','/api/export.csv']:
                try:dataset_id,current=self._dataset()
                except ValueError as error:return self._json({'error':str(error)},400)
            if path=='/api/session':
                return self._json({'dataset_id':dataset_id,'candidates':current.manifest['candidates'],'videos':current.videos,
                                   'reference':{'video_number':1,'time_s':6.,'frame':180},
                                   'review':current.snapshot()})
            if path=='/api/export':
                return self._json({'schema_version':1,'label_scope':'visual approach readiness, not physical stop',
                                   'dataset_id':dataset_id,'assistant_draft':current.manifest,'user_review':current.snapshot()})
            if path=='/api/export.csv':
                out=io.StringIO()
                keys=['id','video_number','source_candidate_id','decision','frame','time_s','note','actor','author_name','visual_ready_confirmed','training_eligible']
                writer=csv.DictWriter(out,fieldnames=keys)
                writer.writeheader(); writer.writerows(current.snapshot()['records'].values())
                payload=('\ufeff'+out.getvalue()).encode()
                self.send_response(200); self.send_header('Content-Type','text/csv; charset=utf-8')
                self.send_header('Content-Disposition','attachment; filename="user-review.csv"')
                self.send_header('Content-Length',str(len(payload))); self.end_headers()
                if self.command!='HEAD':self.wfile.write(payload)
                return
            asset=assets.get(path)
            if asset is None and path.startswith('/datasets/') and manager:
                try:asset=manager.bundle(path.split('/')[2])[1].get(path)
                except (ValueError,IndexError):return self._json({'error':'Not found'},404)
            if asset is None or not asset.is_file():return self._json({'error':'Not found'},404)
            size=asset.stat().st_size
            try:start,end=parse_range(self.headers.get('Range'),size)
            except ValueError:
                self.send_response(416); self.send_header('Content-Range',f'bytes */{size}')
                self.send_header('Content-Length','0'); self.end_headers(); return
            partial=self.headers.get('Range') is not None
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type',mimetypes.guess_type(asset.name)[0] or 'application/octet-stream')
            self.send_header('Accept-Ranges','bytes')
            self.send_header('Content-Length',str(end-start+1))
            self.send_header('Cache-Control','no-cache')
            if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            if self.command=='HEAD':return
            try:
                with asset.open('rb') as stream:
                    stream.seek(start); remaining=end-start+1
                    while remaining:
                        chunk=stream.read(min(131072,remaining))
                        if not chunk:break
                        self.wfile.write(chunk); remaining-=len(chunk)
            except (BrokenPipeError,ConnectionResetError):pass

        def do_HEAD(self):self.do_GET()

        def do_POST(self):
            origin=self.headers.get('Origin')
            if not self._allowed_host() or (origin and origin!=f'http://{self.headers.get("Host")}'):
                return self._json({'error':'Configured host and same-origin requests only'},403)
            path=urlsplit(self.path).path
            if path not in ['/api/review','/api/jobs'] and not re.fullmatch(r'/api/jobs/[a-f0-9]{16}/retry',path):return self._json({'error':'Not found'},404)
            try:
                if self.headers.get_content_type()!='application/json':raise ValueError('JSON required')
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=32768:raise ValueError('Invalid payload size')
                data=json.loads(self.rfile.read(length))
                if not isinstance(data,dict):raise ValueError('JSON object required')
                data['author_name']=author_name(data.get('author_name'))
                self.audit_context={'author_name':data['author_name']}
                if path=='/api/jobs':
                    if manager is None:raise ValueError('자동 분석 기능이 비활성화됐습니다.')
                    job=manager.add(data.get('url'))
                    self.audit_context['dataset_id']=job['id']
                    return self._json({'job':job},202)
                if path.endswith('/retry'):
                    if manager is None:raise ValueError('자동 분석 기능이 비활성화됐습니다.')
                    job=manager.retry(path.split('/')[3])
                    self.audit_context['dataset_id']=job['id']
                    return self._json({'job':job},202)
                dataset_id,current=self._dataset()
                if data.get('dataset_id',dataset_id)!=dataset_id:raise ValueError('데이터셋이 변경됐습니다. 다시 불러와 주세요.')
                event=current.save(data,request_id=self._request_id())
                self.audit_context.update(revision=event['revision'],candidate_id=event['record']['id'])
                self._json({'event':event,'review':current.snapshot(),'dataset_id':dataset_id})
            except ConflictError as error:self._json({'error':str(error)},409)
            except (ValueError,TypeError,KeyError) as error:self._json({'error':str(error)},400)

    server=ThreadingHTTPServer((host,port),Handler)
    server.daemon_threads=True
    return server


def main():
    from auto_jobs import JobManager
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='127.0.0.1',help='Bind only this IPv4 address (default: loopback)')
    parser.add_argument('--port',type=int,default=8768)
    parser.add_argument('--events',type=Path,default=REVIEW/'web_review/user_events.jsonl')
    parser.add_argument('--access-log',type=Path,default=ROOT/'outputs/access_logs/access.jsonl',help='Server-only peer IP/request audit log; never served over HTTP')
    args=parser.parse_args()
    manifest=json.loads((REVIEW/'assistant_review.json').read_text())
    videos=json.loads((REVIEW/'web_media/videos.json').read_text())
    store=ReviewStore(manifest,videos,args.events)
    assets={'/':WEB/'index.html','/app.js':WEB/'app.js','/styles.css':WEB/'styles.css'}
    for video in videos:assets[video['url']]=REVIEW/f'web_media/video-{video["number"]}.mp4'
    for cam in ['head_cam','left_cam','right_cam']:assets[f'/reference/{cam}.jpg']=ROOT/f'outputs/reference_{cam}.jpg'
    manager=JobManager()
    server=create_server(store,assets,args.port,manager=manager,host=args.host,access_log=args.access_log)
    print(f'Review: http://{server.server_address[0]}:{server.server_port}',flush=True)
    print(f'User history: {args.events}',flush=True)
    print(f'Access audit (server only): {args.access_log}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
