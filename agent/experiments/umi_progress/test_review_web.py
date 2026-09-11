import json
import tempfile
import unittest
import threading
import urllib.request
import urllib.error
import inspect
from pathlib import Path

from review_web import ReviewStore, ConflictError, parse_range, create_server


class ReviewStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'events.jsonl'
        self.manifest = {'candidates': [{'id':'V01-C01','video_number':1,'decision':'PROVISIONAL_READY'}]}
        self.videos = [{'number':1,'frames':300,'fps':30}]
        self.store = ReviewStore(self.manifest,self.videos,self.path)

    def tearDown(self):
        self.temp.cleanup()

    def save(self, **changes):
        payload = {'id':'V01-C01','video_number':1,'decision':'APPROVE','frame':60,'note':'확인','revision':0,'author_name':'검수자'}
        payload.update(changes)
        return self.store.save(payload)

    def test_append_edit_reload_preserves_history_and_assistant_draft(self):
        self.save()
        self.save(decision='ADJUST',frame=63,revision=1)
        loaded=ReviewStore(self.manifest,self.videos,self.path).snapshot()
        self.assertEqual(loaded['revision'],2)
        self.assertEqual(loaded['records']['V01-C01']['frame'],63)
        self.assertEqual([e['record']['frame'] for e in loaded['history']],[60,63])
        self.assertEqual(self.manifest['candidates'][0]['decision'],'PROVISIONAL_READY')

    def test_stale_revision_does_not_overwrite_review(self):
        self.save()
        with self.assertRaises(ConflictError):self.save(frame=90)
        self.assertEqual(self.store.snapshot()['revision'],1)

    def test_author_is_required_and_each_revision_preserves_its_author(self):
        for name in [None,'','   ',12,'a'*81,'이름\n위조']:
            with self.assertRaises(ValueError):self.save(author_name=name)
        self.assertFalse(self.path.exists())
        self.save(author_name='  김연구  ')
        self.save(author_name='이검수',revision=1)
        loaded=ReviewStore(self.manifest,self.videos,self.path).snapshot()
        self.assertEqual([e['record']['author_name'] for e in loaded['history']],['김연구','이검수'])

    def test_older_unnamed_records_are_preserved_when_new_named_edit_is_added(self):
        original={'revision':1,'saved_at':'2026-09-09T00:00:00+00:00','record':{
            'id':'V01-C01','video_number':1,'source_candidate_id':'V01-C01','decision':'HOLD',
            'frame':None,'time_s':None,'note':'이전 검수','actor':'user',
            'visual_ready_confirmed':False,'training_eligible':False}}
        self.path.write_text(json.dumps(original,ensure_ascii=False)+'\n')
        before=self.path.read_bytes()
        self.store=ReviewStore(self.manifest,self.videos,self.path)
        self.save(revision=1,author_name='새 검수자')
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual(self.store.snapshot()['history'][0],original)
        self.assertEqual(self.store.snapshot()['records']['V01-C01']['author_name'],'새 검수자')

    def test_invalid_time_or_foreign_video_cannot_write(self):
        for change in [{'frame':300},{'frame':-1},{'frame':None},{'video_number':2},{'frame':1.5}]:
            with self.assertRaises(ValueError):self.save(**change)
        self.assertFalse(self.path.exists())

    def test_add_missing_candidate_then_edit_same_record(self):
        result=self.save(id=None,frame=120)
        key=result['record']['id']
        self.assertTrue(key.startswith('U-'))
        self.save(id=key,frame=123,revision=1)
        self.assertEqual(len(self.store.snapshot()['records']),1)

    def test_exclusion_and_hold_are_not_positive_training_labels(self):
        result=self.save(decision='HOLD',frame=None)
        self.assertFalse(result['record']['training_eligible'])
        self.assertFalse(result['record']['visual_ready_confirmed'])


class MediaRangeTests(unittest.TestCase):
    def test_seek_range_and_suffix(self):
        self.assertEqual(parse_range('bytes=10-19',100),(10,19))
        self.assertEqual(parse_range('bytes=90-',100),(90,99))
        self.assertEqual(parse_range('bytes=-5',100),(95,99))
        self.assertEqual(parse_range(None,100),(0,99))

    def test_invalid_range_fails_instead_of_serving_wrong_frames(self):
        for value in ['bytes=100-','bytes=20-10','bytes=0-1,5-6']:
            with self.assertRaises(ValueError):parse_range(value,100)


class HttpIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='umi-web-test-')
        folder=Path(self.temp.name)
        asset=folder/'test.mp4'; asset.write_bytes(bytes(range(100)))
        self.store=ReviewStore({'candidates':[{'id':'V01-C01','video_number':1}]},
                               [{'number':1,'frames':300,'fps':30}],folder/'events.jsonl')
        self.server=create_server(self.store,{'/media/test.mp4':asset},0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.url=f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(); self.temp.cleanup()

    def post(self, data, origin=None):
        data={'author_name':'검수자',**data}
        headers={'Content-Type':'application/json'}
        if origin:headers['Origin']=origin
        req=urllib.request.Request(self.url+'/api/review',data=json.dumps(data).encode(),headers=headers)
        return urllib.request.urlopen(req)

    def test_http_save_readback_export_and_conflict(self):
        data={'id':'V01-C01','video_number':1,'decision':'APPROVE','frame':60,'note':'임시 검증','revision':0}
        with self.post(data,self.url) as response:self.assertEqual(response.status,200)
        with urllib.request.urlopen(self.url+'/api/session') as response:
            state=json.load(response)['review']
        self.assertEqual(state['records']['V01-C01']['time_s'],2.)
        with self.assertRaises(urllib.error.HTTPError) as error:self.post(data)
        self.assertEqual(error.exception.code,409)
        with urllib.request.urlopen(self.url+'/api/export') as response:
            self.assertEqual(json.load(response)['user_review']['revision'],1)
        with urllib.request.urlopen(self.url+'/api/export.csv') as response:
            self.assertIn('임시 검증',response.read().decode('utf-8-sig'))

    def test_video_seek_supports_partial_content_and_invalid_ranges(self):
        req=urllib.request.Request(self.url+'/media/test.mp4',headers={'Range':'bytes=10-19'})
        with urllib.request.urlopen(req) as response:
            self.assertEqual(response.status,206)
            self.assertEqual(response.headers['Content-Range'],'bytes 10-19/100')
            self.assertEqual(response.read(),bytes(range(10,20)))
        req=urllib.request.Request(self.url+'/media/test.mp4',headers={'Range':'bytes=100-'})
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(req)
        self.assertEqual(error.exception.code,416)

    def test_peer_ip_is_logged_separately_and_linked_to_revision(self):
        payload={'id':'V01-C01','video_number':1,'decision':'HOLD','frame':None,'revision':0,'author_name':'김연구'}
        req=urllib.request.Request(self.url+'/api/review',data=json.dumps(payload).encode(),
            headers={'Content-Type':'application/json','X-Forwarded-For':'203.0.113.99'})
        with urllib.request.urlopen(req) as response:event=json.load(response)['event']
        audit=Path(self.temp.name)/'access.jsonl'
        self.assertTrue(audit.exists(),'HTTP requests must produce a separate audit log')
        row=json.loads(audit.read_text().splitlines()[-1])
        self.assertEqual(row['peer_ip'],'127.0.0.1')
        self.assertEqual(row['author_name'],'김연구')
        self.assertEqual(row['status'],200)
        self.assertEqual(row['request_id'],event['request_id'])
        self.assertEqual((row['dataset_id'],row['revision']),('legacy',1))
        with urllib.request.urlopen(self.url+'/api/export') as response:
            exported=response.read().decode()
            self.assertNotIn('peer_ip',exported)
            self.assertNotIn('203.0.113.99',exported)
        with urllib.request.urlopen(self.url+'/api/export.csv') as response:
            self.assertIn('김연구',response.read().decode('utf-8-sig'))
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(self.url+'/access.jsonl')
        self.assertEqual(error.exception.code,404)
        rows=[json.loads(line) for line in audit.read_text().splitlines()]
        self.assertEqual([r['status'] for r in rows],[200,200,200,404])

    def test_missing_author_rejects_write_but_anonymous_reads_remain_open(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post({'id':'V01-C01','video_number':1,'decision':'HOLD','frame':None,'revision':0,'author_name':''})
        self.assertEqual(error.exception.code,400)
        with urllib.request.urlopen(self.url+'/api/session') as response:
            self.assertEqual(json.load(response)['review']['revision'],0)

    def test_foreign_origin_cannot_modify_local_labels(self):
        data={'id':'V01-C01','video_number':1,'decision':'APPROVE','frame':60,'revision':0}
        with self.assertRaises(urllib.error.HTTPError) as error:self.post(data,'https://example.invalid')
        self.assertEqual(error.exception.code,403)
        self.assertEqual(self.store.snapshot()['revision'],0)

    def test_explicit_bind_host_accepts_matching_origin_and_rejects_foreign_host(self):
        self.assertIn('host',inspect.signature(create_server).parameters,'explicit bind host is missing')
        server=create_server(self.store,{},host='127.0.0.2')
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        base=f'http://127.0.0.2:{server.server_port}'
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            self.assertEqual(server.server_address[0],'127.0.0.2')
            with opener.open(base+'/api/session') as response:self.assertEqual(response.status,200)
            payload={'id':'V01-C01','video_number':1,'decision':'HOLD','frame':None,'revision':0,'author_name':'검수자'}
            req=urllib.request.Request(base+'/api/review',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Origin':base})
            with opener.open(req) as response:self.assertEqual(response.status,200)
            req=urllib.request.Request(base+'/api/session',headers={'Host':f'evil.invalid:{server.server_port}'})
            with self.assertRaises(urllib.error.HTTPError) as error:opener.open(req)
            self.assertEqual(error.exception.code,403)
            req=urllib.request.Request(base+'/api/review',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Origin':'http://evil.invalid'})
            with self.assertRaises(urllib.error.HTTPError) as error:opener.open(req)
            self.assertEqual(error.exception.code,403)
            self.assertEqual(self.store.snapshot()['revision'],1)
        finally:server.shutdown(); server.server_close(); thread.join()


if __name__ == '__main__':unittest.main()
