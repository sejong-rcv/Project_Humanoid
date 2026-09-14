import importlib.util
import json
import tempfile
import unittest
import inspect
import threading
import urllib.request
import urllib.error
from pathlib import Path


class AutoLabelTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('auto_label'), 'HF/Spark pipeline is not implemented')
        import auto_label
        return auto_label

    def test_only_dataset_ids_or_hf_dataset_urls_are_accepted(self):
        m=self.module()
        self.assertEqual(m.parse_repo('https://huggingface.co/datasets/alice/boxes/'), 'alice/boxes')
        self.assertEqual(m.parse_repo('alice/boxes'), 'alice/boxes')
        for value in ['https://evil.invalid/datasets/alice/boxes','../../etc/passwd','https://huggingface.co/models/a/b','a/b;id','a/b/tree/main','a/..']:
            with self.assertRaises(ValueError):m.parse_repo(value)

    def test_model_boundary_is_not_used_as_truth(self):
        m=self.module()
        p={'decision':'READY','per_time':[{'t_s':1.,'state':'NOT_YET'},{'t_s':2.,'state':'READY'},{'t_s':3.,'state':'READY'}], 'boundary_interval_s':[2,3], 'reason':'near','limitations':''}
        d=m.validate_draft(p,[1.,2.,3.])
        self.assertEqual(d['suggested_interval_s'],[1.,2.])
        self.assertTrue(d['warnings'])
        self.assertFalse(d['training_eligible'])
        self.assertFalse(d['user_verified'])
        p['per_time'][0]['state']='READY'
        self.assertIsNone(m.validate_draft(p,[1.,2.,3.])['suggested_interval_s'])

    def test_missing_or_fabricated_times_are_not_accepted(self):
        m=self.module()
        for rows in [[],[{'t_s':99,'state':'READY'}],[{'t_s':1,'state':'SUCCESS'}],[{'t_s':float('nan'),'state':'READY'}]]:
            with self.assertRaises(ValueError):m.validate_draft({'decision':'READY','per_time':rows},[1.])

    def test_chunked_metadata_uses_camera_specific_offsets_and_rejects_mismatch(self):
        m=self.module()
        row={'episode_index':4,'length':60}
        for i,cam in enumerate(m.CAMS):
            prefix=f'videos/observation.images.{cam}'
            row.update({prefix+'/chunk_index':i,prefix+'/file_index':2,prefix+'/from_timestamp':10+i,prefix+'/to_timestamp':12+i})
        ep=m.episode_record(row)
        self.assertEqual(ep['number'],5)
        self.assertEqual(ep['cameras']['right_cam']['offset'],360)
        self.assertEqual(ep['cameras']['left_cam']['path'],'videos/observation.images.left_cam/chunk-001/file-002.mp4')
        row['videos/observation.images.left_cam/to_timestamp']=50
        with self.assertRaises(ValueError):m.episode_record(row)

    def test_job_resume_pins_revision_and_preserves_results(self):
        self.assertIsNotNone(importlib.util.find_spec('auto_jobs'),'job manager not implemented')
        from auto_jobs import JobManager
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(Path(tmp))
            job=manager.add('alice/boxes',launch=False)
            self.assertEqual(manager.add('alice/boxes',launch=False)['id'],job['id'])
            path=Path(tmp)/job['id']/'job.json'
            data=json.loads(path.read_text()); data.update(status='FAILED',revision='a'*40)
            path.write_text(json.dumps(data))
            marker=path.parent/'user_events.jsonl'; marker.write_text('user history')
            resumed=manager.retry(job['id'],launch=False)
            self.assertEqual(resumed['revision'],'a'*40)
            self.assertEqual(marker.read_text(),'user history')
            self.assertEqual(resumed['status'],'QUEUED')
            manager.close()

    def test_dataset_scoped_http_review_never_writes_legacy_history(self):
        from review_web import create_server,ReviewStore
        self.assertIn('manager',inspect.signature(create_server).parameters,'dataset API missing')
        from auto_jobs import JobManager
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); manager=JobManager(root/'jobs')
            job=manager.add('alice/boxes',launch=False); path=manager.path(job['id'])
            manifest={'candidates':[{'id':'V01-C01','video_number':1,'decision':'UNCERTAIN','evidence_url':f'/datasets/{job["id"]}/sheets/V01-C01.jpg'}]}
            videos=[{'number':1,'frames':90,'fps':30,'url':f'/datasets/{job["id"]}/media/video-1.mp4'}]
            (path/'manifest.json').write_text(json.dumps(manifest)); (path/'videos.json').write_text(json.dumps(videos))
            legacy=ReviewStore(manifest,videos,root/'legacy.jsonl')
            server=create_server(legacy,{},manager=manager); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                payload={'id':'V01-C01','video_number':1,'decision':'ADJUST','frame':30,'revision':0,'author_name':'검수자'}
                req=urllib.request.Request(base+'/api/review?dataset='+job['id'],data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req) as response:self.assertEqual(response.status,200)
                with urllib.request.urlopen(base+'/api/session?dataset='+job['id']) as response:
                    self.assertEqual(json.load(response)['review']['records']['V01-C01']['frame'],30)
                manifest['candidates'][0]['spark']={'decision':'READY'}
                (path/'manifest.json').write_text(json.dumps(manifest))
                with urllib.request.urlopen(base+'/api/session?dataset='+job['id']) as response:
                    refreshed=json.load(response)
                    self.assertEqual(refreshed['candidates'][0]['spark']['decision'],'READY')
                    self.assertEqual(refreshed['review']['revision'],1)
                self.assertEqual(legacy.snapshot()['revision'],0)
                with urllib.request.urlopen(base+'/api/export?dataset='+job['id']) as response:
                    self.assertEqual(json.load(response)['dataset_id'],job['id'])
                with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(base+'/api/session?dataset=bad')
                self.assertFalse((root/'legacy.jsonl').exists())
            finally:server.shutdown(); server.server_close(); thread.join(); manager.close()


if __name__=='__main__':unittest.main()
