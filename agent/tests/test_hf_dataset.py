import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

AGENT=Path(__file__).resolve().parents[1]
SCRIPT=AGENT/'tools/hf_dataset.py'
spec=importlib.util.spec_from_file_location('hf_dataset',SCRIPT)
hf=importlib.util.module_from_spec(spec);spec.loader.exec_module(hf)
SHA='a'*40

class FakeApi:
    def __init__(self,sha=SHA,error=None):self.sha=sha;self.error=error;self.calls=[]
    def dataset_info(self,**kwargs):
        self.calls.append(kwargs)
        if self.error:raise self.error
        return SimpleNamespace(sha=self.sha)

class HfDatasetTests(unittest.TestCase):
    def test_normalizes_id_and_dataset_url(self):
        self.assertEqual(hf.normalize_dataset_id('owner/name'),'owner/name')
        self.assertEqual(hf.normalize_dataset_id('https://huggingface.co/datasets/owner/name/'),'owner/name')
        self.assertEqual(hf.normalize_dataset_id('https://www.huggingface.co/datasets/owner/name.git'),'owner/name')
        for bad in ['', 'name', 'a/b/c', 'https://example.com/datasets/a/b', 'https://huggingface.co/a/b']:
            with self.subTest(bad=bad),self.assertRaises(hf.DatasetInputError):hf.normalize_dataset_id(bad)

    def test_remote_resolution_pins_exact_sha_with_fake_client(self):
        api=FakeApi();calls=[]
        def download(**kwargs):
            calls.append(kwargs);path=Path(kwargs['local_dir']);path.mkdir();(path/'data.json').write_text('{}');return str(path)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'run';result=hf.materialize_dataset('owner/name','release',out,api=api,snapshot_download_fn=download)
            self.assertEqual(api.calls,[{'repo_id':'owner/name','revision':'release'}])
            self.assertEqual(calls,[{'repo_id':'owner/name','repo_type':'dataset','revision':SHA,'local_dir':str(out/'snapshot')}])
            self.assertEqual(result['resolved_sha'],SHA);self.assertEqual(result['status'],'DONE')
            self.assertTrue(Path(result['snapshot_path']).is_dir());self.assertEqual(json.loads((out/'metadata.json').read_text()),result)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'run';out.mkdir();sentinel=out/'keep';sentinel.write_text('unchanged')
            with self.assertRaises(FileExistsError):hf.materialize_dataset('owner/name','main',out,api=FakeApi(),snapshot_download_fn=lambda **_:None)
            self.assertEqual(sentinel.read_text(),'unchanged');self.assertFalse((out/'metadata.json').exists())

    def test_remote_failure_writes_failed_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'run'
            with self.assertRaises(RuntimeError):hf.materialize_dataset('owner/name','main',out,api=FakeApi(error=RuntimeError('offline')),snapshot_download_fn=lambda **_:None)
            metadata=json.loads((out/'metadata.json').read_text())
            self.assertEqual(metadata['status'],'FAILED');self.assertEqual(metadata['error']['type'],'RuntimeError')
            self.assertNotIn('token',json.dumps(metadata).lower())

    def test_local_snapshot_is_explicit_and_not_copied(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);local=root/'existing';local.mkdir();(local/'sample').write_text('x');out=root/'run'
            result=hf.materialize_dataset('owner/name','main',out,local_dataset=local)
            self.assertEqual(result['source'],'local_existing_snapshot');self.assertFalse(result['remote_provenance'])
            self.assertIsNone(result['resolved_sha']);self.assertEqual(result['snapshot_path'],str(local.resolve()))
            self.assertFalse((out/'snapshot').exists())

    def test_new_output_cannot_be_mistaken_for_existing_local_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'same'
            with self.assertRaises(hf.DatasetInputError):hf.materialize_dataset('owner/name','main',out,local_dataset=out)
            self.assertEqual(json.loads((out/'metadata.json').read_text())['status'],'FAILED')

    def test_cli_help_and_failed_local_input(self):
        help_run=subprocess.run([sys.executable,str(SCRIPT),'--help'],text=True,capture_output=True)
        self.assertEqual(help_run.returncode,0);self.assertIn('--local-dataset',help_run.stdout)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'run'
            failed=subprocess.run([sys.executable,str(SCRIPT),'owner/name','--output',str(out),'--local-dataset',str(Path(directory)/'missing')],text=True,capture_output=True)
            self.assertEqual(failed.returncode,2);self.assertEqual(json.loads(failed.stderr)['status'],'FAILED')
            self.assertEqual(json.loads((out/'metadata.json').read_text())['status'],'FAILED')

if __name__=='__main__':unittest.main()
