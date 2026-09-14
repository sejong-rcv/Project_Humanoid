import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

AGENT=Path(__file__).resolve().parents[1]
CLI=AGENT/'tools/run_logistics_skill.py'

class LogisticsSkillCliTests(unittest.TestCase):
    def invoke(self,payload=None,raw=None):
        text=raw if raw is not None else json.dumps(payload)
        return subprocess.run([sys.executable,str(CLI),'--code-root',str(AGENT)],input=text,text=True,capture_output=True)

    def motion_payload(self):
        def bank(offset):
            return {'zone':'PALLET','reference_id':7,'xy':[[i+offset,0] for i in range(6)],'usable':[True]*6}
        return {'version':1,'operation':'background-motion','records':[{'seconds':0.,'banks':[bank(0)]},{'seconds':.1,'banks':[bank(3)]}]}

    def test_ordered_motion_state_matches_direct_component(self):
        payload=self.motion_payload();completed=self.invoke(payload)
        self.assertEqual(completed.returncode,0,completed.stderr);actual=json.loads(completed.stdout)
        sys.path.insert(0,str(AGENT/'experiments/rolltainer_view'))
        from background_motion import BackgroundMotion
        direct=BackgroundMotion();expected=[direct.step(x['seconds'],x['banks']) for x in payload['records']]
        self.assertEqual(actual['results'],expected);self.assertEqual(actual['record_count'],2)
        self.assertEqual(actual['excluded_count'],0);self.assertEqual(actual['results'][1]['status'],'MOVING')

    def test_task_cycle_preserves_state_within_batch(self):
        records=[{'row':{'frame':0,'image_receive_time_s':0.,'cycle_id':1,'phase':'CHECK_GRASP','fusion_event':'FUSED_GRASP_CANDIDATE'},'motion':{'valid':False,'non_static':None},'banks':[],'fusion':{'event':'FUSED_GRASP_CANDIDATE','target_id':10}}]
        for frame,t in [(3,.1),(6,.2),(9,.3)]:records.append({'row':{'frame':frame,'image_receive_time_s':t,'cycle_id':1,'phase':'CHECK_GRASP'},'motion':{'valid':True,'non_static':True,'reference_id':7},'banks':[],'fusion':{}})
        completed=self.invoke({'version':1,'operation':'task-cycle','records':records})
        self.assertEqual(completed.returncode,0,completed.stderr);result=json.loads(completed.stdout)
        self.assertEqual(result['results'][0]['inference']['operational_stage'],'CHECK_GRASP')
        self.assertEqual(result['results'][-1]['inference']['operational_stage'],'TRANSPORT')
        self.assertEqual(result['results'][-1]['effective_row']['raw_phase'],'CHECK_GRASP')

    def test_separate_invocations_are_fresh_and_repeatable(self):
        first=self.invoke(self.motion_payload());second=self.invoke(self.motion_payload())
        self.assertEqual(first.returncode,0);self.assertEqual(second.returncode,0)
        self.assertEqual(json.loads(first.stdout),json.loads(second.stdout))
        self.assertEqual(json.loads(first.stdout)['results'][0]['status'],'UNAVAILABLE')

    def test_file_io_list_and_validation_errors(self):
        listed=subprocess.run([sys.executable,str(CLI),'--list-operations'],text=True,capture_output=True)
        self.assertEqual(listed.returncode,0);self.assertIn('task-cycle',json.loads(listed.stdout)['operations'])
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'in.json';target=Path(directory)/'out.json';source.write_text(json.dumps(self.motion_payload()))
            completed=subprocess.run([sys.executable,str(CLI),'--code-root',str(AGENT),'--input',str(source),'--output',str(target)],text=True,capture_output=True)
            self.assertEqual(completed.returncode,0,completed.stderr);self.assertEqual(json.loads(target.read_text())['record_count'],2)
        for value in [{'version':1,'operation':'missing','records':[]},{'version':1,'operation':'zone-assignment','records':[{}]}]:
            completed=self.invoke(value);self.assertEqual(completed.returncode,2);self.assertIn('message',json.loads(completed.stderr))
        completed=self.invoke(raw='{');self.assertEqual(completed.returncode,2);self.assertIn('error',json.loads(completed.stderr))

    def test_existing_output_and_input_file_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'input.json';target=root/'output.json'
            source_text=json.dumps(self.motion_payload());source.write_text(source_text);target.write_text('keep-me')
            command=[sys.executable,str(CLI),'--code-root',str(AGENT),'--input',str(source),'--output',str(target)]
            completed=subprocess.run(command,text=True,capture_output=True)
            self.assertEqual(completed.returncode,2);self.assertEqual(target.read_text(),'keep-me')
            completed=subprocess.run(command[:-1]+[str(source)],text=True,capture_output=True)
            self.assertEqual(completed.returncode,2);self.assertEqual(source.read_text(),source_text)

    def test_path_dependency_and_structural_errors_are_json(self):
        missing=subprocess.run([sys.executable,str(CLI),'--input','/definitely/missing/logistics.json'],text=True,capture_output=True)
        self.assertEqual(missing.returncode,2);self.assertEqual(json.loads(missing.stderr)['error'],'FileNotFoundError')
        with tempfile.TemporaryDirectory() as directory:
            module_dir=Path(directory)/'experiments/rolltainer_view';module_dir.mkdir(parents=True)
            dependency=subprocess.run([sys.executable,str(CLI),'--code-root',directory],input=json.dumps(self.motion_payload()),text=True,capture_output=True)
            self.assertEqual(dependency.returncode,2);self.assertIn(json.loads(dependency.stderr)['error'],['ModuleNotFoundError','ImportError'])
        bad=[
            {'version':1,'operation':'background-motion','records':[{'seconds':'now','banks':[]}]},
            {'version':1,'operation':'background-motion','records':[{'seconds':0.,'banks':['bad']}]},
            {'version':1,'operation':'zone-assignment','records':[{'row':{},'banks':'bad'}]},
            {'version':1,'operation':'task-cycle','records':[{'row':{'image_receive_time_s':0.},'motion':{},'banks':[],'fusion':'bad'}]},
        ]
        for payload in bad:
            completed=self.invoke(payload);self.assertEqual(completed.returncode,2);self.assertIn('message',json.loads(completed.stderr))
        for raw in ['{"version":1,"operation":"background-motion","records":[{"seconds":NaN,"banks":[]}]}',
                    '{"version":1,"operation":"background-motion","records":[{"seconds":Infinity,"banks":[]}]}']:
            completed=self.invoke(raw=raw);self.assertEqual(completed.returncode,2);self.assertIn('non-finite',json.loads(completed.stderr)['message'])

    def test_nonfinite_component_output_is_explicitly_normalized(self):
        spec=importlib.util.spec_from_file_location('run_logistics_skill',CLI);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        safe,count=module.json_safe({'measurement':float('nan'),'other':1.})
        self.assertEqual(safe,{'measurement':None,'other':1.});self.assertEqual(count,1)

if __name__=='__main__':unittest.main()
