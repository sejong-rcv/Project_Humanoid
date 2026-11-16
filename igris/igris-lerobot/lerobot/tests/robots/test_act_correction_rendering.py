"""Render correction evidence without starting models or robot transports."""

import shutil
import subprocess
import unittest

from lerobot.robots.igris_c.act_web import PAGE


@unittest.skipUnless(shutil.which("node"), "Node is used for the isolated browser renderer")
class CorrectionRendering(unittest.TestCase):
    def render(self, checks):
        self.assertTrue("const correctionStates=" in PAGE, "Correction renderer is missing")
        script = "const correctionStates=" + PAGE.split("const correctionStates=", 1)[1].split("function draw(s){", 1)[0]
        self.assertNotIn("?.", script, "Correction renderer must parse on the deployed Node 12 runtime")
        self.assertNotIn("??", script, "Correction renderer must parse on the deployed Node 12 runtime")
        fixture = r'''
const assert=require('assert').strict;
class Element {
 constructor(){this.textContent='';this.children=[];this.className='';this.hidden=false;this.style={};}
 append(...nodes){this.children.push(...nodes);}
 replaceChildren(...nodes){this.children=nodes;}
 set innerHTML(value){throw new Error('Correction data must not be interpreted as HTML');}
}
const nodes=new Map();
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id);},createElement(){return new Element();}};
const put=(id,value)=>document.getElementById(id).textContent=value;
function diagnosticPill(id,text,tone){const node=document.getElementById(id);node.textContent=text;node.className='diag-pill '+tone;}
function event(size=17, overrides={}) {
 const axes=size===14?Array.from({length:14},(_,i)=>i+15):[0,1,2,...Array.from({length:14},(_,i)=>i+15)];
 return {id:1,policy_id:'test',generation:0,policy_seq:0,at:100,elapsed_s:0,
  replan_status:'applied',applied_seq:0,holding:false,max_correction_rad:.021143,
  changed_axes:[25],rows:axes.map(axis=>({axis,name:axis===25?'right_elbow_pitch':'joint_'+axis,
   requested:axis===25?-2.001143:0,corrected:axis===25?-1.98:0,delta:axis===25?0.021143:0,
   trajectory_target:axis===25?-1.98:0,command:axis===25?-1.99:0})),...overrides};
}
function state(e, overrides={}) {return {phase:'policy',correction_log:{capacity:30,total_events:1,latest:e,events:[e],
 current:{policy_seq:e.policy_seq,generation:e.generation,projected:true,holding:false,replan_status:e.replan_status,applied_seq:e.applied_seq}},...overrides};}
'''
        result = subprocess.run([shutil.which("node"), "-e", fixture + script + checks],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_all_axes_and_zero_values_preserve_before_after_and_command_distinction(self):
        self.render(r'''
for(const size of [17,14]) {
 const e=event(size,{id:size});drawCorrections(state(e));
 const rows=nodes.get('correction-targets').children;
 assert.equal(rows.length,size);
 const elbow=rows.find(row=>row.children[0].textContent.includes('SDK 25'));
 assert.match(elbow.className,/changed/);
 assert.deepEqual(elbow.children.slice(1).map(cell=>cell.textContent),['-2.001143','-1.980000','+0.021143','-1.980000','-1.990000']);
 const unchanged=rows.find(row=>row!==elbow);
 assert.equal(unchanged.children[1].textContent,'0.000000');
 assert.equal(unchanged.children[2].textContent,'0.000000');
 assert.equal(unchanged.children[3].textContent,'0.000000');
 assert.match(nodes.get('correction-event-info').textContent,/#0/);
 assert.match(nodes.get('correction-event-info').textContent,/세대 0/);
 assert.match(nodes.get('correction-event-info').textContent,/0.000 s/);
}
''')

    def test_rejected_target_and_retained_trajectory_are_not_claimed_as_executed(self):
        self.render(r'''
const e=event(17,{replan_status:'rejected',policy_seq:7,applied_seq:6});
e.rows.find(row=>row.axis===25).trajectory_target=-1.9;
drawCorrections(state(e));
assert.match(nodes.get('correction-event-state').textContent,/거부.*이전 궤적 유지/);
assert.match(nodes.get('correction-event-state').className,/bad/);
assert.match(nodes.get('correction-event-info').textContent,/채택 결과 #6/);
assert.equal(nodes.get('correction-targets').children.find(row=>row.children[0].textContent.includes('SDK 25')).children[4].textContent,'-1.900000');
drawCorrections(state({...e,id:2,replan_status:'unchanged_goal'}));
assert.match(nodes.get('correction-event-state').textContent,/동일한 목표/);
assert.doesNotMatch(nodes.get('correction-event-state').textContent,/거부/);
''')

    def test_latest_event_is_retained_when_correction_ends_execution_stops_or_connection_drops(self):
        self.render(r'''
const e=event();const s=state(e);drawCorrections(s);
s.correction_log.current.projected=false;s.correction_log.current.policy_seq=1;
drawCorrections(s);
assert.match(nodes.get('correction-current').textContent,/현재 목표 보정 없음/);
assert.equal(nodes.get('correction-targets').children.length,17);
assert.match(nodes.get('correction-event-info').textContent,/#0/);
drawCorrections({...s,phase:'error'});
assert.match(nodes.get('correction-current').textContent,/중단.*마지막/);
assert.equal(nodes.get('correction-targets').children.length,17);
correctionsDisconnected();
assert.match(nodes.get('correction-current').textContent,/연결 끊김/);
assert.equal(nodes.get('correction-targets').children.length,17);
drawCorrections({phase:'idle',correction_log:{capacity:30,total_events:0,latest:null,events:[],current:null}});
assert.match(nodes.get('correction-targets').children[0].children[0].textContent,/보정 기록 없음/);
assert.equal(nodes.get('correction-targets').children[0].children[0].colSpan,6);
assert.equal(nodes.get('correction-summary').hidden,true);
''')

    def test_history_uses_safe_text_and_distinguishes_latest_event_from_current_hold(self):
        self.render(r'''
const e=event(14,{policy_id:'<img src=x onerror=alert(1)>'});
e.rows.find(row=>row.axis===25).name='<script>alert(1)</script>';
const s=state(e);s.correction_log.current.holding=true;
s.correction_log.events=[e,{...e,id:0,policy_seq:3,replan_status:'waiting',applied_seq:-1}];
s.correction_log.total_events=31;drawCorrections(s);
assert.match(nodes.get('correction-current').textContent,/마지막 명령 유지/);
assert.match(nodes.get('correction-event-info').textContent,/<img src=x onerror=alert\(1\)>/);
const log=nodes.get('correction-history').children;
assert.equal(log.length,2);
assert.match(log[0].children[1].textContent,/<script>alert\(1\)<\/script>/);
assert.match(log[0].children[1].textContent,/-2.001143 → -1.980000/);
assert.match(log[1].children[0].textContent,/대기/);
assert.match(nodes.get('correction-count').textContent,/31/);
assert.match(nodes.get('correction-summary').textContent,/<script>alert\(1\)<\/script>/);
''')

    def test_current_application_can_advance_after_frozen_first_event(self):
        self.render(r'''
const e=event(17,{replan_status:'waiting',policy_seq:7,applied_seq:6});
const s=state(e);drawCorrections(s);
assert.match(nodes.get('correction-event-state').textContent,/대기/);
assert.match(nodes.get('correction-current').textContent,/대기/);
s.correction_log.current.replan_status='applied';
s.correction_log.current.applied_seq=7;
drawCorrections(s);
assert.match(nodes.get('correction-current').textContent,/현재 목표 보정됨.*궤적에 채택/);
assert.match(nodes.get('correction-current').className,/good/);
assert.match(nodes.get('correction-event-state').textContent,/대기/);
assert.match(nodes.get('correction-event-info').textContent,/채택 결과 #6/);
assert.match(nodes.get('correction-history').children[0].children[0].textContent,/대기/);
''')

    def test_changed_axis_summary_is_visible_without_scrolling_the_full_table(self):
        self.render(r'''
const e=event();e.changed_axes=[18,25];
Object.assign(e.rows.find(row=>row.axis===18),{name:'left_elbow_pitch',requested:-2.001,corrected:-1.98,delta:.021});
drawCorrections(state(e));
const summary=nodes.get('correction-summary');
assert.equal(summary.hidden,false);
assert.equal(summary.textContent.split('\n').length,2);
assert.match(summary.textContent,/left_elbow_pitch \[SDK 18\] -2.001000 → -1.980000/);
assert.match(summary.textContent,/right_elbow_pitch \[SDK 25\] -2.001143 → -1.980000/);
assert.doesNotMatch(summary.textContent,/joint_0/);
''')

    def test_threshold_warning_keeps_trajectory_status_and_historical_record_separate(self):
        self.render(r'''
const warnings=[{axis:25,name:'right_elbow_pitch',requested:-2.010964,corrected:-1.98,correction_rad:.030964,threshold_rad:.03},
 {axis:26,name:'right_wrist_yaw',requested:-1.59,corrected:-1.569999,correction_rad:.020001,threshold_rad:.01}];
const e=event(17,{replan_status:'rejected',policy_seq:7,applied_seq:6,correction_warnings:warnings});
const s=state(e);s.correction_log.current.correction_warnings=warnings;drawCorrections(s);
assert.equal(nodes.get('correction-current-warning').hidden,false);
assert.match(nodes.get('correction-current-warning').textContent,/경고.*2축/);
assert.match(nodes.get('correction-current-warning').textContent,/중단하지 않음/);
assert.equal(nodes.get('correction-event-warning').hidden,false);
assert.match(nodes.get('correction-event-warning').textContent,/right_elbow_pitch.*0.030964.*0.030000/);
assert.match(nodes.get('correction-event-warning').textContent,/right_wrist_yaw.*0.020001.*0.010000/);
assert.match(nodes.get('correction-event-state').textContent,/거부.*이전 궤적 유지/);
assert.match(nodes.get('correction-history').children[0].children[2].textContent,/0.030964/);
s.correction_log.current.correction_warnings=[];s.correction_log.current.projected=false;drawCorrections(s);
assert.equal(nodes.get('correction-current-warning').hidden,true);
assert.equal(nodes.get('correction-event-warning').hidden,false);
assert.match(nodes.get('correction-event-warning').textContent,/이 보정 기록/);
s.correction_log.current.correction_warnings=warnings;drawCorrections({...s,phase:'error'});
assert.equal(nodes.get('correction-current-warning').hidden,true);
assert.equal(nodes.get('correction-event-warning').hidden,false);
correctionsDisconnected();
assert.equal(nodes.get('correction-current-warning').hidden,true);
''')


if __name__ == "__main__":
    unittest.main()
