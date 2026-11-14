"""HTTP diagnostics and browser rendering without cameras or robot transport."""

import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from lerobot.robots.igris_c.act_diagnostics import InferenceDiagnostics
from lerobot.robots.igris_c.act_web import ActWebControl, ObservationPreview, PAGE


def sample_diagnostic(now, *, seq=1, previous=None):
    tracker = InferenceDiagnostics()
    action = np.zeros(17)
    if previous is not None:
        tracker.update(seq=0, generation=2, observed=now - .07, started=now - .06,
                       finished=now - .05, action=previous,
                       sensors={"mode": "live", "sensors": {}},
                       inference={"forwards_this_call": 1, "output_source": "fresh_forward"})
    return tracker.update(
        seq=seq, generation=2, observed=now - .02, started=now - .01, finished=now,
        action=action,
        sensors={"mode": "live", "sensors": {"head_cam": {
            "kind": "camera", "source": "fixture", "frame_id": 12,
            "received_at": now - .02, "receive_events": [now - .02],
        }}},
        inference={"forwards_this_call": 1, "output_source": "fresh_forward",
                   "temporal_ensemble_coeff": .01, "n_action_steps": 1},
    )


class DiagnosticTransport(unittest.TestCase):
    def test_image_contention_drops_only_pixels_and_keeps_diagnostics(self):
        preview = ObservationPreview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        preview.lock.acquire()
        try:
            accepted = preview.publish({"observation.images.head_cam": np.zeros((2, 3, 3), np.uint8)},
                                       1, 1., 1.1, diagnostics={"seq": 1, "finished": 1.1})
        finally:
            preview.lock.release()
        self.assertFalse(accepted)
        self.assertEqual(preview.diagnostics.read(), {"seq": 1, "finished": 1.1})
        self.assertIsNone(preview.read())


class DiagnosticWeb(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        pose = self.folder / "pose.json"
        pose.write_text(json.dumps({"name": "fixture"}))
        cfg = {"checkpoint": "unused", "device": "cpu", "input_mode": "sample",
               "output_mode": "shadow", "pregrasp_pose": str(pose), "web_port": 0,
               "web_host": "127.0.0.1", "velocity_limit_gate": False}
        policies = {"test": {"name": "fixture", "status": "ready", "checkpoint": "unused",
                             "pose_file": str(pose), "pose_name": "fixture", "images": {"head_cam": (2, 3, 3)}}}
        self.control = ActWebControl(cfg, self.folder, policies=policies)
        self.addCleanup(self.control.close)

    def test_no_measurement_is_unknown_and_status_read_does_not_start(self):
        snapshot = self.control.snapshot()
        self.assertIsNone(snapshot["diagnostics"]["result_hz"])
        self.assertIsNone(snapshot["diagnostics"]["model_forward_hz"])
        self.assertFalse(snapshot["diagnostics"]["available"])
        self.assertFalse(snapshot["velocity_limit_gate"])
        self.assertFalse(self.control.started.is_set())
        self.assertFalse(snapshot["hardware_executed"])

    def test_snapshot_ages_and_hz_decay_without_a_new_preview_or_result(self):
        preview = self.control.start_preview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        now = time.monotonic()
        preview.diagnostics.publish(sample_diagnostic(now))
        self.control.update("policy", sender_diagnostics={"policy_seq": 1, "applied_seq": 1,
                            "observed": now - .02, "applied_at": now,
                            "replan_status": "applied"})
        with patch("lerobot.robots.igris_c.act_web.time.monotonic", return_value=now + .01):
            fresh = self.control.snapshot()
        with patch("lerobot.robots.igris_c.act_web.time.monotonic", return_value=now + 3.):
            stale = self.control.snapshot()
        self.assertIsNone(fresh["observation"])
        self.assertEqual(fresh["diagnostics"]["result_status"], "fresh")
        self.assertGreater(fresh["diagnostics"]["result_hz"], 0)
        self.assertEqual(stale["diagnostics"]["result_status"], "stale")
        self.assertEqual(stale["diagnostics"]["result_hz"], 0)
        self.assertEqual(stale["diagnostics"]["model_forward_hz"], 0)
        self.assertGreater(stale["diagnostics"]["last_result_age_ms"], 2900)
        self.assertEqual(stale["diagnostics"]["sensors"][0]["status"], "stale")

    def test_same_new_output_and_rejected_trajectory_remain_separate(self):
        preview = self.control.start_preview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        now = time.monotonic()
        preview.diagnostics.publish(sample_diagnostic(now, previous=np.zeros(17)))
        self.control.update("policy", sender_diagnostics={"policy_seq": 1, "applied_seq": 0,
                            "observed": now - .02, "applied_at": now - .07,
                            "replan_status": "rejected", "replan_rejections": 3,
                            "last_replan_error": "acceleration limit", "goal_gap_rad": .2})
        view = self.control.snapshot()["diagnostics"]
        self.assertTrue(view["output_exact_same"])
        self.assertEqual(view["result_status"], "fresh")
        self.assertEqual(view["model_status"], "fresh_forward")
        self.assertEqual(view["sender"]["status"], "retained_trajectory")
        self.assertEqual(view["sender"]["last_replan_error"], "acceleration limit")

    def test_model_selection_clears_previous_diagnostics(self):
        preview = self.control.start_preview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        preview.diagnostics.publish(sample_diagnostic(time.monotonic()))
        self.control.update("finished", sender_diagnostics={"replan_status": "rejected"})
        self.control.stop_preview()
        self.assertTrue(self.control.snapshot()["diagnostics"]["available"])
        self.control.select_policy("test")
        cleared = self.control.snapshot()
        self.assertFalse(cleared["diagnostics"]["available"])
        self.assertNotIn("sender_diagnostics", cleared)
        self.assertFalse(self.control.started.is_set())


@unittest.skipUnless(shutil.which("node"), "Node is used only for the isolated browser renderer check")
class DiagnosticRendering(unittest.TestCase):
    def test_renderer_distinguishes_repeated_output_reuse_and_stalled_command(self):
        script = PAGE.split("const resultLabels=", 1)[1].split("function draw(s){", 1)[0]
        script = "const resultLabels=" + script
        fixture = r'''
const assert = require('assert').strict;
class Element {
 constructor(){this.textContent='';this.children=[];this.style={};this.className='';this.hidden=false;}
 append(...nodes){this.children.push(...nodes);}
 replaceChildren(...nodes){this.children=nodes;}
}
const nodes=new Map();
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id);},createElement(){return new Element();}};
const names={head_cam:'Ego camera'},put=(id,value)=>document.getElementById(id).textContent=value;
'''
        checks = r'''
const d={available:true,result_hz:15,model_forward_hz:15,last_result_age_ms:20,last_forward_age_ms:20,
 result_status:'fresh',model_status:'fresh_forward',output_source:'fresh_forward',
 result_count:20,forward_count:20,seq:19,output_exact_same:true,output_near_same:true,
 output_repeat_streak:4,max_action_delta_rad:0,sender:{status:'retained_trajectory',policy_seq:19,applied_seq:10,
 accepted_result_age_ms:20,applied_age_ms:800,replan_rejections:9,last_replan_error:'acceleration limit',goal_gap_rad:.2},
 sensors:[{name:'head_cam',frame_id:12,input_hz:15,receive_hz:30,receive_age_ms:20,status:'reused',frame_reused:true,reuse_count:3,used_on_last_forward:true}]};
drawDiagnostics({phase:'policy',velocity_limit_gate:false,diagnostics:d});
assert.equal(nodes.get('model-forward-hz').textContent,'15.0');
assert.equal(nodes.get('policy-result-hz').textContent,'15.0');
assert.match(nodes.get('output-repeat').textContent,/값이 완전히 같음/);
assert.match(nodes.get('sender-health').textContent,/적용 거부/);
assert.match(nodes.get('sender-reason').textContent,/acceleration limit/);
assert.equal(nodes.get('sender-reason').hidden,false);
assert.match(nodes.get('velocity-gate').textContent,/OFF/);
assert.match(nodes.get('sensor-diagnostics').children[0].children[5].textContent,/재사용/);
drawDiagnostics({phase:'policy',diagnostics:{...d,model_status:'cached_action_chunk',model_forward_hz:0,
 output_source:'cached_action_chunk',sender:{status:'stale_hold',accepted_result_age_ms:900}}});
assert.match(nodes.get('model-health').textContent,/action chunk/);
assert.match(nodes.get('sender-health').textContent,/새 결과 없음/);
drawDiagnostics({phase:'policy',diagnostics:{...d,sensors:[{...d.sensors[0],model_input:false,status:'stale'}]}});
assert.match(nodes.get('sensor-diagnostics').children[0].children[0].textContent,/모니터링용/);
assert.equal(nodes.get('sensor-diagnostics').children[0].children[1].textContent,'—');
assert.equal(nodes.get('sensor-diagnostics').children[0].children[6].textContent,'모델 미사용');

drawDiagnostics({phase:'idle',diagnostics:{available:false,result_hz:null,model_forward_hz:null,
 output_exact_same:false,max_action_delta_rad:null,sensors:[]}});
assert.equal(nodes.get('model-forward-hz').textContent,'—');
assert.match(nodes.get('output-repeat').textContent,/측정 대기/);
diagnosticsDisconnected();
assert.equal(nodes.get('policy-result-hz').textContent,'—');
assert.match(nodes.get('result-health').textContent,/연결 끊김/);
assert.match(nodes.get('sensor-diagnostics').children[0].children[0].textContent,/측정 불가/);
'''
        result = subprocess.run([shutil.which("node"), "-e", fixture + script + checks],
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
