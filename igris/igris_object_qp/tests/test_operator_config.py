import json
import hashlib
from pathlib import Path
import pytest
from igris_object_qp.operator_gui import configured_args
from igris_object_qp.skill_recording import load_recording
from igris_object_qp.ready_trial import plan_operator_ready


ROOT=Path(__file__).resolve().parents[1]


def test_pinned_8125_config_from_different_cwd(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    args=configured_args(['--config',str(ROOT/'config/operator_8125.json')])
    assert '--allow-real-hold' not in args
    ready=ROOT/'skills/ready_20260923.json'
    assert args[args.index('--ready')+1]==str(ready)
    recording=load_recording(ready)
    provenance=json.loads((ROOT/'skills/ready_20260923.provenance.json').read_text())
    assert hashlib.sha256(ready.read_bytes()).hexdigest()==provenance['source_sha256']==provenance['asset_sha256']
    assert len(recording['samples'])==2330
    assert recording['samples'][-1]['t_s']==pytest.approx(12.810447403560635)
    for reverse in (False,True):
        origin=recording['samples'][-1 if reverse else 0]['q31']
        plan=plan_operator_ready(recording,origin,reverse=reverse)
        assert plan.peak<=1.0


def test_config_cannot_arm_real_control(tmp_path):
    config=tmp_path/'config.json';config.write_text(json.dumps({'allow_real_hold':True}))
    with pytest.raises(ValueError,match='authority'):
        configured_args(['--config',str(config)])


def test_explicit_cli_override_last():
    args=configured_args(['--config',str(ROOT/'config/operator_8125.json'),'--port','8140','--allow-real-hold'])
    assert args[-3:]==['--port','8140','--allow-real-hold']


def test_main_record_handover_config_keeps_deployed_assets_and_shared_mailbox():
    import xml.etree.ElementTree as ET
    args = configured_args(['--config', str(ROOT/'config/operator_record_tow_entry_8127.json')])
    ready = Path(args[args.index('--ready')+1])
    assert ready.is_file()
    assert load_recording(ready)['samples'][-1]['t_s'] == pytest.approx(12.810447403560635)
    assert args[args.index('--operator-log-dir')+1] == str(ROOT/'artifacts/operator_events')
    xml = Path(args[args.index('--dds-xml')+1])
    assert xml == ROOT/'config/record_tow_ig17.xml'
    domain = ET.parse(xml).getroot().find('Domain')
    assert domain.find('General/Interfaces/NetworkInterface').get('name') == 'enp3s0'
    assert {p.get('Address') for p in domain.findall('Discovery/Peers/Peer')} == {'192.168.50.247', '192.168.50.163'}
