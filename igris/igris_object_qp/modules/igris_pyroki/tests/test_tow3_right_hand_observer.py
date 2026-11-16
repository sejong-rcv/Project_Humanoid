import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest


def test_launcher_isolates_tow3_discovery_from_shared_sdk_config(tmp_path, monkeypatch):
    import json
    import subprocess
    import xml.etree.ElementTree as ET
    from urllib.parse import urlparse, unquote
    repo = Path(__file__).parents[1]
    # Intercept only the interpreter boundary: execute the real launcher and
    # inspect the actual environment, without starting DDS during this test.
    spy = tmp_path/'python-spy'
    spy.write_text('#!/usr/bin/env python3\nimport os,json\nprint(json.dumps(dict(uri=os.environ["CYCLONEDDS_URI"])))\n')
    spy.chmod(0o755)
    monkeypatch.setenv('IGRIS_SDK_PYTHON',str(spy))
    monkeypatch.setenv('CYCLONEDDS_URI','file:///shared-sdk/robot-only.xml')
    monkeypatch.delenv('IGRIS_TOW3_CYCLONEDDS_URI',raising=False)
    def launch():
        result = subprocess.run(['bash',str(repo/'scripts/run_tow3_right_hand_observer.sh')],
                                capture_output=True,text=True,check=True)
        return json.loads(result.stdout.splitlines()[-1])['uri']
    uri = launch()
    assert uri != 'file:///shared-sdk/robot-only.xml'
    config = ET.parse(unquote(urlparse(uri).path))
    peers = [p.attrib['Address'] for p in config.findall('.//Peer')]
    assert '192.168.99.26' in peers
    assert '192.168.99.17' not in peers
    monkeypatch.setenv('IGRIS_TOW3_CYCLONEDDS_URI','file:///explicit-tow3.xml')
    assert launch() == 'file:///explicit-tow3.xml'


def module():
    path = Path(__file__).parents[1]/'experiments/tow3_right_hand_observer.py'
    spec = importlib.util.spec_from_file_location('observer',path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_observer_extracts_right_arm_only_and_never_constructs_writer():
    observer = module()
    calls = []
    class Factory:
        @classmethod
        def Instance(cls): return cls()
        def Init(self, domain, namespace): calls.append((domain,namespace))
        def IsInitialized(self): return True
    class Subscriber:
        def __init__(self, topic, qos): calls.append(topic)
        def init(self, callback): self.callback = callback; return True
    # Deliberately no publisher/streamer methods. Only subscriber API permitted.
    sdk = SimpleNamespace(ChannelFactory=Factory, LowCmdSubscriber=Subscriber,
                          QosProfile=SimpleNamespace(SensorData=lambda: object()))
    received = []
    factory, sub = observer.subscribe(sdk,0,'igris_c_IG18',received.append)
    assert calls == [(0,'igris_c_IG18'),'rt/lowcmd']
    motors = [SimpleNamespace(q=lambda i=i: i/100) for i in range(31)]
    sub.callback(SimpleNamespace(motors=lambda: motors))
    packet = observer.make_packet(received[0],source='tow3:test',sequence=3,sent_at=10.)
    np.testing.assert_allclose(packet['right_q'],[.22,.23,.24,.25,.26,.27,.28])
    assert packet['sent_at'] == 10.
    motors[22] = SimpleNamespace(q=lambda:float('nan'))
    with pytest.raises(ValueError):
        observer.make_packet(received[0],source='tow3:test',sequence=4,sent_at=10.)
