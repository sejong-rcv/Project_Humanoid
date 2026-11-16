"""Validate the reusable capture trigger without starting DDS or a recorder."""
import importlib.util
import json
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('capture_on_tow3',
    Path(__file__).resolve().parents[1]/'scripts/capture_on_tow3.py')
capture=importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


@pytest.mark.parametrize('packet',[
    None, [], {}, {'received_ns':True,'q':[0.]*31},
    {'received_ns':1,'q':[]}, {'received_ns':1,'q':None},
    {'received_ns':1,'q':[0.]*31},
    {'received_ns':2_000_000_001,'q':[0.]*31},
])
def test_invalid_stale_or_future_input_does_not_trigger(tmp_path,packet):
    path=tmp_path/'input.json';path.write_text(json.dumps(packet))
    assert capture.read_input(path,now_ns=2_000_000_000) is None


def test_fresh_sample_reports_its_original_receive_stamp(tmp_path):
    path=tmp_path/'input.json'
    path.write_text(json.dumps(dict(received_ns=1_900_000_000,q=[0.]*31)))
    assert capture.read_input(path,now_ns=2_000_000_000)==1_900_000_000
    assert capture.read_input(tmp_path/'missing',now_ns=2_000_000_000) is None
