import json
from queue import Full
from types import SimpleNamespace

from igris_object_qp.button_diagnostics import ButtonDiagnostics


def test_jsonl_writer_flushes_records_on_close(tmp_path):
    diagnostics=ButtonDiagnostics(tmp_path,capacity=4)
    diagnostics.record('raw_edge',received_ns=123,reason='edge')
    diagnostics.close()
    rows=[json.loads(line) for line in diagnostics.path.read_text().splitlines()]
    assert rows[0]['event']=='raw_edge' and rows[0]['received_ns']==123
    assert isinstance(rows[0]['logged_ns'],int) and isinstance(rows[0]['monotonic_ns'],int)
    assert diagnostics.snapshot()['dropped']==0


def test_bounded_sink_drops_and_fails_open(tmp_path):
    diagnostics=ButtonDiagnostics(tmp_path,capacity=1);diagnostics.close()
    diagnostics.queue=SimpleNamespace(put_nowait=lambda record:(_ for _ in ()).throw(Full()))
    diagnostics.record('raw_edge',reason='test')
    assert diagnostics.dropped==1


def test_unwritable_target_is_reported_not_raised(tmp_path):
    target=tmp_path/'not-a-directory';target.write_text('occupied')
    diagnostics=ButtonDiagnostics(target)
    diagnostics.record('dispatch',result='success')
    diagnostics.close()
    assert diagnostics.errors>=1 and diagnostics.last_error
