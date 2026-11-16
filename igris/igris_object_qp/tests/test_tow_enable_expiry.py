import ast
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from igris_object_qp.real_tow3_buttons import RealTow3Buttons
from test_real_tow3_buttons import sample


def test_expired_enable_reports_and_next_press_retries(caplog):
    import igris_object_qp.console_panel as module
    source=Path(module.__file__)
    tree=ast.parse(source.read_text())
    update=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='update')
    block=next(n for n in update.body if isinstance(n,ast.While)
               and 'real_buttons.events.empty' in ast.unparse(n.test))
    buttons=RealTow3Buttons();buttons.set_active(True)
    for ms,pressed in ((1000,False),(1100,False),(1110,True),(1160,True)):
        buttons.consume(sample(ms,pressed))
    assert buttons.enabled
    panel=SimpleNamespace(real_buttons=buttons,requests=SimpleQueue(),error='')
    exec(compile(ast.Module(body=[block],type_ignores=[]),str(source),'exec'),
         dict(self=panel,time=SimpleNamespace(monotonic_ns=lambda:2_000_000_000),__name__=module.__name__))
    assert panel.requests.empty() and not buttons.enabled
    assert '미전달' in panel.error and 'event_ns' in caplog.text
    for ms,pressed in ((1200,False),(1300,False),(1310,True),(1360,True)):
        buttons.consume(sample(ms,pressed))
    assert buttons.events.get()==(True,1360000000)
