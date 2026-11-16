"""Exercise the actual GUI construction without DDS, meshes or robot workers."""
import ast
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
import time


class Gui:
    def __init__(self):
        self.path = []
        self.items = []

    def __getattr__(self, method):
        def add(label='tabs', *args, **kwargs):
            item = Handle(self, method, label, tuple(self.path), kwargs)
            self.items.append(item)
            return item
        return add


class Handle:
    def __init__(self, gui, kind, label, path, options):
        self.gui, self.kind, self.label, self.path = gui, kind, label, path
        self.options = options
        self.value=options.get('initial_value')
        self.disabled=options.get('disabled',False)

    def __enter__(self):
        self.gui.path.append(self.label)
        return self

    def __exit__(self, *args):
        self.gui.path.pop()

    def on_click(self, callback):
        self.callback = callback

    def on_update(self, callback):
        self.update_callback = callback

    def on_hold(self, callback, callback_hz=10.0):
        self.hold_callback=callback;self.hold_callback_hz=callback_hz

    def add_tab(self,label):
        return self.gui.add_tab(label)


def test_compact_operator_layout_preserves_callbacks():
    source = Path(__file__).parents[1] / 'src/igris_object_qp/operator_panel.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OperatorPanel')
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    block = next(n for n in init.body if isinstance(n, ast.With))
    gui = Gui()
    panel = SimpleNamespace(hold_session=object(), requests=SimpleQueue())
    actions = SimpleQueue()
    namespace = dict(self=panel, server=SimpleNamespace(gui=gui), profile='test.toml',
                     mock=False, actions=actions, time=time,
                     URDF_JOINT_NAMES=[str(i) for i in range(31)])
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(source), 'exec'), namespace)
    for attribute, request in (
        ('connect_button', 'connect'), ('resume_button', 'resume_low'),
        ('tow3_enable', 'tow3_enable'), ('tow3_pause', 'tow3_pause'),
        ('prepare_button', 'prepare_hold'), ('ready_button', 'ready_tow3_trial'),
        ('enable_hold', 'enable_hold'), ('shoulder_button', 'shoulder_trial'),
    ):
        getattr(panel, attribute).callback(None)
        assert panel.requests.get_nowait() == request
    stop = next(i for i in gui.items if i.label == '제어 종료 → 송신 해제 (전신 Hold 없음)')
    assert stop.path[-1] == '🎮 조작'
    stop.callback(None)
    assert panel.requests.get_nowait() == 'stop_hold'
    assert len(panel.hold_status.path) == 1
    assert len(panel.telemetry_warning.path) == 1
    assert panel.telemetry_warning.visible is False
    assert len(panel.shoulder_button.path) == 3
    assert len(panel.age.path) == 3
    assert '⚙️ 고급 제어' in panel.age.path
    assert '⚙️ 고급 제어' in panel.shoulder_button.path
    assert all('⚙️ 고급 제어' in field.path for field in panel.fields.values())
    assert '⚙️ 고급 제어' in panel.resume_button.path
    assert '⚙️ 고급 제어' in panel.tow3_enable.path
    assert '⚙️ 고급 제어' in panel.home_preset.path
    assert '⚙️ 고급 제어' in panel.walk_preset.path
    assert '⚙️ 고급 제어' in panel.torque_off_button.path
    folders = [i for i in gui.items if i.kind == 'add_folder' and i.path]
    assert folders and all(i.options['expand_by_default'] is False for i in folders)
    assert panel.requests.empty() and actions.empty()
