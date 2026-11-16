import importlib.util
from pathlib import Path

import pytest


def load_runner():
    path = Path(__file__).parents[1] / "experiments/run_room_isaac.py"
    assert path.exists(), "room runner is not implemented"
    spec = importlib.util.spec_from_file_location("room_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_engine_selection_supports_physx_only_runtime():
    runner = load_runner()
    source = 'SimulationManager.switch_physics_engine("physx")\nresult = 240\n'
    adapted = runner.adapt_source(source)
    namespace = {"SimulationManager": type("PhysxOnly", (), {})}
    exec(adapted, namespace)
    assert namespace["result"] == 240


def test_engine_selection_retained_when_available():
    runner = load_runner()
    class Manager:
        @staticmethod
        def switch_physics_engine(engine):
            Manager.selected = engine
    exec(runner.adapt_source('SimulationManager.switch_physics_engine("physx")\n'),
         {"SimulationManager": Manager})
    assert Manager.selected == "physx"


def test_changed_upstream_script_is_not_silently_adapted():
    with pytest.raises(ValueError):
        load_runner().adapt_source("print('different runner')")


def test_legacy_close_preserves_failure_exit_status():
    runner = load_runner()
    class App:
        closed = False
        def close(self):
            self.closed = True
    app = App()
    with pytest.raises(SystemExit) as error:
        runner.close_app(app, exit_code=1)
    assert error.value.code == 1
    assert app.closed


def test_cleanup_cannot_hide_capture_exception():
    runner = load_runner()
    class App:
        def close(self): pass
    with pytest.raises(SystemExit) as error:
        try:
            raise ValueError('capture failed')
        finally:
            runner.close_app(App(), exit_code=0)
    assert error.value.code == 1


def test_detach_gets_path_instead_of_texture_object():
    runner = load_runner()
    class Texture:
        path = "/Render/Product"
    class RGB:
        def detach(self, paths):
            assert paths == ["/Render/Product"]
    source = 'SimulationManager.switch_physics_engine("physx")\nrgb.detach([product])\n'
    exec(runner.adapt_source(source), {"SimulationManager": object,
                                      "rgb": RGB(), "product": Texture()})


def test_capture_hook_runs_after_settling_not_initial_pose():
    runner = load_runner()
    calls = []
    source = ('SimulationManager.switch_physics_engine("physx")\n'
              'value = "settled"\n'
              '    (args.out/"simulation_validation.json").write_text(json.dumps(report,indent=2)+"\\n")\n')
    # Use the actual upstream indentation for the hook inside its try block.
    source = source.replace('value = "settled"\n', 'try:\n    value = "settled"\n') + 'finally:\n    pass\n'
    class Output:
        def __truediv__(self, name): return self
        def write_text(self, data): pass
    from types import SimpleNamespace
    ns = dict(SimulationManager=object, args=SimpleNamespace(out=Output()),
              json=__import__('json'), report={}, capture_room_state=lambda *a: calls.append(1),
              stage=None, sim=None)
    exec(runner.adapt_source(source, capture=True), ns)
    assert calls == [1]
