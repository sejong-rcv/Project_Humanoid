"""Run the supplied room validator without modifying its USD or Python source.

Isaac 5.1 is PhysX-only; the supplied runner's 6.0 engine-selection API is
optional here. This is an environment smoke test, NOT a PyRoki skill executor.
"""
import hashlib
import inspect
from importlib.metadata import version
import os
from pathlib import Path
import sys


def pop_option(name: str) -> str | None:
    """Remove one adapter-only option before handing argv to the upstream runner."""
    try:
        index = sys.argv.index(name)
    except ValueError:
        return None
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{name} requires a value")
    value = sys.argv[index + 1]
    del sys.argv[index : index + 2]
    return value


def adapt_source(source, *, capture=False):
    call = 'SimulationManager.switch_physics_engine("physx")'
    if source.count(call) != 1:
        raise ValueError("Upstream engine selection changed; inspect before running")
    source = source.replace(call, 'if hasattr(SimulationManager, "switch_physics_engine"): ' + call)
    source = source.replace("rgb.detach([product])", "rgb.detach([product.path])")
    if capture:
        marker = '    (args.out/"simulation_validation.json").write_text(json.dumps(report,indent=2)+"\\n")'
        if marker not in source:
            raise ValueError("Upstream capture point changed")
        source = source.replace(marker, '    capture_room_state(stage, sim, args.out)\n' + marker, 1)
    return source.replace("app.close(exit_code=", "close_app(app, exit_code=")


def close_app(app, *, exit_code):
    pending = sys.exc_info()[1]
    if pending is not None and not (isinstance(pending, SystemExit) and pending.code in (None, 0)):
        exit_code = 1
    if "exit_code" in inspect.signature(app.close).parameters:
        app.close(exit_code=exit_code)
    else:
        app.close()
    raise SystemExit(exit_code)


def main():
    configured_source = pop_option("--source") or os.environ.get("ROOM_ISAAC_SOURCE")
    if not configured_source:
        raise ValueError("pass --source or set ROOM_ISAAC_SOURCE")
    capture = "--capture-ik-state" in sys.argv
    if capture:
        sys.argv.remove("--capture-ik-state")
        if "--gui" in sys.argv:
            raise ValueError("capture requires the bounded headless settle run")
    from room_isaac_capture import capture_room_state
    source_path = Path(configured_source).expanduser().resolve()
    source = source_path.read_text()
    print("ROOM_SMOKE runtime=" + version("isaacsim") + " source_sha256="
          + hashlib.sha256(source.encode()).hexdigest() + " NO DDS / NO IK", flush=True)
    sys.argv[0] = str(source_path)
    exec(compile(adapt_source(source, capture=capture), str(source_path), "exec"),
         {"__name__": "__main__", "__file__": str(source_path), "close_app": close_app,
          "capture_room_state": capture_room_state})


if __name__ == "__main__":
    main()
