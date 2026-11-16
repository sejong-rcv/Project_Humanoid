"""Launch the four-model UI on the 4090 without modifying its existing web code."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def verify_upstream(root, manifest):
    """Refuse process-local adapters against an unreviewed upstream revision."""
    actual = {}
    for relative, expected in manifest.items():
        path = root / relative
        actual[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual[relative] != expected:
            raise RuntimeError(f"Remote ACT code changed; review overlay compatibility: {path}")
    return actual


def install_overlay(app, web_module, reset_module):
    """Install adapters within this new process; existing servers are unaffected."""
    from control import guarded_reset_class, guarded_web_class, overlay_page
    from entry import first_frame_target_class, load_entry_profile
    from lerobot.robots.igris_c import act_catalog

    for key in ("gains", "preload"):
        if key not in act_catalog.MODEL_KEYS:
            act_catalog.MODEL_KEYS = (*act_catalog.MODEL_KEYS, key)

    original_execute = app.execute_run
    original_descriptor = app.policy_descriptor
    original_arguments = app.runner.arguments
    original_run = app.runner.run
    original_target = app.runner.InterpolatedTarget

    def target_factory(config):
        profile = load_entry_profile(config)
        return first_frame_target_class(original_target, profile, [])

    app.runner.target_factory_for_config = target_factory

    def arguments(argv=None, *, defaults=None):
        if defaults is None:
            return original_arguments(argv)
        control_defaults = dict(defaults)
        preload = control_defaults.pop("preload", True)
        config = original_arguments(argv, defaults=control_defaults)
        config["preload"] = preload
        return config

    def run(config, result, output, **kwargs):
        profile = load_entry_profile(config)
        events = []
        result["first_frame_entry"] = {"profile_verified": True,
                                       "original_sample_sha256": profile["original_sample_sha256"],
                                       "events": events}
        app.runner.InterpolatedTarget = first_frame_target_class(original_target, profile, events)
        try:
            return original_run(config, result, output, **kwargs)
        finally:
            app.runner.InterpolatedTarget = original_target

    def execute_run(config, output, web, policy_id, models=None):
        cfg = dict(config)
        cfg["init_pose_on_start"] = web.requested_start_mode == "first_frame"
        return original_execute(cfg, output, web, policy_id, models)

    def policy_descriptor(config, name):
        preload = config.get("preload", True)
        if type(preload) is not bool:
            raise ValueError("model preload must be a boolean")
        descriptor = original_descriptor(config, name)
        pose = json.loads(Path(config["pregrasp_pose"]).read_text())
        descriptor["first_frame"] = pose.get("dataset_source", {})
        descriptor["preload"] = preload
        return descriptor

    app.ActWebControl = guarded_web_class(web_module.ActWebControl)
    app.runner.run = run
    app.runner.arguments = arguments
    app.execute_run = execute_run
    app.policy_descriptor = policy_descriptor
    reset_module.PreGraspReset = guarded_reset_class(reset_module.PreGraspReset)
    web_module.PAGE = overlay_page(web_module.PAGE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot-root", type=Path, required=True)
    args, forwarded = parser.parse_known_args(argv)
    root = args.lerobot_root.resolve(strict=True)
    manifest = json.loads(Path(__file__).with_name("upstream_sha256.json").read_text())
    verified = verify_upstream(root, manifest)
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "examples/igris"))
    # The ROS2 wrapper supplies dependencies from the operating environment.
    # Resident model subprocesses must import this worktree's source as well.
    os.environ["PYTHONPATH"] = str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    import run_act_web as app
    from lerobot.robots.igris_c import act_pregrasp, act_web

    install_overlay(app, act_web, act_pregrasp)
    print(json.dumps({"overlay": "pick-place-four-models-v1", "upstream_verified": verified,
                      "auto_motion": False, "pause": "brake_and_hold", "first_pose_auto_resume": False}), flush=True)
    return app.main(forwarded)


if __name__ == "__main__":
    main()
