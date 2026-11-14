"""Load selected policies on CUDA and manage their lifetime from a persistent web UI."""

import argparse
import copy
import json
import queue
import signal
import tempfile
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import run_act_direct as runner

from lerobot.robots.igris_c.act_catalog import ResidentModels, load_catalog
from lerobot.robots.igris_c.act_web import ActWebControl, preview_image_shapes, preview_image_steps
from lerobot.robots.igris_c.act_web_recording import recording_page, recording_web_class


def resolve_asset_paths(cfg, root):
    if root is None:
        return
    for key in ("checkpoint", "dataset_info", "sample", "pregrasp_pose", "controller_params",
                "cyclonedds_xml", "sensors", "stop_file"):
        if cfg.get(key) and not Path(cfg[key]).is_absolute():
            cfg[key] = str((root / cfg[key]).resolve())


def execute_run(config, output, web, policy_id, models=None):
    cfg = copy.deepcopy(config)
    cfg["output_dir"] = str(output)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "policy_id": policy_id,
        "input_mode": cfg["input_mode"],
        "output_mode": cfg["output_mode"],
        "hardware_executed": False,
        "dds_write_attempts": 0,
        "dds_writes": 0,
        "execution_ready": False,
        "error": None,
    }
    web.update("starting", output_dir=str(output.resolve()))
    try:
        if hasattr(web, "prepare_recording_run"):
            web.prepare_recording_run(cfg, output, policy_id)
        (output / "config.json").write_text(json.dumps(cfg, default=str, indent=2) + "\n")
        runner.run(cfg, result, output, web=web)
    except KeyboardInterrupt:
        result["termination_reason"] = "operator_stop"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if models is not None and "ACT server busy:" in result["error"]:
            models.status.pop(policy_id, None)
    finally:
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        web.finish_run(result)
    print(
        json.dumps({k: result[k] for k in ("policy_id", "error", "hardware_executed", "dds_writes")}),
        flush=True,
    )
    return result


def monitor_models(web, models):
    requested = set()
    while not web.shutdown_requested.is_set():
        try:
            action, key = web.model_requests.get(timeout=0.2)
        except queue.Empty:
            pass
        else:
            if web.shutdown_requested.is_set():
                break
            try:
                if action == "load":
                    if models.status.get(key, {}).get("status") == "error":
                        models.unload(key)
                    requested.add(key)
                else:
                    requested.discard(key)
                    web.set_resident(key, models.unload(key))
            except Exception as exc:
                requested.discard(key)
                web.set_resident(key, {"status": "error", "error": str(exc)})
        for key in models.policies:
            if web.shutdown_requested.is_set():
                return
            if key not in requested:
                continue
            with web.lock:
                if web.started.is_set():
                    if web.state["policy_id"] == key:
                        web.policies[key].update(status="active", error=None)
                    continue
            try:
                state = models.ensure(key)
            except Exception as exc:
                state = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            if state["status"] == "error":
                requested.discard(key)
            web.set_resident(key, state)


def policy_descriptor(cfg, name):
    descriptor = {
        "name": name,
        "checkpoint": str(Path(cfg["checkpoint"]).resolve()),
        "pose_file": cfg["pregrasp_pose"],
        "waist_yaw_step_gate": cfg.get("waist_yaw_step_gate", True),
        "pose_name": json.loads(Path(cfg["pregrasp_pose"]).read_text()).get(
            "name", Path(cfg["pregrasp_pose"]).stem
        ),
        "images": {},
        "preview_images": {},
        "status": "unloaded",
        "pid": None,
        "error": None,
    }
    try:
        contract, _, _, _ = runner.load_contract(cfg)
        descriptor.update(
            images=contract.images,
            preview_images=preview_image_shapes(contract.images, preview_image_steps(cfg["checkpoint"])),
        )
    except FileNotFoundError as exc:
        # An unplugged checkpoint drive must not take the other policies offline.
        descriptor.update(status="unavailable", error=f"파일/저장장치 확인 후 웹을 다시 시작하세요: {exc}")
    return descriptor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("examples/igris/act_web_policies.yaml"))
    parser.add_argument("--web-port", type=int, default=8128)
    parser.add_argument("--web-host", choices=("127.0.0.1", "0.0.0.0"), default="0.0.0.0")
    parser.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--rollout-hub-owner", help="Hugging Face user/org for private inference recordings")
    parser.add_argument("--recording-index", type=Path, help="Persistent upload status directory")
    parser.add_argument("--asset-root", type=Path, help="Base for existing relative model/sensor/control paths")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp") / datetime.now().strftime("act-policy-web-%Y%m%d-%H%M%S"),
    )
    options, remaining = parser.parse_known_args(argv)
    if options.rollout_hub_owner is None:
        from huggingface_hub import HfApi

        options.rollout_hub_owner = HfApi().whoami()["name"]
    from lerobot.robots.igris_c import act_web

    act_web.PAGE = recording_page(act_web.PAGE)
    policies = load_catalog(options.catalog)
    socket_root = Path.home() / ".cache/igris-act"
    socket_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="web-", dir=socket_root) as socket_dir:
        descriptors = {}
        for index, (key, policy) in enumerate(policies.items()):
            defaults = policy["config"] | {
                "web_port": options.web_port,
                "web_host": options.web_host,
                "output_dir": str(options.output_dir),
            }
            cfg = runner.arguments(remaining, defaults=defaults)
            resolve_asset_paths(cfg, options.asset_root)
            cfg.update(record_dataset=True, annotate_policy=True,
                       recording_policy_id=key, recording_policy_name=policy["name"],
                       rollout_hub_owner=options.rollout_hub_owner,
                       recording_index=str((options.recording_index or
                                            options.output_dir.parent / "recording-index").resolve()))
            if cfg.get("dataset_root"):
                parser.error("catalog runs use a separate dataset under each run output; omit --dataset-root")
            # This web owns its servers; unloading must never terminate another launcher's model.
            cfg["inference_server"] = str(Path(socket_dir) / f"{index}.sock")
            policy["config"] = cfg
            descriptors[key] = policy_descriptor(cfg, policy["name"])
        output = options.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "catalog.json").write_text(json.dumps(policies, default=str, indent=2) + "\n")
        models = ResidentModels(policies, output / "servers")
        first = next(iter(policies))
        web = recording_web_class(ActWebControl)(policies[first]["config"], output, policies=descriptors)
        web.policy_configs = {key: policy["config"] for key, policy in policies.items()}
        web.update("idle")
        shutting_down = web.shutdown_requested

        def interrupted(*_):
            shutting_down.set()
            web.stopped.set()
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        monitor_thread = threading.Thread(
            target=monitor_models, args=(web, models), daemon=True, name="act-resident-models"
        )
        monitor_thread.start()
        count = 0
        try:
            if options.open_browser:
                threading.Thread(target=webbrowser.open_new_tab, args=(web.url,), daemon=True).start()
            while not shutting_down.is_set():
                if not web.started.wait(0.1):
                    continue
                if shutting_down.is_set():
                    break
                policy_id = web.snapshot()["policy_id"]
                count += 1
                execute_run(
                    policies[policy_id]["config"], output / f"{count:04d}-{policy_id}", web, policy_id, models
                )
        except KeyboardInterrupt:
            pass
        finally:
            shutting_down.set()
            web.stopped.set()
            # Join before closing models: a late load must not spawn a child after cleanup.
            monitor_thread.join()
            try:
                models.close()
            finally:
                web.close()
        print("Policy Studio closed; all models owned by this web were unloaded.", flush=True)


if __name__ == "__main__":
    main()
