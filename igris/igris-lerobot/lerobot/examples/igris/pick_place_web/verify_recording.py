"""Offline five-image recorder + browser controls. No sensors, DDS, GPU or Hub writes."""

import argparse
import asyncio
import base64
import json
import multiprocessing as mp
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from control import guarded_web_class, overlay_page
from verify_browser import CDP
from lerobot.robots.igris_c import act_web
from lerobot.robots.igris_c.act_recording import RolloutRecorder, recording_frame
from lerobot.robots.igris_c.act_web_recording import recording_page, recording_web_class


def record(output):
    images = dict(head_cam=(720, 1280, 3), left_cam=(480, 640, 3), right_cam=(480, 640, 3),
                  tactile_left_heatmap=(80, 320, 3), tactile_right_heatmap=(80, 320, 3))
    axes = tuple(range(15, 29))
    contract = SimpleNamespace(state_indices=axes, action_indices=axes, owned=axes, fps=15., images=images)
    cfg = dict(record_dataset=True, annotate_policy=True, dataset_repo_id="test/offline-inference",
               input_mode="sample", output_mode="shadow", checkpoint="/offline/test")
    output.mkdir()
    recorder = RolloutRecorder(mp.get_context("spawn"), cfg, contract, output)
    recorder.wait_ready()
    rng = np.random.default_rng(17)
    observation = {"observation.state": np.zeros(14, np.float32)}
    observation.update({"observation.images."+k: rng.integers(0, 256, shape, dtype=np.uint8)
                        for k, shape in images.items()})
    started = time.monotonic()
    try:
        for i in range(150):
            wait = started + i/15 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            now = time.monotonic()
            recorder.check()
            name = "pick" if i < 75 else "place"
            item = recording_frame(contract, observation, np.zeros(14), [*np.zeros(31), now],
                stamp=now, started=now, finished=now+.001, seq=i, task="offline synthetic test",
                policy=dict(id=name, name=name, checkpoint="/offline/"+name, model_sha256=name+"-synthetic"))
            recorder.frames.put_nowait(item)
    finally:
        result = recorder.close()
    if result["frames"] != 150 or result["error"] or result["encoder_dropped_frames"]:
        raise AssertionError(result)
    return result


async def browser_check(web, port, output):
    import websockets

    request = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
    with urllib.request.urlopen(request, timeout=5) as response:
        tab = json.load(response)
    async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=16 << 20) as socket:
        browser = CDP(socket)
        await browser.send("Page.enable")
        await browser.send("Runtime.enable")
        await browser.send("Page.navigate", {"url": web.url})

        async def until(expression):
            deadline = time.monotonic() + 10
            while not await browser.evaluate(expression):
                if time.monotonic() > deadline:
                    raise AssertionError(expression)
                await asyncio.sleep(.1)

        await until("!!document.querySelector('[data-action=start]') && !document.querySelector('[data-action=start]').disabled")
        await browser.evaluate("document.querySelector('[data-action=start]').click()")
        await until("fetch('/status').then(r=>r.json()).then(s=>s.phase==='starting')")
        run = output / "fake-control-run"
        run.mkdir()
        web.prepare_recording_run({}, run, "pick")
        web.update("policy")
        await until("document.querySelector('#recording-status').textContent.includes('기록 중')")
        await browser.evaluate("document.querySelector('[data-action=finish_upload]').click()")
        await until("document.querySelector('#recording-status').textContent.includes('마감 중')")
        assert web.stopped.is_set() and not uploaded
        result = dict(frames=150, saved_episodes=1, error=None, dataset_root=str(output / "video/dataset"))
        (run / "recording_result.json").write_text(json.dumps(result))
        web.finish_run({"recording": result})
        await until("document.querySelector('#recording-runs').textContent.includes('업로드 완료')")
        assert len(uploaded) == 1
        image = await browser.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
        (output / "recording-ui.png").write_bytes(base64.b64decode(image["data"]))
        if browser.errors:
            raise AssertionError(browser.errors)
        return dict(javascript_errors=[], finish_button=True, upload_calls=len(uploaded),
                    hardware_commands=0, hub_writes=0)


uploaded = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"recording": record(args.output / "video")}
    root = Path(__file__).resolve().parents[3]
    cfg = dict(checkpoint="/offline/test", device="cpu", input_mode="sample", output_mode="shadow",
               pregrasp_pose=str(root / "examples/igris/init_pose_8125.json"), web_port=0,
               web_host="127.0.0.1", recording_index=str(args.output / "index"), rollout_hub_owner="test")
    policy = dict(name="Pick · offline browser test", checkpoint=cfg["checkpoint"],
                  pose_file=cfg["pregrasp_pose"], pose_name="offline", images={}, status="ready", pid=0, error=None)
    act_web.PAGE = recording_page(overlay_page(act_web.PAGE))
    web = recording_web_class(guarded_web_class(act_web.ActWebControl))(cfg, args.output, policies={"pick": policy})
    web.recordings.uploader = uploaded.append
    web.update("idle")
    with tempfile.TemporaryDirectory() as profile, (args.output / "chrome.log").open("wb") as log:
        process = subprocess.Popen([shutil.which("google-chrome"), "--headless=new", "--disable-gpu",
            "--disable-dev-shm-usage", "--no-first-run", "--remote-debugging-port=0",
            f"--user-data-dir={profile}", "about:blank"], stdout=log, stderr=log)
        try:
            portfile = Path(profile) / "DevToolsActivePort"
            deadline = time.monotonic() + 15
            while not portfile.exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Chrome failed to start")
                time.sleep(.1)
            result["browser"] = asyncio.run(browser_check(web, int(portfile.read_text().splitlines()[0]), args.output))
        finally:
            web.close()
            process.terminate()
            process.wait(timeout=10)
    (args.output / "verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
