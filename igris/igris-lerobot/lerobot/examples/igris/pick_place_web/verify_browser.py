"""Check idle model selection in the deployed UI using headless Chrome's CDP.

Only the policy dropdown is operated. Start, move, pause, stop, and hardware
controls are never clicked. The browser uses a separate temporary profile.
"""

import argparse
import asyncio
import base64
import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.parse
import urllib.request

import websockets


MODELS = ("pick_60", "place_60", "pick_200", "place_200")


class CDP:
    """Serialize debug requests while collecting browser errors."""

    def __init__(self, socket):
        self.socket = socket
        self.sequence = 0
        self.errors = []

    async def send(self, method, params=None):
        self.sequence += 1
        request_id = self.sequence
        await self.socket.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
        while True:
            message = json.loads(await asyncio.wait_for(self.socket.recv(), timeout=15))
            if message.get("method") == "Runtime.exceptionThrown":
                self.errors.append(message["params"]["exceptionDetails"])
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message["result"]

    async def evaluate(self, expression):
        result = await self.send("Runtime.evaluate", {
            "expression": expression, "awaitPromise": True, "returnByValue": True,
        })
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")


async def inspect(url, output, port):
    """Render the page and exercise model selection without starting inference."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
    with urllib.request.urlopen(request, timeout=10) as response:
        tab = json.load(response)
    async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=16 << 20) as socket:
        browser = CDP(socket)
        await browser.send("Page.enable")
        await browser.send("Runtime.enable")
        await browser.send("Emulation.setDeviceMetricsOverride", {
            "width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False,
        })
        await browser.send("Page.navigate", {"url": url})
        deadline = time.monotonic() + 30
        while True:
            ready = await browser.evaluate("document.readyState === 'complete' && !!document.querySelector('#policy-select') && !document.querySelector('#policy-select').disabled && document.querySelector('#policy-select').options.length >= 4")
            if ready:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Web UI did not render a model selector")
            await asyncio.sleep(0.2)
        get_status = "fetch('/status').then(response => response.json())"
        initial = await browser.evaluate(get_status)
        if initial["phase"] not in ("idle", "finished", "error") or not initial.get("can_select"):
            raise RuntimeError("Refusing to interact with an active operator session")
        if initial.get("hardware_executed") or initial.get("dds_writes", 0):
            raise RuntimeError("Expected a new web session with no hardware commands")
        current = {p["id"]: p for p in initial["policies"]}
        if set(current) != set(MODELS) or any(current[key]["status"] != "ready" for key in MODELS):
            raise RuntimeError("All four models must already be resident and ready")
        if initial.get("policy_id") not in MODELS:
            raise RuntimeError("The idle UI must select one of its resident models")
        selected = []
        for model_id in (*MODELS, initial["policy_id"]):
            expression = f"""(() => {{
                const control = document.querySelector('#policy-select');
                if (control.disabled) throw Error('Policy selector is disabled');
                control.value = {json.dumps(model_id)};
                control.dispatchEvent(new Event('change', {{bubbles: true}}));
                return true;
            }})()"""
            await browser.evaluate(expression)
            deadline = time.monotonic() + 5
            while True:
                status = await browser.evaluate(get_status)
                if status["policy_id"] == model_id and status.get("can_select"):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"UI selection did not settle: {model_id}")
                await asyncio.sleep(0.1)
            if status["phase"] != "idle" or status.get("command_count", 0) or status.get("dds_writes", 0) or status.get("hardware_executed"):
                raise AssertionError("Selecting a model unexpectedly started motion or a run")
            selected.append({"model": model_id, "phase": status["phase"],
                             "pose_name": status["pose_name"], "pose_file": status["pose_file"],
                             "server_pid": status["server_pid"], "dds_writes": status.get("dds_writes", 0)})
            await asyncio.sleep(0.4)
        await asyncio.sleep(0.6)
        screenshot = await browser.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
        (output / "web.png").write_bytes(base64.b64decode(screenshot["data"]))
        layout = await browser.evaluate("""({
            title: document.title,
            models: [...document.querySelectorAll('#policy-select option')].map(o=>({value:o.value,text:o.textContent})),
            buttons: [...document.querySelectorAll('button[data-action]')].map(b=>({action:b.dataset.action,label:b.textContent,disabled:b.disabled})),
            horizontalOverflow: document.documentElement.scrollWidth > innerWidth
        })""")
        if browser.errors:
            raise AssertionError(f"Browser reported JavaScript errors: {browser.errors}")
        return {"status": "passed", "url": url, "selections": selected, "layout": layout,
                "javascript_errors": browser.errors, "hardware_commands": 0,
                "clicked_controls": ["policy-select"], "screenshot": str(output / "web.png")}


def main():
    """Run an isolated headless browser against the loopback web listener."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parsed = urllib.parse.urlsplit(args.url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        parser.error("Use the local loopback HTTP listener")
    executable = shutil.which("google-chrome")
    if executable is None:
        parser.error("An existing Google Chrome installation is required")
    args.output.mkdir(parents=True, exist_ok=False)
    profile = args.output / "chrome-profile"
    with (args.output / "chrome.log").open("wb") as log:
        process = subprocess.Popen([
            executable, "--headless=new", "--disable-gpu", "--disable-dev-shm-usage", "--no-first-run",
            "--no-default-browser-check", "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank",
        ], stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        result = {"status": "failed", "hardware_commands": 0}
        try:
            deadline = time.monotonic() + 20
            port_file = profile / "DevToolsActivePort"
            while not port_file.exists():
                if process.poll() is not None:
                    raise RuntimeError("Headless Chrome exited before its debug port was ready")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Headless Chrome did not start")
                time.sleep(0.1)
            port = int(port_file.read_text().splitlines()[0])
            result = asyncio.run(inspect(args.url.rstrip("/"), args.output, port))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "screenshot": result["screenshot"]}))


if __name__ == "__main__":
    main()
