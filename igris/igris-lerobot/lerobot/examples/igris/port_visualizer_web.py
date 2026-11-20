"""Read-only HTTP view of the existing ROS2 receiver, shared by every browser."""

import base64
import json
import signal
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import port_visualizer as pv


class WebMonitor:
    def __init__(self, args):
        self.args = args
        self.bundle = None
        if args.demo:
            sources = pv.demo_sources()
        elif args.transport == "usb":
            sources = pv.usb_sources(args)
        elif args.ros2_input == "bundle":
            sources = pv.bundle_sources(args)
            self.bundle = pv.BundleStream(sources, args)
        else:
            sources = pv.ros2_sources(args)
        self.views = (
            self.bundle.views
            if self.bundle
            else [pv.Stream(source, args, i) for i, source in enumerate(sources)]
        )
        self.workers = [self.bundle] if self.bundle else self.views
        self.lock = threading.Lock()
        self.encoded = {}

    def start(self):
        for worker in self.workers:
            worker.thread.start()

    def close(self):
        for worker in self.workers:
            worker.stop.set()
        for worker in self.workers:
            if worker.thread.ident is not None:
                worker.thread.join(timeout=15)

    def snapshot(self, images=False):
        # Capture one accepted bundle under its lock, then encode outside the receiver lock.
        with self.bundle.lock if self.bundle else nullcontext():
            snapshots = [view.snapshot() for view in self.views]
            bundle = (
                None
                if self.bundle is None
                else {
                    "topic": self.args.bundle_topic,
                    "sequence": self.bundle.sequence,
                    "aligned_ms": self.bundle.aligned_span_ns / 1e6,
                    "raw_ms": self.bundle.span_ns / 1e6,
                }
            )
        panels = []
        now = time.perf_counter()
        with self.lock:
            for index, (view, snapshot) in enumerate(zip(self.views, snapshots, strict=True)):
                image, stamp, count, fps, peak, state, error = snapshot
                age = now - stamp if stamp else None
                if state == "LIVE" and (image is None or age is None or age > 1.5):
                    state, error = "STALE", "No fresh data; waiting for reconnect"
                source = view.source
                panel = {
                    "name": source.name,
                    "topic": source.address,
                    "kind": source.kind,
                    "state": state,
                    "error": error,
                    "frames": count,
                    "fps": fps if state == "LIVE" else 0.0,
                    "age_ms": None if age is None else round(age * 1000),
                    "peak": peak,
                }
                if images:
                    panel["image"] = None
                    if state == "LIVE":
                        cached_stamp, encoded = self.encoded.get(index, (None, None))
                        if cached_stamp != stamp:
                            tactile = source.kind == "tactile"
                            extension = ".png" if tactile else ".jpg"
                            ok, data = cv2.imencode(
                                extension,
                                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                [] if tactile else [cv2.IMWRITE_JPEG_QUALITY, 80],
                            )
                            if not ok:
                                raise RuntimeError(f"Could not encode {source.name}")
                            mime = "image/png" if tactile else "image/jpeg"
                            encoded = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
                            self.encoded[index] = (stamp, encoded)
                        panel["image"] = encoded
                panels.append(panel)
        return {"demo": self.args.demo, "bundle": bundle, "panels": panels}


def make_server(monitor, host, port):
    page = Path(__file__).with_suffix(".html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def log_message(self, *_):
            pass

        def do_GET(self):  # noqa: N802
            if self.path == "/":
                status, body, mime = 200, page, "text/html; charset=utf-8"
            elif self.path in ("/status", "/frame"):
                status, mime = 200, "application/json"
                body = json.dumps(monitor.snapshot(images=self.path == "/frame"), allow_nan=False).encode()
            else:
                status, body, mime = 404, b"Not found", "text/plain"
            try:
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; img-src data:; "
                    "connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "frame-ancestors 'none'; base-uri 'none'",
                )
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # Browser closed or timed out; sensor reception must continue.

    return ThreadingHTTPServer((host, port), Handler)


def run(args):
    monitor = WebMonitor(args)
    # Bind before opening sensors so a port conflict cannot leave a second receiver behind.
    with make_server(monitor, args.host, args.port) as server:
        stopping = threading.Event()
        server.timeout = 0.2
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stopping.set())
        try:
            monitor.start()
            print(
                f"Sensor web viewer: http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}",
                flush=True,
            )
            print(
                f"Listen: {args.host}:{args.port} | remote: http://<this-PC-IP>:{args.port} | Ctrl+C to stop",
                flush=True,
            )
            while not stopping.is_set():
                server.handle_request()
        finally:
            monitor.close()
