"""One-window Linux USB sensor monitor. Run port_visualizer.sh [--demo]."""

import argparse
import errno
import json
import logging
import queue
import signal
import subprocess
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.robots.igris_c.tactile import SerialTactile, SerialTactileConfig, TactileProcessor

BG, CARD, FG, MUTED = "#101820", "#1b2834", "#edf4fa", "#a8bac9"
GREEN, AMBER = "#70e2b4", "#ffc277"
TITLES = ("USB CAMERA 01", "USB CAMERA 02", "GOPRO", "TACTILE 01", "TACTILE 02")


@dataclass(frozen=True)
class Source:
    kind: str
    address: str
    name: str
    usb: str = "unknown"
    node: str = ""
    serial: str = ""

    @property
    def label(self):
        return f"{self.name} | {self.node or self.address} | USB {self.usb}"


def read_text(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def usb_info(path):
    """Follow sysfs to the physical USB device, including every downstream hub port."""
    resolved = path.resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / "idVendor").exists():
            return {
                "usb": parent.name,
                "name": read_text(parent / "product") or read_text(parent / "manufacturer"),
                "serial": read_text(parent / "serial"),
                "manufacturer": read_text(parent / "manufacturer"),
            }
    return {"usb": "unknown", "name": "", "serial": "", "manufacturer": ""}


def stable_device(node, directory):
    for alias in sorted(directory.glob("*")):
        if alias.resolve() == node.resolve():
            return str(alias)
    return str(node)


def command_output(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=3, check=True)
    return result.stdout


def discover(sys=Path("/sys"), dev=Path("/dev")):
    """Metadata only: never open a camera/serial port or send an HTTP command here."""
    found = []
    camera_ports = set()
    for entry in sorted((sys / "class/video4linux").glob("video*")):
        info = usb_info(entry)
        try:
            props = dict(
                line.split("=", 1)
                for line in command_output(
                    ["udevadm", "info", "-q", "property", "-p", str(entry)]
                ).splitlines()
                if "=" in line
            )
        except (OSError, subprocess.SubprocessError):
            props = {}
        caps = props.get("ID_V4L_CAPABILITIES", "")
        if caps and ":capture:" not in caps:
            continue
        if not caps and read_text(entry / "index") not in ("", "0"):
            continue
        if info["usb"] != "unknown" and info["usb"] in camera_ports:
            continue
        camera_ports.add(info["usb"])
        node = dev / entry.name
        found.append(
            Source(
                "camera",
                stable_device(node, dev / "v4l/by-path"),
                read_text(entry / "name") or info["name"] or entry.name,
                info["usb"],
                str(node),
                info["serial"],
            )
        )
    for pattern in ("ttyUSB*", "ttyACM*"):
        for entry in sorted((sys / "class/tty").glob(pattern)):
            info = usb_info(entry)
            node = dev / entry.name
            found.append(
                Source(
                    "tactile",
                    stable_device(node, dev / "serial/by-path"),
                    info["name"] or entry.name,
                    info["usb"],
                    str(node),
                    info["serial"],
                )
            )
    for entry in sorted((sys / "class/net").glob("*")):
        info = usb_info(entry)
        if "gopro" not in (info["name"] + info["manufacturer"]).lower():
            continue
        try:
            interfaces = json.loads(command_output(["ip", "-j", "-4", "addr", "show", "dev", entry.name]))
            addresses = [
                a["local"]
                for interface in interfaces
                for a in interface.get("addr_info", [])
                if a.get("family") == "inet"
            ]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            addresses = []
        # Open GoPro USB HTTP uses .51 on the camera's USB subnet.
        if addresses:
            ip = addresses[0].rsplit(".", 1)[0] + ".51"
        elif len(info["serial"]) >= 3 and info["serial"][-3:].isdigit():
            digits = info["serial"][-3:]
            ip = f"172.2{digits[0]}.1{digits[1:]}.51"
        else:
            continue
        found.append(Source("gopro", ip, info["name"], info["usb"], entry.name, info["serial"]))
    return sorted(found, key=lambda source: (source.usb, source.address))


def demo_sources():
    return [
        Source(
            "tactile" if i >= 3 else "gopro" if i == 2 else "camera",
            f"demo://{i}",
            "SIMULATED " + TITLES[i],
            f"1-7.{i + 1}",
            f"virtual sensor {i + 1}",
            f"DEMO-{i + 1}",
        )
        for i in range(5)
    ]


def tactile_rgb(values):
    return cv2.cvtColor(
        cv2.applyColorMap((np.clip(values, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS),
        cv2.COLOR_BGR2RGB,
    )


def demo_camera(index, elapsed):
    frame = np.full((360, 640, 3), (20, 34, 47), np.uint8)
    for x in range(0, 640, 40):
        cv2.line(frame, (x, 0), (x, 360), (39, 59, 74), 1)
    for y in range(0, 360, 40):
        cv2.line(frame, (0, y), (640, y), (39, 59, 74), 1)
    color = [(105, 220, 180), (95, 181, 250), (245, 182, 98)][index]
    center = (int(320 + 155 * np.sin(elapsed + index)), int(180 + 65 * np.cos(elapsed * 1.4)))
    cv2.circle(frame, center, 45, color, -1)
    cv2.rectangle(frame, (80, 75), (560, 285), color, 2)
    cv2.putText(frame, TITLES[index], (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(
        frame,
        f"SIMULATED  /  {elapsed:06.2f} s",
        (25, 334),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (230, 238, 245),
        1,
    )
    return frame


class Stream:
    """One owner for connect/read/disconnect; Tk only consumes immutable snapshots."""

    def __init__(self, source, args, index):
        self.source, self.args, self.index = source, args, index
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.image, self.stamp, self.count, self.fps, self.peak = None, 0.0, 0, 0.0, 0.0
        self.status, self.error = "CONNECTING", ""
        self.rate_start, self.rate_count = time.perf_counter(), 0
        self.thread = threading.Thread(target=self.run, name=f"port-view-{index}", daemon=True)

    def snapshot(self):
        with self.lock:
            return self.image, self.stamp, self.count, self.fps, self.peak, self.status, self.error

    def state(self, status, error=""):
        with self.lock:
            self.status, self.error, self.image = status, error, None
            self.fps = 0.0

    def publish(self, image, stamp, peak=0.0):
        with self.lock:
            if stamp == self.stamp:
                return
            now = time.perf_counter()
            if self.status != "LIVE":
                self.rate_start, self.rate_count = now, 0
            self.image, self.stamp, self.peak = image, stamp, peak
            self.count += 1
            self.rate_count += 1
            if now - self.rate_start >= 1:
                self.fps = self.rate_count / (now - self.rate_start)
                self.rate_count, self.rate_start = 0, now
            self.status, self.error = "LIVE", ""

    def make_sensor(self):
        s, a = self.source, self.args
        if s.kind == "tactile":
            return SerialTactile(
                SerialTactileConfig(
                    port=s.address, baud=a.baud, g_scale=a.tactile_scale, threshold_g=a.tactile_threshold
                )
            )
        if s.kind == "gopro":
            return GoProCamera(GoProCameraConfig(ip_address=s.address, port=a.gopro_port))
        return OpenCVCamera(
            OpenCVCameraConfig(
                index_or_path=s.address,
                width=a.width,
                height=a.height,
                fps=a.camera_fps,
                fourcc=a.fourcc or None,
                backend=cv2.CAP_V4L2,
            )
        )

    def run_demo(self):
        start = time.perf_counter()
        tactile = self.source.kind == "tactile"
        processor = TactileProcessor(
            SerialTactileConfig(
                port="demo", g_scale=self.args.tactile_scale, threshold_g=self.args.tactile_threshold
            )
        )
        yy, xx = np.mgrid[:12, :32]
        frames = 0
        self.state("CALIBRATING" if tactile else "CONNECTING")
        while not self.stop.wait(0.01 if tactile else 1 / 30):
            elapsed = time.perf_counter() - start
            if tactile:
                contact = np.exp(
                    -((xx - (16 + 9 * np.sin(elapsed + self.index))) ** 2 / 17 + (yy - 6) ** 2 / 4)
                )
                raw = 100 + (0 if frames < 30 else 600 * contact)
                maps = processor.update(np.full((12, 32), raw), np.full(12, 800.0))
                frames += 1
                if maps is None:
                    continue
                self.publish(tactile_rgb(maps[1]), time.perf_counter(), float(maps[0].max()))
            else:
                self.publish(demo_camera(self.index, elapsed), time.perf_counter())

    def run(self):
        if self.args.demo:
            try:
                self.run_demo()
            finally:
                self.state("STOPPED")
            return
        while not self.stop.is_set():
            sensor = None
            try:
                self.state("CALIBRATING" if self.source.kind == "tactile" else "CONNECTING")
                sensor = self.make_sensor()
                sensor.connect()
                self.rate_start, self.rate_count = time.perf_counter(), 0
                while not self.stop.is_set():
                    if self.source.kind == "tactile":
                        raw, visual, stamp = sensor.get_with_timestamp()
                        if stamp != self.stamp:
                            self.publish(tactile_rgb(visual), stamp, float(raw.max()))
                        self.stop.wait(0.004)
                    else:
                        frame, stamp = sensor.async_read_with_timestamp(timeout_ms=1200)
                        if time.perf_counter() - stamp > 1.5:
                            raise TimeoutError("No fresh camera frame")
                        self.publish(frame, stamp)
            except Exception as exc:
                if self.source.kind == "tactile" and getattr(exc, "errno", None) in (
                    errno.EACCES,
                    errno.EPERM,
                ):
                    self.state(
                        "PERMISSION",
                        f"{Path(self.source.address).resolve()}: access denied\n"
                        "Grant serial access (dialout / ACL); see README.",
                    )
                else:
                    self.state("RETRY", f"{type(exc).__name__}: {exc}")
            finally:
                if sensor is not None:
                    try:
                        sensor.disconnect()
                    except Exception as exc:
                        logging.warning("Cleanup failed for %s: %s", self.source.address, exc)
            if not self.stop.is_set():
                self.stop.wait(3)
        self.state("STOPPED")


class Panel:
    def __init__(self, app, index):
        self.app, self.index = app, index
        self.source, self.stream, self.photo = None, None, None
        self.drawn = None
        self.choices = {}
        self.auto_assign = True
        self.selection_error = ""
        box = tk.Frame(app.grid, bg=CARD, padx=14, pady=12)
        box.grid(row=index // 3, column=index % 3, sticky="nsew", padx=6, pady=6)
        box.columnconfigure(0, weight=1)
        box.rowconfigure(3, weight=1)
        tk.Label(box, text=TITLES[index], bg=CARD, fg=FG, font=("DejaVu Sans", 13, "bold"), anchor="w").grid(
            row=0, column=0, sticky="ew"
        )
        self.state_label = tk.Label(box, text="WAITING", bg=CARD, fg=AMBER, anchor="e")
        self.state_label.grid(row=0, column=1, sticky="e")
        self.select = ttk.Combobox(box, state="readonly", width=28)
        self.select.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 6))
        self.select.bind("<<ComboboxSelected>>", self.choose)
        self.port = tk.Label(
            box,
            text="USB port: waiting for device",
            bg=CARD,
            fg=MUTED,
            anchor="w",
            justify="left",
            font=("DejaVu Sans Mono", 9),
            height=4,
        )
        self.port.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.port.bind("<Button-1>", self.copy_port)
        self.canvas = tk.Canvas(box, bg="#101d28", highlightthickness=0, width=320, height=180)
        self.canvas.grid(row=3, column=0, columnspan=2, sticky="nsew", pady=8)
        self.metrics = tk.Label(box, text="-- Hz    age --    frames 0", bg=CARD, fg=MUTED, anchor="w")
        self.metrics.grid(row=4, column=0, columnspan=2, sticky="ew")
        self.detail = tk.Label(box, text="", bg=CARD, fg=AMBER, anchor="nw", justify="left", height=2)
        self.detail.grid(row=5, column=0, columnspan=2, sticky="ew", pady=4)
        actions = tk.Frame(box, bg=CARD)
        actions.grid(row=6, column=0, columnspan=2, sticky="w")
        self.start_button = ttk.Button(actions, text="Start / Reconnect", command=self.start)
        self.start_button.pack(side="left")
        ttk.Button(actions, text="Stop", command=self.stop).pack(side="left", padx=6)

    def accepts(self, source):
        return (
            source.kind == "tactile"
            if self.index >= 3
            else source.kind in (("camera", "gopro") if self.index == 2 else ("camera",))
        )

    def available(self, sources):
        values = [s for s in sources if self.accepts(s)]
        if self.source is not None and self.source not in values:
            values.append(self.source)
        self.choices = {s.label: s for s in values}
        self.select.configure(values=["(unassigned)", *self.choices])
        if self.source:
            self.select.set(self.source.label)

    def assign(self, source):
        self.source = source
        self.select.set(source.label)
        self.port.configure(
            text=f"USB {source.usb}  |  {source.node or source.address}\n"
            f"{source.address}\nS/N {source.serial or 'not reported'}"
        )

    def clear(self):
        self.source, self.stream = None, None
        self.select.set("(unassigned)")
        self.port.configure(text="USB port: waiting for device")
        self.drawn = None

    def choose(self, _event=None):
        if self.stream and self.stream.thread.is_alive():
            return
        if self.select.get() == "(unassigned)":
            self.clear()
            self.auto_assign = False
            self.selection_error = ""
            return
        source = self.choices[self.select.get()]
        if any(
            p is not self and p.source and (p.source.kind, p.source.address) == (source.kind, source.address)
            for p in self.app.panels
        ):
            self.selection_error = "Device already assigned. Stop and unassign its other panel first."
            self.select.set(self.source.label if self.source else "")
            return
        self.assign(source)
        self.stream = None
        self.selection_error = ""

    def copy_port(self, _event=None):
        if self.source:
            self.app.root.clipboard_clear()
            self.app.root.clipboard_append(
                f"USB {self.source.usb}\n{self.source.node}\n{self.source.address}"
            )
            self.app.footer.configure(text="Copied USB port and device path to clipboard")

    def start(self):
        if self.source is None or (self.stream and self.stream.thread.is_alive()):
            return
        self.stream = Stream(self.source, self.app.args, self.index)
        self.stream.thread.start()

    def stop(self):
        if self.stream:
            self.stream.stop.set()

    def refresh(self):
        image, stamp, count, fps, peak, state, error = (
            self.stream.snapshot() if self.stream else (None, 0, 0, 0, 0, "WAITING", "")
        )
        alive = bool(self.stream and self.stream.thread.is_alive())
        age = time.perf_counter() - stamp if stamp else 0
        if state == "LIVE" and age > 1.5:
            state, image, error = "STALE", None, "No fresh data; waiting for reconnect"
        if alive and self.stream.stop.is_set():
            state, image = "STOPPING", None
        self.select.configure(state="disabled" if alive else "readonly")
        self.start_button.configure(state="disabled" if alive or self.source is None else "normal")
        self.state_label.configure(text=state, fg=GREEN if state == "LIVE" else AMBER)
        extra = f"    peak {peak:.2f}" if self.index >= 3 else ""
        self.metrics.configure(text=f"{fps:.1f} Hz    age {age * 1000:.0f} ms    frames {count}{extra}")
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.port.configure(wraplength=width)
        self.detail.configure(
            wraplength=width,
            text=error
            or self.selection_error
            or (
                "Keep unloaded during the first 30 baseline frames"
                if state == "CALIBRATING"
                else "12 x 32 | normalized contact 0..1 (not Newtons)"
                if self.index >= 3
                else ""
            ),
        )
        key = (stamp, width, height, state)
        if key != self.drawn:
            self.drawn = key
            self.canvas.delete("all")
            if image is not None:
                pil = Image.fromarray(image)
                scale = min(width / pil.width, height / pil.height)
                size = (max(1, int(pil.width * scale)), max(1, int(pil.height * scale)))
                pil = pil.resize(
                    size, Image.Resampling.NEAREST if self.index >= 3 else Image.Resampling.BILINEAR
                )
                self.photo = ImageTk.PhotoImage(pil)
                self.canvas.create_image(width // 2, height // 2, image=self.photo)
            else:
                self.canvas.create_text(
                    width // 2, height // 2, text=state, fill=MUTED, font=("DejaVu Sans", 16)
                )
        return state == "LIVE"


class App:
    def __init__(self, root, args):
        self.root, self.args, self.closing = root, args, False
        self.autostart = not args.no_autostart
        self.scan_thread = None
        self.scan_results = queue.Queue()
        self.last_scan = 0.0
        root.title("USB Port Visualizer" + (" — DEMO / NO HARDWARE" if args.demo else ""))
        root.geometry("1440x930")
        root.minsize(1080, 760)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", padding=(10, 6))
        header = tk.Frame(root, bg=BG, padx=18, pady=12)
        header.pack(fill="x")
        tk.Label(header, text="USB PORT VISUALIZER", bg=BG, fg=FG, font=("DejaVu Sans", 20, "bold")).pack(
            side="left"
        )
        badge = "DEMO / SIMULATED" if args.demo else "LIVE INPUTS"
        tk.Label(header, text=badge, bg=BG, fg=GREEN, padx=20).pack(side="left")
        for text, action in (
            ("Scan USB", self.scan),
            ("Start all", self.start_all),
            ("Stop all", self.stop_all),
        ):
            ttk.Button(header, text=text, command=action).pack(side="right", padx=4)
        self.grid = tk.Frame(root, bg=BG, padx=8)
        self.grid.pack(fill="both", expand=True)
        for col in range(3):
            self.grid.columnconfigure(col, weight=1, uniform="panels")
        for row in range(2):
            self.grid.rowconfigure(row, weight=1, uniform="panels")
        self.panels = [Panel(self, index) for index in range(5)]
        info = tk.Frame(self.grid, bg=CARD, padx=20, pady=18)
        info.grid(row=1, column=2, sticky="nsew", padx=6, pady=6)
        self.summary = tk.Label(
            info, text="0 / 5 LIVE", bg=CARD, fg=GREEN, font=("DejaVu Sans", 26, "bold"), anchor="w"
        )
        self.summary.pack(fill="x", pady=(0, 14))
        tk.Label(info, text="PORT GUIDE", bg=CARD, fg=FG, anchor="w", font=("DejaVu Sans", 12, "bold")).pack(
            fill="x"
        )
        guide = (
            "USB 1-7.2 = bus 1 / root port 7 / hub port 2\n"
            "by-path keeps the USB socket identity.\n"
            "Moved USB paths reconnect after the next scan.\n\n"
            "Camera 01/02 and tactile 01/02 are slots,\n"
            "not automatic left/right labels.\n\n"
            "Tactile: keep unloaded at every Start.\n"
            "Stop + Start also resets the tactile baseline.\n\n"
            "Hz = observed fresh frames; age = host receive age.\n"
            "Age excludes exposure / transport latency."
        )
        tk.Label(
            info,
            text=guide,
            bg=CARD,
            fg=MUTED,
            justify="left",
            anchor="nw",
            wraplength=385,
            font=("DejaVu Sans", 10),
        ).pack(fill="x", pady=12)
        gradient = tactile_rgb(np.linspace(0, 1, 256)[None, :])
        self.legend = ImageTk.PhotoImage(Image.fromarray(gradient).resize((310, 18)))
        tk.Label(info, image=self.legend, bg=CARD, anchor="w").pack(fill="x")
        tk.Label(
            info, text="0  no contact                       1  full scale", bg=CARD, fg=MUTED, anchor="w"
        ).pack(fill="x")
        self.footer = tk.Label(root, text="Waiting for sensors", bg=BG, fg=MUTED, anchor="w", padx=18, pady=8)
        self.footer.pack(side="bottom", fill="x", before=self.grid)
        self.scan()
        self.tick()

    def scan(self):
        if self.closing or (self.scan_thread and self.scan_thread.is_alive()):
            return
        self.last_scan = time.monotonic()

        def work():
            try:
                sources = demo_sources() if self.args.demo else discover()
                # Match a discovered device to keep its USB metadata where possible.
                if (
                    self.args.gopro_ip
                    and not self.args.demo
                    and not any(s.kind == "gopro" and s.address == self.args.gopro_ip for s in sources)
                ):
                    sources.append(Source("gopro", self.args.gopro_ip, "GoPro (manual IP)"))
                self.scan_results.put((sources, ""))
            except Exception as exc:
                self.scan_results.put(([], f"Scan failed: {exc}"))

        self.scan_thread = threading.Thread(target=work, daemon=True)
        self.scan_thread.start()

    def apply_sources(self, sources):
        for panel in self.panels:
            panel.available(sources)
        # Reserve GoPro candidates before assigning ordinary UVC cameras.
        for index in (2, 0, 1, 3, 4):
            panel = self.panels[index]
            if not panel.auto_assign and panel.source is None:
                continue
            if panel.source is not None:
                # /dev/videoN and ttyUSBN may change after reconnecting the same USB socket.
                refreshed = next(
                    (s for s in sources if (s.kind, s.address) == (panel.source.kind, panel.source.address)),
                    None,
                )
                if refreshed is not None:
                    panel.assign(refreshed)
                    continue
                if panel.stream and panel.stream.thread.is_alive():
                    panel.stop()
                    continue
                panel.clear()
            used = {(p.source.kind, p.source.address) for p in self.panels if p.source}
            choices = [s for s in sources if panel.accepts(s) and (s.kind, s.address) not in used]
            if index == 2:
                choices = [s for s in choices if s.kind == "gopro" or "gopro" in s.name.lower()]
                choices.sort(key=lambda s: s.address != self.args.gopro_ip)
            if choices:
                panel.assign(choices[0])
                if self.autostart:
                    panel.start()
        for panel in self.panels:
            panel.available(sources)

    def start_all(self):
        if not self.closing:
            self.autostart = True
            for panel in self.panels:
                panel.start()

    def stop_all(self):
        self.autostart = False
        for panel in self.panels:
            panel.stop()

    def tick(self):
        if self.closing:
            return
        try:
            sources, error = self.scan_results.get_nowait()
            self.apply_sources(sources)
            self.footer.configure(
                text=error
                or f"{len(sources)} inputs found | USB scan every 3 s | "
                "Select a port when stopped; Start reconnects. "
                + ("DEMO: all inputs and USB paths are simulated." if self.args.demo else "")
            )
        except queue.Empty:
            pass
        live = sum(panel.refresh() for panel in self.panels)
        self.summary.configure(text=f"{live} / 5 LIVE")
        if time.monotonic() - self.last_scan > 3:
            self.scan()
        self.root.after(40, self.tick)

    def close(self):
        self.closing = True
        self.stop_all()
        self.footer.configure(text="Closing sensor connections; waiting for readers and GoPro cleanup...")
        if any(p.stream and p.stream.thread.is_alive() for p in self.panels):
            self.root.after(100, self.close)
        else:
            self.root.destroy()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Synthetic inputs only; never access sensors")
    parser.add_argument(
        "--no-autostart", action="store_true", help="Discover devices; start only with buttons"
    )
    parser.add_argument(
        "--gopro-ip", type=lambda value: str(IPv4Address(value)), help="Override GoPro USB IPv4"
    )
    parser.add_argument(
        "--gopro-port", type=int, default=554, help="GoPro RTSP server port (TCP, default: 554)"
    )
    parser.add_argument("--baud", type=int, default=2_000_000)
    parser.add_argument("--width", type=int, default=640, help="UVC capture width")
    parser.add_argument("--height", type=int, default=480, help="UVC capture height")
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG", help="UVC codec; use an empty string for device default")
    parser.add_argument("--tactile-scale", type=float, default=3.0)
    parser.add_argument("--tactile-threshold", type=float, default=0.05)
    args = parser.parse_args(argv)
    if min(args.baud, args.width, args.height, args.camera_fps) <= 0:
        parser.error("baud, width, height and camera-fps must be positive")
    if args.fourcc and len(args.fourcc) != 4:
        parser.error("fourcc must have four characters or be empty")
    try:
        GoProCameraConfig(ip_address=args.gopro_ip or "127.0.0.1", port=args.gopro_port)
        SerialTactileConfig(port="validate", g_scale=args.tactile_scale, threshold_g=args.tactile_threshold)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.WARNING)
    cv2.setNumThreads(1)
    root = tk.Tk()
    app = App(root, args)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: root.after(0, app.close))
    root.mainloop()


if __name__ == "__main__":
    main()
