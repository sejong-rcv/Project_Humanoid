"""Read-only right-hand object panel for the saved-grasp 8095 preview."""
from collections import deque
import socket
import threading
import time
from uuid import uuid4
import numpy as np
from igris_pyroki.geometry import Pose
from igris_pyroki.right_hand_teleop import (
    HandInput, LatestHandInput, create_right_hand_preview, decode_hand_packet)


class RightHandBoxPanel:
    def __init__(self, server, ik, start, primitives, box_size, object_wxyz, *, port=19095):
        self.server = server
        self.stop = threading.Event()
        self.mailbox = LatestHandInput()
        self.preview = None
        self.update = None
        self.capture_pending = False
        self.worker_status = 'WARMUP | one-time compilation; Lock unavailable'
        self.receiver_status = 'starting'
        self.lock = threading.Lock()
        self.timings = deque(maxlen=150)
        self.last_display = 0.
        self.completed_at = None
        self.gui_source = 'gui:'+uuid4().hex
        self.gui_sequence = 0
        hand = ik.forward(start).right
        self.handle = server.scene.add_transform_controls('/preview/right_hand_input',
            position=hand.position, wxyz=hand.wxyz, scale=.12, visible=False)
        with server.gui.add_folder('Right-hand object teleop — PREVIEW ONLY'):
            server.gui.add_markdown('**No robot commands.** Right hand controls the box center and '
                'orientation; both robot hands keep the captured grasp.\n'
                'TOW3 input is read-only. GUI handle is a separate, explicitly selected test input. '
                'Release input lock keeps the virtual box grasp; it does not open grippers.')
            self.source = server.gui.add_dropdown('Right-hand source',
                options=('TOW3 observer','GUI handle (test)'),initial_value='TOW3 observer')
            self.capture_button = server.gui.add_button('Capture right hand & lock',disabled=True)
            self.release_button = server.gui.add_button('Release input lock')
            self.state_text = server.gui.add_text('Right-hand status',self.worker_status,disabled=True)
            self.input_text = server.gui.add_text('Input diagnostics','Waiting for observer',disabled=True)
            self.timing_text = server.gui.add_text('Latency (recent)', 'Not measured',disabled=True)
            server.gui.add_markdown('Translation gain **0.5**; rotation gain **1.0** about box center. '
                'CPU bounded 3-iteration IK, up to 30 Hz. Latest input only. '
                '100 ms acceptance deadline; 200 ms input timeout requires recapture. '
                'Collision/grasp checks remain enabled. No automatic long detour search.')
        @self.capture_button.on_click
        def capture(_):
            with self.lock:
                if self.preview is not None:
                    self.preview.release()
                self.capture_pending = True
        @self.release_button.on_click
        def release(_):
            with self.lock:
                self.capture_pending = False
                if self.preview is not None:
                    self.preview.release()
        @self.source.on_update
        def source_changed(event):
            release(event)
            self.handle.visible = self.source.value == 'GUI handle (test)'
        def receive():
            try:
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                    sock.bind(('127.0.0.1',port)); sock.settimeout(.1)
                    self.receiver_status = f'127.0.0.1:{port} read-only input'
                    while not self.stop.is_set():
                        try:
                            raw,_ = sock.recvfrom(4096)
                            sample = decode_hand_packet(raw,received_at=time.monotonic())
                            self.mailbox.put(sample)
                        except socket.timeout:
                            continue
                        except (ValueError,KeyError,TypeError):
                            self.receiver_status = 'Rejected invalid/stale packet'
            except OSError as exc:
                self.receiver_status = f'Input socket error: {exc}'
        def work():
            try:
                begin = time.monotonic()
                preview = create_right_hand_preview(ik,start,primitives,box_size,object_wxyz)
                self.warmup_s = time.monotonic()-begin
                with self.lock:
                    self.preview = preview
                self.worker_status = f'UNLOCKED | warmup {time.monotonic()-begin:.2f}s'
                while not self.stop.is_set():
                    begin = time.monotonic()
                    if self.source.value == 'GUI handle (test)':
                        self.gui_sequence += 1
                        sample = HandInput(self.gui_source,self.gui_sequence,begin,
                            pose=Pose(self.handle.position,self.handle.wxyz))
                    else:
                        sample = self.mailbox.latest()
                    with self.lock:
                        capture_now = self.capture_pending
                        self.capture_pending = False
                    if capture_now:
                        try:
                            preview.capture(sample)
                        except ValueError as exc:
                            self.worker_status = str(exc)
                    result = preview.step(sample)
                    ended = time.monotonic()
                    with self.lock:
                        self.update = result
                        self.completed_at = ended
                        if result.solve_s > .001:
                            self.timings.append((1000*result.solve_s,1000*result.input_age_s))
                    self.worker_status = ('TRACKING' if result.accepted else
                        'AT TARGET' if result.reasons == ('at_target',) else
                        'UNLOCKED' if result.reasons == ('unlocked',) else
                        'HOLD | '+','.join(result.reasons))
                    self.stop.wait(max(0,1/30-(time.monotonic()-begin)))
            except Exception as exc:
                self.worker_status = f'WORKER ERROR | {type(exc).__name__}: {exc}'
        self.receiver_thread = threading.Thread(target=receive,daemon=True)
        self.worker_thread = threading.Thread(target=work,daemon=True)
        self.receiver_thread.start(); self.worker_thread.start()

    def poll(self):
        now = time.monotonic()
        with self.lock:
            result = self.update
            preview = self.preview
            timings = list(self.timings)
            completed = self.completed_at
        if now-self.last_display > .2:
            self.last_display = now
            sample = self.mailbox.latest()
            fresh = sample is not None and 0 <= now-sample.sent_at <= .2
            test = self.source.value == 'GUI handle (test)'
            self.capture_button.disabled = preview is None or not (test or fresh)
            self.state_text.value = self.worker_status
            if completed is not None and now-completed > .1:
                self.state_text.value = 'HOLD | waiting for solver; GUI remains responsive'
            self.input_text.value = ('GUI TEST — not TOW3' if test else
                f'{self.receiver_status} | received={self.mailbox.received} | '+
                ('NO FRESH INPUT' if not fresh else f'source={sample.source} | age={(now-sample.sent_at)*1000:.1f}ms'))
            if timings:
                p95 = np.percentile(timings,95,axis=0)
                self.timing_text.value = (f'p95 solve+check={p95[0]:.1f}ms | input→checked={p95[1]:.1f}ms | '
                    f'last result age={1000*(now-completed):.1f}ms; browser paint excluded')
        return result

    def close(self):
        self.stop.set()
        if self.preview is not None:
            self.preview.release()
        self.receiver_thread.join(timeout=.3)
