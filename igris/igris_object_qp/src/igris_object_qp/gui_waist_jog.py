"""Deadman-scoped GUI waist yaw intent over the active session mailbox."""
from pathlib import Path
import json
import math
import threading
import time

from .simulator_ipc import write_packet


SOURCE_JOYSTICK = '조이스틱'
SOURCE_GUI = 'GUI 버튼'
INTENT_FILE = 'gui_waist_intent.json'
LEASE_NS = 200_000_000
LEFT_DIRECTION = -1.0
RIGHT_DIRECTION = 1.0


def resolve_gui_waist_axes(axes, packet, now_ns, *, enabled=True, fresh=True,
                           allow_waist=True):
    """Return axes with only yaw replaced; absent intent preserves legacy input."""
    resolved=list(axes)
    if packet is None:
        return resolved
    if not isinstance(packet,dict) or packet.get('source') not in (
            SOURCE_JOYSTICK,SOURCE_GUI):
        resolved[0]=0.
        return resolved
    if packet['source']==SOURCE_JOYSTICK:
        return resolved
    direction=packet.get('direction');stamp=packet.get('monotonic_ns')
    valid=(type(direction) in (int,float) and not isinstance(direction,bool)
           and math.isfinite(direction) and direction in (-1,0,1)
           and type(stamp) is int and 0<=now_ns-stamp<=LEASE_NS)
    resolved[0]=(float(direction) if valid and enabled and fresh and allow_waist else 0.)
    return resolved


def read_and_resolve_gui_waist_axes(directory, axes, now_ns, **gates):
    path=Path(directory)/INTENT_FILE
    try:
        packet=json.loads(path.read_text())
    except FileNotFoundError:
        packet=None
    except (OSError,UnicodeError,json.JSONDecodeError):
        packet={}  # Present but unreadable/malformed: fail closed, not passthrough.
    return resolve_gui_waist_axes(
        axes,packet,now_ns,**gates)


def waist_jog_allowed(session, status):
    """Panel-side convenience gate; worker gates remain authoritative."""
    if session is None or getattr(session,'pending',None) is not None:
        return False
    active=getattr(session,'active',None);process=getattr(active,'process',None)
    try:
        if not process or not process.is_alive():return False
    except Exception:
        return False
    if not isinstance(status,str) or not status.startswith('TOW3_'):
        return False
    suffix=status.removeprefix('TOW3_')
    return not (suffix in ('PAUSED','INPUT_HOLD','INPUT_REJECTED','FAULT')
                or suffix.startswith('READY') or suffix.startswith('RETURNING_READY'))


class GuiWaistJog:
    """Own GUI-only state. Methods are async to stay on Viser's event loop."""
    def __init__(self, source_handle, left_button, right_button, *, clock=time.monotonic_ns):
        self._lock=threading.RLock()
        self.source_handle=source_handle
        self.left_button=left_button;self.right_button=right_button
        self.clock=clock
        self.directory=None;self.allowed=False
        self._holds={}
        self._accept_after_ns=0
        self._set_disabled(True)

    @property
    def source(self):
        with self._lock:
            value=getattr(self.source_handle,'value',SOURCE_JOYSTICK)
            return value if value in (SOURCE_JOYSTICK,SOURCE_GUI) else SOURCE_JOYSTICK

    def _set_disabled(self, disabled):
        with self._lock:
            self.left_button.disabled=bool(disabled)
            self.right_button.disabled=bool(disabled)

    def _prune(self, now_ns):
        with self._lock:
            self._holds={key:stamp for key,stamp in self._holds.items()
                         if 0<=now_ns-stamp<=LEASE_NS}

    def _intent(self, now_ns):
        with self._lock:
            self._prune(now_ns)
            directions={key[1] for key in self._holds}
            if len(directions)!=1:return 0.,now_ns
            direction=float(next(iter(directions)))
            # Release/disconnect/file refresh must not renew somebody else's hold.
            stamp=max(stamp for key,stamp in self._holds.items() if key[1]==direction)
            return direction,stamp

    def _write(self, now_ns=None):
        with self._lock:
            if self.directory is None:return
            now_ns=self.clock() if now_ns is None else now_ns
            if self.allowed and self.source==SOURCE_GUI:
                direction,stamp=self._intent(now_ns)
            else:
                direction,stamp=0.,now_ns
            try:
                write_packet(self.directory/INTENT_FILE,dict(
                    version=1,source=self.source,direction=direction,monotonic_ns=stamp))
            except OSError:
                # Worker absence/session teardown is equivalent to clearing intent.
                pass

    def _clear(self, now_ns=None):
        with self._lock:
            self._holds.clear();self._write(now_ns)

    def bind(self, directory, allowed):
        with self._lock:
            directory=None if directory is None else Path(directory)
            now_ns=self.clock()
            if directory!=self.directory:
                self._clear(now_ns)
                self.directory=directory
                self._holds.clear()
                self._accept_after_ns=now_ns+50_000_000
                self._write(now_ns)
            allowed=bool(allowed)
            if allowed!=self.allowed:
                self.allowed=allowed
                if not allowed:self._clear(now_ns)
            self._set_disabled(not (self.allowed and self.source==SOURCE_GUI))

    async def on_source_update(self, event):
        with self._lock:
            now_ns=self.clock()
            self._holds.clear()
            self._accept_after_ns=now_ns+50_000_000
            self._write(now_ns)
            self._set_disabled(not (self.allowed and self.source==SOURCE_GUI))

    async def hold(self, event, direction):
        with self._lock:
            now_ns=self.clock();client_id=getattr(event,'client_id',None)
            if (client_id is None or not self.allowed or self.source!=SOURCE_GUI
                    or now_ns<self._accept_after_ns):
                self._clear(now_ns)
                return
            self._holds[(client_id,float(direction))]=now_ns
            self._write(now_ns)

    async def release(self, event, direction):
        with self._lock:
            now_ns=self.clock();client_id=getattr(event,'client_id',None)
            if client_id is not None:self._holds.pop((client_id,float(direction)),None)
            self._write(now_ns)

    async def on_client_disconnect(self, client):
        with self._lock:
            now_ns=self.clock();client_id=getattr(client,'client_id',None)
            if client_id is None:client_id=getattr(client,'_client_id',None)
            if client_id is not None:
                self._holds={key:stamp for key,stamp in self._holds.items() if key[0]!=client_id}
            self._write(now_ns)

    def close(self):
        with self._lock:
            self.allowed=False;self._set_disabled(True);self._clear()


def scoped_button_row_css(left_button, right_button):
    """Lay out only these two native Viser button wrappers side by side."""
    left=getattr(getattr(left_button,'_impl',None),'uuid',None)
    right=getattr(getattr(right_button,'_impl',None),'uuid',None)
    if not left or not right:return ''
    selectors=','.join(f'div:has(> button[id="{uuid}"])' for uuid in (left,right))
    return (f'<style>{selectors}{{display:inline-block;width:50%;margin-inline:0!important;'
            'box-sizing:border-box;vertical-align:top;}'
            f'div:has(> button[id="{left}"]){{padding-right:2px;}}'
            f'div:has(> button[id="{right}"]){{padding-left:2px;}}</style>')
