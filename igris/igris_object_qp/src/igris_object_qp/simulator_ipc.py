"""Latest-value file transport to an explicitly isolated vendor simulator."""
import json
import math
import os
import time
from pathlib import Path

OWNED = (0, *range(15, 29))


class SessionClock:
    """Idle waiting is unlimited; the first Enable starts the run budget."""
    def __init__(self, duration):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('duration must be positive and finite')
        self.duration = duration
        self.started = None

    def enable(self, now):
        if self.started is None:
            self.started = now

    def expired(self, now):
        return self.started is not None and now-self.started >= self.duration


def can_enable(packet):
    return bool(packet and packet.get('status') == 'WAIT_ENABLE'
                and 0 <= packet.get('ipc_age_s', float('inf')) <= .5)


def write_packet(path, packet):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(packet, allow_nan=False))
    tmp.replace(path)


def read_packet(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def command_target(packet, session, now_ns, previous, duration=.02, velocity=.5):
    """Hold stale inputs; scale owned-axis step to Core's quintic speed bound."""
    if not isinstance(packet, dict) or packet.get('session') != session:
        return list(previous), 'STALE_HOLD'
    stamp = packet.get('monotonic_ns')
    if type(stamp) is not int or not 0 <= now_ns-stamp <= 500_000_000:
        return list(previous), 'STALE_HOLD'
    if packet.get('enabled') is not True:
        return list(previous), 'DISABLED'
    if packet.get('mode') == 'FAULT' or packet.get('accepted') is not True:
        raise ValueError('workflow rejected target')
    if packet.get('mode') in ('PAUSED', 'INPUT_HOLD'):
        return list(previous), packet['mode']
    q = packet.get('q')
    if not isinstance(q, list) or len(q) != 31 or any(
        isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(x) for x in q
    ):
        raise ValueError('expected 31 finite joint positions')
    # External targets never own legs, waist pitch/roll, or head.
    axes = (0,) if packet.get('mode') == 'ARM_HOLD' else OWNED
    delta = max(abs(q[i]-previous[i]) for i in axes)
    alpha = min(1., velocity*duration/1.875/max(delta, 1e-12))
    out = list(previous)
    for i in axes:
        out[i] += alpha*(q[i]-previous[i])
    return out, 'TRACKING' if alpha == 1. else 'CATCHING_UP'


class SimulatorMailbox:
    def __init__(self, directory):
        self.directory = Path(directory)
        manifest = read_packet(self.directory/'session.json')
        if not manifest or manifest.get('kind') != 'vendor-sim-network-none':
            raise ValueError('not an isolated vendor simulator session')
        self.session = manifest['session']
        self.enabled = False

    def publish(self, flow):
        write_packet(self.directory/'command.json', dict(
            session=self.session, monotonic_ns=time.monotonic_ns(), enabled=self.enabled,
            mode=flow.state, accepted=flow.state != 'FAULT', q=list(map(float, flow.q))))

    def snapshot(self):
        packet = read_packet(self.directory/'telemetry.json')
        if not packet or packet.get('session') != self.session:
            return None
        packet['ipc_age_s'] = (time.monotonic_ns()-packet['monotonic_ns'])/1e9
        return packet


class SimulatorPanel:
    def __init__(self, server, adapter, directory):
        from viser.extras import ViserUrdf
        from igris_pyroki.solver import load_pyroki_urdf
        from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
        self.mailbox = SimulatorMailbox(directory)
        self.adapter = adapter
        self.last = 0.
        with server.gui.add_folder('Manufacturer SIM — Core command bridge', expand_by_default=True):
            server.gui.add_markdown('**SIM ONLY / network none.** Green: planned; blue: measured. '
                'Enable initializes this simulator and enters WALK_LOW. End sends Joint Hold and ends the session. '
                'No obstacle scene is loaded in MuJoCo; the Viser table is a reference only. '
                'This does not validate READY collision clearance.')
            self.enable = enable = server.gui.add_button('Enable SIM commands', disabled=True)
            def arm(_):
                if not can_enable(self.mailbox.snapshot()):
                    return
                self.mailbox.enabled = True
                enable.disabled = True
            enable.on_click(arm)
            def end(_): self.mailbox.enabled = False
            server.gui.add_button('End SIM session / Joint Hold').on_click(end)
            self.status = server.gui.add_text('SIM bridge','WAITING',disabled=True)
            self.mode = server.gui.add_text('SIM mode / frames','--',disabled=True)
            self.error = server.gui.add_text('SIM arm target error','--',disabled=True)
        self.root = server.scene.add_frame('/sim_feedback',position=(0,0,.89064),show_axes=False,visible=False)
        self.model = viser_urdf_with_rgba(ViserUrdf, server, load_pyroki_urdf(load_meshes=True),
            root_node_name='/sim_feedback/robot',rgba=(45,125,245,.6))

    def update(self, flow, now):
        self.mailbox.publish(flow)
        if now-self.last < .1:return
        self.last = now
        packet = self.mailbox.snapshot()
        self.enable.disabled = self.mailbox.enabled or not can_enable(packet)
        if packet and packet.get('status') in ('FAULT', 'ENDED'):
            self.mailbox.enabled = False
        self.root.visible = bool(packet and packet['ipc_age_s'] <= .5 and
                                 packet.get('age_s') is not None and packet['age_s'] <= .5 and packet.get('q'))
        if not packet:
            self.status.value = 'WAITING / no SIM telemetry'
            return
        self.status.value = packet['status'] + (' / STALE' if packet['ipc_age_s'] > .5 else '')
        if packet['status'] in ('FAULT', 'ENDED'):
            self.status.value += ' / new session required'
        self.mode.value = f"{packet.get('robot_mode')} | {packet.get('frames',0)} frames | {packet.get('error','')}"
        q = packet.get('q')
        if self.root.visible:
            self.model.update_cfg(self.adapter.to_pyroki(q))
            base = packet.get('base')
            if base:
                self.root.position=base['xyz'];self.root.wxyz=base['wxyz']
            err=max(abs(q[i]-flow.q[i]) for i in OWNED)
            self.error.value=f'{math.degrees(err):.2f} deg (planned vs measured)'

    def close(self):
        write_packet(self.mailbox.directory/'command.json', dict(
            session=self.mailbox.session,monotonic_ns=time.monotonic_ns(),enabled=False))
