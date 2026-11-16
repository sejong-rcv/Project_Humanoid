"""Viser TOW3 skill recorder and offline player. No robot command transport."""
import argparse
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
import shutil
import tempfile
import time

import numpy as np
from tow3.transport import MasterArmSubscriber
from .skill_recording import Capture, load_recording, save_recording, lock_waist
from .skill_buttons import SkillButtons, can_replay_saved


class PersistentSubscriber(MasterArmSubscriber):
    def _run(self):
        while not self._stop.is_set():
            super()._run()
            if self.last_error.startswith('reader:'):
                return


def main():
    import viser
    from viser.extras import ViserUrdf
    from igris_pyroki.solver import load_pyroki_urdf
    from igris_pyroki.joint_map import IgrisJointMap
    from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8121)
    parser.add_argument('--directory', type=Path, default=root/'artifacts/tow3_skills')
    parser.add_argument('--dds-xml', type=Path, default=root/'config/preview_tow3_ig17.xml')
    parser.add_argument('--namespace', default='igris_c_IG18')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--load',type=Path,help='Load a saved trajectory for visual inspection on startup')
    parser.add_argument('--home-q-json', type=Path, help='JSON array of 31 SDK-order Home angles (rad)')
    parser.add_argument('--left-c-index', type=int, choices=(0,3), default=None,
                        help='Verified DDS button index for left C; unset disables physical Save')
    args = parser.parse_args()
    import json
    home_q=np.zeros(31) if args.home_q_json is None else np.asarray(json.loads(args.home_q_json.read_text()),float)
    if home_q.shape != (31,) or not np.isfinite(home_q).all():
        raise ValueError('Home must contain 31 finite SDK joint angles')
    capture = Capture()
    actions = SimpleQueue()
    buttons = SkillButtons(args.left_c_index)
    def receive(sample):
        capture.put(sample)
        for action in buttons.consume(sample):
            actions.put(action)
    server = viser.ViserServer(host='127.0.0.1', port=args.port)
    server.scene.add_grid('/ground', width=3., height=3.)
    server.scene.add_frame('/robot_root', position=(0.,0.,.89064), show_axes=False)
    urdf = load_pyroki_urdf(load_meshes=True)
    robot = viser_urdf_with_rgba(ViserUrdf, server, urdf, root_node_name='/robot_root/robot', rgba=(60,160,220,.9))
    mapping = IgrisJointMap.from_pyroki_names(robot.get_actuated_joint_names())
    robot.update_cfg(mapping.sdk_to_pyroki(home_q))
    ghost_root=server.scene.add_frame('/home_ghost',position=(0.,0.,.89064),show_axes=False)
    ghost=viser_urdf_with_rgba(ViserUrdf,server,load_pyroki_urdf(load_meshes=True),
        root_node_name='/home_ghost/robot',rgba=(245,175,65,.22))
    ghost_map=IgrisJointMap.from_pyroki_names(ghost.get_actuated_joint_names())
    ghost.update_cfg(ghost_map.sdk_to_pyroki(home_q))
    @server.on_client_connect
    def camera(client):
        client.camera.position = (2.6,1.6,1.5)
        client.camera.look_at = (0.,0.,.95)
        client.camera.up_direction = (0.,0.,1.)
    server.gui.add_markdown('## TOW3 motion skill recorder\n'
        '**Visualization only — no robot commands.** QP is not applied.\n'
        'Recorded: 31 TOW3 joints (rad), input buttons/axes, host receipt times. '
        'Fingers use saved hand geometry when present, otherwise display defaults.\n'
        '**Obstacle avoidance is NOT validated.** Check the entire path before later robot execution.')
    state = server.gui.add_text('Status', 'Waiting for TOW3', disabled=True)
    show_home=server.gui.add_checkbox('Show Home ghost (orange)', True)
    server.gui.add_markdown('**Waist yaw / roll / pitch locked to Home.** '
        'Live display, saved trajectories and replay are waist-locked. Raw input is retained separately. '
        'Old files are unchanged; their waist is locked only for display.')
    stream = server.gui.add_text('Input', 'Waiting', disabled=True)
    mode = server.gui.add_dropdown('Display', options=('Live TOW3','Replay'), initial_value='Live TOW3')
    server.gui.add_markdown('Left A: live TOW3 · Left B: record/stop · Left C: save · Right A: replay saved. '
        + (f'Left C DDS index: {args.left_c_index}.' if args.left_c_index is not None else '**Left C awaiting mapping; use Save GUI button.**'))
    button_state = server.gui.add_text('DDS buttons [0..7]', '', disabled=True)
    name = server.gui.add_text('Skill name', datetime.now().strftime('ready_%Y%m%d_%H%M%S'))
    notice = server.gui.add_text('Result', '', disabled=True)
    use_home=server.gui.add_checkbox('Ready skill: prepend Home transition', True)
    transition=server.gui.add_slider('Home transition seconds (next recording)',min=.5,max=15.,step=.5,initial_value=3.)
    server.gui.add_markdown('Ready skill: Home → first TOW3 sample → complete demonstration. '
        'The transition is added to the SAVED timeline; live view remains raw TOW3. '
        + ('**Home = all 31 joints zero (provisional, manufacturer preset NOT verified).**' if args.home_q_json is None
           else 'Home supplied by configuration; not verified against manufacturer preset.')
        + ' Quintic interpolation does not certify collision clearance or joint/velocity limits.')
    def button(label, action):
        handle = server.gui.add_button(label)
        handle.on_click(lambda _: actions.put(action))
    button('1. Record', 'record')
    button('2. Stop', 'stop')
    button('3. Save', 'save')
    confirm = server.gui.add_checkbox('Confirm discard unsaved recording', False)
    button('Discard recording', 'discard')
    def files():
        return tuple(sorted(p.name for p in args.directory.glob('*.json'))) or ('(none)',)
    select = server.gui.add_dropdown('Saved skills', options=files())
    button('Refresh files', 'refresh')
    button('Load selected skill', 'load')
    play = server.gui.add_checkbox('Play', False)
    speed = server.gui.add_slider('Playback speed', min=.1,max=2.,step=.1,initial_value=.5)
    frame = server.gui.add_slider('Frame',min=0,max=1,step=1,initial_value=0)
    table=server.scene.add_box('/workbench',dimensions=(.8,1.5,.86),position=(.6,0,.43),
        color=(175,100,85),opacity=.22,visible=False)
    table_info=server.gui.add_text('Trajectory table check','Not checked',disabled=True)
    pose_info=server.gui.add_text('Arm angles (deg)','',disabled=True)
    server.gui.add_markdown('Generated trajectories marked REVIEW/BLOCKED are inspection only. '
        'The shown front table does NOT include the side obstacles in the photograph.')
    server.gui.add_markdown(f'Save folder: `{args.directory}`\n'
        'Record → Stop → Save → Load → Play. Frame slider scrubs while paused. '
        'A gap over 0.5 s ends recording. Maximum 10 minutes.')
    loaded = None
    def configure_environment(data):
        env=data.get('environment',{})
        table.visible=all(key in env for key in ('table_front_x_m','table_height_m'))
        if table.visible:
            h=env['table_height_m']; x=env['table_front_x_m']
            table.dimensions=(.8,1.5,h); table.position=(x+.4,0.,h/2)
        validation=data.get('validation',{})
        table_info.value=('REVIEW only; inspect validation metadata' if validation.get('diagnostic_only')
                          else 'Sampled table check only' if validation.get('sampled_table_check_passed') else 'Not checked')
    if args.load is not None:
        loaded=load_recording(args.load)
        ts=np.asarray([s['t_s'] for s in loaded['samples']])
        frame.max=max(1,len(ts)-1); frame.value=0; mode.value='Replay'
        configure_environment(loaded)
        notice.value=f'Loaded {args.load.name}'
    cursor = 0.
    was_playing = False
    subscriber = None
    xml_dir = tempfile.TemporaryDirectory(prefix='igris-skill-dds-',dir='/tmp')
    try:
        if not args.offline:
            xml = Path(xml_dir.name)/'dds.xml'
            shutil.copyfile(args.dds_xml,xml)
            subscriber = PersistentSubscriber(receive,dds_xml=xml,domain=0,namespace=args.namespace,
                on_error=lambda err: actions.put(('error',str(err))))
            subscriber.start()
        print(f'SKILL VISER READY http://127.0.0.1:{server.get_port()} | READ ONLY',flush=True)
        previous = time.monotonic()
        while True:
            now = time.monotonic()
            dt, previous = now-previous, now
            while not actions.empty():
                action = actions.get()
                try:
                    if isinstance(action,tuple):
                        raise ValueError(action[1])
                    if action == 'record_toggle':
                        action = 'stop' if capture.active else 'record'
                    if action == 'live':
                        mode.value='Live TOW3'; play.value=False
                    elif action == 'replay_saved':
                        if can_replay_saved(capture,loaded):
                            mode.value='Replay'; frame.value=0; cursor=0.; was_playing=False; play.value=True
                        else:
                            notice.value='Right A ignored: current recording has not been saved'
                    if action == 'record':
                        capture.start(home_q=home_q if use_home.value else None,transition_s=transition.value,waist_home=home_q)
                        mode.value='Live TOW3'; play.value=False
                    elif action == 'stop':
                        capture.stop()
                    elif action == 'save':
                        saved=capture.export()
                        path=save_recording(args.directory,name.value,saved)
                        capture.discard(); select.options=files(); select.value=path.name
                        loaded=saved; ts=np.asarray([s['t_s'] for s in loaded['samples']])
                        configure_environment(loaded)
                        frame.max=max(1,len(ts)-1); frame.value=0; play.value=False
                        notice.value=f'Saved {path.name}'
                        name.value=datetime.now().strftime('ready_%Y%m%d_%H%M%S')
                    elif action == 'discard':
                        if not confirm.value: raise ValueError('Check discard confirmation first')
                        capture.discard(); confirm.value=False
                    elif action == 'refresh':
                        select.options=files()
                    elif action == 'load':
                        if capture.active: raise ValueError('Stop recording before loading')
                        loaded=load_recording(args.directory/select.value)
                        configure_environment(loaded)
                        ts=np.asarray([s['t_s'] for s in loaded['samples']])
                        frame.max=max(1,len(ts)-1); frame.value=0; play.value=False
                        mode.value='Replay'; notice.value=f'Loaded {select.value}: {ts[-1]:.2f} s'
                except (ValueError,OSError,KeyError,TypeError) as exc:
                    notice.value=str(exc)
            capture.check_stale()
            with capture.lock:
                sample=capture.latest
                count=len(capture.rows)
                duration=capture.rows[-1]['t_s'] if count else 0
                state.value=f'{capture.reason} | {count} samples | {duration:.2f} s'
            age=(time.monotonic_ns()-sample.received_ns)/1e9 if sample else float('inf')
            stream.value=f'{"LIVE" if age<.5 else "STALE"} | age {age:.2f} s'
            button_state.value=str(tuple(sample.buttons)) if sample is not None else 'Waiting'
            q=None
            if mode.value=='Live TOW3':
                play.value=False
                if sample is not None: q=sample.q31
            elif loaded is not None:
                idx=min(int(frame.value),len(ts)-1)
                if play.value:
                    if not was_playing: cursor=float(ts[idx]) if idx<len(ts)-1 else 0.
                    cursor=min(float(ts[-1]),cursor+dt*speed.value)
                    idx=max(0,int(np.searchsorted(ts,cursor,side='right')-1))
                    frame.value=idx
                    if cursor>=ts[-1]: play.value=False
                q=loaded['samples'][idx]['q31']
                if 'table_clearance_m' in loaded['samples'][idx]:
                    row=loaded['samples'][idx]
                    table_info.value=f"{'BLOCKED path' if loaded.get('validation',{}).get('diagnostic_only') else 'Sampled only'} | t={row['t_s']:.2f}s | expanded table clearance {row['table_clearance_m']*100:.1f} cm"
            was_playing=play.value
            ghost_root.visible=show_home.value
            hand_q=loaded.get('hand_q') if loaded is not None and mode.value=='Replay' else None
            ghost.update_cfg(mapping.sdk_to_pyroki(home_q,hand_q))
            if q is not None:
                robot.update_cfg(mapping.sdk_to_pyroki(lock_waist(q,home_q),hand_q))
                angles=np.rad2deg(np.asarray(q)[[15,16,18,22,23,25]])
                pose_info.value=f'L pitch/roll/elbow {angles[:3].round(1)} | R {angles[3:].round(1)}'
            time.sleep(max(0,.033-(time.monotonic()-now)))
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop('GUI closed')
        if capture.rows:
            rescue=save_recording(args.directory,'recovered_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'),capture.export())
            print(f'Unsaved recording recovered: {rescue}',flush=True)
        if subscriber is not None: subscriber.close()
        server.stop()
        xml_dir.cleanup()


if __name__ == '__main__':
    main()
