"""Offline measured READY sequence playback in Viser; no DDS or robot commands."""
import argparse
import bisect
import json
from pathlib import Path
import time

import numpy as np

from .ready_sequence import validate


class Playback:
    def __init__(self, data):
        self.data = validate(data)
        self.times = [s['t_s'] for s in data['samples']]
        self.q = np.asarray([s['q'] for s in data['samples']])
        self.duration = self.times[-1]

    def sample(self, cursor):
        """Interpolate for display only; hold through missing-data intervals."""
        if not np.isfinite(cursor):
            raise ValueError('Playback time must be finite')
        cursor = float(np.clip(cursor, 0., self.duration))
        i = max(0, bisect.bisect_right(self.times, cursor)-1)
        arm = self.q[i]
        gap = False
        if i+1 < len(self.times) and cursor > self.times[i]:
            a, b = self.times[i:i+2]
            gap = b-a > self.data['max_gap_s'] or any(
                g['start_s'] < b and g['end_s'] > a for g in self.data.get('gaps', []))
            if not gap:
                alpha = (cursor-a)/(b-a)
                arm = (1-alpha)*arm+alpha*self.q[i+1]
        q31 = np.asarray(self.data['reference_q31'], dtype=float).copy()
        q31[self.data['joint_indices']] = arm
        return q31, i, gap


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--port', type=int, default=8130)
    args = parser.parse_args(argv)
    data = json.loads(args.recording.read_text())
    if data.get('schema') == 'igris-ready-bimanual-sequence-v1':
        from .ready_alignment import AlignedPlayback
        playback = AlignedPlayback(data)
        arm_note = '양팔을 합친 시퀀스를 재생합니다. 허리·하지는 저장된 표시용 자세로 고정됩니다. '
    else:
        playback = Playback(data)
        arm_note = '선택한 팔만 재생합니다. 반대 팔·허리·하지는 녹화 시작 시점의 자세로 표시합니다. '

    import viser
    from viser.extras import ViserUrdf
    from igris_pyroki.solver import load_pyroki_urdf
    from igris_pyroki.joint_map import IgrisJointMap
    from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba

    server = viser.ViserServer(host='127.0.0.1', port=args.port)
    server.scene.add_grid('/ground', width=3., height=3.)
    server.scene.add_frame('/robot_root', position=(0., 0., .89064), show_axes=False)
    robot = viser_urdf_with_rgba(ViserUrdf, server, load_pyroki_urdf(load_meshes=True),
        root_node_name='/robot_root/robot', rgba=(60, 160, 220, .9))
    mapping = IgrisJointMap.from_pyroki_names(robot.get_actuated_joint_names())

    @server.on_client_connect
    def camera(client):
        client.camera.position = (2.6, 1.6, 1.5)
        client.camera.look_at = (0., 0., .95)
        client.camera.up_direction = (0., 0., 1.)

    server.gui.add_markdown('## 실측 READY 시퀀스\n'
        '**오프라인 시각화 전용 — 실기 명령 없음.**\n\n'
        + arm_note +
        '손가락은 모델 기본값이며 녹화 대상이 아닙니다.\n\n'
        '**충돌·동역학 미검증.** HOME 연결 동작은 추가하지 않습니다. '
        '수신 공백은 직전 자세에서 대기한 뒤 다음 실측 샘플로 넘어갑니다.')
    server.gui.add_text('파일', args.recording.name, disabled=True)
    server.gui.add_text('기록', f'{data["side"]} | {len(playback.times)} samples | '
                        f'{playback.duration:.3f} s | {data.get("quality", "unknown")}', disabled=True)
    play = server.gui.add_checkbox('재생', False)
    speed = server.gui.add_slider('재생 배속', min=.1, max=2., step=.1, initial_value=1.)
    timeline = server.gui.add_slider('시간 (s)', min=0., max=playback.duration,
                                     step=min(.01, playback.duration), initial_value=0.)
    status = server.gui.add_text('샘플 / 수신 공백', '', disabled=True)
    server.gui.add_markdown('재생을 끄면 시간 슬라이더로 탐색할 수 있습니다. 끝에서 재생을 켜면 처음부터 반복합니다.')
    print(f'READY SEQUENCE VISER http://127.0.0.1:{server.get_port()} | OFFLINE ONLY', flush=True)
    previous = time.monotonic()
    was_playing = False
    try:
        while True:
            now = time.monotonic()
            dt, previous = now-previous, now
            if play.value:
                if not was_playing and timeline.value >= playback.duration:
                    timeline.value = 0.
                elif was_playing:
                    timeline.value = min(playback.duration, timeline.value+dt*speed.value)
                    if timeline.value >= playback.duration:
                        play.value = False
            was_playing = play.value
            q31, i, gap = playback.sample(timeline.value)
            robot.update_cfg(mapping.sdk_to_pyroki(q31))
            status.value = f'{i+1}/{len(playback.times)} | ' + ('수신 공백: 보간하지 않음' if gap else '기록 재생')
            time.sleep(1/60)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == '__main__':
    main()
