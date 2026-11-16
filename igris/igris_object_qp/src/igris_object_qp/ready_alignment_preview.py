"""Viser editor for two independent measured arm timelines. Offline only."""
import argparse
import json
from pathlib import Path
from queue import SimpleQueue
import time

from .ready_alignment import Alignment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, required=True)
    parser.add_argument('--right', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8131)
    parser.add_argument('--output', type=Path, default=Path('artifacts/ready_sequences/merged'))
    parser.add_argument('--result-json', type=Path, help='Pipeline result receipt, written only after conversion')
    parser.add_argument('--exit-after-convert', action='store_true')
    args = parser.parse_args(argv)
    sources = dict(left=args.left, right=args.right)
    alignment = Alignment(*(json.loads(p.read_text()) for p in sources.values()))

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

    server.gui.add_markdown('## 양팔 READY 시간 맞추기\n'
        '**실기 연결 없음 · 자동 충돌 검증 없음**\n\n'
        '① 왼팔·오른팔 시작 시점을 각각 조절 → ② 공통 시간으로 동시 재생 → ③ 합쳐 저장 + READY 변환.\n\n'
        '시작 이전 구간은 제외합니다. 원본 속도는 유지하며 먼저 끝난 팔은 마지막 자세를 유지합니다. '
        '허리·하지는 왼팔 녹화의 시작 자세로 고정 표시합니다. 손가락은 모델 기본값입니다.')
    starts = []
    source_status = []
    actions = SimpleQueue()
    for side, player in zip(('left', 'right'), alignment.players):
        with server.gui.add_folder('왼팔 원본' if side == 'left' else '오른팔 원본'):
            server.gui.add_text('파일', sources[side].name, disabled=True)
            server.gui.add_text('기록 품질', player.data.get('quality', 'unknown'), disabled=True)
            handle = server.gui.add_slider('시작 시점 (s)', min=0., max=player.duration,
                step=min(.001, player.duration), initial_value=0.)
            handle.on_update(lambda _: actions.put('starts'))
            starts.append(handle)
            source_status.append(server.gui.add_text('현재 원본 시간', '', disabled=True))
    play = server.gui.add_checkbox('양팔 동시 재생', False)
    speed = server.gui.add_slider('미리보기 배속 (저장에는 미적용)', min=.1, max=2., step=.1, initial_value=1.)
    timeline = server.gui.add_slider('공통 시간 (s)', min=0., max=alignment.duration,
        step=min(.001, alignment.duration), initial_value=0.)
    server.gui.add_button('선택한 시작점으로 돌아가기').on_click(lambda _: actions.put('rewind'))
    server.gui.add_button('현재 양팔 위치를 새 시작점으로').on_click(lambda _: actions.put('rebase'))
    save = server.gui.add_button('합쳐 저장 (양팔 시퀀스)')
    save.on_click(lambda _: actions.put('save'))
    convert = server.gui.add_button('합쳐 저장 + READY 변환')
    convert.on_click(lambda _: actions.put('convert'))
    result = server.gui.add_text('저장 결과', '', disabled=True)
    server.gui.add_markdown('**READY 변환**: 관절 하한/상한 및 손목 PJS 보정 · '
        '1 rad/s 제한에 맞춰 빠른 구간만 시간축 보정(목표 0.95 rad/s) · '
        '정/역방향 속도 검사. 관절별 최대 5° 보정 예산을 넘으면 변환을 거부합니다. '
        '별도 READY 파일과 `.report.json`을 저장하며 실기 동작이나 충돌 검증은 하지 않습니다.')
    server.gui.add_markdown('수신 공백은 보간하지 않습니다. 원본 파일은 변경하지 않습니다. '
        '각각 녹화한 팔을 합친 것이므로 양팔 간 충돌은 별도로 확인해야 합니다.')
    print(f'READY ALIGNMENT VISER http://127.0.0.1:{server.get_port()} | OFFLINE ONLY', flush=True)
    previous = time.monotonic()
    was_playing = False
    try:
        while True:
            now = time.monotonic()
            dt, previous = now-previous, now
            while not actions.empty():
                action = actions.get()
                if action in ('starts', 'rebase'):
                    if action == 'rebase':
                        for h, p, s in zip(starts, alignment.players, alignment.starts):
                            h.value = min(p.duration, s+timeline.value)
                    alignment.set_starts(*(h.value for h in starts))
                    play.value = False
                    timeline.value = 0.
                    timeline.max = max(.001, alignment.duration)
                    save.disabled = alignment.duration <= 0
                    convert.disabled = alignment.duration <= 0
                elif action == 'rewind':
                    play.value = False
                    timeline.value = 0.
                elif action in ('save', 'convert'):
                    try:
                        path = alignment.save(args.output, sources)
                        result.value = str(path.resolve())
                        print(f'SAVED {path.resolve()}', flush=True)
                        if action == 'convert':
                            from .ready_conversion import convert_file
                            try:
                                ready_path, report_path = convert_file(path)
                            except (ValueError, OSError, KeyError, TypeError) as exc:
                                result.value = f'원본 저장됨: {path.name} | READY 변환 실패: {exc}'
                            else:
                                result.value = f'READY: {ready_path} | 보고서: {report_path.name}'
                                print(f'READY {ready_path}\nREPORT {report_path}', flush=True)
                                if args.result_json:
                                    from .simulator_ipc import write_packet
                                    write_packet(args.result_json, dict(
                                        merged=str(path.resolve()), ready=str(ready_path.resolve()),
                                        report=str(report_path.resolve())))
                                if args.exit_after_convert:
                                    return
                    except (ValueError, OSError) as exc:
                        result.value = f'저장 실패: {exc}'
            if play.value and alignment.duration > 0:
                if not was_playing and timeline.value >= alignment.duration:
                    timeline.value = 0.
                elif was_playing:
                    timeline.value = min(alignment.duration, timeline.value+dt*speed.value)
                    if timeline.value >= alignment.duration:
                        play.value = False
            elif alignment.duration <= 0:
                play.value = False
            was_playing = play.value
            q31, info = alignment.sample(timeline.value)
            robot.update_cfg(mapping.sdk_to_pyroki(q31))
            for handle, entry in zip(source_status, info):
                label = '수신 공백' if entry['gap'] else '끝 자세 유지' if entry['end_hold'] else '재생'
                handle.value = f'{entry["source_time_s"]:.3f} s | {label}'
            time.sleep(1/60)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == '__main__':
    main()
