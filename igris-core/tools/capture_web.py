"""Local pose preview and raw capture workbench. Optional validated LowCmd execution."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from igris_capture_control.capture_session import CaptureSession, read_rgbd_packet
from igris_capture_control.camera_calibration import CameraCalibration
from igris_capture_control.capture_preview import preview_pose, PRESETS, parse_ik
from launcher_observe.observe_server import observation

CSS_SOURCE = Path('/home/tjkim/Documents/Codex/2026-09-10/https-github-com-robrosinc-igris-c/outputs/igris_launcher/index.html')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8789)
    p.add_argument('--feed-dir', type=Path, required=True)
    p.add_argument('--camera-calibration', type=Path, help='Saved SDK calibration bound to the current DDS source')
    p.add_argument('--executor-root', type=Path, help='Optional launcher module directory')
    p.add_argument('--executor-config', type=Path)
    p.add_argument('--executor-profile', type=Path)
    p.add_argument('--enable-lowcmd', action='store_true', help='Explicit live LowCmd enable; requires reviewed gains')
    args = p.parse_args()
    args.feed_dir = args.feed_dir.resolve()
    calibration = CameraCalibration(args.camera_calibration) if args.camera_calibration else None
    camera_adapter = None
    if calibration and not args.executor_root:
        p.error('--camera-calibration preview requires --executor-root with calibrated_sim/runner.py')
    executor = None
    if args.enable_lowcmd and not args.executor_root:
        p.error('--enable-lowcmd requires --executor-root')
    if args.executor_root:
        if not args.executor_config:
            p.error('--executor-config is required')
        sys.path.insert(0, str(args.executor_root.resolve()))
        if calibration:
            from calibrated_sim.runner import verify_camera_model
            camera_adapter = verify_camera_model
        from calibration_web import WebExecutor
        executor = WebExecutor(args.executor_config, args.feed_dir/'execution',
                               args.executor_profile, args.enable_lowcmd)
    session = CaptureSession(args.feed_dir/'captures', calibration=calibration)
    stop = threading.Event()
    job_lock = threading.Lock()
    job = dict(busy=False, error=None, image=None)

    def ingest():
        while not stop.is_set():
            try:
                metadata, jpeg, depth = read_rgbd_packet(args.feed_dir/'frame.packet')
                session.ingest(metadata, jpeg, depth)
            except (OSError, ValueError, KeyError) as exc:
                print('Capture feed:', str(exc), flush=True)
            stop.wait(.1)

    def check_camera():
        while not stop.is_set():
            calibration.refresh_identity()
            stop.wait(5)

    def preview(snapshot, candidate, custom_joints=None):
        try:
            out = args.feed_dir/'previews'/uuid.uuid4().hex
            result = preview_pose(snapshot, candidate, out, custom_joints,
                                  calibration.path if calibration else None, camera_adapter)
            if executor:
                result['execution_plan_id'] = executor.prepare(result)
            with session.lock:
                session.preview = result
            with job_lock:
                job['image'] = (out/'preview.jpg').read_bytes()
        except Exception as exc:
            with job_lock:
                job['error'] = str(exc)
        finally:
            with job_lock:
                job['busy'] = False

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, value, mime='application/json; charset=utf-8'):
            data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def allowed(self):
            return self.headers.get('Host') == f'127.0.0.1:{args.port}'

        def do_GET(self):
            if not self.allowed():
                return self.send(403, {'error': 'loopback host required'})
            path = urlsplit(self.path).path
            if path == '/':
                css = re.search(r'<style>(.*?)</style>', CSS_SOURCE.read_text(), re.S).group(1)
                html = (ROOT/'tools/launcher_observe/capture.html').read_text().replace('__LAUNCHER_CSS__', css)
                return self.send(200, html.encode(), 'text/html; charset=utf-8')
            if path == '/api/observation':
                return self.send(200, observation(args.feed_dir))
            if path == '/api/session':
                status = session.status()
                if executor:
                    status['execution'] = executor.status()
                    status['can_execute'] = (status['execution']['phase']=='PREPARED' and not status['execution']['operation_busy'] and
                                             status['execution']['telemetry_fresh'] and status['execution']['low_ready'] and
                                             status['execution']['robot_mode']=='ROBOT_STATE_LOW' and
                                             status['preview'] is not None and
                                             status['preview'].get('execution_plan_id')==status['execution']['plan_id'])
                    status['actuation_commands_sent'] = status['execution']['published'] if status['execution']['live'] else 0
                    if status['execution']['phase'] in ('EXECUTING','SETTLING','FAULT') or status['execution']['releasing']:
                        status['can_capture'] = False
                        status['capture_blocks'].append('실행 중지 및 실측 정지 확인이 필요합니다')
                    status['execution_blocks'] = []
                    es=status['execution']
                    if not es['telemetry_fresh']:status['execution_blocks'].append('실제 로봇 상태 수신을 확인하세요')
                    if es['robot_mode']!='ROBOT_STATE_LOW' or not es['low_ready']:status['execution_blocks'].append('실행 전 HOME → LOW 준비를 완료하세요')
                    if es['phase'] in ('EXECUTING','SETTLING','HOLDING','REACHED','FAULT'):status['execution_blocks'].append('다음 경로 입력 전 Hold로 반환하세요')
                    elif not status['can_execute']:status['execution_blocks'].append('현재 입력값으로 미리보기를 생성하세요')
                with job_lock:
                    status['preview_busy'], status['preview_error'] = job['busy'], job['error']
                status['presets'] = [dict(id=v['id'],label=v.get('label',v['id']),joints_rad=v['joints_rad']) for v in json.loads(PRESETS.read_text())['presets']]
                return self.send(200, status)
            if path == '/camera.jpg':
                if not observation(args.feed_dir)['camera_fresh']:
                    return self.send(503, {'error': 'camera stream stale'})
                with session.lock:
                    # Annotation uses the exact packet displayed in the capture status.
                    payload = session.annotated
                    if not session.latest or not 0 <= time.time()-session.latest['camera_received_unix_s'] < 1.:
                        payload = None
                return self.send(200, payload, 'image/jpeg') if payload else self.send(503, {'error': 'frame unavailable'})
            if path == '/preview.jpg':
                with job_lock:
                    image = job['image']
                return self.send(200, image, 'image/jpeg') if image else self.send(404, {'error': 'preview unavailable'})
            return self.send(404, {'error': 'not found'})

        def do_POST(self):
            origin = f'http://127.0.0.1:{args.port}'
            if not self.allowed() or self.headers.get('Origin') != origin:
                return self.send(403, {'error': 'same-origin request required'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4096:
                    raise ValueError('invalid request size')
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('JSON object required')
                path = urlsplit(self.path).path
                if path == '/api/capture':
                    return self.send(200, executor.capture(session) if executor else session.capture())
                if path == '/api/executor/shutdown':
                    if not executor:raise ValueError('실행기가 연결되지 않았습니다')
                    result=executor.shutdown(body)
                    with session.lock:session.preview=None
                    return self.send(200,result)
                if path == '/api/executor/enter_low':
                    if not executor:raise ValueError('실행기가 연결되지 않았습니다')
                    result=executor.enter_low(body)
                    with session.lock:session.preview=None
                    return self.send(200,result)
                if path == '/api/execute':
                    if not executor:
                        session.execute(body)
                    with session.lock:
                        if not session.preview or body.get('plan_id') != session.preview.get('execution_plan_id'):
                            raise ValueError('현재 미리보기와 실행 경로가 다릅니다')
                        return self.send(200, executor.execute(body))
                if path in ('/api/executor/heartbeat', '/api/executor/stop', '/api/executor/release'):
                    if not executor:
                        raise ValueError('실행기가 연결되지 않았습니다')
                    return self.send(200, getattr(executor, path.rsplit('/',1)[1])())
                if path == '/api/preview':
                    if executor and executor.status()['phase'] not in ('IDLE','PREPARED','RELEASED'):
                        raise ValueError('현재 제어권 반환 후 새 미리보기를 요청하세요')
                    candidate = body.get('candidate')
                    if 'joints' not in body and candidate not in {p['id'] for p in json.loads(PRESETS.read_text())['presets']}:
                        raise ValueError('알 수 없는 후보입니다')
                    state = observation(args.feed_dir)
                    if not state['joints_fresh'] or not state['robot_fresh']:
                        raise ValueError('최신 관절·로봇 상태가 필요합니다')
                    custom_joints=parse_ik(body['joints'],body.get('unit','rad'),state['q']) if 'joints' in body else None
                    if custom_joints is not None:candidate='custom_ik'
                    with job_lock:
                        if job['busy']:
                            raise ValueError('미리보기 계산 중입니다')
                        job.update(busy=True, error=None, image=None)
                    with session.lock:
                        session.preview = None
                    threading.Thread(target=preview, args=(state, candidate, custom_joints), daemon=True).start()
                    return self.send(202, {'status': 'PREVIEWING', 'candidate': candidate})
                return self.send(404, {'error': 'not found'})
            except (ValueError, KeyError, RuntimeError) as exc:
                return self.send(409, {'error': str(exc)})

        def log_message(self, *_):
            pass

    threading.Thread(target=ingest, daemon=True).start()
    if calibration:
        threading.Thread(target=check_camera, daemon=True).start()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'http://127.0.0.1:{args.port}/ | RAW CAPTURE / PREVIEW | executor attached={executor is not None}, live={args.enable_lowcmd}', flush=True)
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()
        if executor:
            executor.close()


if __name__ == '__main__':
    main()
