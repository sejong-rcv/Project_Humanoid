"""Read-only observation page for the IGRIS launcher; never imports the control backend."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
STATES = ['NOT_READY', 'IDLE', 'STOP', 'LOW', 'HIGH_MOTION_ACTIVE', 'HIGH_MOTION_STANDBY',
          'WALK_LOW', 'WALK_HIGH_MOTION_ACTIVE', 'WALK_HIGH_MOTION_STANDBY', 'WHOLE_BODY_CONTROL']


def observation(directory, now=None):
    now = time.time() if now is None else now
    try:
        result = json.loads((directory/'observation.json').read_text())
    except (OSError, ValueError):
        result = {}
    for kind, key in [('camera', 'camera_received_unix_s'), ('joints', 'low_received_unix_s'), ('robot', 'robot_received_unix_s')]:
        age = now-result[key] if result.get(key, 0) > 0 else None
        result[kind+'_age_s'] = age
        result[kind+'_fresh'] = age is not None and 0 <= age < 1.0
    code = result.get('robot_state_code', -1)
    result['robot_state_label'] = STATES[code] if result['robot_fresh'] and 0 <= code < len(STATES) else '수신 대기 / 끊김'
    result['read_only'] = True
    result['calibration_sample_valid'] = False
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8789)
    p.add_argument('--feed-dir', type=Path, required=True)
    args = p.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, payload, mime='application/json; charset=utf-8'):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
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

        def do_GET(self):
            if self.headers.get('Host') != f'127.0.0.1:{args.port}':
                return self.send(403, {'error': 'loopback host required'})
            path = urlsplit(self.path).path
            if path == '/':
                # Reuse the launcher typography and colours, without its control scripts/token.
                css = re.search(r'<style>(.*?)</style>', (ROOT/'index.html').read_text(), re.S).group(1)
                html = (ROOT/'observe.html').read_text().replace('__LAUNCHER_CSS__', css)
                return self.send(200, html.encode(), 'text/html; charset=utf-8')
            if path == '/api/observation':
                return self.send(200, observation(args.feed_dir))
            if path == '/camera.jpg':
                status = observation(args.feed_dir)
                if not status['camera_fresh']:
                    return self.send(503, {'error': 'camera stream stale'})
                try:
                    return self.send(200, (args.feed_dir/'camera.jpg').read_bytes(), 'image/jpeg')
                except OSError:
                    return self.send(503, {'error': 'camera frame unavailable'})
            return self.send(404, {'error': 'not found'})

        def do_POST(self):
            return self.send(403, {'error': 'read-only observation: robot commands unavailable'})

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'http://127.0.0.1:{args.port} | READ ONLY | {args.feed_dir}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
