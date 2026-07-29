"""에피소드 플레이어 공용 헬퍼 — ROS/Isaac 비의존(터미널 stdlib + numpy).

parse_keys/quintic_q 는 순수 함수(유닛 테스트), RawTerminal 은 stdin cbreak 컨텍스트.
실기 플레이어(ai_worker/rcv_worker_replay/keys.py)는 저장소가 달라 이 파일의
parse_keys/RawTerminal 을 복제해 쓴다 — 수정 시 양쪽 동기화할 것.
"""
import os
import select
import sys

import numpy as np


def parse_keys(buf: bytes) -> list:
    """터미널 입력 바이트열 → 액션 목록(순서 보존).

    →(\\x1b[C)=next, ←(\\x1b[D)=prev, Enter/Space=replay, q=quit. 그 외 무시.
    """
    acts, i = [], 0
    while i < len(buf):
        if buf[i:i + 3] == b"\x1b[C":
            acts.append("next"); i += 3
        elif buf[i:i + 3] == b"\x1b[D":
            acts.append("prev"); i += 3
        elif buf[i] in b"\r\n ":
            acts.append("replay"); i += 1
        elif buf[i] in b"qQ":
            acts.append("quit"); i += 1
        elif buf[i:i + 1] == b"\x1b":
            i += 3          # 기타 escape 시퀀스(위/아래 등) 통째로 스킵 — 꼬리 잘림도 흡수
        else:
            i += 1
    return acts


def quintic_q(q0, q1, n: int) -> np.ndarray:
    """q0→q1 quintic(양끝 속도·가속 0) 위치열 (max(2,n), D)."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    tau = np.linspace(0.0, 1.0, max(2, int(n)))
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    return q0[None, :] + s[:, None] * (q1 - q0)[None, :]


class RawTerminal:
    """stdin cbreak(에코 없음·줄버퍼 없음, 출력 처리는 유지) + 논블로킹 폴링."""

    def __enter__(self):
        import termios
        import tty
        self._fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc):
        import termios
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
        return False

    def poll_actions(self) -> list:
        buf = b""
        while select.select([self._fd], [], [], 0)[0]:
            chunk = os.read(self._fd, 64)
            if not chunk:
                break
            buf += chunk
        return parse_keys(buf)
