#!/usr/bin/env python3
"""IGRIS-C(17호기) 관절 + 카메라 수신.

    from igris_io import IgrisReceiver
    rx = IgrisReceiver().start()
    obs = rx.get()
    #   obs["joint_pos"]    (31,) PJS 관절 위치 (rad) — 검증 기준
    #   obs["joint_pos_ms"] (31,) MS  관절 위치
    #   obs["joint_vel"]    (31,)
    #   obs["joint_tau_est"], obs["motor_tau_est"] (31,) estimated torque, Nm
    #   obs["lowstate_receive_monotonic_s"], obs["lowstate_source_time_s"]
    #   obs["images"]       {"d435_color": jpeg_bytes, "eyes_stereo": jpeg_bytes}
    #   obs["seq"], obs["stamp"]
    rx.stop()

단독 실행: python igris_io.py     # 관절/카메라 수신 상태를 1초마다 출력
"""
import os
import sys
import threading
import time

import numpy as np
from cyclonedds.core import Qos, Policy
from cyclonedds.domain import DomainParticipant
from cyclonedds.sub import DataReader, Subscriber
from cyclonedds.topic import Topic
from messages.igris_c_msgs import LowState, CompressedMessage, ImageFrame

# --- 17호기 고정 설정 --------------------------------------------------------
# Current recording laptop: wired eno1. The robot must be reachable on this network.
# Override per PC: IGRIS_DDS_INTERFACE=eno1 uv run --no-sync lerobot-record ...
# This URI is shared by the lowstate receiver and the lowcmd subscriber.
IFACE = os.environ.get("IGRIS_DDS_INTERFACE", "eno1")
DOMAIN = 0
NS = "igris_c_IG17"              # 17호기 네임스페이스
CAMERAS = ["eyes_stereo", "rcv_wrist_left", "rcv_wrist_right"]   # 쓰는 카메라 채널 (2026-09-01 실기 30fps 확인)
TACTILE = ["rcv_tactile_left", "rcv_tactile_right"]   # tactile 채널 (ImageFrame 8×32 32FC1)


# AllowMulticast 미지정 = 기본값 spdp(디스커버리만 멀티캐스트).
# 로봇의 cyclonedds.xml 도 기본값을 쓰므로 설정을 맞춘다.
URI = (
    '<CycloneDDS><Domain><General><Interfaces>'
    f'<NetworkInterface name="{IFACE}" autodetermine="false"/></Interfaces>'
    '</General>'
    '<Internal><SocketReceiveBufferSize max="64MiB"/>'
    '<SocketSendBufferSize max="64MiB"/></Internal>'
    '</Domain></CycloneDDS>'
)


class IgrisReceiver:
    """관절 + 카메라를 백그라운드로 받아 최신값을 보관."""

    def __init__(self, want_cameras: bool = True, want_tactile: bool = True, want_lowstate: bool = True):
        self.want_cameras = want_cameras
        self.want_tactile = want_tactile
        self.want_lowstate = want_lowstate
        self._lock = threading.Lock()
        self._obs = {"ready": False, "images": {}, "tactile": {}, "tactile_stamp": {}}
        self._cam_times = {c: [] for c in CAMERAS + TACTILE}   # 최근 프레임 도착 시각(순간 fps 계산용)
        self._run = False
        self._threads = []
        self._lowstate_source_origin_ns = None

    def _low_loop(self, low):
        """관절(lowstate) 전용 스레드."""
        while self._run:
            ls = None
            for m in low.take(N=50):
                ls = m
            if ls is not None:
                received = time.monotonic()
                source_ns = int(ls.header.sec) * 1_000_000_000 + int(ls.header.nanosec)
                if self._lowstate_source_origin_ns is None:
                    self._lowstate_source_origin_ns = source_ns
                pjs, ms = ls.joint_state, ls.motor_state
                with self._lock:
                    self._obs.update(
                        ready=True, seq=ls.header.seq,
                        stamp=ls.header.sec + ls.header.nanosec / 1e9,
                        joint_pos=np.array([j.q for j in pjs], np.float32),
                        joint_vel=np.array([j.dq for j in pjs], np.float32),
                        joint_pos_ms=np.array([j.q for j in ms], np.float32),
                        joint_tau_est=np.array([j.tau_est for j in pjs], np.float32),
                        motor_tau_est=np.array([j.tau_est for j in ms], np.float32),
                        lowstate_receive_monotonic_s=received,
                        lowstate_source_time_s=(source_ns - self._lowstate_source_origin_ns) / 1e9,
                    )
            time.sleep(0.001)

    def _cam_loop(self, channel, rd):
        """카메라 채널마다 독립 스레드 — 서로 경합하지 않아 각자 최대 fps."""
        while self._run:
            buf = None
            for m in rd.take(N=40):
                if hasattr(m, "image_data"):
                    buf = bytes(m.image_data)
            if buf is not None:
                now = time.time()
                with self._lock:
                    self._obs["images"][channel] = buf
                    tl = self._cam_times[channel]
                    tl.append(now)
                    cutoff = now - 3.0
                    while tl and tl[0] < cutoff:
                        tl.pop(0)
            time.sleep(0.0005)

    def _tactile_loop(self, channel, rd):
        """tactile 채널 스레드 — 32FC1 ImageFrame 을 (8, 32) float32 로 저장."""
        while self._run:
            m = None
            for s in rd.take(N=40):
                m = s
            if m is not None:
                if (m.height, m.width) != (8, 32):
                    raise ValueError("Legacy DDS tactile must emit 8x32")
                arr = np.frombuffer(bytes(m.image_data), np.float32).reshape(8, 32).copy()
                now = time.time()
                with self._lock:
                    self._obs["tactile"][channel] = arr
                    self._obs["tactile_stamp"][channel] = m.header.sec + m.header.nanosec / 1e9
                    tl = self._cam_times[channel]
                    tl.append(now)
                    cutoff = now - 3.0
                    while tl and tl[0] < cutoff:
                        tl.pop(0)
            time.sleep(0.001)

    def start(self, wait: float = 6.0):
        """수신 시작. 관절을 요청한 경우에만 첫 lowstate를 기다린다."""
        os.environ["CYCLONEDDS_URI"] = URI
        self._dp = DomainParticipant(DOMAIN)
        self._qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(5))
        self._sub = Subscriber(self._dp)
        self._run = True
        # Topic/Reader 는 메인 스레드에서 미리 만든다.
        # (cyclonedds 의 IDL populate 가 thread-safe 하지 않아, 여러 스레드가
        #  동시에 Topic 을 만들면 초기화가 충돌한다.)
        self._threads = []
        if self.want_lowstate:
            low = DataReader(self._sub, Topic(self._dp, f"{NS}/rt/lowstate", LowState, qos=self._qos), qos=self._qos)
            self._threads.append(threading.Thread(target=self._low_loop, args=(low,), daemon=True))
        if self.want_cameras:
            for c in CAMERAS:
                rd = DataReader(self._sub, Topic(self._dp, f"{NS}/sensor/{c}", CompressedMessage, qos=self._qos), qos=self._qos)
                self._threads.append(threading.Thread(target=self._cam_loop, args=(c, rd), daemon=True))
        if self.want_tactile:
            for c in TACTILE:
                rd = DataReader(self._sub, Topic(self._dp, f"{NS}/sensor/{c}", ImageFrame, qos=self._qos), qos=self._qos)
                self._threads.append(threading.Thread(target=self._tactile_loop, args=(c, rd), daemon=True))
        for t in self._threads:
            t.start()
        if not self.want_lowstate:
            return self
        end = time.time() + wait
        while time.time() < end:
            if self.get()["ready"]:
                return self
            time.sleep(0.1)
        self._run = False
        raise RuntimeError(f"[{IFACE}] {NS} 로봇을 못 찾음 — 로봇이 켜져 있는지 확인")

    def get(self) -> dict:
        with self._lock:
            o = dict(self._obs)
            o["images"] = dict(self._obs["images"])
            o["tactile"] = dict(self._obs["tactile"])
            o["tactile_stamp"] = dict(self._obs["tactile_stamp"])
            return o

    def image(self, channel: str):
        """특정 카메라 최신 JPEG bytes 만 반환(전체 복사 없음). MJPEG 스트림용."""
        with self._lock:
            return self._obs["images"].get(channel)

    def joints(self):
        """관절 스냅샷만 가볍게. (ready, seq, joint_pos list)"""
        with self._lock:
            if not self._obs.get("ready"):
                return None
            return {"seq": self._obs["seq"],
                    "q": [round(float(x), 4) for x in self._obs["joint_pos"]]}

    def fps(self, channel: str) -> float:
        """최근 3초 기준 순간 fps."""
        with self._lock:
            tl = self._cam_times.get(channel, [])
            if len(tl) < 2:
                return 0.0
            span = tl[-1] - tl[0]
            return (len(tl) - 1) / span if span > 0 else 0.0

    def stop(self):
        self._run = False
        for t in getattr(self, "_threads", []):
            t.join(timeout=2)


def _main():
    igris = IgrisReceiver()
    print(f"[{IFACE}] {NS} 연결 중...")
    try:
        igris.start()
    except RuntimeError as e:
        print(f"  실패: {e}")
        sys.exit(1)
    print("연결됨. Ctrl+C 로 종료\n")

    try:
        while True:
            time.sleep(1)

            obs = igris.get()              # 최신 관측 스냅샷 (dict)
            joints = obs["joint_pos"]      # PJS 관절 위치 배열 (31,) — 인덱스별 신체부위:
                                           #   0~2 waist / 3~8 left_leg / 9~14 right_leg
                                           #   15~21 left_arm / 22~28 right_arm / 29~30 neck

            # 카메라별 순간 fps (최근 3초 기준 — 누적평균이 아니라 실제 현재값)
            cam_status = "  ".join(
                f"{channel}:{igris.fps(channel):.0f}fps"
                for channel in CAMERAS + TACTILE
            )

            # 한 줄 요약 출력: 시퀀스번호 · 허리 3축 · 왼팔 첫~끝 관절 · 카메라 fps
            print(
                f"seq={obs['seq']}  "
                f"waist={joints[0]:+.2f},{joints[1]:+.2f},{joints[2]:+.2f}  "
                f"l_arm={joints[15]:+.2f}..{joints[21]:+.2f}  | {cam_status}"
            )
    except KeyboardInterrupt:
        igris.stop()
        print("\n종료.")


if __name__ == "__main__":
    _main()
