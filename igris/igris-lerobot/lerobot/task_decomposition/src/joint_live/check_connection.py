"""로봇 연결 확인: joint_live.py 실행 전에 네트워크와 관절 값 수신을 차례로 확인한다.

1. 랜카드(IGRIS_DDS_INTERFACE) 주소가 로봇과 같은 대역(앞 세 자리)인지
2. 로봇 IP로 ping이 가는지
3. DDS로 관절 값(rt/lowstate)이 오는지, 초당 몇 개 오는지, 어깨 토크 값
   (ping은 되는데 3이 실패하면 namespace(호기)가 다르거나, 공유기가 멀티캐스트를 막는 경우)

실행: IGRIS_DDS_INTERFACE=<랜카드 이름, USB LAN en8 / Wi-Fi en0> python check_connection.py
설정: configs/joint_live.yaml (robot_ip, namespace, connect_s, joint_names, joint.squeeze_joints)
"""
from pathlib import Path
import re
import subprocess
import sys
import time

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
# igris_io와 messages는 설치된 패키지가 아니라 상위 igris-lerobot 폴더의 공통 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT.parent.parent))
import igris_io  # noqa: E402


def main():
    cfg = OmegaConf.load(ROOT / 'configs/joint_live.yaml')
    # 1. 랜카드 IPv4 주소 (macOS ipconfig / Linux ip), 앞 세 자리가 로봇과 같으면 같은 대역
    command = (['ipconfig', 'getifaddr', igris_io.IFACE] if sys.platform == 'darwin'
               else ['ip', '-4', '-o', 'addr', 'show', igris_io.IFACE])
    found = re.search(r'\d+\.\d+\.\d+\.\d+', subprocess.run(command, capture_output=True, text=True).stdout)
    ip = found.group() if found else ''
    same = ip.rsplit('.', 1)[0] == cfg.robot_ip.rsplit('.', 1)[0]
    print(f"1. {igris_io.IFACE} 주소 {ip or '없음'}, 로봇 {cfg.robot_ip} -> {'같은 대역' if same else '다른 대역 IGRIS_DDS_INTERFACE=en8 로 설정하거나 wifi는 en0으로 바꿔서 해보세요 -wjson-'}")
    # import pdb; pdb.set_trace()
    # 2. ping 3번 (최대 5초: macOS -t / Linux -w), 실패해도 DDS는 확인 (방화벽이 ping만 막을 수 있음)
    ping = subprocess.run(['ping', '-c', '3', '-t' if sys.platform == 'darwin' else '-w', '5', cfg.robot_ip],
                          capture_output=True, text=True)
    lines = (ping.stdout or ping.stderr).strip().splitlines()
    print(f"2. ping {'OK' if ping.returncode == 0 else '실패'}: {lines[-1] if lines else ''}")

    # 3. 로봇 호기 네임스페이스로 관절 값만 받음, connect_s초 안에 안 오면 실패
    igris_io.NS = cfg.namespace
    rx = igris_io.IgrisReceiver(want_cameras=False, want_tactile=False)
    try:
        rx.start(wait=cfg.connect_s)
    except RuntimeError as e:
        print(f'3. DDS 실패: {e}')
        return
    # 3초 동안 들어온 서로 다른 seq 수 = 초당 받은 관절 값 수
    seqs, end = set(), time.monotonic() + 3
    while time.monotonic() < end:
        seqs.add(rx.get()['seq'])
        time.sleep(.001)
    obs = rx.get()
    rx.stop()
    names = list(cfg.joint_names)
    torque = '  '.join(f"{name} {obs['joint_tau_est'][names.index(name)]:+.2f}" for name in cfg.joint.squeeze_joints)
    print(f'3. DDS OK: 관절 값 초당 {len(seqs) / 3:.0f}개, 어깨 토크(Nm) {torque}')


if __name__ == '__main__':
    main()
