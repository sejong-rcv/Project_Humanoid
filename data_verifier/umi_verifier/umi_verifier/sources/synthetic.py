"""합성 궤적 3종: success / too_wide / drop. 통합 게이트의 정답 입력."""
import numpy as np
from umi_verifier.types import Pose, TrajectoryFrame, EpisodeMeta

# 왼손이 +y측에서 -y를 봄, 오른손이 -y측에서 +y를 봄 (마주보기, z축 회전)
QUAT_L = np.array([0.7071068, 0.0, 0.0, -0.7071068])  # wxyz: yaw -90deg
QUAT_R = np.array([0.7071068, 0.0, 0.0, 0.7071068])   # wxyz: yaw +90deg

def _lerp(a, b, s):
    return a + (b - a) * s

def _segments(cfg, scenario):
    box = cfg["scene"]["box"]
    fx, fy, fz = box["front_center"]
    rx, ry, rz = box["rear_center"]
    bw = box["dims"][1]                 # y 방향 폭 0.15
    box_h = box["dims"][2]
    squeeze = bw - 0.01                 # 0.14 침투 압착
    wide = bw + 0.07 if scenario == "too_wide" else squeeze
    lift = 0.15
    place_z = rz + box_h                # 뒷박스 상판 위 박스 중심 높이
    # (구간길이 s, 중점 시작->끝, 손간거리 시작->끝)
    home_mid = np.array([0.45, 0.0, 0.95])
    grasp_mid = np.array([fx, fy, fz])
    lift_mid = np.array([fx, fy, fz + lift])
    over_mid = np.array([rx, ry, rz + box_h + lift])
    place_mid = np.array([rx, ry, place_z])
    open_d = 0.30
    segs = [
        (2.0, home_mid, grasp_mid, open_d, open_d),
        (1.0, grasp_mid, grasp_mid, open_d, wide),
        (2.0, grasp_mid, lift_mid, wide, wide),
        (3.0, lift_mid, over_mid, wide, wide),
        (2.0, over_mid, place_mid, wide, wide),
        (2.0, place_mid, place_mid + np.array([-0.15, 0, 0.1]), wide, open_d),
    ]
    return segs

def make_episode(scenario: str, cfg: dict, fps: float = 30.0) -> list:
    assert scenario in ("success", "too_wide", "drop")
    segs = _segments(cfg, scenario)
    frames, t = [], 0.0
    dt = 1.0 / fps
    for dur, m0, m1, d0, d1 in segs:
        n = int(round(dur * fps))
        for i in range(n):
            s = i / max(n - 1, 1)
            mid = _lerp(np.asarray(m0, float), np.asarray(m1, float), s)
            d = _lerp(d0, d1, s)
            if scenario == "drop" and 7.0 <= t < 8.0:
                d = _lerp(0.14, 0.30, t - 7.0)
            elif scenario == "drop" and t >= 8.0:
                d = 0.30
            half = np.array([0.0, d / 2.0, 0.0])
            frames.append(TrajectoryFrame(
                t=t,
                left_pose=Pose(pos=mid + half, quat=QUAT_L.copy()),
                right_pose=Pose(pos=mid - half, quat=QUAT_R.copy()),
                left_grip=0.0, right_grip=0.0,
            ))
            t += dt
    return frames

class SyntheticSource:
    def __init__(self, cfg: dict, scenarios: list):
        self._cfg = cfg
        self._eps = {s: make_episode(s, cfg) for s in scenarios}
        self._order = list(scenarios)

    def episodes(self):
        for s in self._order:
            fr = self._eps[s]
            fps = 1.0 / (fr[1].t - fr[0].t)
            yield EpisodeMeta(episode_id=s, num_frames=len(fr), fps=round(fps, 3))

    def frames(self, episode_id: str):
        yield from self._eps[episode_id]
