"""rollout_recorder 순수 로직 (ROS 비의존 — 유닛 테스트 가능).

커맨드 보간(cubic Hermite — JTC 스플라인과 동일 조건), sensor_msgs/Image 디코드,
cameras.yaml 로드, lift/head 잠금 자세 검사, raw run 디렉토리 IO, 루프 프롬프트 파싱.
ROS 노드·CLI 는 rollout_recorder.py 가 담당.
"""
import bisect
import json
from pathlib import Path

import numpy as np

# setup 후 lift/head 실측 vs traj 잠금값 허용오차 (스펙 §4-1)
LIFT_TOL_M = 0.01
HEAD_TOL_RAD = 0.05
TRAJ_SUFFIX = ".traj.json"


def command_at(t, q, qd, t_exec, time_scale=1.0):
    """스케일된 실행 시각 t_exec(초, t[0] 기준) 에서의 커맨드 관절값.

    JTC 가 positions+velocities 로 만드는 cubic Hermite 를 재현 — 웨이포인트에선
    q 값과 정확히 일치(time_scale 1.0 + 15Hz tick 이면 포인트 1:1). 파일 qd 는
    builders.build_arm_goal 과 동일하게 ÷time_scale 스케일. 범위 밖은 양 끝값 유지.
    """
    times = [(x - t[0]) * time_scale for x in t]
    if t_exec <= times[0]:
        return [float(v) for v in q[0]]
    if t_exec >= times[-1]:
        return [float(v) for v in q[-1]]
    i = bisect.bisect_right(times, t_exec)
    t0, t1 = times[i - 1], times[i]
    h = t1 - t0
    s = (t_exec - t0) / h
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    out = []
    for j in range(len(q[0])):
        p0, p1 = q[i - 1][j], q[i][j]
        v0, v1 = qd[i - 1][j] / time_scale, qd[i][j] / time_scale
        out.append(float(h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1))
    return out


def decode_image_msg(encoding, height, width, step, data):
    """sensor_msgs/Image 필드 → (H,W,3) uint8 RGB. 지원: rgb8/bgr8/rgba8/bgra8."""
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(encoding)
    if ch is None:
        raise ValueError(f"지원하지 않는 encoding: {encoding!r} "
                         "(rgb8/bgr8/rgba8/bgra8 만 지원)")
    arr = np.frombuffer(bytes(data), dtype=np.uint8)
    rows = arr.reshape(height, step)[:, : width * ch].reshape(height, width, ch)
    rgb = rows[:, :, [2, 1, 0]] if encoding.startswith("bgr") else rows[:, :, :3]
    return np.ascontiguousarray(rgb)


def load_cameras_yaml(path):
    """cameras.yaml → {이름: 토픽}. 이름이 최종 데이터셋의 observation.images.<이름> 키."""
    import yaml
    doc = yaml.safe_load(Path(path).read_text())
    if not isinstance(doc, dict) or not doc:
        raise ValueError("cameras.yaml 은 비어있지 않은 {이름: 토픽} 매핑이어야 함")
    for k, v in doc.items():
        if not isinstance(v, str) or not v.startswith("/"):
            raise ValueError(f"cameras.yaml[{k}]={v!r} — '/'로 시작하는 토픽이어야 함")
    if len(set(doc.values())) != len(doc):
        raise ValueError("cameras.yaml: 토픽 중복")
    return {str(k): v for k, v in doc.items()}


def check_locked_pose(js_pos, locked_joints):
    """setup 후 lift/head 실측이 traj 잠금값 허용오차 내인지. 오류 목록(빈=통과)."""
    tols = {"lift_joint": LIFT_TOL_M, "head_joint1": HEAD_TOL_RAD,
            "head_joint2": HEAD_TOL_RAD}
    errs = []
    for name, tol in tols.items():
        want, got = locked_joints.get(name), js_pos.get(name)
        if want is None or got is None:
            errs.append(f"{name}: 잠금값({want}) 또는 실측({got}) 없음")
        elif abs(got - want) > tol:
            errs.append(f"{name}: 실측 {got:+.4f} vs 잠금 {want:+.4f} (허용 ±{tol})")
    return errs


def parse_start_choice(s):
    """에피소드 시작 프롬프트: Enter=go, s=skip, q=quit. 그 외 None(재입력)."""
    return {"": "go", "s": "skip", "q": "quit"}.get(s.strip().lower())


def parse_end_choice(s):
    """에피소드 종료 프롬프트: Enter=next, r=retry, d=discard, q=quit."""
    return {"": "next", "r": "retry", "d": "discard", "q": "quit"}.get(s.strip().lower())


def select_episodes(traj_paths, only=None, done=()):
    """정렬된 traj 경로 → [(eid, Path)]. only=대상 eid 집합(None=전부), done=스킵."""
    out = []
    for p in traj_paths:
        eid = p.name[: -len(TRAJ_SUFFIX)] if p.name.endswith(TRAJ_SUFFIX) else p.stem
        if only is not None and eid not in only:
            continue
        if eid in done:
            continue
        out.append((eid, p))
    return out


class TickWriter:
    """에피소드 raw 디렉토리 기록기 — ticks.jsonl + cams/<이름>/%06d.jpg + meta.json."""

    def __init__(self, ep_dir, cam_names):
        from rcv_worker_replay.limits import EXPECTED_JOINT_NAMES
        self._joint_names = EXPECTED_JOINT_NAMES
        self.ep_dir = Path(ep_dir)
        self.cam_names = list(cam_names)
        for n in self.cam_names:
            (self.ep_dir / "cams" / n).mkdir(parents=True, exist_ok=True)
        self._f = open(self.ep_dir / "ticks.jsonl", "w")
        self.n = 0
        self.stale = {n: 0 for n in self.cam_names}
        self._prev_stamps = {}
        self.samples = []   # [(t_exec, {joint: pos})] — report.tracking_errors 입력

    def write_tick(self, t_exec, q_cmd, q_meas, js_age, cams):
        """cams: {이름: (stamp_s, rgb ndarray)} — 각 카메라의 최신 프레임."""
        import cv2
        rec = {"i": self.n, "t": float(t_exec),
               "q_cmd": [float(x) for x in q_cmd],
               "q_meas": [None if x is None else float(x) for x in q_meas],
               "js_age": float(js_age), "cam_stamps": {}}
        for name in self.cam_names:
            stamp, rgb = cams[name]
            rec["cam_stamps"][name] = float(stamp)
            if self._prev_stamps.get(name) == stamp:
                self.stale[name] += 1
            cv2.imwrite(str(self.ep_dir / "cams" / name / f"{self.n:06d}.jpg"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            self._prev_stamps[name] = stamp
        self._f.write(json.dumps(rec) + "\n")
        self.samples.append((float(t_exec), dict(zip(self._joint_names, q_meas))))
        self.n += 1

    def finish(self, meta):
        self._f.close()
        doc = dict(meta, ticks=self.n, stale=self.stale)
        (self.ep_dir / "meta.json").write_text(
            json.dumps(doc, indent=1, ensure_ascii=False))


def read_ticks(ep_dir):
    p = Path(ep_dir) / "ticks.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line]


def read_meta(ep_dir):
    return json.loads((Path(ep_dir) / "meta.json").read_text())


def patch_meta(ep_dir, **kv):
    doc = read_meta(ep_dir)
    doc.update(kv)
    (Path(ep_dir) / "meta.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False))
    return doc
