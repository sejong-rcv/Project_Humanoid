# 검증 통과 궤적의 실기(rcv_worker) 재생 — 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** umi_verifier가 PASS 판정한 q14 joint 궤적을 JSON으로 export하고, ai_worker에 rcv_worker bringup(신규 variant)과 replay CLI 패키지를 추가해 FollowJointTrajectory 액션 goal 1회 전송으로 실기 재생한다.

**Architecture:** 3조각 — ① umi_verifier에 순수 파이썬 trajectory export, ② ai_worker에 `rcv_worker_follower` bringup(ffw_bg2_rev4 복제 + tolerance 안전장치), ③ ai_worker에 `rcv_worker_replay` ament_python 패키지(preflight → setup → execute → monitor → report). 검증과 실행은 traj JSON 파일로만 연결된다.

**Tech Stack:** Python 3, ROS2 (Humble 개발 PC / Jazzy 로봇 PC), ros2_control JointTrajectoryController, rclpy, pytest.

스펙: `data_verifier/docs/superpowers/specs/2026-07-10-real-robot-replay-design.md`

## Global Constraints

- **실기 제어 절대 금지.** 모든 테스트는 mock 하드웨어(`use_mock_hardware:=true`) 또는 ROS 없는 유닛 테스트. 실기 절차는 문서(Task 9)로만 작성한다.
- **umi_verifier에 ROS import 금지** (기존 원칙). export는 json/numpy만 사용.
- **`rcv_worker_replay` 의존성은 `rclpy, trajectory_msgs, control_msgs, sensor_msgs, action_msgs, builtin_interfaces`만.** ai_worker의 다른 패키지에 의존하지 않는다 (Humble 호스트 단독 빌드 가능해야 함).
- **ai_worker 저장소는 dirty 상태**(`smcho-vr-mujoco` 브랜치, 타인 로컬 수정 다수). `git add -A` / `git add .` **금지** — 각 커밋은 이 계획에 명시된 파일만 `git add <경로>`로 추가한다. 기존 파일 수정은 `ffw_bringup/setup.py` 한 곳뿐.
- ai_worker 작업은 새 브랜치 `rcv-worker-replay`에서 한다 (Task 2에서 생성). data_verifier 작업은 Project_Humanoid 저장소 현재 브랜치(`umi-verifier`)에 커밋한다.
- 조인트 순서 불변: `JOINT_ORDER = arm_l_joint1..7 + arm_r_joint1..7` (14개). traj 스키마 문자열: `rcv_worker_traj/v1`.
- `--time-scale`은 1.0 이상만 허용(감속 전용). 속도 상한 2.5 rad/s (umi_verifier tier1과 동일).
- replay CLI 종료코드: 0=성공, 2=preflight 실패, 3=실행 중 abort, 4=사용자 중단.
- 경로 표기: `PH=/home/rcv/workspace/Project_Humanoid` — 각 셸에서 먼저 `export PH=/home/rcv/workspace/Project_Humanoid` 실행. ROS 작업공간은 `~/ros2_ws` (Task 4에서 생성).
- ROS 관련 명령/테스트 전에는 항상 `source /opt/ros/humble/setup.bash` (빌드 후에는 `source ~/ros2_ws/install/setup.bash` 추가).

---

### Task 1: umi_verifier trajectory export

**Files:**
- Create: `PH/data_verifier/umi_verifier/umi_verifier/export.py`
- Create: `PH/data_verifier/umi_verifier/tests/test_export.py`
- Modify: `PH/data_verifier/umi_verifier/umi_verifier/cli/verify_dataset.py` (verdict 산출 직후에 export 연결)
- Modify: `PH/data_verifier/umi_verifier/config/default.yaml` (report 섹션에 2키 추가)

**Interfaces:**
- Consumes: `umi_verifier.types.JOINT_ORDER`, `IKFrameResult.q`(np (14,)), `EpisodeVerdict.passed`, `cfg["scene"]["lift_position"]`
- Produces: `export_episode(out_dir, episode_id, verdict, times, iks, cfg, fps) -> Path | None` — `rcv_worker_traj/v1` JSON 파일. Task 5의 `load_traj`가 이 포맷을 읽는다.

- [ ] **Step 1: 실패하는 테스트 작성**

`PH/data_verifier/umi_verifier/tests/test_export.py`:

```python
import json
import numpy as np
import pytest

from umi_verifier.export import export_episode
from umi_verifier.types import EpisodeVerdict, IKFrameResult, JOINT_ORDER

CFG = {"scene": {"lift_position": -0.5}}


def _iks(n):
    return [IKFrameResult(success=True, q=np.arange(14, dtype=float) * 0.01 * (i + 1),
                          pos_err=0.001, rot_err=0.01) for i in range(n)]


def _verdict(eid, passed):
    return EpisodeVerdict(episode_id=eid, passed=passed)


def test_pass_roundtrip(tmp_path):
    times = [0.0, 1 / 30, 2 / 30]
    p = export_episode(tmp_path, "ep_0001", _verdict("ep_0001", True), times, _iks(3), CFG, 30.0)
    doc = json.loads(p.read_text())
    assert doc["schema"] == "rcv_worker_traj/v1"
    assert doc["episode"] == "ep_0001" and doc["verdict"] == "PASS"
    assert doc["joint_names"] == JOINT_ORDER
    assert doc["locked_joints"] == {"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0}
    assert doc["rate_hz"] == 30.0
    assert len(doc["points"]) == 3
    # qd: 첫 포인트 0, 이후 (q_i - q_{i-1}) / dt
    assert doc["points"][0]["qd"] == [0.0] * 14
    q0, q1 = np.array(doc["points"][0]["q"]), np.array(doc["points"][1]["q"])
    expect = (q1 - q0) / (times[1] - times[0])
    assert np.allclose(doc["points"][1]["qd"], expect)


def test_fail_not_written(tmp_path):
    p = export_episode(tmp_path, "ep_x", _verdict("ep_x", False), [0.0], _iks(1), CFG, 30.0)
    assert p is None and not list(tmp_path.glob("*.json"))


def test_none_iks_not_written(tmp_path):
    p = export_episode(tmp_path, "ep_y", _verdict("ep_y", True), [0.0], None, CFG, 30.0)
    assert p is None
```

- [ ] **Step 2: 실패 확인**

```bash
cd $PH/data_verifier/umi_verifier
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_export.py -v
```
Expected: FAIL — `ModuleNotFoundError: umi_verifier.export`

- [ ] **Step 3: 구현**

`PH/data_verifier/umi_verifier/umi_verifier/export.py`:

```python
"""PASS 에피소드의 q14 궤적을 실기 재생용 JSON(rcv_worker_traj/v1)으로 내보낸다.

qd 는 replay 의 velocity feed-forward 와 동일한 정의: qd_i = (q_i - q_{i-1}) / (t_i - t_{i-1}),
qd_0 = 0 (정지 출발). ROS 비의존 — json/numpy 만 사용(모듈 원칙).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from umi_verifier.types import JOINT_ORDER

SCHEMA = "rcv_worker_traj/v1"


def export_episode(out_dir, episode_id, verdict, times, iks, cfg, fps):
    """verdict.passed 이고 iks 가 있을 때만 쓴다. 반환: 파일 경로 또는 None."""
    if not verdict.passed or iks is None:
        return None
    points, prev_t, prev_q = [], None, None
    for t, r in zip(times, iks):
        q = np.asarray(r.q, dtype=float)
        assert q.shape == (14,), f"q shape {q.shape} != (14,)"
        if prev_t is None or t <= prev_t:
            qd = np.zeros(14)
        else:
            qd = (q - prev_q) / (t - prev_t)
        points.append({"t": float(t), "q": q.tolist(), "qd": qd.tolist()})
        prev_t, prev_q = t, q
    doc = {
        "schema": SCHEMA,
        "episode": episode_id,
        "verdict": "PASS",
        "created": datetime.now(timezone.utc).astimezone().isoformat(),
        "joint_names": list(JOINT_ORDER),
        "locked_joints": {
            "lift_joint": float(cfg["scene"]["lift_position"]),
            "head_joint1": 0.0,
            "head_joint2": 0.0,
        },
        "rate_hz": float(fps),
        "points": points,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{episode_id}.traj.json"
    p.write_text(json.dumps(doc))
    return p
```

- [ ] **Step 4: 테스트 통과 확인**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_export.py -v
```
Expected: 3 passed

- [ ] **Step 5: verify_dataset 연결 + config**

`config/default.yaml`의 `report:` 섹션 마지막에 추가:

```yaml
  export_trajectory: false   # true 면 PASS 에피소드의 q14 궤적을 실기 재생용으로 export
  export_dir: verified_trajectories
```

`cli/verify_dataset.py` 수정 — `_run()`에서 `writer = ReportWriter(out)` 다음 줄에:

```python
    export_dir = (cfg["report"].get("export_dir", "verified_trajectories")
                  if cfg["report"].get("export_trajectory", False) else None)
```

그리고 `writer.write_episode(v, ts)` 바로 다음(같은 들여쓰기)에:

```python
        if export_dir:
            from umi_verifier.export import export_episode
            ep = export_episode(export_dir, eid, v, [f.t for f in frames], iks, cfg, meta.fps)
            if ep:
                print(f"[export] {ep}", flush=True)
```

주의: `iks`는 try 블록에서 `iks = None`으로 초기화되므로 tier1/2 미실행·예외 시 None → export 안 됨(의도된 동작: IK 없이 PASS된 tier0-only 실행은 export 대상 아님).

- [ ] **Step 6: 전체 유닛 테스트 회귀 확인**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/ -v
```
Expected: 기존 테스트 포함 전부 passed

- [ ] **Step 7: 커밋**

```bash
cd $PH && git add data_verifier/umi_verifier/umi_verifier/export.py \
  data_verifier/umi_verifier/tests/test_export.py \
  data_verifier/umi_verifier/umi_verifier/cli/verify_dataset.py \
  data_verifier/umi_verifier/config/default.yaml
git commit -m "feat(umi_verifier): PASS 에피소드 q14 궤적 export (rcv_worker_traj/v1)"
```

---

### Task 2: ai_worker 작업 브랜치 + 기구 일치 검사 도구

**Files:**
- Create: `PH/ai_worker/tools/check_rcv_worker_kinematics.py`
- Test: `PH/ai_worker/tools/test_check_kinematics.py`

**Interfaces:**
- Produces: `python3 tools/check_rcv_worker_kinematics.py <urdf_A> <urdf_B>` — 구동 17조인트의 type/parent/child/origin/axis/limit 비교, 일치 exit 0 / 불일치 exit 1. dxl 매핑 재사용(Task 3)의 근거.

- [ ] **Step 1: 작업 브랜치 생성**

```bash
cd $PH/ai_worker && git checkout -b rcv-worker-replay
```
Expected: `Switched to a new branch 'rcv-worker-replay'` (dirty 파일들은 워킹트리에 그대로 남음 — 건드리지 않는다)

- [ ] **Step 2: 실패하는 테스트 작성**

`PH/ai_worker/tools/test_check_kinematics.py`:

```python
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).parent / "check_rcv_worker_kinematics.py"

URDF_TMPL = """<robot name="x">
  <joint name="lift_joint" type="prismatic">
    <parent link="base_link"/><child link="lift_link"/>
    <origin xyz="0 0 {z}" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-0.5" upper="0.0" velocity="4.8" effort="1000"/>
  </joint>
</robot>"""


def _run(a, b):
    return subprocess.run([sys.executable, str(TOOL), str(a), str(b), "--joints", "lift_joint"],
                          capture_output=True, text=True)


def test_match(tmp_path):
    a = tmp_path / "a.urdf"; a.write_text(URDF_TMPL.format(z="1.0"))
    b = tmp_path / "b.urdf"; b.write_text(URDF_TMPL.format(z="1.00000"))  # 수치 동등
    r = _run(a, b)
    assert r.returncode == 0, r.stdout + r.stderr


def test_mismatch(tmp_path):
    a = tmp_path / "a.urdf"; a.write_text(URDF_TMPL.format(z="1.0"))
    b = tmp_path / "b.urdf"; b.write_text(URDF_TMPL.format(z="1.1"))
    r = _run(a, b)
    assert r.returncode == 1 and "lift_joint" in r.stdout
```

- [ ] **Step 3: 실패 확인**

```bash
cd $PH/ai_worker && python3 -m pytest tools/test_check_kinematics.py -v
```
Expected: FAIL (도구 파일 없음)

- [ ] **Step 4: 도구 구현**

`PH/ai_worker/tools/check_rcv_worker_kinematics.py`:

```python
#!/usr/bin/env python3
"""두 URDF 의 구동 조인트 기구 일치 검사 (rcv_worker vs ffw_bg2_rev4 전개본).

비교 항목: type / parent / child / origin xyz,rpy / axis / limit(lower,upper,velocity).
수치는 float 로 정규화해 비교(표기 차이 무시). 일치 exit 0, 불일치 목록 출력 후 exit 1.

사용:
  python3 tools/check_rcv_worker_kinematics.py A.urdf B.urdf [--joints j1,j2,...]
"""
import argparse
import sys
import xml.etree.ElementTree as ET

DEFAULT_JOINTS = (["lift_joint", "head_joint1", "head_joint2"]
                  + [f"arm_l_joint{i}" for i in range(1, 8)]
                  + [f"arm_r_joint{i}" for i in range(1, 8)])


def _vec(s, default):
    return tuple(round(float(x), 9) for x in (s or default).split())


def joint_sigs(path, joints):
    sigs = {}
    for j in ET.parse(path).getroot().iter("joint"):
        n = j.get("name")
        if n not in joints:
            continue
        o, a, l = j.find("origin"), j.find("axis"), j.find("limit")
        sigs[n] = {
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": _vec(o.get("xyz") if o is not None else None, "0 0 0"),
            "rpy": _vec(o.get("rpy") if o is not None else None, "0 0 0"),
            "axis": _vec(a.get("xyz") if a is not None else None, "1 0 0"),
            "limit": (tuple(round(float(l.get(k)), 9) for k in ("lower", "upper", "velocity"))
                      if l is not None else None),
        }
    return sigs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urdf_a")
    ap.add_argument("urdf_b")
    ap.add_argument("--joints", default=",".join(DEFAULT_JOINTS))
    args = ap.parse_args()
    joints = args.joints.split(",")
    sa, sb = joint_sigs(args.urdf_a, joints), joint_sigs(args.urdf_b, joints)
    bad = []
    for n in joints:
        if n not in sa:
            bad.append(f"{n}: A({args.urdf_a}) 에 없음")
        elif n not in sb:
            bad.append(f"{n}: B({args.urdf_b}) 에 없음")
        elif sa[n] != sb[n]:
            bad.append(f"{n}: 불일치\n  A={sa[n]}\n  B={sb[n]}")
    print(f"비교 대상: {len(joints)}개 구동 조인트")
    if bad:
        print("\n".join(bad))
        sys.exit(1)
    print("일치 — 기구(type/parent/child/origin/axis/limit) 동일. dxl 매핑 재사용 근거 확보.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 테스트 통과 확인**

```bash
python3 -m pytest tools/test_check_kinematics.py -v
```
Expected: 2 passed

- [ ] **Step 6: 실제 URDF 대조 실행**

```bash
cd $PH && python3 ai_worker/tools/check_rcv_worker_kinematics.py \
  assets/rcv_worker/rcv_worker.urdf \
  ai_worker/ffw_description/urdf/ffw_bg2_rev4_follower/ffw_bg2_follower.urdf
```
Expected: `일치 …` exit 0. **불일치가 나오면**: 출력 전체를 보존하고 어떤 조인트가 다른지 확인 — bg2 전개본(`ffw_bg2_follower.urdf`)이 stale일 수 있다. 불일치가 limit/origin 수 mm 수준이면 rcv_worker.urdf 쪽이 참(실기 정의)이므로 그대로 진행하되 결과를 Task 9 문서의 리스크 절에 기록한다. 구조적 불일치(parent/child/axis)면 중단하고 사용자에게 보고.

- [ ] **Step 7: 커밋**

```bash
cd $PH/ai_worker && git add tools/check_rcv_worker_kinematics.py tools/test_check_kinematics.py
git commit -m "feat: rcv_worker vs bg2_rev4 기구 일치 검사 도구"
```

---

### Task 3: rcv_worker_follower description (URDF 래퍼 + ros2_control xacro)

**Files:**
- Create: `PH/ai_worker/tools/make_rcv_worker_description.py` (생성기)
- Create(생성됨): `PH/ai_worker/ffw_description/urdf/rcv_worker_follower/rcv_worker_follower.urdf.xacro`
- Create(복사+치환): `PH/ai_worker/ffw_description/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro`

**Interfaces:**
- Consumes: `assets/rcv_worker/rcv_worker.urdf`, `ffw_description/ros2_control/ffw_bg2_rev4_follower/ffw_bg2_follower.ros2_control.xacro`(로컬 수정본 — 실기 튜닝 반영 가능성이 있으므로 이 버전을 그대로 복사)
- Produces: xacro 매크로 `rcv_worker_follower_system(use_sim, use_mock_hardware, mock_sensor_commands)`; Task 4 launch가 `rcv_worker_follower.urdf.xacro`를 전개한다.

참고: rcv_worker.urdf의 메시 경로는 상대경로(`meshes/*.stl`)라 rviz 시각화는 동작하지 않는다. controller_manager/JTC/replay는 메시를 쓰지 않으므로 기능에는 무관 — 이 제약을 생성 파일 주석에 남긴다.

- [ ] **Step 1: ros2_control xacro 복사 + 이름 치환**

```bash
cd $PH/ai_worker
mkdir -p ffw_description/ros2_control/rcv_worker_follower
cp ffw_description/ros2_control/ffw_bg2_rev4_follower/ffw_bg2_follower.ros2_control.xacro \
   ffw_description/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro
sed -i 's/name="ffw_bg2_follower_system"/name="rcv_worker_follower_system"/; s/<ros2_control name="ffw_bg2_follower"/<ros2_control name="rcv_worker_follower"/' \
   ffw_description/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro
grep -c "rcv_worker_follower" ffw_description/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro
```
Expected: `2` (매크로명 1 + ros2_control name 1). 그 외 내용(dxl ID/레지스터/17축)은 바이트 동일해야 한다:
```bash
diff <(sed 's/rcv_worker_follower_system/ffw_bg2_follower_system/; s/<ros2_control name="rcv_worker_follower"/<ros2_control name="ffw_bg2_follower"/' ffw_description/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro) \
     ffw_description/ros2_control/ffw_bg2_rev4_follower/ffw_bg2_follower.ros2_control.xacro && echo SAME
```
Expected: `SAME`

- [ ] **Step 2: URDF 래퍼 생성기 작성**

`PH/ai_worker/tools/make_rcv_worker_description.py`:

```python
#!/usr/bin/env python3
"""assets/rcv_worker/rcv_worker.urdf → ffw_description/urdf/rcv_worker_follower/rcv_worker_follower.urdf.xacro

본문(기구)은 무수정 복사. 변경점 3가지만:
  1) <robot> 태그에 xacro 네임스페이스 + use_sim/use_mock_hardware/mock_sensor_commands args
  2) 말미에 rcv_worker_follower ros2_control xacro include + 매크로 호출
  3) 헤더 주석(원본 경로, 메시 상대경로 제약)
사용: python3 tools/make_rcv_worker_description.py <src_urdf> <dst_xacro>
"""
import re
import sys
from pathlib import Path

HEADER = '''<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="rcv_worker">
  <!-- 생성 파일: tools/make_rcv_worker_description.py 가 assets/rcv_worker/rcv_worker.urdf 에서 생성.
       기구 본문은 원본 무수정. 메시 경로가 상대경로라 rviz 시각화는 미지원(제어 기능 무관). -->
  <xacro:arg name="use_sim" default="false" />
  <xacro:arg name="use_mock_hardware" default="false" />
  <xacro:arg name="mock_sensor_commands" default="false" />'''

FOOTER = '''  <xacro:include filename="$(find ffw_description)/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro" />
  <xacro:rcv_worker_follower_system
    use_sim="$(arg use_sim)"
    use_mock_hardware="$(arg use_mock_hardware)"
    mock_sensor_commands="$(arg mock_sensor_commands)"/>
</robot>'''


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text()
    text, n = re.subn(r"<robot\s+name=\"rcv_worker\"\s*>", HEADER, text, count=1)
    assert n == 1, "<robot name=\"rcv_worker\"> 태그를 찾지 못함"
    text, n = re.subn(r"</robot>\s*$", FOOTER, text, count=1)
    assert n == 1, "</robot> 닫는 태그를 찾지 못함"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    print(f"생성: {dst}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 생성 실행 + XML 유효성 확인**

```bash
cd $PH/ai_worker
python3 tools/make_rcv_worker_description.py \
  ../assets/rcv_worker/rcv_worker.urdf \
  ffw_description/urdf/rcv_worker_follower/rcv_worker_follower.urdf.xacro
python3 -c "import xml.etree.ElementTree as ET; ET.parse('ffw_description/urdf/rcv_worker_follower/rcv_worker_follower.urdf.xacro'); print('XML OK')"
```
Expected: `생성: …` 후 `XML OK`

- [ ] **Step 4: 커밋**

```bash
git add tools/make_rcv_worker_description.py \
  ffw_description/urdf/rcv_worker_follower/rcv_worker_follower.urdf.xacro \
  ffw_description/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro
git commit -m "feat: rcv_worker_follower description (URDF 래퍼 + bg2_rev4 기반 ros2_control)"
```

---

### Task 4: rcv_worker bringup (컨트롤러 yaml + launch) + 빌드 검증

**Files:**
- Create: `PH/ai_worker/ffw_bringup/config/rcv_worker_follower/rcv_worker_follower_ai_hardware_controller.yaml`
- Create: `PH/ai_worker/ffw_bringup/launch/rcv_worker_follower_ai.launch.py`
- Modify: `PH/ai_worker/ffw_bringup/setup.py` (config 설치 1줄)

**Interfaces:**
- Consumes: Task 3의 `rcv_worker_follower.urdf.xacro`
- Produces: 액션 서버 `/arm_l_controller/follow_joint_trajectory`, `/arm_r_controller/…`, `/head_controller/…`, `/lift_controller/…`; 토픽 `/joint_states`. Task 5~8의 replay가 이 인터페이스를 사용.

- [ ] **Step 1: 컨트롤러 yaml 작성**

`PH/ai_worker/ffw_bringup/config/rcv_worker_follower/rcv_worker_follower_ai_hardware_controller.yaml` (bg2_rev4 복제 + constraints 추가. path tolerance: arm 0.35 rad, head 0.2 rad, lift 0.05 m):

```yaml
/**:
  controller_manager:
    ros__parameters:
      use_sim_time: False
      update_rate: 100  # Hz

      arm_l_controller:
        type: joint_trajectory_controller/JointTrajectoryController

      arm_r_controller:
        type: joint_trajectory_controller/JointTrajectoryController

      head_controller:
        type: joint_trajectory_controller/JointTrajectoryController

      lift_controller:
        type: joint_trajectory_controller/JointTrajectoryController

      joint_state_broadcaster:
        type: joint_state_broadcaster/JointStateBroadcaster

/**:
  arm_l_controller:
    ros__parameters:
      joints:
        - arm_l_joint1
        - arm_l_joint2
        - arm_l_joint3
        - arm_l_joint4
        - arm_l_joint5
        - arm_l_joint6
        - arm_l_joint7
      command_interfaces:
        - position
      state_interfaces:
        - position
        - velocity
      allow_nonzero_velocity_at_trajectory_end: true
      allow_partial_joints_goal: true
      constraints:
        stopped_velocity_tolerance: 0.1
        goal_time: 1.0
        arm_l_joint1: {trajectory: 0.35, goal: 0.05}
        arm_l_joint2: {trajectory: 0.35, goal: 0.05}
        arm_l_joint3: {trajectory: 0.35, goal: 0.05}
        arm_l_joint4: {trajectory: 0.35, goal: 0.05}
        arm_l_joint5: {trajectory: 0.35, goal: 0.05}
        arm_l_joint6: {trajectory: 0.35, goal: 0.05}
        arm_l_joint7: {trajectory: 0.35, goal: 0.05}

/**:
  arm_r_controller:
    ros__parameters:
      joints:
        - arm_r_joint1
        - arm_r_joint2
        - arm_r_joint3
        - arm_r_joint4
        - arm_r_joint5
        - arm_r_joint6
        - arm_r_joint7
      command_interfaces:
        - position
      state_interfaces:
        - position
        - velocity
      allow_nonzero_velocity_at_trajectory_end: true
      allow_partial_joints_goal: true
      constraints:
        stopped_velocity_tolerance: 0.1
        goal_time: 1.0
        arm_r_joint1: {trajectory: 0.35, goal: 0.05}
        arm_r_joint2: {trajectory: 0.35, goal: 0.05}
        arm_r_joint3: {trajectory: 0.35, goal: 0.05}
        arm_r_joint4: {trajectory: 0.35, goal: 0.05}
        arm_r_joint5: {trajectory: 0.35, goal: 0.05}
        arm_r_joint6: {trajectory: 0.35, goal: 0.05}
        arm_r_joint7: {trajectory: 0.35, goal: 0.05}

/**:
  head_controller:
    ros__parameters:
      joints:
        - head_joint1
        - head_joint2
      command_interfaces:
        - position
      state_interfaces:
        - position
        - velocity
      allow_nonzero_velocity_at_trajectory_end: true
      allow_partial_joints_goal: true
      constraints:
        stopped_velocity_tolerance: 0.1
        goal_time: 1.0
        head_joint1: {trajectory: 0.2, goal: 0.05}
        head_joint2: {trajectory: 0.2, goal: 0.05}

/**:
  lift_controller:
    ros__parameters:
      joints:
        - lift_joint
      command_interfaces:
        - position
      state_interfaces:
        - position
        - velocity
      allow_nonzero_velocity_at_trajectory_end: true
      constraints:
        stopped_velocity_tolerance: 0.1
        goal_time: 1.0
        lift_joint: {trajectory: 0.05, goal: 0.01}
```

주의: `{trajectory: 0.35, goal: 0.05}` flow 스타일이 rcl yaml 파서에서 문제되면(Jazzy에서 spawn 실패 시) block 스타일로 풀어쓴다:
```yaml
        arm_l_joint1:
          trajectory: 0.35
          goal: 0.05
```

- [ ] **Step 2: launch 파일 작성**

`PH/ai_worker/ffw_bringup/launch/rcv_worker_follower_ai.launch.py`:

```python
#!/usr/bin/env python3
# rcv_worker follower bringup — 검증 통과 궤적 재생 전용.
# ffw_bg2_follower_ai.launch.py 기반 축소: leader 텔레옵 remapping / 카메라 /
# init_position / head_eef_tracker 제거 (setup 이동은 rcv_worker_replay 가 수행).

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument('start_rviz', default_value='false',
                              description='Whether to execute rviz2'),
        DeclareLaunchArgument('use_sim', default_value='false',
                              description='Start robot in Gazebo simulation.'),
        DeclareLaunchArgument('use_mock_hardware', default_value='false',
                              description='Use mock hardware mirroring command.'),
        DeclareLaunchArgument('mock_sensor_commands', default_value='false',
                              description='Enable mock sensor commands.'),
    ]

    start_rviz = LaunchConfiguration('start_rviz')
    use_sim = LaunchConfiguration('use_sim')
    use_mock_hardware = LaunchConfiguration('use_mock_hardware')
    mock_sensor_commands = LaunchConfiguration('mock_sensor_commands')

    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name='xacro')]),
        ' ',
        PathJoinSubstitution([FindPackageShare('ffw_description'),
                              'urdf', 'rcv_worker_follower',
                              'rcv_worker_follower.urdf.xacro']),
        ' ',
        'use_sim:=', use_sim,
        ' ',
        'use_mock_hardware:=', use_mock_hardware,
        ' ',
        'mock_sensor_commands:=', mock_sensor_commands,
    ])
    # ParameterValue(value_type=str): URDF 문자열이 yaml 로 재해석되는 것을 방지
    # (Humble/Jazzy 양쪽 안전).
    robot_description = {
        'robot_description': ParameterValue(robot_description_content, value_type=str)
    }

    controller_manager_config = PathJoinSubstitution([
        FindPackageShare('ffw_bringup'), 'config', 'rcv_worker_follower',
        'rcv_worker_follower_ai_hardware_controller.yaml'
    ])
    rviz_config_file = PathJoinSubstitution([
        FindPackageShare('ffw_description'), 'rviz', 'ffw_bg2.rviz'
    ])

    control_node = Node(
        package='controller_manager',
        executable='ros2_control_node',
        parameters=[robot_description, controller_manager_config],
        output='both',
        condition=UnlessCondition(use_sim),
    )

    robot_state_pub_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[robot_description, {'use_sim_time': use_sim}],
        output='screen',
    )

    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster'],
        output='screen',
    )

    robot_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'arm_l_controller',
            'arm_r_controller',
            'head_controller',
            'lift_controller',
        ],
        output='screen',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config_file],
        output='screen',
        condition=IfCondition(start_rviz),
    )
    delay_rviz = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[rviz_node],
        )
    )

    return LaunchDescription(declared_arguments + [
        control_node,
        robot_state_pub_node,
        joint_state_broadcaster_spawner,
        robot_controller_spawner,
        delay_rviz,
    ])
```

- [ ] **Step 3: setup.py에 config 설치 추가**

`PH/ai_worker/ffw_bringup/setup.py`의 data_files에서 `config/ffw_lg2_leader` 항목 다음 줄에 추가:

```python
        (os.path.join('share', package_name, 'config/rcv_worker_follower'),
         glob('config/rcv_worker_follower/*')),
```

- [ ] **Step 4: 작업공간 빌드**

```bash
mkdir -p ~/ros2_ws/src && ln -sfn $PH/ai_worker ~/ros2_ws/src/ai_worker
cd ~/ros2_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select ffw_description ffw_bringup --symlink-install
```
Expected: 2 packages finished (다른 ffw 패키지는 빌드하지 않는다 — Jazzy 의존 리스크 회피)

- [ ] **Step 5: xacro 전개 검증**

```bash
source ~/ros2_ws/install/setup.bash
xacro ~/ros2_ws/src/ai_worker/ffw_description/urdf/rcv_worker_follower/rcv_worker_follower.urdf.xacro \
  use_mock_hardware:=true > /tmp/rcv_expanded.urdf
python3 - <<'EOF'
import xml.etree.ElementTree as ET
r = ET.parse("/tmp/rcv_expanded.urdf").getroot()
rc = r.findall("ros2_control")
assert len(rc) == 1, f"ros2_control 블록 {len(rc)}개"
assert rc[0].get("name") == "rcv_worker_follower"
plugin = rc[0].find("hardware/plugin").text
assert plugin == "mock_components/GenericSystem", plugin
joints = [j.get("name") for j in rc[0].findall("joint")]
assert len(joints) == 17, f"조인트 {len(joints)}개"
print("전개 OK — mock plugin, 17 joints:", sorted(joints) == sorted(
    ["lift_joint", "head_joint1", "head_joint2"]
    + [f"arm_l_joint{i}" for i in range(1, 8)] + [f"arm_r_joint{i}" for i in range(1, 8)]))
EOF
```
Expected: `전개 OK — … True`

- [ ] **Step 6: mock bringup 기동 스모크 테스트**

```bash
timeout 25 ros2 launch ffw_bringup rcv_worker_follower_ai.launch.py use_mock_hardware:=true 2>&1 | tee /tmp/bringup.log
grep -E "Configured and activated (arm_l_controller|arm_r_controller|head_controller|lift_controller|joint_state_broadcaster)" /tmp/bringup.log | wc -l
```
Expected: `5` (컨트롤러 5개 활성화. spawner 성공 문구가 배포판에 따라 다르면 `ros2 control list_controllers`를 별도 터미널에서 실행해 5개 `active` 확인으로 대체)

- [ ] **Step 7: 커밋**

```bash
cd $PH/ai_worker
git add ffw_bringup/config/rcv_worker_follower/rcv_worker_follower_ai_hardware_controller.yaml \
  ffw_bringup/launch/rcv_worker_follower_ai.launch.py ffw_bringup/setup.py
git commit -m "feat: rcv_worker_follower bringup (JTC 4개 + tolerance 안전장치)"
```

---

### Task 5: rcv_worker_replay 패키지 골격 + limits + traj 로더/preflight

**Files:**
- Create: `PH/ai_worker/rcv_worker_replay/package.xml`
- Create: `PH/ai_worker/rcv_worker_replay/setup.py`
- Create: `PH/ai_worker/rcv_worker_replay/setup.cfg`
- Create: `PH/ai_worker/rcv_worker_replay/resource/rcv_worker_replay` (빈 파일)
- Create: `PH/ai_worker/rcv_worker_replay/rcv_worker_replay/__init__.py` (빈 파일)
- Create: `PH/ai_worker/rcv_worker_replay/rcv_worker_replay/limits.py`
- Create: `PH/ai_worker/rcv_worker_replay/rcv_worker_replay/traj_file.py`
- Test: `PH/ai_worker/rcv_worker_replay/test/test_traj_file.py`

**Interfaces:**
- Consumes: Task 1의 `rcv_worker_traj/v1` JSON
- Produces: `load_traj(path) -> TrajFile` (필드: `episode, verdict, joint_names, locked_joints, rate_hz, t:[N], q:[N][14], qd:[N][14]`), `preflight_static(traj, time_scale=1.0, force=False) -> list[str]`(빈 목록=통과), `limits.ARM_L_JOINTS/ARM_R_JOINTS/EXPECTED_JOINT_NAMES/POSITION_LIMITS/LOCKED_LIMITS/MAX_JOINT_VEL`

- [ ] **Step 1: 패키지 골격 작성**

`package.xml`:

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>rcv_worker_replay</name>
  <version>0.1.0</version>
  <description>검증 통과 joint 궤적(rcv_worker_traj/v1)의 rcv_worker 실기 재생 CLI</description>
  <maintainer email="kimyg911@gmail.com">rcv</maintainer>
  <license>Apache 2.0</license>
  <depend>rclpy</depend>
  <depend>trajectory_msgs</depend>
  <depend>control_msgs</depend>
  <depend>sensor_msgs</depend>
  <depend>action_msgs</depend>
  <depend>builtin_interfaces</depend>
  <test_depend>python3-pytest</test_depend>
  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
```

`setup.py`:

```python
from setuptools import find_packages, setup

package_name = 'rcv_worker_replay'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rcv',
    maintainer_email='kimyg911@gmail.com',
    description='검증 통과 joint 궤적(rcv_worker_traj/v1)의 rcv_worker 실기 재생 CLI',
    license='Apache 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'replay_episode = rcv_worker_replay.replay_node:main',
        ],
    },
)
```

`setup.cfg`:

```ini
[develop]
script_dir=$base/lib/rcv_worker_replay
[install]
install_scripts=$base/lib/rcv_worker_replay
```

`resource/rcv_worker_replay` — 빈 파일 (`touch`), `rcv_worker_replay/__init__.py` — 빈 파일.

`rcv_worker_replay/limits.py`:

```python
"""rcv_worker URDF(assets/rcv_worker/rcv_worker.urdf)에서 추출한 관절 한계.

패키지 독립성(ai_worker 타 패키지 비의존)을 위해 상수로 내장. URDF 가 바뀌면
tools/check_rcv_worker_kinematics.py 로 대조 후 갱신할 것.
"""
ARM_L_JOINTS = [f"arm_l_joint{i}" for i in range(1, 8)]
ARM_R_JOINTS = [f"arm_r_joint{i}" for i in range(1, 8)]
EXPECTED_JOINT_NAMES = ARM_L_JOINTS + ARM_R_JOINTS

POSITION_LIMITS = {
    "arm_l_joint1": (-3.14, 3.14),
    "arm_l_joint2": (0.0, 3.14),
    "arm_l_joint3": (-3.14, 3.14),
    "arm_l_joint4": (-2.9361, 1.0786),
    "arm_l_joint5": (-3.14, 3.14),
    "arm_l_joint6": (-1.57, 1.57),
    "arm_l_joint7": (-1.8201, 1.5804),
    "arm_r_joint1": (-3.14, 3.14),
    "arm_r_joint2": (-3.14, 0.0),
    "arm_r_joint3": (-3.14, 3.14),
    "arm_r_joint4": (-2.9361, 1.0786),
    "arm_r_joint5": (-3.14, 3.14),
    "arm_r_joint6": (-1.57, 1.57),
    "arm_r_joint7": (-1.5804, 1.8201),
}

LOCKED_LIMITS = {
    "lift_joint": (-0.5, 0.0),
    "head_joint1": (-0.2317, 0.6951),
    "head_joint2": (-0.35, 0.35),
}

MAX_JOINT_VEL = 2.5  # rad/s — umi_verifier tier1.max_joint_vel 과 동일
```

- [ ] **Step 2: 실패하는 테스트 작성**

`test/test_traj_file.py`:

```python
import json

import pytest

from rcv_worker_replay.limits import EXPECTED_JOINT_NAMES
from rcv_worker_replay.traj_file import load_traj, preflight_static


def make_doc(**over):
    n = 4
    dt = 1 / 30
    doc = {
        "schema": "rcv_worker_traj/v1",
        "episode": "ep_t", "verdict": "PASS", "created": "2026-07-10T00:00:00",
        "joint_names": list(EXPECTED_JOINT_NAMES),
        "locked_joints": {"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0},
        "rate_hz": 30.0,
        "points": [{"t": i * dt,
                    "q": [0.001 * i] * 7 + [-0.001 * i] * 7,
                    "qd": [0.0] * 14} for i in range(n)],
    }
    doc.update(over)
    return doc


def write(tmp_path, doc):
    p = tmp_path / "t.traj.json"
    p.write_text(json.dumps(doc))
    return p


def test_load_ok(tmp_path):
    tr = load_traj(write(tmp_path, make_doc()))
    assert tr.episode == "ep_t" and len(tr.t) == 4 and len(tr.q[0]) == 14
    assert preflight_static(tr) == []


def test_bad_schema(tmp_path):
    with pytest.raises(ValueError):
        load_traj(write(tmp_path, make_doc(schema="other/v9")))


def test_fail_verdict_rejected_unless_force(tmp_path):
    tr = load_traj(write(tmp_path, make_doc(verdict="FAIL")))
    assert any("verdict" in e for e in preflight_static(tr))
    assert preflight_static(tr, force=True) == []


def test_joint_name_mismatch(tmp_path):
    doc = make_doc()
    doc["joint_names"] = list(reversed(doc["joint_names"]))
    tr = load_traj(write(tmp_path, doc))
    assert any("joint_names" in e for e in preflight_static(tr))


def test_position_limit_violation(tmp_path):
    doc = make_doc()
    doc["points"][2]["q"][1] = -0.5  # arm_l_joint2 lower=0.0 위반
    tr = load_traj(write(tmp_path, doc))
    assert any("arm_l_joint2" in e and "위치" in e for e in preflight_static(tr))


def test_velocity_limit_and_time_scale(tmp_path):
    doc = make_doc()
    # point1 에서 0.1 rad 점프 → 0.1/(1/30) = 3.0 rad/s > 2.5
    doc["points"][1]["q"] = [0.1] * 7 + [-0.1] * 7
    doc["points"][2]["q"] = [0.1] * 7 + [-0.1] * 7
    doc["points"][3]["q"] = [0.1] * 7 + [-0.1] * 7
    tr = load_traj(write(tmp_path, doc))
    assert any("속도" in e for e in preflight_static(tr, time_scale=1.0))
    # time_scale 2.0 → 실행 속도 1.5 rad/s 로 감속되어 통과
    assert preflight_static(tr, time_scale=2.0) == []


def test_time_scale_below_one_rejected(tmp_path):
    tr = load_traj(write(tmp_path, make_doc()))
    assert any("time_scale" in e for e in preflight_static(tr, time_scale=0.5))


def test_non_monotonic_t(tmp_path):
    doc = make_doc()
    doc["points"][2]["t"] = doc["points"][1]["t"]
    tr = load_traj(write(tmp_path, doc))
    assert any("단조" in e for e in preflight_static(tr))
```

- [ ] **Step 3: 실패 확인**

```bash
cd $PH/ai_worker/rcv_worker_replay && python3 -m pytest test/test_traj_file.py -v
```
Expected: FAIL — `ModuleNotFoundError: rcv_worker_replay.traj_file` (같은 디렉토리에서 실행하므로 패키지는 소스로 import됨)

- [ ] **Step 4: 구현**

`rcv_worker_replay/traj_file.py`:

```python
"""rcv_worker_traj/v1 로드 + 정적 preflight (ROS 비의존 — 유닛 테스트 가능).

ROS 연결 검사(/joint_states 수신, 액션 서버 응답)는 replay_node.wait_ready 가 담당.
"""
import json
from dataclasses import dataclass

from rcv_worker_replay.limits import (EXPECTED_JOINT_NAMES, LOCKED_LIMITS,
                                      MAX_JOINT_VEL, POSITION_LIMITS)

SCHEMA = "rcv_worker_traj/v1"


@dataclass
class TrajFile:
    episode: str
    verdict: str
    joint_names: list
    locked_joints: dict
    rate_hz: float
    t: list   # [N]
    q: list   # [N][14]
    qd: list  # [N][14]


def load_traj(path):
    with open(path) as f:
        doc = json.load(f)
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"지원하지 않는 스키마: {doc.get('schema')!r} (기대: {SCHEMA})")
    pts = doc["points"]
    return TrajFile(
        episode=doc["episode"], verdict=doc["verdict"],
        joint_names=doc["joint_names"], locked_joints=doc["locked_joints"],
        rate_hz=doc["rate_hz"],
        t=[p["t"] for p in pts], q=[p["q"] for p in pts], qd=[p["qd"] for p in pts])


def preflight_static(traj, time_scale=1.0, force=False):
    """정적 검사. 오류 문자열 목록 반환(빈 목록 = 통과)."""
    errs = []
    if traj.verdict != "PASS" and not force:
        errs.append(f"verdict={traj.verdict} — PASS 가 아님 (--force 로만 우회)")
    if time_scale < 1.0:
        errs.append(f"time_scale={time_scale} — 1.0 이상(감속 전용)만 허용")
    if traj.joint_names != EXPECTED_JOINT_NAMES:
        errs.append("joint_names 불일치: 앞 7=arm_l_joint1..7, 뒤 7=arm_r_joint1..7 이어야 함")
        return errs  # 이후 인덱스 기반 검사가 무의미
    if not traj.t or not (len(traj.t) == len(traj.q) == len(traj.qd)):
        errs.append("points 비어 있음 또는 t/q/qd 길이 불일치")
        return errs
    for i in range(1, len(traj.t)):
        if traj.t[i] <= traj.t[i - 1]:
            errs.append(f"t 비단조 증가: index {i}")
            break
    for name, (lo, hi) in LOCKED_LIMITS.items():
        v = traj.locked_joints.get(name)
        if v is None or not (lo <= v <= hi):
            errs.append(f"locked_joints[{name}]={v} — 범위 [{lo}, {hi}] 밖이거나 없음")
    for j, name in enumerate(traj.joint_names):
        lo, hi = POSITION_LIMITS[name]
        for i, row in enumerate(traj.q):
            if not (lo <= row[j] <= hi):
                errs.append(f"{name} 위치 한계 초과: point {i} q={row[j]:.4f} 범위 [{lo}, {hi}]")
                break
    # 실기 실행 속도 = 원본 속도 / time_scale ≤ MAX_JOINT_VEL
    # ⇔ 원본 속도 ≤ MAX_JOINT_VEL * time_scale
    vmax_raw = MAX_JOINT_VEL * time_scale
    for j, name in enumerate(traj.joint_names):
        for i in range(1, len(traj.t)):
            dt = traj.t[i] - traj.t[i - 1]
            if dt <= 0:
                break
            v = abs(traj.q[i][j] - traj.q[i - 1][j]) / dt
            if v > vmax_raw + 1e-9:
                errs.append(f"{name} 속도 한계 초과: point {i} 원본 {v:.3f} rad/s "
                            f"> 허용 {vmax_raw:.3f} (실행 상한 {MAX_JOINT_VEL} × time_scale)")
                break
    return errs
```

- [ ] **Step 5: 테스트 통과 확인**

```bash
python3 -m pytest test/test_traj_file.py -v
```
Expected: 8 passed

- [ ] **Step 6: 커밋**

```bash
cd $PH/ai_worker
git add rcv_worker_replay/package.xml rcv_worker_replay/setup.py rcv_worker_replay/setup.cfg \
  rcv_worker_replay/resource/rcv_worker_replay rcv_worker_replay/rcv_worker_replay/__init__.py \
  rcv_worker_replay/rcv_worker_replay/limits.py rcv_worker_replay/rcv_worker_replay/traj_file.py \
  rcv_worker_replay/test/test_traj_file.py
git commit -m "feat(rcv_worker_replay): 패키지 골격 + traj 로더/정적 preflight"
```

---

### Task 6: goal/setup 궤적 빌더 + 실행 리포트

**Files:**
- Create: `PH/ai_worker/rcv_worker_replay/rcv_worker_replay/builders.py`
- Create: `PH/ai_worker/rcv_worker_replay/rcv_worker_replay/report.py`
- Test: `PH/ai_worker/rcv_worker_replay/test/test_builders.py`
- Test: `PH/ai_worker/rcv_worker_replay/test/test_report.py`

**Interfaces:**
- Consumes: Task 5의 `TrajFile`, `limits.ARM_L_JOINTS/ARM_R_JOINTS`
- Produces:
  - `build_arm_goal(traj, side, time_scale=1.0, path_tolerance_rad=0.35, goal_tolerance_rad=0.05, goal_time_s=1.0) -> FollowJointTrajectory.Goal` (side: `'l'|'r'`)
  - `build_setup_goal(joint_names, start, end, duration_s=5.0) -> FollowJointTrajectory.Goal` (quintic 100포인트)
  - `tracking_errors(traj, samples, time_scale=1.0) -> dict[str, {"max": float, "rms": float}]` — `samples: [(t_exec, {joint: pos})]`
  - `write_report(path, data: dict) -> Path`

이 테스트들은 ROS 메시지 타입을 import하므로 **`source /opt/ros/humble/setup.bash` 후 실행**한다 (rclpy 런타임은 불필요).

- [ ] **Step 1: 실패하는 테스트 작성**

`test/test_builders.py`:

```python
import math

from rcv_worker_replay.builders import build_arm_goal, build_setup_goal
from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS
from rcv_worker_replay.traj_file import TrajFile


def _traj():
    n, dt = 5, 1 / 30
    return TrajFile(
        episode="ep", verdict="PASS",
        joint_names=ARM_L_JOINTS + ARM_R_JOINTS,
        locked_joints={"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0},
        rate_hz=30.0,
        t=[i * dt for i in range(n)],
        q=[[0.01 * i] * 7 + [-0.01 * i] * 7 for i in range(n)],
        qd=[[0.3] * 7 + [-0.3] * 7 for _ in range(n)])


def _tfs(p):
    return p.time_from_start.sec + p.time_from_start.nanosec * 1e-9


def test_arm_goal_split_and_scale():
    g_l = build_arm_goal(_traj(), "l", time_scale=2.0)
    g_r = build_arm_goal(_traj(), "r", time_scale=2.0)
    assert list(g_l.trajectory.joint_names) == ARM_L_JOINTS
    assert list(g_r.trajectory.joint_names) == ARM_R_JOINTS
    assert len(g_l.trajectory.points) == 5
    # 좌/우 분할: q14 의 앞/뒤 7개
    assert g_l.trajectory.points[2].positions[0] == 0.02
    assert g_r.trajectory.points[2].positions[0] == -0.02
    # 시간 스케일: tfs = t * 2, 속도 = qd / 2
    assert abs(_tfs(g_l.trajectory.points[3]) - 3 / 30 * 2.0) < 1e-9
    assert abs(g_l.trajectory.points[0].velocities[0] - 0.15) < 1e-12
    # tolerance 필드
    assert len(g_l.path_tolerance) == 7 and g_l.path_tolerance[0].position == 0.35
    assert len(g_l.goal_tolerance) == 7 and g_l.goal_tolerance[0].position == 0.05
    assert g_l.goal_time_tolerance.sec == 1


def test_setup_goal_quintic():
    g = build_setup_goal(["a", "b"], [0.0, 1.0], [1.0, 0.0], duration_s=4.0)
    pts = g.trajectory.points
    assert len(pts) == 100
    assert pts[0].positions[0] == 0.0 and abs(pts[-1].positions[0] - 1.0) < 1e-9
    assert pts[-1].positions[1] < 1e-9
    # 양 끝 속도 0 (quintic)
    assert abs(pts[0].velocities[0]) < 1e-9 and abs(pts[-1].velocities[0]) < 1e-9
    assert abs(_tfs(pts[-1]) - 4.0) < 1e-6
    # 중간 지점 s(0.5)=0.5
    mid = pts[49]
    assert abs(mid.positions[0] - 0.5) < 0.02
```

`test/test_report.py`:

```python
import json

from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS
from rcv_worker_replay.report import tracking_errors, write_report
from rcv_worker_replay.traj_file import TrajFile


def _traj():
    # 1초 동안 0 → 0.3 선형 램프 (모든 조인트 동일)
    n = 31
    return TrajFile(
        episode="ep", verdict="PASS",
        joint_names=ARM_L_JOINTS + ARM_R_JOINTS,
        locked_joints={}, rate_hz=30.0,
        t=[i / 30 for i in range(n)],
        q=[[0.01 * i] * 14 for i in range(n)],
        qd=[[0.3] * 14 for _ in range(n)])


def test_perfect_tracking_near_zero():
    traj = _traj()
    names = traj.joint_names
    samples = [(t, {nm: 0.3 * t for nm in names}) for t in
               [0.05, 0.33, 0.5, 0.77, 0.99]]
    errs = tracking_errors(traj, samples)
    assert all(v["max"] < 1e-6 and v["rms"] < 1e-6 for v in errs.values())


def test_constant_offset_detected():
    traj = _traj()
    names = traj.joint_names
    samples = [(t, {nm: 0.3 * t + 0.02 for nm in names}) for t in [0.2, 0.5, 0.8]]
    errs = tracking_errors(traj, samples)
    assert all(abs(v["max"] - 0.02) < 1e-9 for v in errs.values())


def test_time_scale_interp():
    traj = _traj()
    names = traj.joint_names
    # time_scale 2 → 실행 t=1.0 은 원본 t=0.5 지점 = 0.15
    samples = [(1.0, {nm: 0.15 for nm in names})]
    errs = tracking_errors(traj, samples, time_scale=2.0)
    assert all(v["max"] < 1e-9 for v in errs.values())


def test_write_report(tmp_path):
    p = write_report(tmp_path / "r.json", {"result": "success", "exit_code": 0})
    assert json.loads(p.read_text())["result"] == "success"
```

- [ ] **Step 2: 실패 확인**

```bash
source /opt/ros/humble/setup.bash
cd $PH/ai_worker/rcv_worker_replay && python3 -m pytest test/test_builders.py test/test_report.py -v
```
Expected: FAIL — `ModuleNotFoundError: rcv_worker_replay.builders`

- [ ] **Step 3: 구현**

`rcv_worker_replay/builders.py`:

```python
"""FollowJointTrajectory goal / setup 궤적 빌더.

ROS 메시지 타입만 사용(rclpy 런타임 불필요) — 유닛 테스트 가능.
setup 궤적은 ffw_bringup/joint_trajectory_executor.py 의 quintic 패턴을 따른다.
"""
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS


def _duration(sec_float):
    d = Duration()
    d.sec = int(sec_float)
    d.nanosec = int(round((sec_float - int(sec_float)) * 1e9))
    return d


def build_arm_goal(traj, side, time_scale=1.0, path_tolerance_rad=0.35,
                   goal_tolerance_rad=0.05, goal_time_s=1.0):
    """traj 의 q14 를 좌/우 7개로 갈라 해당 팔 goal 생성. side: 'l'|'r'.

    첫 포인트 time_from_start=0 — setup 단계가 팔을 첫 웨이포인트에 맞춰 두므로
    시작 오차는 ~0 이다(점프 없음).
    """
    names = ARM_L_JOINTS if side == "l" else ARM_R_JOINTS
    sl = slice(0, 7) if side == "l" else slice(7, 14)
    jt = JointTrajectory()
    jt.joint_names = list(names)
    t0 = traj.t[0]
    for t, q, qd in zip(traj.t, traj.q, traj.qd):
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in q[sl]]
        p.velocities = [float(x) / time_scale for x in qd[sl]]
        p.time_from_start = _duration((t - t0) * time_scale)
        jt.points.append(p)
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = jt
    goal.path_tolerance = [JointTolerance(name=n, position=float(path_tolerance_rad))
                           for n in names]
    goal.goal_tolerance = [JointTolerance(name=n, position=float(goal_tolerance_rad))
                           for n in names]
    goal.goal_time_tolerance = _duration(goal_time_s)
    return goal


def build_setup_trajectory(joint_names, start, end, duration_s=5.0, num_points=100):
    """현재 자세 → 목표 자세 quintic 보간(양 끝 속도/가속 0)."""
    jt = JointTrajectory()
    jt.joint_names = list(joint_names)
    for i in range(num_points):
        tau = i / (num_points - 1)
        s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        sd = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / duration_s
        p = JointTrajectoryPoint()
        p.positions = [a + (b - a) * s for a, b in zip(start, end)]
        p.velocities = [(b - a) * sd for a, b in zip(start, end)]
        p.time_from_start = _duration(tau * duration_s)
        jt.points.append(p)
    return jt


def build_setup_goal(joint_names, start, end, duration_s=5.0):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = build_setup_trajectory(joint_names, start, end, duration_s)
    return goal
```

`rcv_worker_replay/report.py`:

```python
"""실행 리포트: 명령 궤적(선형보간) vs /joint_states 기록의 per-joint 오차 + JSON 저장."""
import bisect
import json
import math
from pathlib import Path


def _command_at(times, col, t):
    """스케일된 시각 t 에서의 명령값 선형보간. 범위 밖은 양 끝값 유지."""
    if t <= times[0]:
        return col[0]
    if t >= times[-1]:
        return col[-1]
    i = bisect.bisect_right(times, t)
    t0, t1 = times[i - 1], times[i]
    w = (t - t0) / (t1 - t0)
    return col[i - 1] + (col[i] - col[i - 1]) * w


def tracking_errors(traj, samples, time_scale=1.0):
    """samples: [(t_exec, {joint: pos})] — t_exec 는 execute 시작 기준 경과초.

    반환: {joint: {"max": float, "rms": float}} (기록 없는 조인트는 생략)
    """
    t0 = traj.t[0]
    times = [(t - t0) * time_scale for t in traj.t]
    out = {}
    for j, name in enumerate(traj.joint_names):
        col = [row[j] for row in traj.q]
        errs = [abs(pos[name] - _command_at(times, col, t))
                for t, pos in samples if pos.get(name) is not None]
        if errs:
            out[name] = {"max": max(errs),
                         "rms": math.sqrt(sum(e * e for e in errs) / len(errs))}
    return out


def write_report(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return p
```

- [ ] **Step 4: 테스트 통과 확인**

```bash
python3 -m pytest test/ -v
```
Expected: test_traj_file 8개 + test_builders 2개 + test_report 4개 전부 passed

- [ ] **Step 5: 커밋**

```bash
cd $PH/ai_worker
git add rcv_worker_replay/rcv_worker_replay/builders.py rcv_worker_replay/rcv_worker_replay/report.py \
  rcv_worker_replay/test/test_builders.py rcv_worker_replay/test/test_report.py
git commit -m "feat(rcv_worker_replay): goal/setup 빌더 + 추종 오차 리포트"
```

---

### Task 7: replay 노드 + CLI

**Files:**
- Create: `PH/ai_worker/rcv_worker_replay/rcv_worker_replay/replay_node.py`
- Test: `PH/ai_worker/rcv_worker_replay/test/test_monitor.py`

**Interfaces:**
- Consumes: Task 5 `load_traj/preflight_static`, Task 6 `build_arm_goal/build_setup_goal/tracking_errors/write_report`, Task 4의 액션 서버 4개 + `/joint_states`
- Produces: 콘솔 스크립트 `replay_episode` (setup.py Task 5에서 이미 선언). 순수 함수 `monitor_decision(status_l, status_r, js_age_s, watchdog_s=0.5) -> 'wait'|'cancel_all'|'done_ok'|'done_abort'`. 리포트 JSON `<episode>.replay_report.json`.

- [ ] **Step 1: monitor_decision 실패 테스트 작성**

`test/test_monitor.py`:

```python
from action_msgs.msg import GoalStatus

from rcv_worker_replay.replay_node import monitor_decision

EXE = GoalStatus.STATUS_EXECUTING
OK = GoalStatus.STATUS_SUCCEEDED
AB = GoalStatus.STATUS_ABORTED
CA = GoalStatus.STATUS_CANCELED


def test_wait_while_both_executing():
    assert monitor_decision(EXE, EXE, js_age_s=0.1) == "wait"


def test_watchdog_trips():
    assert monitor_decision(EXE, EXE, js_age_s=0.6) == "cancel_all"


def test_one_abort_cancels_other():
    assert monitor_decision(AB, EXE, js_age_s=0.1) == "cancel_all"
    assert monitor_decision(EXE, AB, js_age_s=0.1) == "cancel_all"


def test_both_done_ok():
    assert monitor_decision(OK, OK, js_age_s=0.1) == "done_ok"


def test_both_done_mixed_is_abort():
    assert monitor_decision(OK, AB, js_age_s=0.1) == "done_abort"
    assert monitor_decision(CA, CA, js_age_s=0.1) == "done_abort"


def test_one_ok_one_running_waits():
    assert monitor_decision(OK, EXE, js_age_s=0.1) == "wait"
```

- [ ] **Step 2: 실패 확인**

```bash
source /opt/ros/humble/setup.bash
cd $PH/ai_worker/rcv_worker_replay && python3 -m pytest test/test_monitor.py -v
```
Expected: FAIL — `ModuleNotFoundError: rcv_worker_replay.replay_node`

- [ ] **Step 3: 구현**

`rcv_worker_replay/replay_node.py`:

```python
#!/usr/bin/env python3
"""검증 통과 궤적(rcv_worker_traj/v1)을 rcv_worker 실기에서 재생하는 CLI.

흐름: load → preflight → (--dry-run 종료) → setup(lift→head→arm_l→arm_r, quintic)
      → 확인 → execute(양팔 goal 동시 전송 + 감시) → 추종오차 리포트 저장.
안전: 한쪽 팔 abort 시 반대쪽 즉시 cancel, /joint_states 0.5s 워치독, Ctrl+C 전체 cancel.
종료코드: 0=성공, 2=preflight 실패, 3=실행 중 abort, 4=사용자 중단.

사용:
  replay_episode <traj.json> [--time-scale 2.0] [--setup-duration 5.0]
                 [--dry-run] [--yes] [--force] [--report-dir DIR]
                 [--path-tolerance 0.35] [--goal-tolerance 0.05]
"""
import argparse
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState

from rcv_worker_replay.builders import build_arm_goal, build_setup_goal
from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS, EXPECTED_JOINT_NAMES
from rcv_worker_replay.report import tracking_errors, write_report
from rcv_worker_replay.traj_file import load_traj, preflight_static

ACTIONS = {
    "arm_l": "/arm_l_controller/follow_joint_trajectory",
    "arm_r": "/arm_r_controller/follow_joint_trajectory",
    "head": "/head_controller/follow_joint_trajectory",
    "lift": "/lift_controller/follow_joint_trajectory",
}
WATCHDOG_S = 0.5
_DONE = (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED)


def monitor_decision(status_l, status_r, js_age_s, watchdog_s=WATCHDOG_S):
    """실행 감시 1틱의 판정(순수 함수).

    반환: 'wait' | 'cancel_all' | 'done_ok' | 'done_abort'
    """
    if js_age_s > watchdog_s:
        return "cancel_all"
    l_done, r_done = status_l in _DONE, status_r in _DONE
    if l_done and r_done:
        ok = (status_l == GoalStatus.STATUS_SUCCEEDED
              and status_r == GoalStatus.STATUS_SUCCEEDED)
        return "done_ok" if ok else "done_abort"
    if (l_done and status_l != GoalStatus.STATUS_SUCCEEDED) or \
       (r_done and status_r != GoalStatus.STATUS_SUCCEEDED):
        return "cancel_all"
    return "wait"


class ReplayNode(Node):

    def __init__(self):
        super().__init__("rcv_worker_replay")
        self.ac = {k: ActionClient(self, FollowJointTrajectory, v)
                   for k, v in ACTIONS.items()}
        self.js_pos = {}
        self.js_stamp = None
        self.recording = None   # None 또는 [(t_exec, {joint: pos})]
        self.record_t0 = None
        self.active_handles = []
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)

    def _on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            self.js_pos[n] = p
        self.js_stamp = time.monotonic()
        if self.recording is not None:
            snap = {n: self.js_pos.get(n) for n in EXPECTED_JOINT_NAMES}
            self.recording.append((time.monotonic() - self.record_t0, snap))

    def js_age(self):
        return float("inf") if self.js_stamp is None else time.monotonic() - self.js_stamp

    def wait_ready(self, timeout_s=5.0):
        """오류 문자열 반환, 정상이면 None."""
        deadline = time.monotonic() + timeout_s
        needed = set(EXPECTED_JOINT_NAMES) | {"lift_joint", "head_joint1", "head_joint2"}
        while time.monotonic() < deadline and not needed.issubset(self.js_pos):
            rclpy.spin_once(self, timeout_sec=0.1)
        missing = needed - set(self.js_pos)
        if missing:
            return (f"/joint_states 미수신 조인트: {sorted(missing)} "
                    "(bringup 실행 여부 / ROS_DOMAIN_ID 확인)")
        for k, c in self.ac.items():
            if not c.wait_for_server(timeout_sec=max(0.1, deadline - time.monotonic())):
                return f"액션 서버 미응답: {ACTIONS[k]}"
        return None

    def current(self, names):
        return [self.js_pos[n] for n in names]

    def cancel_all(self):
        for h in self.active_handles:
            try:
                h.cancel_goal_async()
            except Exception:
                pass
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _send(self, key, goal):
        """goal 전송 + accept 대기. 반환: goal handle 또는 None."""
        f = self.ac[key].send_goal_async(goal)
        deadline = time.monotonic() + 5.0
        while not f.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        h = f.result() if f.done() else None
        if h is None or not h.accepted:
            return None
        self.active_handles.append(h)
        return h

    def run_goal_blocking(self, key, goal, timeout_s):
        """setup 단계용 동기 실행. 반환: GoalStatus 상수."""
        h = self._send(key, goal)
        if h is None:
            return GoalStatus.STATUS_UNKNOWN
        rf = h.get_result_async()
        deadline = time.monotonic() + timeout_s
        while not rf.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not rf.done():
            h.cancel_goal_async()
            return GoalStatus.STATUS_UNKNOWN
        self.active_handles.remove(h)
        return rf.result().status

    def execute_arms(self, goal_l, goal_r, duration_s):
        """양팔 동시 실행 + 감시. 반환: ('ok'|'abort'|'watchdog', status_l, status_r)."""
        h_l = self._send("arm_l", goal_l)
        h_r = self._send("arm_r", goal_r)
        if h_l is None or h_r is None:
            self.cancel_all()
            return ("abort", GoalStatus.STATUS_UNKNOWN, GoalStatus.STATUS_UNKNOWN)
        rf_l, rf_r = h_l.get_result_async(), h_r.get_result_async()
        st_l = st_r = GoalStatus.STATUS_EXECUTING
        deadline = time.monotonic() + duration_s + 10.0
        while True:
            rclpy.spin_once(self, timeout_sec=0.05)
            if rf_l.done():
                st_l = rf_l.result().status
            if rf_r.done():
                st_r = rf_r.result().status
            d = monitor_decision(st_l, st_r, self.js_age())
            if d == "wait":
                if time.monotonic() > deadline:
                    d = "cancel_all"
                else:
                    continue
            if d == "cancel_all":
                was_watchdog = self.js_age() > WATCHDOG_S
                self.cancel_all()
                st_l = rf_l.result().status if rf_l.done() else GoalStatus.STATUS_UNKNOWN
                st_r = rf_r.result().status if rf_r.done() else GoalStatus.STATUS_UNKNOWN
                return ("watchdog" if was_watchdog else "abort", st_l, st_r)
            return ("ok" if d == "done_ok" else "abort", st_l, st_r)


def _confirm(prompt, auto_yes):
    if auto_yes:
        return True
    return input(f"{prompt} [y/N] ").strip().lower() == "y"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="1.0 이상(감속 전용). 2.0 = 절반 속도")
    ap.add_argument("--setup-duration", type=float, default=5.0)
    ap.add_argument("--path-tolerance", type=float, default=0.35, help="rad")
    ap.add_argument("--goal-tolerance", type=float, default=0.05, help="rad")
    ap.add_argument("--dry-run", action="store_true",
                    help="preflight + goal 구성까지만 (ROS 연결/전송 없음)")
    ap.add_argument("--yes", action="store_true", help="오퍼레이터 확인 생략")
    ap.add_argument("--force", action="store_true", help="verdict!=PASS 우회")
    ap.add_argument("--report-dir", default=None,
                    help="리포트 저장 디렉토리 (기본: traj 파일 옆)")
    args = ap.parse_args()

    try:
        traj = load_traj(args.traj)
    except (OSError, ValueError, KeyError) as e:
        print(f"[preflight 실패] traj 파일 로드 불가: {e}")
        sys.exit(2)
    report_dir = Path(args.report_dir) if args.report_dir else Path(args.traj).parent
    report_path = report_dir / f"{traj.episode}.replay_report.json"
    report = {"episode": traj.episode, "traj_file": str(args.traj),
              "time_scale": args.time_scale, "result": None, "exit_code": None,
              "status": {}, "tracking": {}}

    errs = preflight_static(traj, args.time_scale, args.force)
    if errs:
        print("[preflight 실패]")
        for e in errs:
            print(" -", e)
        report.update(result="preflight_failed", exit_code=2, errors=errs)
        write_report(report_path, report)   # 스펙 §5: 모든 종료 경로에서 리포트
        sys.exit(2)

    goal_l = build_arm_goal(traj, "l", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    goal_r = build_arm_goal(traj, "r", args.time_scale,
                            args.path_tolerance, args.goal_tolerance)
    exec_duration = (traj.t[-1] - traj.t[0]) * args.time_scale
    print(f"에피소드 {traj.episode}: {len(traj.t)} 포인트, "
          f"실행 {exec_duration:.1f}s (time_scale {args.time_scale})")

    if args.dry_run:
        print("[dry-run] preflight 통과, goal 구성 완료 — 전송하지 않음")
        print(f"  arm_l 시작 {[round(x, 3) for x in goal_l.trajectory.points[0].positions]}")
        print(f"  arm_l 종료 {[round(x, 3) for x in goal_l.trajectory.points[-1].positions]}")
        print(f"  arm_r 시작 {[round(x, 3) for x in goal_r.trajectory.points[0].positions]}")
        print(f"  arm_r 종료 {[round(x, 3) for x in goal_r.trajectory.points[-1].positions]}")
        sys.exit(0)

    rclpy.init()
    node = ReplayNode()
    code = 0
    try:
        err = node.wait_ready()
        if err:
            print(f"[preflight 실패] {err}")
            report["result"] = "preflight_failed"
            code = 2
            sys.exit(code)

        setup_plan = [
            ("lift", ["lift_joint"], [traj.locked_joints["lift_joint"]]),
            ("head", ["head_joint1", "head_joint2"],
             [traj.locked_joints["head_joint1"], traj.locked_joints["head_joint2"]]),
            ("arm_l", ARM_L_JOINTS, [float(x) for x in traj.q[0][:7]]),
            ("arm_r", ARM_R_JOINTS, [float(x) for x in traj.q[0][7:]]),
        ]
        print("Setup 이동 목표(현재 → 목표 최대 이동량):")
        for key, names, target in setup_plan:
            cur = node.current(names)
            dmax = max(abs(a - b) for a, b in zip(cur, target))
            print(f"  {key}: 최대 {dmax:.3f}")
        if not _confirm("Setup 이동을 시작할까요?", args.yes):
            report["result"] = "user_cancel"
            code = 4
            sys.exit(code)
        for key, names, target in setup_plan:
            g = build_setup_goal(names, node.current(names), target, args.setup_duration)
            st = node.run_goal_blocking(key, g, args.setup_duration + 5.0)
            if st != GoalStatus.STATUS_SUCCEEDED:
                print(f"[setup 실패] {key}: status={st}")
                report["result"] = "setup_failed"
                report["status"][key] = int(st)
                code = 3
                sys.exit(code)
            print(f"  setup {key} 완료")

        if not _confirm(f"본 궤적을 실행할까요? ({exec_duration:.1f}s)", args.yes):
            report["result"] = "user_cancel"
            code = 4
            sys.exit(code)
        node.recording, node.record_t0 = [], time.monotonic()
        kind, st_l, st_r = node.execute_arms(goal_l, goal_r, exec_duration)
        samples = node.recording
        node.recording = None
        report["status"] = {"arm_l": int(st_l), "arm_r": int(st_r)}
        report["tracking"] = tracking_errors(traj, samples, args.time_scale)
        report["result"] = {"ok": "success", "abort": "aborted",
                            "watchdog": "watchdog_cancel"}[kind]
        code = 0 if kind == "ok" else 3
        if code == 0:
            worst = max((v["max"] for v in report["tracking"].values()), default=0.0)
            print(f"[성공] 최대 추종 오차 {worst:.4f} rad")
        else:
            print(f"[중단] {report['result']} (arm_l={st_l}, arm_r={st_r})")
    except KeyboardInterrupt:
        print("\n[사용자 중단] goal 전체 cancel — 로봇은 현 위치 유지")
        node.cancel_all()
        report["result"] = "user_cancel"
        code = 4
    finally:
        report["exit_code"] = code
        try:
            p = write_report(report_path, report)
            print(f"리포트: {p}")
        except OSError as e:
            print(f"리포트 저장 실패: {e}")
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
```

구현 주의점:
- `sys.exit()`가 try 안에서 호출되면 `SystemExit`이 finally를 거쳐 전파된다 — 리포트 저장·shutdown은 finally에서 반드시 실행된다. `except KeyboardInterrupt`는 `SystemExit`을 잡지 않는다(의도된 동작).
- `run_goal_blocking`에서 성공 경로는 `active_handles`에서 제거하지만 실패 경로는 남는다 — 이후 `cancel_all()`이 정리하므로 무해.

- [ ] **Step 4: 테스트 + dry-run 스모크**

```bash
python3 -m pytest test/ -v
```
Expected: 전체 passed (monitor 6개 포함)

```bash
cd ~/ros2_ws && colcon build --packages-select rcv_worker_replay --symlink-install
source install/setup.bash
python3 -c "
import json, math
doc = {'schema': 'rcv_worker_traj/v1', 'episode': 'smoke', 'verdict': 'PASS',
       'created': 'x', 'joint_names': [f'arm_l_joint{i}' for i in range(1,8)] + [f'arm_r_joint{i}' for i in range(1,8)],
       'locked_joints': {'lift_joint': -0.5, 'head_joint1': 0.0, 'head_joint2': 0.0},
       'rate_hz': 30.0,
       'points': [{'t': i/30, 'q': [0.001*i]*7 + [-0.001*i]*7, 'qd': [0.0]*14} for i in range(30)]}
open('/tmp/smoke.traj.json', 'w').write(json.dumps(doc))
"
replay_episode /tmp/smoke.traj.json --dry-run; echo "exit=$?"
```
Expected: `[dry-run] preflight 통과 …` / `exit=0` (bringup 없이 동작 — dry-run은 ROS 연결을 하지 않는다)

- [ ] **Step 5: 커밋**

```bash
cd $PH/ai_worker
git add rcv_worker_replay/rcv_worker_replay/replay_node.py rcv_worker_replay/test/test_monitor.py
git commit -m "feat(rcv_worker_replay): replay CLI (preflight→setup→execute→monitor→report)"
```

---

### Task 8: mock 하드웨어 통합 테스트 (T2)

**Files:**
- Create: `PH/ai_worker/rcv_worker_replay/test/integration/make_synthetic_traj.py`
- Create: `PH/ai_worker/rcv_worker_replay/test/integration/check_mock_report.py`
- Create: `PH/ai_worker/rcv_worker_replay/test/integration/README.md`

**Interfaces:**
- Consumes: Task 4 bringup(mock), Task 7 `replay_episode`
- Produces: 통합 테스트 절차 문서 + 자동 판정 스크립트. cross-distro는 이 구성이 Humble 단독이므로, Jazzy 대조는 로봇 PC에서 T4 시 확인(README에 명시).

- [ ] **Step 1: 합성 traj 생성기 작성**

`test/integration/make_synthetic_traj.py`:

```python
#!/usr/bin/env python3
"""mock 통합 테스트용 합성 traj — 한계 중앙 부근 소진폭 사인, 10초 @30Hz.

최대 속도 = AMP * 2π * FREQ = 0.2 * 2π * 0.2 ≈ 0.25 rad/s (한계 2.5 의 1/10).
사용: python3 make_synthetic_traj.py --out /tmp/synthetic.traj.json [--verdict PASS|FAIL]
"""
import argparse
import json
import math

JOINTS = [f"arm_l_joint{i}" for i in range(1, 8)] + [f"arm_r_joint{i}" for i in range(1, 8)]
# 각 조인트 한계 중앙 부근의 안전 중심 자세 (arm_l_joint2 하한 0.0, arm_r_joint2 상한 0.0 주의)
CENTER = [0.0, 0.6, 0.0, -0.9, 0.0, 0.0, 0.0,
          0.0, -0.6, 0.0, -0.9, 0.0, 0.0, 0.0]
AMP, FREQ, DUR, FPS = 0.2, 0.2, 10.0, 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--verdict", default="PASS")
    args = ap.parse_args()
    n = int(DUR * FPS) + 1
    points = []
    for i in range(n):
        t = i / FPS
        w = 2 * math.pi * FREQ
        q = [c + AMP * math.sin(w * t + 0.3 * j) for j, c in enumerate(CENTER)]
        qd = [AMP * w * math.cos(w * t + 0.3 * j) for j in range(14)]
        points.append({"t": t, "q": q, "qd": qd})
    doc = {"schema": "rcv_worker_traj/v1", "episode": "synthetic_mock",
           "verdict": args.verdict, "created": "synthetic",
           "joint_names": JOINTS,
           "locked_joints": {"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0},
           "rate_hz": FPS, "points": points}
    with open(args.out, "w") as f:
        json.dump(doc, f)
    print(f"생성: {args.out} ({n} 포인트, verdict={args.verdict})")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 리포트 판정기 작성**

`test/integration/check_mock_report.py`:

```python
#!/usr/bin/env python3
"""mock 통합 테스트 리포트 자동 판정.

mock(GenericSystem)은 명령을 그대로 상태로 에코하므로 추종 오차는 제어주기 1틱
수준(≪0.05 rad)이어야 한다. 사용: python3 check_mock_report.py <report.json>
"""
import json
import sys

MAX_RMS, MAX_MAX = 0.05, 0.15


def main():
    doc = json.load(open(sys.argv[1]))
    problems = []
    if doc["result"] != "success":
        problems.append(f"result={doc['result']} (기대: success)")
    if doc["exit_code"] != 0:
        problems.append(f"exit_code={doc['exit_code']}")
    if not doc["tracking"]:
        problems.append("tracking 비어 있음 (joint_states 기록 실패?)")
    for j, v in doc["tracking"].items():
        if v["rms"] > MAX_RMS:
            problems.append(f"{j} rms={v['rms']:.4f} > {MAX_RMS}")
        if v["max"] > MAX_MAX:
            problems.append(f"{j} max={v['max']:.4f} > {MAX_MAX}")
    if problems:
        print("[통합 테스트 실패]")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print(f"[통합 테스트 통과] {len(doc['tracking'])}개 조인트, "
          f"최대 rms={max(v['rms'] for v in doc['tracking'].values()):.5f} rad")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 런북 작성**

`test/integration/README.md`:

````markdown
# mock 하드웨어 통합 테스트 (실기 없음)

`mock_components/GenericSystem`이 하드웨어 대역 — 명령을 그대로 상태로 에코한다.
검증 범위: 액션 서버 배선 / preflight / setup→execute 시퀀스 / joint_states 기록 /
리포트 생성. **동역학 검증이 아니다** (동역학은 Isaac 검증, 실기 추종은 실기 체크리스트에서).

## 준비 (1회)

```bash
mkdir -p ~/ros2_ws/src && ln -sfn ~/workspace/Project_Humanoid/ai_worker ~/ros2_ws/src/ai_worker
cd ~/ros2_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select ffw_description ffw_bringup rcv_worker_replay --symlink-install
```

## 터미널 A — mock bringup

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch ffw_bringup rcv_worker_follower_ai.launch.py use_mock_hardware:=true
# 확인: ros2 control list_controllers → 5개 active
```

## 터미널 B — 시나리오 3개

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
cd ~/ros2_ws/src/ai_worker/rcv_worker_replay/test/integration

# 1) 정상 재생: exit 0 + 리포트 판정 통과
python3 make_synthetic_traj.py --out /tmp/synthetic.traj.json
replay_episode /tmp/synthetic.traj.json --yes; echo "exit=$?"        # 기대: exit=0
python3 check_mock_report.py /tmp/synthetic_mock.replay_report.json  # 기대: 통과

# 2) preflight 거부: FAIL verdict → exit 2, 모터 명령 0건
python3 make_synthetic_traj.py --out /tmp/fail.traj.json --verdict FAIL
replay_episode /tmp/fail.traj.json --yes; echo "exit=$?"             # 기대: exit=2

# 3) dry-run (bringup 불필요): exit 0
replay_episode /tmp/synthetic.traj.json --dry-run; echo "exit=$?"    # 기대: exit=0

# 4) (참고용, 비결정적) tolerance 극소값 abort — mock 은 명령을 그대로 에코하므로
#    추종 오차가 거의 0 이라 abort 가 재현되지 않을 수 있다. abort→반대쪽 cancel
#    로직의 결정적 검증은 test/test_monitor.py (유닛) 가 담당한다.
replay_episode /tmp/synthetic.traj.json --yes --path-tolerance 0.000001; echo "exit=$?"
# abort 발생 시: exit=3 + 리포트 result=aborted / 미발생 시: exit=0 (둘 다 정상 판정)
```

참고:
- mock은 모든 조인트가 0에서 시작 → setup 단계가 lift(-0.5)/양팔 첫 포즈로 이동시킨다.
- 리포트는 traj 파일 옆(`/tmp/synthetic_mock.replay_report.json`)에 생성된다.
- 개발 PC(Humble) ↔ 로봇 PC(Jazzy) cross-distro DDS는 이 테스트 범위 밖 —
  로봇 PC bringup 후 `ros2 action list` 가 개발 PC에서 보이는지로 실기 체크리스트
  1단계에서 확인한다 (`trajectory_msgs`/`control_msgs`는 두 배포판 간 정의 동일).
````

- [ ] **Step 4: 통합 테스트 실제 수행**

위 README의 준비 + 터미널 A/B 절차를 그대로 실행한다 (터미널 A는 `run_in_background` 또는 별도 셸로).
Expected:
- 시나리오 1: `exit=0`, `[통합 테스트 통과] 14개 조인트, 최대 rms=…`
- 시나리오 2: `exit=2`, 출력에 `verdict=FAIL — PASS 가 아님`
- 시나리오 3: `exit=0`

실패 시 systematic-debugging으로 원인 규명 후 수정 (bringup 로그 `/tmp/bringup.log` 확인).

- [ ] **Step 5: 커밋**

```bash
cd $PH/ai_worker
git add rcv_worker_replay/test/integration/make_synthetic_traj.py \
  rcv_worker_replay/test/integration/check_mock_report.py \
  rcv_worker_replay/test/integration/README.md
git commit -m "test(rcv_worker_replay): mock 하드웨어 통합 테스트 (재생/거부/dry-run)"
```

---

### Task 9: 사용 문서 + 실기 체크리스트 (T4 — 문서만, 실행 금지)

**Files:**
- Create: `PH/ai_worker/rcv_worker_replay/README.md`
- Create: `PH/ai_worker/rcv_worker_replay/REAL_ROBOT_CHECKLIST.md`

**Interfaces:**
- Consumes: Task 1~8 전부
- Produces: 엔드투엔드 사용 문서. 실기 절차는 사용자 입회 실행 전용.

- [ ] **Step 1: README 작성**

`rcv_worker_replay/README.md`:

````markdown
# rcv_worker_replay

umi_verifier 가 Isaac Sim 에서 검증(PASS)한 q14 joint 궤적을 rcv_worker 실기에서
재생하는 CLI. 설계: `data_verifier/docs/superpowers/specs/2026-07-10-real-robot-replay-design.md`

## 전체 흐름

```
[개발 PC] umi_verifier (report.export_trajectory: true 로 실행)
   → verified_trajectories/<episode>.traj.json      # PASS 에피소드만 생성됨
[로봇 PC] ros2 launch ffw_bringup rcv_worker_follower_ai.launch.py
[개발 PC] replay_episode <episode>.traj.json --time-scale 2.0   # 첫 실행은 감속
   → <episode>.replay_report.json                   # 명령 vs 실제 추종 오차
```

## 1. 궤적 export (개발 PC)

`umi_verifier/config/default.yaml` 에서 `report.export_trajectory: true` 로 두고
verify_dataset 을 실행하면 PASS 에피소드가 `report.export_dir` 에 저장된다.

## 2. bringup (로봇 PC)

```bash
ros2 launch ffw_bringup rcv_worker_follower_ai.launch.py            # 실기 (Dynamixel)
ros2 launch ffw_bringup rcv_worker_follower_ai.launch.py use_mock_hardware:=true  # mock
```

## 3. 재생 (개발 PC — 로봇 PC 와 같은 LAN + 같은 ROS_DOMAIN_ID)

```bash
export ROS_DOMAIN_ID=<로봇과 동일>
replay_episode ep_0003.traj.json --dry-run          # 전송 없이 preflight 확인
replay_episode ep_0003.traj.json --time-scale 2.0   # 절반 속도 재생
replay_episode ep_0003.traj.json                    # 정속 재생
```

옵션: `--yes`(확인 생략) `--force`(verdict!=PASS 우회) `--setup-duration` `--path-tolerance`
`--goal-tolerance` `--report-dir`. 종료코드: 0 성공 / 2 preflight 실패 / 3 실행 중 abort / 4 사용자 중단.

**실기 첫 실행 전 반드시 `REAL_ROBOT_CHECKLIST.md` 를 따를 것.**

## 안전 장치

- preflight: verdict/조인트명/위치·속도 한계/액션 서버 — 모터 명령 0건 상태에서 판정
- 실행 중: JTC path_tolerance(로봇 PC 쪽 자체 abort), 한쪽 팔 abort 시 반대쪽 cancel,
  /joint_states 0.5s 워치독, Ctrl+C = 전체 cancel(로봇은 현 위치 유지)
- 하드웨어: `disable_torque_at_init: true`, `dynamixel_hardware_interface/set_dxl_torque`
  서비스로 토크 차단 가능

## 테스트

```bash
cd rcv_worker_replay && python3 -m pytest test/ -v     # 유닛 (humble source 필요)
test/integration/README.md                              # mock 통합 (실기 불필요)
```
````

- [ ] **Step 2: 실기 체크리스트 작성**

`rcv_worker_replay/REAL_ROBOT_CHECKLIST.md`:

````markdown
# 실기 재생 체크리스트 — 사용자 입회 필수

각 단계에서 한 명은 항상 E-stop 옆에 대기한다. 어떤 단계든 이상 징후(이상음, 예상 밖
움직임, 경고 로그)가 보이면 즉시 E-stop → 원인 규명 전 다음 단계 진행 금지.

## 0. 사전 확인 (모터 무전원 가능)

- [ ] 로봇 주변 작업공간에 사람/장애물 없음, E-stop 동작 확인
- [ ] 로봇 PC 와 개발 PC 가 같은 LAN, `ROS_DOMAIN_ID` 동일
- [ ] traj 파일의 `locked_joints.lift_joint` 값(-0.5)이 현재 작업 환경과 맞는지 확인

## 1. bringup + 통신 확인 (로봇은 움직이지 않음)

- [ ] 로봇 PC: `ros2 launch ffw_bringup rcv_worker_follower_ai.launch.py`
      (`disable_torque_at_init: true` 라 자발적 움직임 없음)
- [ ] 로봇 PC: `ros2 control list_controllers` → 5개 active
- [ ] 개발 PC: `ros2 topic echo /joint_states --once` 수신 확인 (cross-distro DDS 확인 지점)
- [ ] 개발 PC: `ros2 action list | grep follow_joint_trajectory` → 4개 표시

## 2. dry-run (전송 없음)

- [ ] `replay_episode <ep>.traj.json --dry-run` → exit 0, 시작/종료 포즈가 상식적인지 확인

## 3. setup 이동만 확인 (절반 속도, 본 궤적 직전에 중단)

- [ ] `replay_episode <ep>.traj.json --time-scale 2.0 --setup-duration 10.0`
      → setup(lift/head/양팔 첫 포즈) 완료까지 관찰, "본 궤적을 실행할까요?" 에서 `n` 입력
- [ ] setup 중 움직임이 매끄럽고 예상 방향인지, 이상음 없는지 확인

## 4. 절반 속도 재생

- [ ] 짧은 에피소드로 `replay_episode <ep>.traj.json --time-scale 2.0` 전체 실행
- [ ] 리포트의 per-joint max/rms 오차 확인 (수 도(°) 이내 기대)
- [ ] path_tolerance abort 가 발생했다면 원인 규명 전 재시도 금지

## 5. 정속 재생

- [ ] 4 가 정상일 때만: `replay_episode <ep>.traj.json`
- [ ] 리포트 오차를 sim 검증 리포트와 비교 — sim-to-real 추종 갭 정량화

## 이상 시 대응

- Ctrl+C: goal 전체 cancel — 로봇은 현 위치 유지(탈진 아님)
- 토크 차단: `ros2 service call /dynamixel_hardware_interface/set_dxl_torque ...` 또는 E-stop
- dxl 매핑 의심(방향 반전/이상 조인트): 즉시 중단 후
  `tools/check_rcv_worker_kinematics.py` 결과와 ros2_control xacro 의 dxl ID 재검토
````

- [ ] **Step 3: 커밋**

```bash
cd $PH/ai_worker
git add rcv_worker_replay/README.md rcv_worker_replay/REAL_ROBOT_CHECKLIST.md
git commit -m "docs(rcv_worker_replay): 사용 문서 + 실기 체크리스트"
```

- [ ] **Step 4: 계획 완료 확인**

```bash
cd $PH/ai_worker && git log --oneline rcv-worker-replay ^smcho-vr-mujoco
cd $PH && git log --oneline -2
python3 -m pytest $PH/ai_worker/rcv_worker_replay/test/ $PH/ai_worker/tools/ -v 2>&1 | tail -3
```
Expected: ai_worker 커밋 7개(Task 2~9), Project_Humanoid 커밋 1개(Task 1), 전체 테스트 passed
