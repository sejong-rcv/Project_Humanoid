"""Isaac Lab HDF5 → LeRobot v3 데이터셋.

**conda env ``lerobot``(py3.12 / lerobot 0.5.2)에서 실행한다** — sim에 의존하지 않는다:

  source /home/rcv/miniconda3/etc/profile.d/conda.sh && conda activate lerobot
  python scripts/convert_to_lerobot.py --hdf5 <녹화.hdf5> --root <출력 디렉토리>

입력 = ``record.py``가 쓴 HDF5 (``data/demo_N/obs/joint_pos`` 51D, ``data/demo_N/actions`` 39D).
출력 = ``observation.state`` + ``action``만 담은 데이터셋. 카메라 RGB는 없다 — XR teleop 세션이
성능상 카메라를 제거하기 때문이다(계획서 "스펙 대비 범위 노트").

핸드 축약: 핸드는 on/off 설계(트리거 → 닫힘 리밋 80% 또는 0)라, 39D 액션의 핸드 22칸을
손당 1칸 바이너리(1.0=닫힘 / 0.0=열림)로 접어 **19D**로 저장한다
[좌 EE 7 | 우 EE 7 | grip_l | grip_r | 허리 3]. 녹화값은 rate limit 램프라 중간값이 섞여
있는데, 변환기는 sim 비의존이라 관절 리밋을 모르므로 관절별 "데이터셋 전체 최대 변위"를
닫힘 기준으로 삼아 평균 닫힘율 ≥ 0.5를 닫힘으로 판정한다.

리샘플링: 녹화 프레임 간격 = ``env.step`` 1회 = ``sim.dt × decimation`` = 0.02 s → **50 Hz**다
(계획서가 가정한 30 Hz가 아니다 — ``step_hz``는 벽시계 속도만 제한하고 프레임 간 sim 시간은
바꾸지 못한다). 50 Hz는 15 Hz의 정수배가 아니므로 정수 subsample 대신 1/fps 간격 시점마다 가장
가까운 원본 프레임을 고른다(타임스탬프 오차 ≤ 원본 주기의 절반 = 10 ms). 원본 주기는 HDF5의
``data.attrs["env_args"]/sim_args``에서 읽는다.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

STATE_KEY = "obs/joint_pos"
ACTION_KEY = "actions"
TASK = "igris_free_manipulation"  # LeRobot의 태스크(자연어 지시) 라벨

# record.py가 쓰는 39D 액션 레이아웃 (teleop_common.py 계약)
RAW_ACTION_DIM = 39
L_EE, R_EE, HAND, WAIST = slice(0, 7), slice(7, 14), slice(14, 36), slice(36, 39)
# 핸드 22칸 내 좌/우 몫 — TriggerHandMapper.LEFT_SLICES/RIGHT_SLICES와 동일 레이아웃
HAND_LEFT = (slice(0, 6), slice(12, 17))
HAND_RIGHT = (slice(6, 12), slice(17, 22))
# 데이터셋 전체 최대 변위가 이보다 작은 관절 = 한 번도 안 닫힌 관절 → 닫힘 판정에서 제외
CLOSE_REF_MIN_RAD = 0.05


def hand_close_fraction(hand: np.ndarray, close_refs: np.ndarray, slices) -> np.ndarray:
    """(T, 22) 핸드 블록 → 한 손의 닫힘율 (T,) ∈ [0, 1].

    관절별 |값| / 닫힘 기준(close_refs)의 유효 관절 평균. 미러링된 관절(오른손 엄지 등)은
    닫힘 방향이 음수라 절대값으로 비교한다.
    """
    cols = np.concatenate([np.arange(22)[s] for s in slices])
    refs = close_refs[cols]
    valid = refs >= CLOSE_REF_MIN_RAD
    if not valid.any():  # 이 손은 데이터셋 내내 안 닫힘
        return np.zeros(len(hand))
    frac = np.abs(hand[:, cols[valid]]) / refs[valid]
    return np.clip(frac.mean(axis=1), 0.0, 1.0)


def collapse_actions(actions: np.ndarray, close_refs: np.ndarray) -> np.ndarray:
    """39D → 19D [좌 EE 7 | 우 EE 7 | grip_l | grip_r | 허리 3]. grip 1.0=닫힘 / 0.0=열림."""
    hand = actions[:, HAND]
    grip_l = (hand_close_fraction(hand, close_refs, HAND_LEFT) >= 0.5).astype(np.float32)
    grip_r = (hand_close_fraction(hand, close_refs, HAND_RIGHT) >= 0.5).astype(np.float32)
    return np.concatenate(
        [actions[:, L_EE], actions[:, R_EE], grip_l[:, None], grip_r[:, None], actions[:, WAIST]],
        axis=1,
    )

parser = argparse.ArgumentParser(description="Isaac Lab HDF5 -> LeRobot v3 데이터셋")
parser.add_argument("--hdf5", type=Path, required=True, help="record.py가 쓴 HDF5")
parser.add_argument("--repo_id", type=str, default="local/igris_c_teleop_v0")
parser.add_argument("--root", type=Path, required=True, help="출력 데이터셋 루트 디렉토리")
parser.add_argument("--fps", type=int, default=15, help="출력 데이터셋 프레임레이트")
args = parser.parse_args()


def resample_indices(n_src: int, source_hz: float, fps: int) -> np.ndarray:
    """1/fps 간격 시점마다 가장 가까운 원본 프레임 인덱스."""
    n_out = int(np.floor((n_src - 1) * fps / source_hz)) + 1
    return np.clip(np.rint(np.arange(n_out) * source_hz / fps).astype(int), 0, n_src - 1)


with h5py.File(args.hdf5, "r") as f:
    demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
    if not demos:
        raise SystemExit(f"[FAIL] {args.hdf5}에 에피소드가 없다")

    sim_args = json.loads(f["data"].attrs["env_args"]).get("sim_args")
    if sim_args is None:
        raise SystemExit("[FAIL] HDF5에 sim_args가 없다 — record.py로 녹화한 파일인지 확인할 것")
    source_hz = 1.0 / (sim_args["dt"] * sim_args["decimation"])

    first = f[f"data/{demos[0]}"]
    state_dim = first[STATE_KEY].shape[1]
    raw_action_dim = first[ACTION_KEY].shape[1]
    if raw_action_dim != RAW_ACTION_DIM:
        raise SystemExit(f"[FAIL] 액션이 {raw_action_dim}D — record.py의 39D 규약과 다르다")
    action_dim = RAW_ACTION_DIM - 22 + 2  # 핸드 22칸 → grip 2칸 = 19D

    # 1차 패스: 닫힘 기준 = 관절별 |핸드 액션| 데이터셋 전체 최대
    close_refs = np.zeros(22)
    for demo in demos:
        hand = np.abs(np.asarray(f[f"data/{demo}"][ACTION_KEY], dtype=np.float32)[:, HAND])
        close_refs = np.maximum(close_refs, hand.max(axis=0))

    print(f"[convert] {len(demos)} 에피소드 | 원본 {source_hz:.1f}Hz → {args.fps}Hz | "
          f"state {state_dim}D, action {raw_action_dim}D → {action_dim}D (핸드 22 → grip 2)")

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=args.root,
        features={
            "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
            "action": {"dtype": "float32", "shape": (action_dim,), "names": None},
        },
        use_videos=False,
    )

    for demo in demos:
        g = f[f"data/{demo}"]
        state = np.asarray(g[STATE_KEY], dtype=np.float32)
        actions = collapse_actions(np.asarray(g[ACTION_KEY], dtype=np.float32), close_refs)
        indices = resample_indices(min(len(state), len(actions)), source_hz, args.fps)
        closed_l = int(actions[indices, 14].sum())
        closed_r = int(actions[indices, 15].sum())
        for i in indices:
            dataset.add_frame({"observation.state": state[i], "action": actions[i], "task": TASK})
        dataset.save_episode()
        print(f"[convert]   {demo}: {len(state)} → {len(indices)} 프레임 "
              f"(닫힘 좌 {closed_l}/우 {closed_r} 프레임)")

# finalize()를 빼면 parquet footer 메타데이터가 안 써져서 데이터셋을 다시 열 수 없다.
dataset.finalize()
print(f"[OK] LeRobot 데이터셋: {args.root} ({len(demos)} 에피소드)")
