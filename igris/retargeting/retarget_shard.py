"""Process one shard of a subset, single-process.

Replaces the mp.Pool inside smplx_to_robot_dataset.py. That pool reliably wedged
at the tail of every subset: the last one or two tasks never returned, every
worker sat in futex_wait at 0% CPU, and starmap never finished. Sharding into
independent OS processes removes the pool entirely, so one bad clip can only cost
its own shard, never the whole run.

Reuses process_file() from the upstream script so the .pkl output is identical.
A clip counts as pending until its .pkl exists AND unpickles; a shard that dies
mid-write therefore leaves nothing a later pass will skip.
"""
import argparse
import functools
import os
import pickle
import sys
from pathlib import Path

from natsort import natsorted

GMR = Path(__file__).resolve().parent / "GMR"
sys.path.insert(0, str(GMR / "scripts"))

import smplx_to_robot_dataset as s2r  # noqa: E402

SMPLX_FOLDER = GMR / "assets" / "body_models"
HARD = GMR / "assets" / "hard_motions"
EXCLUDE = ["BMLrub", "EKUT", "crawl", "_lie", "upstairs", "downstairs"]


def hard_motions():
    names = []
    for p in (HARD / "0.txt", HARD / "1.txt"):
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if "Motion:" in line:
                names.append(line.split(":")[1].strip().split(",")[0].strip().split(".")[0])
    return set(names)


def usable(path):
    try:
        with open(path, "rb") as f:
            return isinstance(pickle.load(f), dict)
    except Exception:
        return False


def needs_work(t):
    """존재하지 않거나, 잘려서 못 읽는 산출물이면 다시 만들어야 한다."""
    if not os.path.exists(t):
        return True
    if usable(t):
        return False
    os.remove(t)
    return True


def all_clips(src, tgt):
    """대상 clip 전체를 결정적 순서로 나열한다.

    산출물 존재 여부와 무관하게 만드는 것이 핵심이다. 샤드는 이 목록을 stripe 로
    나눠 갖는데, 목록이 시작 시점에 따라 달라지면 늦게 뜬 샤드가 다른 stripe 를
    집어 첫 패스에서 일부 clip 이 아무에게도 배정되지 않는다.
    """
    skip = hard_motions()
    out = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames.sort()
        for fn in natsorted(filenames):
            if fn.endswith("_stagei.npz") or not fn.endswith(".npz"):
                continue
            name = fn.split(".")[0]
            if name in skip or any(c in name for c in EXCLUDE):
                continue
            s = os.path.join(dirpath, fn)
            out.append((s, s.replace(str(src), str(tgt)).replace(".npz", ".pkl")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--src_folder", required=True)
    ap.add_argument("--tgt_folder", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--restarts", type=int, default=0, help="첫 프레임 IK 무작위 재시작 수 (G1 은 16)")
    ap.add_argument("--count_only", action="store_true", help="남은 clip 수만 출력하고 종료")
    a = ap.parse_args()

    clips = all_clips(a.src_folder, a.tgt_folder)
    if a.count_only:
        n = sum(1 for _, t in clips if needs_work(t))
        print(f"PENDING {n}")   # GMR import 배너가 stdout 에 섞이므로 마커 필요
        return

    if a.restarts:
        # process_file 은 retarget_frames 를 모듈 전역 이름으로 부르므로, 여기서 갈아끼우면
        # 그대로 전달된다. GMR/ 은 vendored 트리라 손대지 않는다.
        s2r.retarget_frames = functools.partial(s2r.retarget_frames, first_frame_restarts=a.restarts)

    mine = [(s, t) for s, t in clips[a.shard :: a.nshards] if needs_work(t)]
    for s, t in mine:
        try:
            s2r.process_file(s, t, a.robot, SMPLX_FOLDER, a.tgt_folder, len(mine), False)
        except Exception as e:  # one bad clip must not take out the shard
            print(f"[shard {a.shard}] FAILED {s}: {type(e).__name__}: {e}", flush=True)
            continue
        if os.path.exists(t) and not usable(t):
            os.remove(t)
            print(f"[shard {a.shard}] CORRUPT (removed) {t}", flush=True)
    print(f"[shard {a.shard}] done {len(mine)} clips", flush=True)


if __name__ == "__main__":
    main()
