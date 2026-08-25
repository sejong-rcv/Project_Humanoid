"""S0 페어 코퍼스: AMASS clip 선정 → npz 심링크 → IGRIS-C(pelvis)·G1 리타게팅 → 정합 검사 → phi/pairs.json.

    conda run -n gmr python tools/pair_corpus.py --n 60 --nshards 6        # 전체
    conda run -n gmr python tools/pair_corpus.py --skip_retarget            # 검사·pairs.json 만
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import motion_common as mc  # noqa: E402
from phi_fit import path_len_xy  # noqa: E402

ROOT = mc.ROOT
AMASS, SEG, OLD, PHI = ROOT / "AMASS_dataset", ROOT / "qc" / "segments.jsonl", ROOT / "retargeted", ROOT / "phi"
SUBSETS, KEYWORDS = ("CMU", "ACCAD"), ("walk", "turn", "run")
ROBOTS = {"igris": ("robros_igris_c_v2_pelvis", 0), "g1": ("g1_29dof_with_hand", 16)}


def select(n, per_folder=12):
    # CMU 파일명은 숫자(05/05_03)라 KEYWORDS 에 걸리지 않는다 → 후보는 ACCAD 82개/폴더 8개뿐.
    # per_folder=4 면 상한이 28개라 60개를 못 채운다.
    cands = []
    for line in open(SEG):
        p = json.loads(line)["path"]                      # 예: ACCAD/Female1Walking_c3d/B10_-_walk_turn_left_(45)_stageii.pkl
        if p.split("/")[0] not in SUBSETS or not any(k in p.lower() for k in KEYWORDS):
            continue
        old = OLD / p
        if not old.exists() or not (AMASS / p.replace(".pkl", ".npz")).exists():
            continue
        d = pickle.load(open(old, "rb"))
        L, T = path_len_xy(d["root_pos"]), len(d["root_pos"])
        if L >= 1.0 and T >= 100:
            cands.append((L, p))
    cands.sort(reverse=True)
    out, count = [], {}
    for L, p in cands:
        folder = p.rsplit("/", 1)[0]
        if count.get(folder, 0) >= per_folder:
            continue
        count[folder] = count.get(folder, 0) + 1
        out.append(p)
        if len(out) == n:
            break
    return sorted(out)


def link(clips):
    for p in clips:
        src = AMASS / p.replace(".pkl", ".npz")
        dst = PHI / "src" / p.replace(".pkl", ".npz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(src, dst)


def run_shards(key, nshards, passes=3):
    robot, restarts = ROBOTS[key]
    tgt = PHI / key
    for _ in range(passes):
        procs = [subprocess.Popen([sys.executable, str(ROOT / "retarget_shard.py"), "--robot", robot,
                                   "--src_folder", str(PHI / "src"), "--tgt_folder", str(tgt),
                                   "--shard", str(i), "--nshards", str(nshards), "--restarts", str(restarts)],
                                  env={**os.environ, "OMP_NUM_THREADS": "1", "GMR_MEM_THRESHOLD_GB": "8"}) for i in range(nshards)]
        for pr in procs:
            pr.wait()
        pending = subprocess.run([sys.executable, str(ROOT / "retarget_shard.py"), "--robot", robot, "--src_folder",
                                  str(PHI / "src"), "--tgt_folder", str(tgt), "--count_only"],
                                 capture_output=True, text=True).stdout
        if "PENDING 0" in pending:
            return
    raise SystemExit(f"{key}: 리타게팅 미완 — {pending.strip().splitlines()[-1]}")


def verify(clips):
    pairs, excluded = [], []
    for p in clips:
        pi, pg = PHI / "igris" / p, PHI / "g1" / p
        why = None
        if not (pi.exists() and pg.exists()):
            why = "missing"
        else:
            di, dg = pickle.load(open(pi, "rb")), pickle.load(open(pg, "rb"))
            if len(di["root_pos"]) != len(dg["root_pos"]):
                why = f"frames {len(di['root_pos'])} vs {len(dg['root_pos'])}"
            elif abs(float(di["fps"]) - float(dg["fps"])) > 1e-6:      # AMASS 경로는 ≈29.9 (50 아님); 양쪽 일치만 요구
                why = f"fps {di['fps']} vs {dg['fps']}"
            elif di["dof_pos"].shape[1] != 29 or dg["dof_pos"].shape[1] != 43:
                why = f"dof {di['dof_pos'].shape[1]}/{dg['dof_pos'].shape[1]}"
            else:
                jump = max(np.linalg.norm(np.diff(np.asarray(d["root_pos"]), axis=0), axis=1).max() for d in (di, dg))
                if jump > 0.2:
                    why = f"root jump {jump:.2f} m"
        (excluded if why else pairs).append({"name": p[:-4], "igris": str(pi), "g1": str(pg), **({"why": why} if why else {})})
    return pairs, excluded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--nshards", type=int, default=6)
    ap.add_argument("--per_folder", type=int, default=12, help="폴더당 상한 (--n 을 올릴 때 같이 올려야 한다)")
    ap.add_argument("--skip_retarget", action="store_true")
    a = ap.parse_args()
    PHI.mkdir(exist_ok=True)
    lst = PHI / "pair_clips.txt"
    clips = lst.read_text().split() if lst.exists() else select(a.n, a.per_folder)
    lst.write_text("\n".join(clips) + "\n")
    link(clips)
    if not a.skip_retarget:
        for key in ("igris", "g1"):
            run_shards(key, a.nshards)
    pairs, excluded = verify(clips)
    (PHI / "pairs.json").write_text(json.dumps({"pairs": pairs, "excluded": excluded}, indent=1))
    print(f"pairs {len(pairs)}  excluded {len(excluded)}  ->  {PHI / 'pairs.json'}")
    for e in excluded:
        print("  excluded", e["name"], e["why"])


if __name__ == "__main__":
    main()
