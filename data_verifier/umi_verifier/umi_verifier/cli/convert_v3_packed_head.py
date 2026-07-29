"""LeRobot v3 packed-EE+head 데이터셋 → lift 파이프라인용 변환 (add-on, convert_v3_packed 무수정).

입력: v3 data/chunk-*/file-*.parquet, 컬럼 `action`(23f: L[x,y,z,qx,qy,qz,qw,grip](8) +
      R[동일](8) + head[x,y,z,qx,qy,qz,qw](7)) — 기준 데이터셋 rcvsungmincho/vr_with_head_v5.
출력: convert_v3_packed 와 동일 형식 + head_pose(7f [x,y,z,qw,qx,qy,qz]) 컬럼.
주의: 쿼터니언 재배열 xyzw(입력) → wxyz(파이프라인 Pose 규약). head 는 gripper 슬롯이 없다.

사용: ~/isaacsim/python.sh -m umi_verifier.cli.convert_v3_packed_head <v3_dir> <out_dir> [--field action|observation.state]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _pose7(P):  # [x,y,z,qx,qy,qz,qw,...] → [x,y,z,qw,qx,qy,qz], 쿼터니언 정규화
    q = P[:, [6, 3, 4, 5]]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.concatenate([P[:, :3], q], axis=1)


def convert(src: Path, out: Path, field: str = "action") -> list:
    fps = json.loads((src / "meta" / "info.json").read_text())["fps"]
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta" / "info.json").write_text(json.dumps({"fps": fps}))
    written = []
    for f in sorted(glob.glob(str(src / "data" / "chunk-*" / "*.parquet"))):
        tbl = pq.read_table(f)
        a = np.array(tbl[field].to_pylist(), dtype=np.float64)      # (N,23)
        ts = np.array(tbl["timestamp"].to_pylist(), dtype=np.float64)
        eps = np.array(tbl["episode_index"].to_pylist())
        assert a.shape[1] == 23, f"{f}: action 23f(EE 16 + head 7) 기대, got {a.shape}"
        for e in sorted(set(eps.tolist())):
            m = eps == e
            L, R, H = a[m, 0:8], a[m, 8:16], a[m, 16:23]
            l7, r7, h7 = _pose7(L), _pose7(R), _pose7(H)
            t = ts[m] - ts[m][0]
            outtbl = pa.table({
                "timestamp": t,
                "left_ee_pose": list(l7), "right_ee_pose": list(r7),
                "left_gripper": L[:, 7], "right_gripper": R[:, 7],
                "head_pose": list(h7),
            })
            dst = out / "data" / "chunk-000" / f"episode_{int(e):06d}.parquet"
            pq.write_table(outtbl, dst)
            written.append(dst)
            print(f"ep{e}: {int(m.sum())}f {t[-1]:.1f}s "
                  f"| head_z [{h7[:, 2].min():.3f},{h7[:, 2].max():.3f}] "
                  f"| Lz [{l7[:, 2].min():.3f},{l7[:, 2].max():.3f}] "
                  f"| NaN {int(np.isnan(a[m]).sum())} → {dst.name}")
    return written


def main():
    argv = sys.argv[1:]
    src, out = Path(argv[0]), Path(argv[1])
    field = argv[3] if len(argv) > 3 and argv[2] == "--field" else "action"
    convert(src, out, field)


if __name__ == "__main__":
    main()
