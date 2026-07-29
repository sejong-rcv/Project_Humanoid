#!/usr/bin/env python3
"""rollout raw run 디렉토리 자동 판정. 사용: python3 check_rollout_raw.py <run_dir> <기대 성공 수>"""
import json
import sys
from pathlib import Path

MIN_TICK_RATIO = 0.8   # 기대 tick 수(재생시간×15Hz) 대비 하한


def main():
    run = Path(sys.argv[1])
    want_ok = int(sys.argv[2])
    problems = []
    meta = json.loads((run / "run_meta.json").read_text())
    if meta.get("schema") != "rollout_raw/v1":
        problems.append(f"run_meta schema={meta.get('schema')}")
    cam_names = sorted(meta["cameras"])
    eps = sorted(d for d in run.iterdir() if (d / "meta.json").exists())
    ok = []
    for d in eps:
        m = json.loads((d / "meta.json").read_text())
        if m["result"] != "success":
            continue
        ok.append(d.name)
        ticks = [json.loads(x) for x in
                 (d / "ticks.jsonl").read_text().splitlines() if x]
        if m["ticks"] != len(ticks):
            problems.append(f"{d.name}: meta.ticks({m['ticks']}) != jsonl({len(ticks)})")
        dur = ticks[-1]["t"] if ticks else 0
        if len(ticks) < dur * 15 * MIN_TICK_RATIO:
            problems.append(f"{d.name}: tick {len(ticks)}개 < 기대 {dur * 15:.0f}×{MIN_TICK_RATIO}")
        for rec in ticks:
            if any(v is None for v in rec["q_meas"]):
                problems.append(f"{d.name}: tick {rec['i']} q_meas None")
                break
            for c in cam_names:
                if not (d / "cams" / c / f"{rec['i']:06d}.jpg").exists():
                    problems.append(f"{d.name}: {c}/{rec['i']:06d}.jpg 누락")
                    break
        stale = m.get("stale", {})
        if any(v > m["ticks"] * 0.5 for v in stale.values()):
            problems.append(f"{d.name}: stale 과다 {stale}")
    if len(ok) != want_ok:
        problems.append(f"success {len(ok)}개 (기대 {want_ok}): {ok}")
    if problems:
        print("[통합 raw 검증 실패]")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print(f"[통합 raw 검증 통과] success {ok}")


if __name__ == "__main__":
    main()
