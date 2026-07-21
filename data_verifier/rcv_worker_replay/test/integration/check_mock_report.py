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
