#!/usr/bin/env bash
# 고아 CloudXR 런타임 정리: teleop 비정상 종료 후 "CloudXR runtime failed to start within 30s.
# Process exited with code 0" 에러가 나면 이 스크립트를 실행하고 teleop을 재시작한다.
set -u
PIDS=$(pgrep -f "isaacteleop.cloudxr.runtime" || true)
if [ -n "$PIDS" ]; then
    echo "고아 CloudXR 런타임 종료: $PIDS"
    kill $PIDS 2>/dev/null; sleep 2
    kill -9 $(pgrep -f "isaacteleop.cloudxr.runtime") 2>/dev/null || true
else
    echo "실행 중인 CloudXR 런타임 없음"
fi
rm -f ~/.cloudxr/run/cloudxr.pid ~/.cloudxr/run/runtime_started ~/.cloudxr/run/ipc_cloudxr
echo "정리 완료 — teleop을 다시 실행하세요"
