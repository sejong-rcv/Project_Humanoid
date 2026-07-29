#!/usr/bin/env bash
# =============================================================================
# cuRobo IK 백엔드 환경 세팅 (다른 머신에서 파이프라인 실행용)
#
# NVlabs/curobo 를 핀 커밋으로 클론(또는 서브모듈 사용) → 전용 venv 생성 →
# torch(cu12x)+cuRobo 설치 → umi_verifier 를 그 venv 에 editable 설치.
# 완료 후 CUROBO_PY=<CUROBO_DIR>/.venv/bin/python 을 .env 에 적으면 run_pipeline.sh 가 쓴다.
#
# 요구: NVIDIA GPU + 드라이버, CUDA 12.x 호환, python3.10+, git.
# =============================================================================
set -euo pipefail

# 이 스크립트가 검증된 cuRobo 커밋(현재 개발 환경과 동일). v0.8.0 + 13 커밋.
CUROBO_COMMIT="${CUROBO_COMMIT:-8726021}"
CUROBO_REPO="${CUROBO_REPO:-https://github.com/NVlabs/curobo}"
# cuRobo 소스 위치. 서브모듈로 넣었다면 그 경로를 지정(기본: 홈 아래 별도 클론).
CUROBO_DIR="${CUROBO_DIR:-$HOME/workspace/curobo}"
# torch 인덱스(설치된 CUDA 에 맞게). 기본 cu128(=현재 검증 환경, torch 2.11).
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

UV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[setup] cuRobo 소스 준비: $CUROBO_DIR @ $CUROBO_COMMIT"
if [[ ! -d "$CUROBO_DIR/.git" ]]; then
  git clone "$CUROBO_REPO" "$CUROBO_DIR"
fi
git -C "$CUROBO_DIR" fetch --all --tags
git -C "$CUROBO_DIR" checkout "$CUROBO_COMMIT"

echo "[setup] venv 생성: $CUROBO_DIR/.venv"
python3 -m venv "$CUROBO_DIR/.venv"
VPY="$CUROBO_DIR/.venv/bin/python"
"$VPY" -m pip install --upgrade pip wheel

echo "[setup] torch 설치 ($TORCH_INDEX)"
"$VPY" -m pip install torch --index-url "$TORCH_INDEX"

echo "[setup] cuRobo 설치(editable, warp 커널 컴파일 포함 — 수 분 소요)"
"$VPY" -m pip install -e "$CUROBO_DIR"

echo "[setup] umi_verifier 를 cuRobo venv 에 editable 설치(서버가 import 하려면 필요)"
"$VPY" -m pip install -e "$UV"

echo ""
echo "[setup] 완료. 다음을 $UV/.env 에 추가하세요:"
echo "    CUROBO_PY=$VPY"
echo ""
echo "[setup] 확인: cuRobo import 테스트"
"$VPY" -c "import curobo, umi_verifier; print('  curobo + umi_verifier OK')"
