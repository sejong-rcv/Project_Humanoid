#!/usr/bin/env bash
# =============================================================================
# UMI EE 데이터셋 → joint trajectory 변환 → 시뮬 재생(옵션: mp4 녹화) 파이프라인
#
#   1) HF 데이터셋 다운로드(parquet+meta)   2) v3 packed → 파이프라인 포맷 변환
#   3) cuRobo IK 서버 기동(fresh)           4) EE pose → q14 joint trajectory JSON
#   5) Isaac 재생 (헤드리스 녹화 또는 GUI 인터랙티브)
#
# 파라미터는 아래 블록에서 직접 고치거나 환경변수로 덮어쓴다:
#   DATASET_REPO=rcvsungmincho/xxx NAME=xxx CONFIG=config/umi_15hz.yaml ./run_pipeline.sh
# =============================================================================
set -euo pipefail

# ── 사용자 수정 파라미터 ─────────────────────────────────────────────────────
DATASET_REPO="${DATASET_REPO:-rcvsungmincho/15hz_complete}"  # HF dataset repo id
NAME="${NAME:-15hz_complete}"                                # 출력 폴더/에피소드 이름
CONFIG="${CONFIG:-config/umi_15hz.yaml}"                     # umi_verifier config(fps·scene·robot). $UV 기준 상대경로 허용
RECORD="${RECORD:-1}"                                        # 1=헤드리스 mp4 녹화, 0=GUI 인터랙티브(화살표)
RETARGET="${RETARGET:-0}"                                    # 1=config 의 retarget.hand_gap_delta_m 적용
AUTO="${AUTO:-1}"                                            # 녹화 모드에서 앞 N개 재생
FORCE="${FORCE:-0}"                                          # 1=다운로드·변환 캐시 무시하고 재수행

# ── 경로/바이너리 (환경에 맞게 — .env 또는 환경변수로 덮어쓰기 권장) ──────────
# UV 는 이 스크립트 위치(umi_verifier 루트)에서 자동 유도 → clone 위치 무관하게 동작.
UV="${UV:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
# ISAAC_PY·CUROBO_PY 는 머신마다 다르다 → $UV/.env 에 실제 경로를 넣어두면 아래에서 읽는다.
[[ -f "$UV/.env" ]] && set -a && . "$UV/.env" && set +a
ISAAC_PY="${ISAAC_PY:-$HOME/isaacsim/python.sh}"             # pyarrow·Isaac 보유 파이썬
CUROBO_PY="${CUROBO_PY:-$HOME/workspace/curobo/.venv/bin/python}"  # cuRobo 서버용 파이썬
IK_ADDR="${IK_ADDR:-tcp://127.0.0.1:5560}"                  # cuRobo 서버 ZMQ 주소(ping 확인용)
# ─────────────────────────────────────────────────────────────────────────────

# 실행 바이너리 존재 확인(다른 머신에서 첫 실행 시 친절한 에러)
[[ -x "$ISAAC_PY" ]]  || { echo "[ERR] Isaac python 없음: $ISAAC_PY  ($UV/.env 의 ISAAC_PY 설정 or Isaac Sim 설치)" >&2; exit 1; }
[[ -x "$CUROBO_PY" ]] || { echo "[ERR] cuRobo python 없음: $CUROBO_PY ($UV/.env 의 CUROBO_PY 설정 or setup_curobo.sh 실행)" >&2; exit 1; }

# CONFIG 를 절대경로로 정규화(load_config 는 CWD 기준 상대경로라 실행 위치에 흔들리지 않게).
[[ "$CONFIG" = /* ]] || CONFIG="$UV/$CONFIG"
[[ -f "$CONFIG" ]] || { echo "[ERR] config 없음: $CONFIG" >&2; exit 1; }

SRC="$UV/log/datasets/${NAME}_src"       # 다운로드 원본(v3 packed)
DS="$UV/log/datasets/${NAME}"            # 변환본(LeRobotDatasetSource 포맷)
OUT="$UV/log/convert_${NAME}"            # traj JSON + 서버로그 + 영상
TRAJ="$OUT/traj"
SERVER_LOG="$OUT/curobo_server.log"
mkdir -p "$OUT"

SERVER_PID=""
cleanup() {   # 스크립트 종료 시 우리가 띄운 cuRobo 서버 정리
  [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

log() { echo "[pipeline] $*"; }

# ── 1) 다운로드 ──────────────────────────────────────────────────────────────
if [[ "$FORCE" = 1 || ! -s "$SRC/data/chunk-000/file-000.parquet" ]]; then
  log "1/5 다운로드: $DATASET_REPO"
  mkdir -p "$SRC/meta" "$SRC/data/chunk-000"
  B="https://huggingface.co/datasets/${DATASET_REPO}/resolve/main"
  curl -fsSL "$B/meta/info.json" -o "$SRC/meta/info.json"
  curl -fsSL "$B/data/chunk-000/file-000.parquet" -o "$SRC/data/chunk-000/file-000.parquet"
  python3 -c "import json;d=json.load(open('$SRC/meta/info.json'));print('  episodes',d['total_episodes'],'frames',d['total_frames'],'fps',d['fps'])"
else
  log "1/5 다운로드 건너뜀(캐시 있음, FORCE=1 로 재수행)"
fi

# ── 2) v3 packed 변환 ────────────────────────────────────────────────────────
if [[ "$FORCE" = 1 || ! -s "$DS/data/chunk-000/episode_000000.parquet" ]]; then
  log "2/5 v3 packed 변환 → $DS"
  PYTHONPATH="$UV" "$ISAAC_PY" -m umi_verifier.cli.convert_v3_packed "$SRC" "$DS"
else
  log "2/5 변환 건너뜀(캐시 있음)"
fi

# ── 3) cuRobo IK 서버(fresh) ────────────────────────────────────────────────
log "3/5 cuRobo 서버 기동(fresh, config=$(basename "$CONFIG"))"
pkill -f "umi_verifier.ik.curobo_server" 2>/dev/null || true   # 기존 서버 정리(fresh 결정성)
sleep 1
( cd "$UV" && PYTHONPATH="$UV" "$CUROBO_PY" -m umi_verifier.ik.curobo_server --config "$CONFIG" ) \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
# "listening on" 뜰 때까지 대기(최대 180s)
for _ in $(seq 1 90); do
  grep -q "listening on" "$SERVER_LOG" 2>/dev/null && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[ERR] 서버 조기 종료 — 로그:"; tail -20 "$SERVER_LOG"; exit 1; }
  sleep 2
done
grep -q "listening on" "$SERVER_LOG" || { echo "[ERR] 서버 준비 타임아웃 — 로그:"; tail -20 "$SERVER_LOG"; exit 1; }
log "    서버 준비됨 ($IK_ADDR)"

# ── 4) EE pose → q14 joint trajectory JSON ──────────────────────────────────
log "4/5 IK 변환 → $TRAJ"
RETARG_FLAG=()
[[ "$RETARGET" = 1 ]] && RETARG_FLAG=(--retarget)
PYTHONPATH="$UV" "$ISAAC_PY" -m umi_verifier.cli.convert_to_traj \
  --dataset "$DS" --out "$TRAJ" --config "$CONFIG" "${RETARG_FLAG[@]}"

# 서버는 재생 단계에 불필요 — 정리
kill "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""

# ── 5) Isaac 재생 ────────────────────────────────────────────────────────────
if [[ "$RECORD" = 1 ]]; then
  log "5/5 재생 녹화(헤드리스, auto=$AUTO)"
  PYTHONPATH="$UV" "$ISAAC_PY" -m umi_verifier.cli.replay_player \
    --traj-dir "$TRAJ" --dataset "$DS" --config "$CONFIG" \
    --auto "$AUTO" --headless --record
  echo ""
  log "완료. mp4:"
  find "$TRAJ/video/episodes" -name "*.mp4" -printf "  %p\n" 2>/dev/null || true
else
  log "5/5 GUI 인터랙티브 재생 (→ 다음 | ← 이전 | Enter 다시 | q 종료)"
  PYTHONPATH="$UV" "$ISAAC_PY" -m umi_verifier.cli.replay_player \
    --traj-dir "$TRAJ" --dataset "$DS" --config "$CONFIG"
fi
