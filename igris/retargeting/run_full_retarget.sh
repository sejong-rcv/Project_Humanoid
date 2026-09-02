#!/usr/bin/env bash
# Retarget the full AMASS dataset onto IGRIS-C.
#
# Robot: robros_igris_c_v2_pelvis — pelvis-rooted IGRIS-C + RCV hand (tools/build_pelvis_model.py, 2026-08-25).
# (이전: robros_igris_c_v2 — the torso-rooted articulation the motion-tracking
# student policy trains and deploys on. Regenerate its MJCF with
# tools/sync_mjcf_from_isaaclab.py; do not hand-edit it.
#
# Parallelism: N independent single-process shards per subset, not mp.Pool.
# The upstream pool wedged at the tail of every subset (last 1-2 tasks never
# returned, all workers in futex_wait at 0% CPU) and a clip dies in the IK path
# every so often, which a pool cannot survive. With shards a crash costs only
# that shard's remaining clips.
#
# Resumable: a clip is pending until its .pkl exists and unpickles, so passes
# repeat until nothing is left. A pass that adds nothing while clips remain is
# reported as stuck rather than silently accepted.
set -u

ROOT=/home/rcv/workspace/Project_Humanoid/igris/retargeting
SRC="$ROOT/AMASS_dataset"
OUT="$ROOT/retargeted_pelvis"     # torso 모델 산출물(retargeted/)과 섞이지 않게 분리
LOG="$OUT/run.log"
ROBOT=robros_igris_c_v2_pelvis

SHARDS=26            # ~80% of 32 cores
MAX_PASSES=8         # extra passes mop up clips lost to shard crashes
STALL_LIMIT=3        # 크래시는 산발적이라, 무진전 패스가 연속 이만큼일 때만 포기한다
MIN_FREE_GB=25
STAGGER=0.3          # 26 cold interpreters importing at once race and segfault

# One BLAS thread per shard (default pools oversubscribe: 13m11s CPU -> 3m28s).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# FK on CPU: same wall time as cuda:0 (6% of the work) without 26 CUDA contexts.
export GMR_FK_DEVICE=cpu
# Chunked SMPL-X keeps a shard near 0.8 GB even on the longest clip (was 12 GB).
export GMR_SMPLX_CHUNK=512
export GMR_MEM_THRESHOLD_GB=8

# BMLrub and EKUT are dropped by the exclusion filter in retarget_shard.py, so
# they are not listed here; iterating them would only log empty subsets.
# 재개 시 환경변수로 덮어쓸 수 있다: SUBSETS="ACCAD GRAB ..." ./run_full_retarget.sh
SUBSETS=${SUBSETS:-"SSM HumanEva PosePrior TotalCapture SFU MoSh CNRS Transitions DFaust SOMA HDM05 DanceDB EyesJapanDataset ACCAD GRAB BMLmovi CMU WEIZMANN KIT"}

# 남은 clip 수를 센다. count_only 프로세스 자체가 import 경합으로 죽을 수 있으므로
# 재시도하고, 끝내 못 세면 빈 문자열을 돌려준다 (호출부는 이를 "완료"로 취급하지 않는다).
count_left() {
  local sub=$1 tgt=$2 n
  for _ in 1 2 3; do
    n=$(python "$ROOT/retarget_shard.py" --robot "$ROBOT" \
          --src_folder "$SRC/$sub" --tgt_folder "$tgt" --count_only 2>/dev/null \
          | sed -n "s/^PENDING //p" | tail -1)
    case "$n" in ''|*[!0-9]*) ;; *) echo "$n"; return 0 ;; esac
  done
  echo ""
}

mkdir -p "$OUT/errlog"
echo "=== full AMASS retarget started $(date -Is)  robot=$ROBOT shards=$SHARDS ===" | tee -a "$LOG"

for SUB in $SUBSETS; do
  [ -d "$SRC/$SUB" ] || { echo "skip missing subset $SUB" | tee -a "$LOG"; continue; }
  TGT="$OUT/$SUB"
  ERR="$OUT/errlog/${SUB}.log"

  FREE=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc '0-9')
  [ "$FREE" -lt "$MIN_FREE_GB" ] && { echo "ABORT: only ${FREE}GB free" | tee -a "$LOG"; exit 1; }

  T0=$(date +%s)
  stalls=0
  for pass in $(seq 1 $MAX_PASSES); do
    before=$(find "$TGT" -name '*.pkl' 2>/dev/null | wc -l)
    for s in $(seq 0 $((SHARDS-1))); do
      # stdout carries per-clip failures; it must not go to /dev/null.
      # ~3% of cold starts die in the import path (SIGSEGV / SIGFPE, or a bogus
      # TypeError out of re/scipy) when 26 interpreters import at once. Retrying
      # the shard is idempotent -- it re-checks what is already on disk -- and is
      # far cheaper than losing a whole pass to one dead shard.
      ( for attempt in 1 2 3; do
          python "$ROOT/retarget_shard.py" --robot "$ROBOT" \
            --src_folder "$SRC/$SUB" --tgt_folder "$TGT" \
            --shard "$s" --nshards "$SHARDS" >>"$ERR" 2>&1 && break
          echo "  shard $s attempt $attempt died, retrying" >>"$ERR"
        done ) &
      sleep "$STAGGER"
    done
    wait
    after=$(find "$TGT" -name '*.pkl' 2>/dev/null | wc -l)
    if [ "$after" -ne "$before" ]; then stalls=0; continue; fi
    LEFT=$(count_left "$SUB" "$TGT")
    [ -n "$LEFT" ] && [ "$LEFT" -eq 0 ] && break
    stalls=$((stalls+1))
    [ "$stalls" -lt "$STALL_LIMIT" ] && continue
    echo "  STUCK: $SUB stalled $stalls passes with ${LEFT:-unknown} clips left (see $ERR)" | tee -a "$LOG"
    break
  done
  T1=$(date +%s)

  LEFT=$(count_left "$SUB" "$TGT")
  N=$(find "$TGT" -name '*.pkl' 2>/dev/null | wc -l)
  SZ=$(du -sh "$TGT" 2>/dev/null | cut -f1)
  echo "[$(date -Is)] $SUB pkl=$N left=${LEFT:-?} size=${SZ:-0} passes=$pass elapsed=$((T1-T0))s free=${FREE}GB" | tee -a "$LOG"
done

TOT=$(find "$OUT" -name '*.pkl' 2>/dev/null | wc -l)
echo "=== TOTAL: $TOT pkl, $(du -sh "$OUT" 2>/dev/null | cut -f1) ===" | tee -a "$LOG"
echo "=== all done $(date -Is) ===" | tee -a "$LOG"
