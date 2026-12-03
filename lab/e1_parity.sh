#!/usr/bin/env bash
# E1: numerical parity of picotron parallel strategies against a single-process baseline.
# Every config sees the same 4 samples per optimizer step (global batch = 4 x 128 tokens), 20 steps.
#   bash lab/e1_parity.sh up   # upstream behaviour (CPU fix + lab logging only)
#   bash lab/e1_parity.sh fx   # TP-init, CP-grad-sync and resume fixes, plus layout-independent init seeding
#   bash lab/e1_parity.sh tpfix  # TP-init fix alone (fixed code, no extra seeding)
set -u
cd "$(dirname "$0")/.."
V=${1:?variant up|fx|tpfix}
case "$V" in
  up)    EXTRA=(--picotron third_party/picotron) ;;
  fx)    EXTRA=(--picotron third_party/picotron-fixed --invariant_init 42) ;;
  tpfix) EXTRA=(--picotron third_party/picotron-fixed) ;;
  *) echo "unknown variant $V"; exit 2 ;;
esac
run() { local n=$1; shift; python3 lab/run.py --name "${V}_$n" "${EXTRA[@]}" "$@" || echo "FAILED: ${V}_$n"; }

if [ "$V" = tpfix ]; then
  run base --ga 4
  run tp2  --tp 2 --ga 4
  run tp4  --tp 4 --ga 4
  exit 0
fi

run base            --ga 4
run base_repeat     --ga 4
run dp2             --dp 2 --ga 2
run dp4             --dp 4 --ga 1
run tp2             --tp 2 --ga 4
run tp4             --tp 4 --ga 4
run pp2_afab        --pp 2 --pp_engine afab --ga 4
run pp2_1f1b        --pp 2 --pp_engine 1f1b --ga 4
run pp4_1f1b        --pp 4 --pp_engine 1f1b --ga 4
run cp2             --cp 2 --ga 4
run dp2_tp2_pp2     --dp 2 --tp 2 --pp 2 --ga 2
run tp2_pp2_cp2     --tp 2 --pp 2 --cp 2 --ga 4
if [ "$V" = up ]; then
  # Controls: what a "real" difference looks like
  run ctrl_mbs4       --mbs 4 --ga 1
  run ctrl_rope_bf16  --ga 4 --rope_dtype bfloat16
  run ctrl_lr_1pct    --ga 4 --lr 3.03e-4
fi
