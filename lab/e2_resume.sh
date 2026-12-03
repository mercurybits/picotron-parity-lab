#!/usr/bin/env bash
# E2: checkpoint / resume. For each code version: a continuous 20-step run, a 10-step run that saves a
# checkpoint, and a run that resumes from that checkpoint to step 20.
#   orig  = upstream behaviour (third_party/picotron, lab/instrument)
#   fixed = with the resume fix (third_party/picotron-fixed, lab/all-fixes)
set -u
cd "$(dirname "$0")/.."
run() { python3 lab/run.py "$@" || echo "FAILED: $*"; }
for V in orig fixed; do
  if [ "$V" = orig ]; then P=third_party/picotron; else P=third_party/picotron-fixed; fi
  # Single process
  run --name e2_${V}_1p_cont    --ga 4 --steps 20 --picotron $P
  run --name e2_${V}_1p_first10 --ga 4 --steps 10 --save_every 10 --keep_ckpt --picotron $P
  run --name e2_${V}_1p_resume  --ga 4 --steps 20 --load results/runs/e2_${V}_1p_first10/ckpt/10 --picotron $P
  # 3D parallel: DP=2 x TP=2 x PP=2
  run --name e2_${V}_3d_cont    --dp 2 --tp 2 --pp 2 --ga 2 --steps 20 --picotron $P
  run --name e2_${V}_3d_first10 --dp 2 --tp 2 --pp 2 --ga 2 --steps 10 --save_every 10 --keep_ckpt --picotron $P
  run --name e2_${V}_3d_resume  --dp 2 --tp 2 --pp 2 --ga 2 --steps 20 --load results/runs/e2_${V}_3d_first10/ckpt/10 --picotron $P
done
