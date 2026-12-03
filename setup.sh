#!/usr/bin/env bash
# Reproduce the two picotron checkouts used by the experiments.
#   third_party/picotron        upstream 59714b1 + CPU fix + lab instrumentation  (original behaviour)
#   third_party/picotron-fixed  the above + all fixes                             (fixed behaviour)
# Requires: Python 3.10, torch 2.2 (CPU is enough), the packages in third_party/picotron/requirements.txt,
# plus cached HuggingFaceTB/SmolLM-360M-Instruct and roneneldan/TinyStories (see README).
set -euo pipefail
cd "$(dirname "$0")"
UPSTREAM=https://github.com/huggingface/picotron.git
BASE=59714b1
P=patches
[ -d third_party/picotron ] || git clone -q "$UPSTREAM" third_party/picotron
cd third_party/picotron
git checkout -q "$BASE"
git checkout -q -B lab/instrument "$BASE"
git am -q ../../$P/0001-*.patch ../../$P/0002-*.patch ../../$P/0003-*.patch
git worktree add -q -B lab/all-fixes ../picotron-fixed HEAD
cd ../picotron-fixed
git am -q ../../$P/0004-*.patch ../../$P/0005-*.patch ../../$P/0006-*.patch ../../$P/0007-*.patch ../../$P/0008-*.patch
echo "Ready. Link your model weights: ln -s <path>/hf_model_safetensors third_party/picotron{,-fixed}/hf_model_safetensors"
