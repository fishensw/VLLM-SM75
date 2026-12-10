#!/bin/bash
# Build vllm-sm75:qwen4-v039 from a vLLM 0.35 nightly base (SM75 / Turing only).
# Chain: v035 (FlashQLA SM75 + Firefly) -> v036 -> v037 (HiSparse resolve kernel)
#        -> v039 (QSA SM75 Tensor Core kernels + TP-sharded indexer + compact HiSparse staging)
set -euo pipefail
cd "$(dirname "$0")/build"

BASE="${BASE:-vllm/vllm-openai:nightly-x86_64}"
MAX_JOBS="${MAX_JOBS:-4}"

docker build --build-arg BASE="$BASE" --build-arg MAX_JOBS="$MAX_JOBS" \
  -t vllm-sm75:qwen4-v035 -f Dockerfile.v035 .
docker build -t vllm-sm75:qwen4-v036 -f Dockerfile.v036 .
docker build -t vllm-sm75:qwen4-v037 -f Dockerfile.v037 .
docker build -t vllm-sm75:qwen4-v039 -f Dockerfile.v039 .

docker image inspect vllm-sm75:qwen4-v039 --format 'Built vllm-sm75:qwen4-v039 {{.Id}}'
