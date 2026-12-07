#!/usr/bin/env bash
# =============================================================================
#  vLLM 0.33.0 + FlashStates + SM75 (Turing / 4x Tesla T10 16GB) launch script
#
#  Verified on 4x Tesla T10 16GB (TP4, FP8 target, 262K max context,
#  249,999-token long-context inference verified):
#    - Structured output : 128.7 tok/s (MTP-5 acceptance rate 98.8%)
#    - Free-form writing :  50.2 tok/s (MTP-5 acceptance rate 25.2%)
#    - 262K prompt prefill: 2,942 tok/s
#
#  Usage:
#    export VLLM_API_KEY='replace-with-your-api-key'
#    export MODEL_ROOT=/srv/models
#    export MODEL=/models/Qwen3.8-27B-FP8
#    export VLLM_SM75_CACHE_ROOT=/srv/vllm-sm75/cache
#    bash docker/run-flashstates.sh [start|stop|restart|status|logs] [-- extra vllm args...]
# =============================================================================
set -euo pipefail

ACTION="${1:-start}"
case "$ACTION" in
  start|stop|restart|status|logs)
    if [[ $# -gt 0 ]]; then
      shift
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs} [extra vllm args...]" >&2
    exit 2
    ;;
esac

CONTAINER_NAME="${CONTAINER_NAME:-vllm-sm75-fs}"
IMAGE="${IMAGE:-vllm-sm75:v0.33.0-flashstates-sm75}"
PORT="${PORT:-8000}"

case "$ACTION" in
  stop)
    if docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1; then
      echo "Stopped $CONTAINER_NAME"
    else
      echo "Container $CONTAINER_NAME is not running"
    fi
    exit 0
    ;;
  status)
    docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format 'Status: {{.Status}}'
    curl -s -m 5 -o /dev/null -w 'Health HTTP: %{http_code}\n' "http://127.0.0.1:${PORT}/health" || true
    if command -v free >/dev/null 2>&1; then
      free -m | awk 'NR==2{printf "Host RAM: %d MB available / %d MB total\n", $7, $2}'
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=index,memory.used,temperature.gpu --format=csv,noheader | sed 's/^/GPU /'
    fi
    exit 0
    ;;
  logs)
    exec docker logs -f --tail 100 "$CONTAINER_NAME"
    ;;
  restart)
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    ;;
  start)
    ;;
esac

: "${VLLM_API_KEY:?Set VLLM_API_KEY to your own API key}"
CACHE_ROOT="${VLLM_SM75_CACHE_ROOT:?Set VLLM_SM75_CACHE_ROOT to an absolute host cache directory}"
[[ "$CACHE_ROOT" == /* ]] || { echo 'VLLM_SM75_CACHE_ROOT must be an absolute path' >&2; exit 2; }
MODEL_CACHE_ROOT="${VLLM_SM75_MODEL_CACHE_ROOT:-$CACHE_ROOT/models}"
[[ "$MODEL_CACHE_ROOT" == /* ]] || { echo 'VLLM_SM75_MODEL_CACHE_ROOT must be an absolute path' >&2; exit 2; }

MODEL="${MODEL:-/models/Qwen3.8-27B-FP8}"
SERVE_NAME="${SERVED_MODEL_NAME:-VLLM-Qwen3.8-27B}"

mkdir -p \
  "$MODEL_CACHE_ROOT" \
  "$CACHE_ROOT/fp8/vllm" \
  "$CACHE_ROOT/shared/flashinfer" \
  "$CACHE_ROOT/fp8/triton" \
  "$CACHE_ROOT/shared/torch_extensions"

mounts=(
  --volume "$MODEL_CACHE_ROOT:/root/.cache/huggingface"
  --volume "$MODEL_CACHE_ROOT:/root/.cache/modelscope"
  --volume "$CACHE_ROOT/shared/torch_extensions:/root/.cache/torch_extensions"
  --volume "$CACHE_ROOT/shared/flashinfer:/root/.cache/flashinfer"
  --volume "$CACHE_ROOT/fp8/triton:/root/.triton/cache"
  --volume "$CACHE_ROOT/fp8/vllm:/root/.cache/vllm"
)

if [[ -n "${MODEL_ROOT:-}" ]]; then
  [[ "$MODEL_ROOT" == /* && -d "$MODEL_ROOT" ]] || {
    echo 'MODEL_ROOT must be an existing absolute directory' >&2
    exit 2
  }
  mounts+=(--volume "$MODEL_ROOT:/models:ro")
fi

# Pre-flight memory check (skip on non-Linux or in unit tests with SKIP_MEM_CHECK=1)
MIN_MEM_AVAIL_MB="${MIN_MEM_AVAIL_MB:-6000}"
if [[ "${SKIP_MEM_CHECK:-0}" != "1" && -r /proc/meminfo ]]; then
  mem_avail="$(awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo)"
  if [[ -n "$mem_avail" && "$mem_avail" -lt "$MIN_MEM_AVAIL_MB" ]]; then
    echo "Available host RAM is ${mem_avail} MB (< ${MIN_MEM_AVAIL_MB} MB); aborting launch" >&2
    exit 2
  fi
fi

docker image inspect "$IMAGE" >/dev/null 2>&1 || {
  echo "Docker image not found: $IMAGE" >&2
  exit 2
}

if [[ "$ACTION" == "start" ]]; then
  if docker ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER_NAME"; then
    echo "Container $CONTAINER_NAME already exists; use '$0 restart' or '$0 stop' first" >&2
    exit 2
  fi
fi

TP_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
SHM_SIZE="${SHM_SIZE:-24g}"
PREFILL_COST_D="${PREFILL_COST_D:-2.230e-5}"
PREFILL_COST_E="${PREFILL_COST_E:-4.34e-6}"
LEAF_IDLE_SECONDS="${PREFIX_CACHE_LEAF_IDLE_SECONDS:-60}"
SPECULATIVE_CONFIG="${SPECULATIVE_CONFIG:-{\"method\":\"mtp\",\"num_speculative_tokens\":5,\"truncate_acceptance_at_stop\":true,\"disable_eagle_block_drop\":true}}"
REASONING_EFFORT_MAP="${REASONING_EFFORT_MAP:-{\"high\":\"xhigh\",\"medium\":\"medium\",\"low\":\"low\",\"minimal\":\"low\"}}"
CHAT_TEMPLATE_KWARGS="${DEFAULT_CHAT_TEMPLATE_KWARGS:-{\"enable_thinking\": true}}"

exec docker run --detach --name "$CONTAINER_NAME" \
  --gpus all \
  --shm-size "$SHM_SIZE" \
  --ulimit nofile=1048576:1048576 \
  --publish "${PORT}:8000" \
  "${mounts[@]}" \
  --env VLLM_API_KEY="$VLLM_API_KEY" \
  --env OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
  --env PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  --env NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}" \
  "$IMAGE" \
  "$MODEL" \
  --served-model-name "$SERVE_NAME" \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size "$TP_SIZE" --disable-custom-all-reduce \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-model-len "$MAX_MODEL_LEN" \
  --attention-config '{"backend":"FLASHINFER"}' \
  --gdn-prefill-backend flashqla_sm75 \
  --kv-cache-dtype fp8_e4m3 \
  --dtype float16 \
  --enable-prefix-caching \
  --mamba-frontier-checkpoint \
  --mamba-prefill-export \
  --prefix-cache-eviction gds \
  --prefill-cost-coefficients "$PREFILL_COST_D" "$PREFILL_COST_E" \
  --prefix-cache-leaf-last \
  --prefix-cache-leaf-idle-seconds "$LEAF_IDLE_SECONDS" \
  --reasoning-parser qwen3 \
  --reasoning-effort-map "$REASONING_EFFORT_MAP" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --default-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS" \
  --enable-prompt-tokens-details \
  --allowed-origins '["*"]' \
  --allowed-methods '["*"]' \
  --allowed-headers '["*"]' \
  --speculative-config "$SPECULATIVE_CONFIG" \
  --disable-log-requests \
  "$@"
