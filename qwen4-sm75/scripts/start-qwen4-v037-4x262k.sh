#!/bin/bash
# =============================================================================
#  T10 vLLM 0.35 + SM75 v037 ULTIMATE: 4x262K (1.057M Active KV) + MTP k=5 + EXTREME LOSSLESS SPEED
#  Model: darrellbest/Qwen4-35B-A3B-Heretic-FP8 + Official 1207 MTP (aeea6b31)
#  5 Lossless Kernel & Systems Optimizations:
#    1. hisparse_resolve_sm75.cu (L2-cached global scratch CUDA kernel -> unlocks MTP k=5 on 4x262K!)
#    2. HiSparse GQA 2-Way Shared Host Pool (cuts 1.057M host RAM 50%: 22.2 -> 11.1 GiB!)
#    3. CustomAllreduce 4xT10 P2P (<=160KB 1-shot FP16, 4.92x faster decode AR) + PYNCCL (>160KB)
#    4. Humming 0.1.20 SM75 FP8 MoE & Linear (faster than Marlin + saves 480 MiB VRAM!)
#    5. PLE MADV_RANDOM+WILLNEED Zero-Syscall mmap + 5 GiB Cgroup ZRAM Reclaim + PLE RAM Prewarm
# =============================================================================
set -u

NAME=vllm-sm75-qwen4
IMG=vllm-sm75:qwen4-v037
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-replace-with-your-api-key}"
MODEL_DIR="/models/Qwen4-35B-A3B-Heretic-FP8"
SERVED_NAME="${SERVED_NAME:-VLLM-Qwen4-35B-A3B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-2147483648}"
MTP_K="${MTP_K:-2}"
HOST_POOL_GIB="${HOST_POOL_GIB:-11.1}"
DEV_BUF_SIZE="${DEV_BUF_SIZE:-6528}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

case "${1:-start}" in
  stop)
    docker rm -f "$NAME" >/dev/null 2>&1 && echo "Stopped $NAME" || echo "$NAME not running"
    exit 0 ;;
  status)
    docker ps -a --filter "name=^/${NAME}$" --format 'Status: {{.Status}}'
    curl -s -m 5 -o /dev/null -w 'Health HTTP: %{http_code}\n' "http://127.0.0.1:$PORT/health" || true
    free -h
    nvidia-smi --query-gpu=index,pstate,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader | sed 's/^/GPU /'
    exit 0 ;;
  logs)
    exec docker logs -f --tail 100 "$NAME" ;;
  restart)
    docker rm -f "$NAME" >/dev/null 2>&1 || true ;;
  start) ;;
  *) echo "Usage: $0 {start|stop|restart|status|logs}"; exit 1 ;;
esac

docker rm -f "$NAME" vllm-sm75-fs >/dev/null 2>&1 || true
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "Image not found: $IMG" >&2; exit 2; }

mkdir -p \
  /opt/vllm-sm75/cache/qwen4-fp8/triton \
  /opt/vllm-sm75/cache/qwen4-fp8/vllm \
  /opt/vllm-sm75/cache/shared/flashinfer \
  /opt/vllm-sm75/cache/shared/torch_extensions

docker run -d --name "$NAME" \
  --gpus all \
  --shm-size 24g \
  --ulimit nofile=1048576:1048576 \
  --ulimit memlock=-1:-1 \
  -p "${PORT}:8000" \
  -v /opt/models:/models:ro \
  -v /mnt/usb/models:/mnt/usb/models:ro \
  -v /opt/vllm-sm75/cache/shared/torch_extensions:/root/.cache/torch_extensions \
  -v /opt/vllm-sm75/model-cache:/root/.cache/huggingface \
  -v /opt/vllm-sm75/model-cache:/root/.cache/modelscope \
  -v /opt/vllm-sm75/cache/shared/flashinfer:/root/.cache/flashinfer \
  -v /opt/vllm-sm75/cache/qwen4-fp8/triton:/root/.triton/cache \
  -v /opt/vllm-sm75/cache/qwen4-fp8/vllm:/root/.cache/vllm \
  -e VLLM_API_KEY="$API_KEY" \
  -e OMP_NUM_THREADS=1 \
  -e MALLOC_ARENA_MAX=2 \
  -e MALLOC_TRIM_THRESHOLD_=131072 \
  -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128 \
  -e NCCL_P2P_LEVEL=SYS \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_FIREFLY=0 \
  -e VLLM_FIREFLY_AR=off \
  -e VLLM_SM75_PCIE_CUSTOM_AR=1 \
  -e VLLM_SM75_CUSTOM_AR_MAX_SIZE=163840 \
  -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=0 \
  -e SM75_GDN_B1_METADATA=1 \
  "$IMG" \
  "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --trust-remote-code \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 4 \
  --dtype float16 \
  --kv-cache-dtype fp8_e4m3 \
  --gdn-prefill-backend flashqla_sm75 \
  --kernel-config '{"moe_backend":"humming","linear_backend":"humming"}' \
  --engram-config '{"disk_offload": true}' \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --no-enable-extensible-kv-cache \
  --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
  --scheduler-reserve-full-isl \
  --attention-config "{\"hisparse_config\":{\"device_buffer_size\":${DEV_BUF_SIZE}}}" \
  --kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":${HOST_POOL_GIB}}}" \
  --enable-prefix-caching \
  --enable-mamba-shared-prefix-checkpoint \
  --async-scheduling \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --enable-prompt-tokens-details \
  --allowed-origins '["*"]' \
  --allowed-methods '["*"]' \
  --allowed-headers '["*"]' \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_K},\"index_share_for_mtp_iteration\":true}" \
  --disable-log-requests \
  $EXTRA_ARGS

# Background watcher: reclaim 5 GiB cold worker anon RAM into ZRAM (if root) and pre-warm PLE into DDR4 RAM
(
  for _ in $(seq 1 90); do
    sleep 5
    if [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/health 2>/dev/null)" = "200" ]; then
      CID=$(docker inspect -f '{{.Id}}' "$NAME" 2>/dev/null)
      CG=$(find /sys/fs/cgroup -maxdepth 4 -name "*${CID}*" 2>/dev/null | head -n 1)
      [ -n "$CG" ] && [ -w "$CG/memory.reclaim" ] && echo 5368709120 > "$CG/memory.reclaim" 2>/dev/null || true
      python3 /opt/models/prewarm_ple_cache.py >/tmp/ple_prewarm.log 2>&1
      break
    fi
  done
) >/dev/null 2>&1 &
