#!/usr/bin/env bash
# Fresh installs for vLLM-SM75 v0.1.8-beta2 (supports SM75_TP=4 or SM75_TP=8).
set -euo pipefail
umask 077
edition=${1:-}
[[ $# == 1 && ( "$edition" == standard || "$edition" == ultra ) ]] ||
  { echo 'Usage: bash run.sh standard|ultra' >&2; exit 2; }
: "${MODEL_CACHE:?Set MODEL_CACHE to the absolute ModelScope cache root}"
: "${VLLM_API_KEY:?Export a private model API key}"
[[ $MODEL_CACHE == /* && -d "$MODEL_CACHE/hub/models" ]] ||
  { echo 'Expected MODEL_CACHE/hub/models/' >&2; exit 1; }
[[ ${#VLLM_API_KEY} -ge 8 && ${#VLLM_API_KEY} -le 512 && ! $VLLM_API_KEY =~ [[:space:]] ]] ||
  { echo 'Expected 8 to 512 non-space characters for the model API key' >&2; exit 1; }
tp=${SM75_TP:-4}
[[ $tp == 4 || $tp == 8 ]] || { echo 'Set SM75_TP=4 or SM75_TP=8' >&2; exit 2; }
shm=${SM75_SHM_SIZE:-$([[ $tp == 8 ]] && echo 64g || echo 32g)}
gpus_csv=$([[ $tp == 8 ]] && echo 0,1,2,3,4,5,6,7 || echo 0,1,2,3)
state=${SM75_DATA:-$HOME/.local/share/vllm-sm75}/"$edition"
[[ $state == /* ]] || { echo 'SM75_DATA must be absolute' >&2; exit 2; }

args=(--rm -d --gpus all --shm-size "$shm" --name "vllm-sm75-$edition"
      -p 127.0.0.1:8000:8000 -e VLLM_API_KEY
      -e VLLM_SM75_PROFILE=auto -e CUDA_VISIBLE_DEVICES="$gpus_csv"
      -e NCCL_P2P_LEVEL=SYS -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_SOCKET_IFNAME=lo
      -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
      -v "$MODEL_CACHE:/root/.cache/modelscope:ro")

case "$edition" in
  standard)
    image=vllm-sm75:v0.1.8-beta2
    dcp=$([[ $tp == 8 ]] && echo 4 || echo 2)
    batch=${SM75_BATCH:-$([[ $tp == 8 ]] && echo 10240 || echo 5120)}
    seqs=${SM75_SEQS:-$([[ $tp == 8 ]] && echo 8 || echo 4)}
    for model in Qwen4-35B-A3B-NVFP4 Qwen4-35B-A3B-Dflash2; do
      [[ -f "$MODEL_CACHE/hub/models/RadixArk/$model/config.json" ]] ||
        { echo "Missing RadixArk/$model" >&2; exit 1; }
    done
    args+=(-e VLLM_KV_CACHE_LAYOUT=BLNHC)
    cmd=(/root/.cache/modelscope/hub/models/RadixArk/Qwen4-35B-A3B-NVFP4
         --host 0.0.0.0 --port 8000 --served-model-name Qwen4-35B-A3B-NVFP4
         --dtype half --tensor-parallel-size "$tp" --decode-context-parallel-size "$dcp"
         --prefill-context-parallel-size 1 --kv-cache-dtype nvfp4 --trust-remote-code
         --enable-hc-sp --enable-batch-sharded-sampling --enable-chunked-prefill --max-num-batched-tokens "$batch"
         --long-prefill-token-threshold "$([[ $tp == 8 ]] && echo 2560 || echo 1920)"
         --max-num-seqs "$seqs" --max-model-len -1 --gpu-memory-utilization 0.91
         --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint
         --prefix-cache-eviction gds --prefix-cache-leaf-last
         --additional-config '{"gdn_prefill_backend":"triton"}'
         --speculative-config '{"method":"dflash","model":"/root/.cache/modelscope/hub/models/RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"float16","attention_backend":"TRITON_ATTN","draft_sample_method":"greedy"}'
         --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}')
    ;;
  ultra)
    image=vllm-sm75:v0.1.8-ultra-beta2
    lib=${PSTATE_NVAPI_LIB:-/usr/lib64/libnvidia-api.so.1}
    [[ $lib == /* && -f $lib ]] || { echo 'Set PSTATE_NVAPI_LIB to the host driver library' >&2; exit 1; }
    args+=(-p 127.0.0.1:1615:1615 -e SM75_SINGLE_CONTAINER=1 -e SM75_CONSOLE_ROOT=/data
           -e SM75_CONSOLE_HOST=0.0.0.0 -e SM75_CONSOLE_PORT=1615
           -v "$lib:/usr/local/nvidia/lib64/libnvidia-api.so.1:ro"
           -v "$state/console:/data" -v "$state/cache:/data/cache"
           -v "$state/home:/dsh/home" -v "$state/workspace:/dsh/workspace")
    cmd=()
    ;;
esac

if [[ ${SM75_DRY_RUN:-0} == 1 ]]; then
  printf '%q ' docker run "${args[@]}" "$image" "${cmd[@]}"
  printf '\n'
  exit 0
fi
docker image inspect "$image" >/dev/null
if [[ $edition == ultra ]]; then mkdir -p "$state"/{console,cache,home,workspace}; fi
exec docker run "${args[@]}" "$image" "${cmd[@]}"
