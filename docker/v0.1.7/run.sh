#!/usr/bin/env bash
# Fresh installs only. ModelScope cache layout, four GPUs, loopback ports.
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
state=${SM75_DATA:-$HOME/.local/share/vllm-sm75}/"$edition"
[[ $state == /* ]] || { echo 'SM75_DATA must be absolute' >&2; exit 2; }
args=(--rm -d --gpus all --shm-size 32g --name "vllm-sm75-$edition"
      -p 127.0.0.1:8000:8000 -e VLLM_API_KEY
      -v "$MODEL_CACHE:/root/.cache/modelscope:ro")
case "$edition" in
  standard)
    image=vllm-sm75:v0.1.7
    batch=${SM75_BATCH:-5376}
    [[ $batch == 5376 || $batch == 4096 ]] || { echo 'Use 5376 or 4096' >&2; exit 2; }
    for model in Qwen4-35B-A3B-NVFP4 Qwen4-35B-A3B-Dflash2; do
      [[ -f "$MODEL_CACHE/hub/models/RadixArk/$model/config.json" ]] ||
        { echo "Missing RadixArk/$model" >&2; exit 1; }
    done
    args+=(--entrypoint sm75-serve-four)
    cmd=(--batch "$batch" --host 0.0.0.0 --port 8000)
    ;;
  ultra)
    image=vllm-sm75:v0.1.7-ultra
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
