#!/usr/bin/env bash
set -euo pipefail

# Pure-bash default P-State launcher wrapper for sm75-rt (ZERO Python/curl/jq).
# Launches nvidia-pstated ONLY when:
#   1. POWER_MODE=pstate and SM75_PSTATE_DISABLE!=1
#   2. At least one target GPU is a Tesla T10 (skips cleanly on 2080 Ti / T4 / RTX Turing)
#   3. libnvidia-api.so.1 is present (honoring PSTATE_NVAPI_LIB + /usr/lib64 + standard paths)

if [[ "${SM75_PSTATE_DISABLE:-0}" == "1" || "${POWER_MODE:-pstate}" != "pstate" ]]; then
  exec /usr/local/bin/sm75-rt "$@"
fi

case "${1:-}" in
  doctor|plan|audit-ptx|pcie-throughput)
    exec /usr/local/bin/sm75-rt "$@"
    ;;
esac

for arg in "$@"; do
  case "${arg}" in
    --check-config|--print-effective-config|--print-schema|-h|--help|-V|--version)
      exec /usr/local/bin/sm75-rt "$@"
      ;;
  esac
done

find_nvapi_lib() {
  local cand
  if [[ -n "${PSTATE_NVAPI_LIB:-}" && -f "${PSTATE_NVAPI_LIB}" ]]; then
    printf '%s\n' "${PSTATE_NVAPI_LIB}"
    return 0
  fi
  for cand in \
    /usr/lib64/libnvidia-api.so.1 \
    /usr/local/nvidia/lib64/libnvidia-api.so.1 \
    /usr/local/nvidia/lib/libnvidia-api.so.1 \
    /usr/lib/x86_64-linux-gnu/libnvidia-api.so.1 \
    /usr/local/lib/libnvidia-api.so.1; do
    if [[ -f "${cand}" ]]; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  return 1
}

detect_t10_gpu_ids() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi

  local query_filter=""
  if [[ -n "${PSTATE_GPUS:-}" ]]; then
    query_filter="${PSTATE_GPUS//[[:space:]]/}"
  elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    local cvd="${CUDA_VISIBLE_DEVICES//[[:space:]]/}"
    case "${cvd}" in
      all|ALL|"")
        query_filter=""
        ;;
      none|void|NONE|VOID)
        return 0
        ;;
      *)
        query_filter="${cvd}"
        ;;
    esac
  fi

  local smi_out=""
  if [[ -n "${query_filter}" ]]; then
    smi_out="$(nvidia-smi --query-gpu=index,name --format=csv,noheader -i "${query_filter}" 2>/dev/null || true)"
  else
    smi_out="$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null || true)"
  fi

  local line idx name name_lc
  local ids=()
  while IFS=',' read -r idx name; do
    idx="${idx//[[:space:]]/}"
    idx="${idx//$'\r'/}"
    name="${name//$'\r'/}"
    [[ "${idx}" =~ ^[0-9]+$ ]] || continue
    name_lc="${name,,}"
    if [[ "${name_lc}" == *"tesla t10"* || "${name_lc}" =~ (^|[^a-z0-9])t10([^a-z0-9]|$) ]]; then
      ids+=("${idx}")
    fi
  done <<< "${smi_out}"

  if (( ${#ids[@]} > 0 )); then
    local IFS=','
    printf '%s\n' "${ids[*]}"
  fi
}

PSTATE_PID=""
if [[ -x /usr/local/bin/nvidia-pstated ]]; then
  T10_GPU_IDS="$(detect_t10_gpu_ids || true)"
  NVAPI_SO="$(find_nvapi_lib || true)"

  if [[ -n "${T10_GPU_IDS}" && -n "${NVAPI_SO}" ]]; then
    PSTATE_LOW="${PSTATE_LOW:-8}"
    PSTATE_HIGH="${PSTATE_HIGH:-16}"
    if [[ "${PSTATE_LOW}" == "0" && "${PSTATE_HIGH}" == "0" ]]; then
      echo "[pstate] refusing -psl 0 -psh 0 (pins T10 at ~645MHz)" >&2
      exit 2
    fi
    PSTATE_UTIL="${PSTATE_UTIL:-5}"
    PSTATE_IDLE_TIMEOUT="${PSTATE_IDLE_TIMEOUT:-30}"
    PSTATE_IBS="${PSTATE_IBS:-${PSTATE_IDLE_TIMEOUT}}"
    PSTATE_POLL="${PSTATE_POLL:-5}"
    PSTATE_POLL_MS="${PSTATE_POLL_MS:-100}"

    NVAPI_DIR="$(dirname "${NVAPI_SO}")"
    PSTATE_LD_PATH="${NVAPI_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    LD_LIBRARY_PATH="${PSTATE_LD_PATH}" /usr/local/bin/nvidia-pstated \
      -i "${T10_GPU_IDS}" \
      -psl "${PSTATE_LOW}" \
      -psh "${PSTATE_HIGH}" \
      -ut "${PSTATE_UTIL}" \
      -ibs "${PSTATE_IBS}" \
      -si "${PSTATE_POLL_MS}" >&2 &
    PSTATE_PID=$!
    echo "[pstate] started nvidia-pstated pid=${PSTATE_PID} gpus=${T10_GPU_IDS} nvapi=${NVAPI_SO} (-psl ${PSTATE_LOW} -psh ${PSTATE_HIGH} -ut ${PSTATE_UTIL} -ibs ${PSTATE_IBS} -si ${PSTATE_POLL_MS} poll=${PSTATE_POLL}s)" >&2
  elif [[ -z "${T10_GPU_IDS}" ]]; then
    # Non-T10 GPUs (RTX 2080 Ti, Tesla T4, Titan RTX, etc.) manage P-states natively.
    exec /usr/local/bin/sm75-rt "$@"
  else
    echo "[pstate] skipping nvidia-pstated: Tesla T10 detected (gpus=${T10_GPU_IDS}) but libnvidia-api.so.1 was not found (set PSTATE_NVAPI_LIB or mount /usr/lib64/libnvidia-api.so.1)" >&2
    exec /usr/local/bin/sm75-rt "$@"
  fi
else
  exec /usr/local/bin/sm75-rt "$@"
fi

/usr/local/bin/sm75-rt "$@" &
RT_PID=$!

stop_pstated() {
  if [[ -n "${PSTATE_PID}" ]] && kill -0 "${PSTATE_PID}" 2>/dev/null; then
    local i
    kill -INT "${PSTATE_PID}" 2>/dev/null || true
    for ((i = 0; i < 20; i++)); do
      kill -0 "${PSTATE_PID}" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "${PSTATE_PID}" 2>/dev/null; then
      kill -TERM "${PSTATE_PID}" 2>/dev/null || true
      for ((i = 0; i < 5; i++)); do
        kill -0 "${PSTATE_PID}" 2>/dev/null || break
        sleep 0.1
      done
    fi
    if kill -0 "${PSTATE_PID}" 2>/dev/null; then
      kill -KILL "${PSTATE_PID}" 2>/dev/null || true
    fi
    wait "${PSTATE_PID}" 2>/dev/null || true
  fi
  PSTATE_PID=""
}

on_term() {
  kill -TERM "${RT_PID}" 2>/dev/null || true
}
trap on_term TERM INT

rc=0
while true; do
  if wait "${RT_PID}"; then
    rc=0
    break
  else
    rc=$?
    kill -0 "${RT_PID}" 2>/dev/null || break
  fi
done
stop_pstated
exit "${rc}"
