#!/usr/bin/env bash
# Pure-RT Ultra in-container P-State supervisor (POWER_MODE=pstate):
#   - Active GPU load or recent inference traffic -> driver auto (PSTATE_HIGH=16).
#   - Low GPU util and no new traffic for PSTATE_IDLE_TIMEOUT seconds (default 30s) -> P8 (~10 W).
# Pure bash: depends only on nvidia-pstated and nvidia-smi (uses /dev/tcp for /metrics; zero Python/curl required).
set -uo pipefail

if [[ -n "${PSTATE_GPUS:-}" ]]; then
  GPU_IDS="$PSTATE_GPUS"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  cvd="${CUDA_VISIBLE_DEVICES//[[:space:]]/}"
  case "$cvd" in
    all|ALL|"")
      GPU_IDS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' \r' | grep -E '^[0-9]+$' | paste -sd, - || true)
      ;;
    none|void|NONE|VOID)
      GPU_IDS=""
      ;;
    *)
      if [[ "$cvd" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        GPU_IDS="$cvd"
      else
        GPU_IDS=$(nvidia-smi --query-gpu=index --format=csv,noheader -i "$cvd" 2>/dev/null | tr -d ' \r' | grep -E '^[0-9]+$' | paste -sd, - || true)
      fi
      ;;
  esac
else
  GPU_IDS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' \r' | grep -E '^[0-9]+$' | paste -sd, - || true)
fi
if [[ -z "${GPU_IDS:-}" ]]; then
  echo "[pstate] no target GPUs resolved from PSTATE_GPUS/CUDA_VISIBLE_DEVICES/nvidia-smi; exiting" >&2
  exit 0
fi
PSTATE_HIGH="${PSTATE_HIGH:-16}"
PSTATE_LOW="${PSTATE_LOW:-8}"
IDLE_TIMEOUT="${PSTATE_IDLE_TIMEOUT:-30}"
UTIL_THRESHOLD="${PSTATE_UTIL:-5}"
CONFIRM="${PSTATE_CONFIRM:-0}"
POLL="${PSTATE_POLL:-5}"
METRICS_URL="${PSTATE_METRICS_URL:-http://127.0.0.1:8000/metrics}"

if [[ "$PSTATE_LOW" == 0 && "$PSTATE_HIGH" == 0 ]]; then
  echo "[pstate] refusing -psl 0 -psh 0 (pins T10 at ~645MHz)" >&2
  exit 2
fi
if ! command -v nvidia-pstated >/dev/null 2>&1; then
  echo "[pstate] nvidia-pstated not found in image" >&2
  exit 1
fi

parse_metrics_url() {
  local rest="${METRICS_URL#http://}"
  rest="${rest#https://}"
  local hostport="${rest%%/*}"
  METRICS_PATH="/${rest#*/}"
  if [[ "$METRICS_PATH" == "/$rest" ]]; then METRICS_PATH="/metrics"; fi
  if [[ "$hostport" == *:* ]]; then
    METRICS_HOST="${hostport%:*}"
    METRICS_PORT="${hostport##*:}"
  else
    METRICS_HOST="$hostport"
    METRICS_PORT="8000"
  fi
}
METRICS_HOST="127.0.0.1"
METRICS_PORT="8000"
METRICS_PATH="/metrics"
parse_metrics_url

echo $$ > /tmp/pstate-supervisor.pid
mode=""
pstate_pid=""
pstate_failed=0
PSTATE_ERR_LOG="/tmp/nvidia-pstated.err.$$"
last_activity="$(date +%s)"
idle_since=0
ready=0
warned_metrics=0
warned_util=0
STATE_FILE="${SM75_PSTATE_STATE_PATH:-/tmp/pstate-state.json}"

stop_pstated() {
  if [[ -n "$pstate_pid" ]]; then
    if kill -0 "$pstate_pid" 2>/dev/null; then
      kill -INT "$pstate_pid" 2>/dev/null || true
      for _ in $(seq 1 20); do kill -0 "$pstate_pid" 2>/dev/null || break; sleep 0.1; done
      if kill -0 "$pstate_pid" 2>/dev/null; then
        kill -TERM "$pstate_pid" 2>/dev/null || true
        for _ in $(seq 1 5); do kill -0 "$pstate_pid" 2>/dev/null || break; sleep 0.1; done
      fi
      if kill -0 "$pstate_pid" 2>/dev/null; then
        kill -KILL "$pstate_pid" 2>/dev/null || true
      fi
    fi
    wait "$pstate_pid" 2>/dev/null || true
  fi
  pstate_pid=""
}

start_pstated() { # $1: active|idle
  local low high
  if [[ "$1" == active ]]; then low="$PSTATE_HIGH"; high="$PSTATE_HIGH"; else low="$PSTATE_LOW"; high="$PSTATE_HIGH"; fi
  : > "$PSTATE_ERR_LOG" 2>/dev/null || true
  nvidia-pstated -i "$GPU_IDS" -psl "$low" -psh "$high" -ut 0 -ibs 1 -si 100 2>>"$PSTATE_ERR_LOG" &
  pstate_pid=$!
  pstate_failed=0
  mode="$1"
  echo "[pstate] mode=$1 (-psl $low -psh $high)"
}

set_mode() {
  [[ "$mode" == "$1" ]] && return 0
  stop_pstated
  start_pstated "$1"
}

max_util() {
  local u
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$GPU_IDS" 2>/dev/null \
      | tr -d ' \r' | grep -E '^[0-9]+$' | sort -n | tail -1) || return 1
  [[ -n "$u" ]] || return 1
  echo "$u"
}

fetch_metrics_raw() {
  local raw=""
  raw="$(
    exec 3<>"/dev/tcp/${METRICS_HOST}/${METRICS_PORT}" 2>/dev/null || exit 1
    printf 'GET %s HTTP/1.0\r\nHost: %s\r\nConnection: close\r\n\r\n' "${METRICS_PATH}" "${METRICS_HOST}" >&3 || exit 1
    local line header_ok=0
    IFS= read -r -t 2 line <&3 || exit 1
    case "$line" in
      *" 200 "*) header_ok=1 ;;
    esac
    [[ "$header_ok" == 1 ]] || exit 1
    while IFS= read -r -t 2 line <&3; do
      line="${line%$'\r'}"
      [[ -z "$line" ]] && break
    done
    while IFS= read -r -t 2 line <&3; do
      printf '%s\n' "${line%$'\r'}"
    done
    exec 3>&- 3<&-
  )" || raw=""
  if [[ -z "$raw" ]] && command -v curl >/dev/null 2>&1; then
    raw="$(curl -s -m 2 "$METRICS_URL" 2>/dev/null || true)"
  fi
  [[ -n "$raw" ]] || return 1
  printf '%s\n' "$raw"
}

metrics_total() {
  local body t
  body="$(fetch_metrics_raw)" || return 1
  t="$(printf '%s\n' "$body" | awk '
      /^vllm:(prompt_tokens_total|generation_tokens_total|request_success_total)/ { s += $NF; found = 1 }
      /^sm75_rt_(requests_total|generated_tokens_total|prompt_tokens_total)/ { s += $NF; found = 1 }
      /^vllm:num_requests_(running|waiting)/ { found = 1 }
      END { if (found) printf "%d", s + 0 }')" || return 1
  [[ -n "$t" ]] || return 1
  echo "$t"
}

write_state() {
  local next="$1" util="$2" now="$3" err_msg="${4:-}"
  local tmp="${STATE_FILE}.tmp.$$"
  if [[ -n "$err_msg" ]]; then
    printf '{"mode":"%s","idle_timeout":%s,"idle_remaining":%s,"util":%s,"updated":%s,"engine_runtime":"sm75-rt","error":"%s"}\n' \
      "$mode" "$IDLE_TIMEOUT" "$next" "$util" "$now" "$err_msg" > "$tmp" 2>/dev/null && mv -f "$tmp" "$STATE_FILE" 2>/dev/null || rm -f "$tmp" 2>/dev/null
  else
    printf '{"mode":"%s","idle_timeout":%s,"idle_remaining":%s,"util":%s,"updated":%s,"engine_runtime":"sm75-rt"}\n' \
      "$mode" "$IDLE_TIMEOUT" "$next" "$util" "$now" > "$tmp" 2>/dev/null && mv -f "$tmp" "$STATE_FILE" 2>/dev/null || rm -f "$tmp" 2>/dev/null
  fi
}

stop_requested=0
sleep_pid=""
on_terminate() {
  trap '' TERM INT
  stop_requested=1
  if [[ -n "$sleep_pid" ]]; then
    kill "$sleep_pid" 2>/dev/null || true
    wait "$sleep_pid" 2>/dev/null || true
    sleep_pid=""
  fi
  stop_pstated
  rm -f /tmp/pstate-supervisor.pid "$STATE_FILE" "$PSTATE_ERR_LOG"
  exit 0
}
trap 'on_terminate' TERM INT

echo "[pstate] pure-rt supervisor start: gpus=${GPU_IDS} idle_timeout=${IDLE_TIMEOUT}s util<${UTIL_THRESHOLD}% confirm=${CONFIRM}s poll=${POLL}s metrics=${METRICS_URL}"
start_pstated active
last_total=""
last_err=""
while [[ "$stop_requested" == 0 ]]; do
  sleep "$POLL" &
  sleep_pid=$!
  wait "$sleep_pid" 2>/dev/null || true
  sleep_pid=""
  [[ "$stop_requested" == 0 ]] || break
  now=$(date +%s)

  if [[ -n "$pstate_pid" ]] && ! kill -0 "$pstate_pid" 2>/dev/null; then
    pstate_rc=0
    wait "$pstate_pid" 2>/dev/null || pstate_rc=$?
    err_tail=""
    if [[ -f "$PSTATE_ERR_LOG" ]]; then
      err_tail="$(tail -n 5 "$PSTATE_ERR_LOG" 2>/dev/null | tr '\n' ' ' | sed 's/["\\]/ /g' | cut -c1-300 || true)"
    fi
    echo "[pstate] ERROR: nvidia-pstated pid=${pstate_pid} exited prematurely (rc=${pstate_rc}): ${err_tail}" >&2
    mode="error"
    pstate_pid=""
    pstate_failed=1
    last_err="${err_tail:-nvidia-pstated exited with rc=${pstate_rc}}"
    write_state 0 0 "$now" "$last_err"
  fi

  if [[ -f /tmp/pstate-command.json ]]; then
    cmd=$(sed -n 's/.*"action"[[:space:]]*:[[:space:]]*"\([a-z0-9]*\)".*/\1/p' /tmp/pstate-command.json 2>/dev/null || true)
    rm -f /tmp/pstate-command.json
    if [[ "$cmd" == "p8" ]]; then
      pstate_failed=0
      last_err=""
      set_mode idle
      idle_since=$now
      last_activity=$(( now - IDLE_TIMEOUT ))
      echo "[pstate] manual P8 requested; holding until activity"
    elif [[ "$cmd" == "active" ]]; then
      pstate_failed=0
      last_err=""
      idle_since=0
      last_activity=$now
      set_mode active
      echo "[pstate] manual active requested; driver auto (${PSTATE_HIGH})"
    fi
  fi

  total=$(metrics_total) || total=""
  if [[ -n "$total" ]]; then
    if (( ready == 0 )); then
      ready=1
      last_activity=$now
      echo "[pstate] sm75-rt engine ready; idle countdown starts now"
    fi
    if [[ -n "$last_total" && "$total" != "$last_total" ]]; then
      last_activity=$now
    fi
    last_total="$total"
  else
    if (( ready == 1 )); then
      ready=0
      last_total=""
      echo "[pstate] metrics unavailable; holding driver auto until engine is ready again"
    fi
    if (( warned_metrics == 0 )); then
      warned_metrics=1
      echo "[pstate] metrics not ready yet; idle timer will start after first successful read"
    fi
  fi

  util=$(max_util) || util=""
  if [[ -z "$util" ]]; then
    if (( warned_util == 0 )); then
      warned_util=1
      echo "[pstate] gpu utilization unavailable; treating as busy" >&2
    fi
    util=100
  fi
  if (( util >= UTIL_THRESHOLD )); then
    last_activity=$now
  fi

  next=$(( IDLE_TIMEOUT - (now - last_activity) ))
  (( next < 0 )) && next=0
  if (( pstate_failed == 1 )); then
    mode="error"
    write_state 0 "$util" "$now" "$last_err"
    continue
  fi
  write_state "$next" "$util" "$now"

  if (( ready == 1 )) && (( now - last_activity >= IDLE_TIMEOUT )); then
    if (( idle_since == 0 )); then
      idle_since=$now
      echo "[pstate] idle condition reached (util=${util}%, no request for $((now - last_activity))s); confirming ${CONFIRM}s"
    fi
    if (( now - idle_since >= CONFIRM )); then
      set_mode idle
    fi
  else
    if (( idle_since != 0 )); then
      echo "[pstate] activity detected; back to driver auto (${PSTATE_HIGH})"
    fi
    idle_since=0
    set_mode active
  fi
done
stop_pstated
