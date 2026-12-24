#!/usr/bin/env bash
# VLLM-SM75-RT CUDA SM75 Zero-Spill (LMEM + STACK) Auditor.
#
# Audits one or more compiled `.so` / `.o` artifacts with `cuobjdump --dump-resource-usage`,
# parsing every kernel's REG / SHARED(SMEM) / STACK / LOCAL(LMEM) usage, printing
# per-file and aggregate totals (MAX_LMEM, MAX_STACK, MAX_SMEM, TOTAL_KERNELS), and
# exiting non-zero if ANY kernel has LMEM > 0 B or STACK > 0 B (or exceeds configured limits).
#
# Usage:
#   rt/scripts/audit_lmem_sm75.sh /build/out/libvllm_sm75_aot.so /build/out/libhumming_sm75_aot.so
#   rt/scripts/audit_lmem_sm75.sh --verbose /build/out/libvllm_sm75_aot.so
#   rt/scripts/audit_lmem_sm75.sh --max-spill 0 /build/out/libvllm_sm75_aot.so

set -euo pipefail

MAX_LMEM=0
MAX_STACK=0
MAX_SPILL=0
HAS_MAX_LMEM=0
HAS_MAX_STACK=0
HAS_MAX_SPILL=0
VERBOSE=0
READ_STDIN=0
TARGETS=()

usage() {
  cat <<'EOF'
Usage: audit_lmem_sm75.sh [OPTIONS] <file.so|file.o> [file2.so ...]

Options:
  --max-lmem <bytes>   Maximum allowed LOCAL/LMEM bytes per kernel (default: 0)
  --max-stack <bytes>  Maximum allowed STACK bytes per kernel (default: 0)
  --max-spill <bytes>  Maximum allowed LOCAL+STACK bytes per kernel (default: 0)
  -v, --verbose        Print resource usage for every parsed kernel
  --stdin              Read raw `cuobjdump --dump-resource-usage` text from stdin
  -h, --help           Show this help message

Exit codes:
  0  All audited artifacts parsed >= 1 kernel and satisfied LMEM/STACK zero-spill limits
  1  At least one kernel exceeded LMEM/STACK limit, or an artifact failed audit / had 0 kernels
  2  Invalid arguments
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-lmem)
      if [[ $# -lt 2 ]] || ! [[ "$2" =~ ^[0-9]+$ ]]; then
        echo "ERROR: --max-lmem requires a non-negative integer" >&2
        exit 2
      fi
      MAX_LMEM="$2"
      HAS_MAX_LMEM=1
      shift 2
      ;;
    --max-stack)
      if [[ $# -lt 2 ]] || ! [[ "$2" =~ ^[0-9]+$ ]]; then
        echo "ERROR: --max-stack requires a non-negative integer" >&2
        exit 2
      fi
      MAX_STACK="$2"
      HAS_MAX_STACK=1
      shift 2
      ;;
    --max-spill)
      if [[ $# -lt 2 ]] || ! [[ "$2" =~ ^[0-9]+$ ]]; then
        echo "ERROR: --max-spill requires a non-negative integer" >&2
        exit 2
      fi
      MAX_SPILL="$2"
      HAS_MAX_SPILL=1
      shift 2
      ;;
    -v|--verbose)
      VERBOSE=1
      shift
      ;;
    --stdin)
      READ_STDIN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        TARGETS+=("$1")
        shift
      done
      ;;
    -*)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      TARGETS+=("$1")
      shift
      ;;
  esac
done

if [[ "${READ_STDIN}" -eq 0 && "${#TARGETS[@]}" -eq 0 ]]; then
  echo "ERROR: at least one .so or .o path is required (or pass --stdin)" >&2
  usage >&2
  exit 2
fi

if [[ "${READ_STDIN}" -eq 0 ]] && ! command -v cuobjdump >/dev/null 2>&1; then
  echo "ERROR: cuobjdump not found in PATH" >&2
  exit 127
fi

# Resolve effective per-metric limits:
# - Default (no flags): LMEM=0, STACK=0, SPILL=0
# - Only --max-spill N: allow LMEM+STACK <= N (individual caps follow N)
# - --max-lmem/--max-stack without --max-spill: cap each individually (unpassed stays 0)
if [[ "${HAS_MAX_SPILL}" -eq 1 ]]; then
  if [[ "${HAS_MAX_LMEM}" -eq 0 ]]; then MAX_LMEM="${MAX_SPILL}"; fi
  if [[ "${HAS_MAX_STACK}" -eq 0 ]]; then MAX_STACK="${MAX_SPILL}"; fi
  EFFECTIVE_MAX_SPILL="${MAX_SPILL}"
else
  EFFECTIVE_MAX_SPILL=$((MAX_LMEM + MAX_STACK))
fi

AWK_PARSER='
function extract_metric(line, key,    re, tok, pos) {
  re = "(^|[^A-Za-z0-9_])" key ":[0-9]+"
  if (match(line, re)) {
    tok = substr(line, RSTART, RLENGTH)
    pos = index(tok, ":")
    return substr(tok, pos + 1) + 0
  }
  return -1
}

function parse_func_name(line,    s) {
  s = line
  sub(/^[[:space:]]*Function[[:space:]]*:?[[:space:]]*/, "", s)
  sub(/[[:space:]].*$/, "", s)
  sub(/:$/, "", s)
  return s
}

function flush_func(    spill, bad_lmem, bad_stack, bad_spill) {
  if (cur_func == "" || cur_seen == 0) {
    cur_func = ""
    cur_reg = 0
    cur_smem = 0
    cur_lmem = 0
    cur_stack = 0
    cur_seen = 0
    return
  }

  spill = cur_lmem + cur_stack

  kernels++
  if (cur_reg > max_reg) max_reg = cur_reg
  if (cur_smem > max_smem) max_smem = cur_smem
  if (cur_stack > max_stack) max_stack = cur_stack
  if (cur_lmem > max_lmem_obs) max_lmem_obs = cur_lmem
  if (spill > max_spill_obs) max_spill_obs = spill

  bad_lmem = (cur_lmem > max_lmem_limit)
  bad_stack = (cur_stack > max_stack_limit)
  bad_spill = (spill > max_spill_limit)

  if (bad_lmem) lmem_violations++
  if (bad_stack) stack_violations++

  if (bad_lmem || bad_stack || bad_spill) {
    violations++
    printf "  [FAIL_SPILL] LMEM=%5d B  STACK=%5d B  SPILL=%5d B  SMEM=%6d B  REG=%3d  %s\n", cur_lmem, cur_stack, spill, cur_smem, cur_reg, cur_func
  } else if (verbose == 1) {
    printf "  [OK]         LMEM=%5d B  STACK=%5d B  SPILL=%5d B  SMEM=%6d B  REG=%3d  %s\n", cur_lmem, cur_stack, spill, cur_smem, cur_reg, cur_func
  }

  cur_func = ""
  cur_reg = 0
  cur_smem = 0
  cur_lmem = 0
  cur_stack = 0
  cur_seen = 0
}

BEGIN {
  kernels = 0
  max_reg = 0
  max_smem = 0
  max_stack = 0
  max_lmem_obs = 0
  max_spill_obs = 0
  violations = 0
  lmem_violations = 0
  stack_violations = 0
  cur_func = ""
  cur_reg = 0
  cur_smem = 0
  cur_lmem = 0
  cur_stack = 0
  cur_seen = 0
}

/^[[:space:]]*(Fatbin([^A-Za-z0-9_]|$)|Resource[[:space:]]+usage:|Common:|arch[[:space:]]*=|code[[:space:]]+for[[:space:]]+sm_[0-9]+)/ {
  flush_func()
  next
}

/^[[:space:]]*Function([[:space:]]*:|[[:space:]]+)/ {
  flush_func()
  cur_func = parse_func_name($0)
  cur_reg = 0
  cur_smem = 0
  cur_lmem = 0
  cur_stack = 0
  cur_seen = 0
  if ($0 !~ /(^|[^A-Za-z0-9_])(REG|SHARED|SMEM|LOCAL|LMEM|STACK):[0-9]+/) {
    next
  }
}

cur_func != "" && $0 ~ /(^|[^A-Za-z0-9_])(REG|SHARED|SMEM|LOCAL|LMEM|STACK):[0-9]+/ {
  v = extract_metric($0, "REG")
  if (v >= 0) { if (v > cur_reg) cur_reg = v; cur_seen = 1 }

  v = extract_metric($0, "SHARED")
  if (v >= 0) { if (v > cur_smem) cur_smem = v; cur_seen = 1 }
  v = extract_metric($0, "SMEM")
  if (v >= 0) { if (v > cur_smem) cur_smem = v; cur_seen = 1 }

  v = extract_metric($0, "LOCAL")
  if (v >= 0) { if (v > cur_lmem) cur_lmem = v; cur_seen = 1 }
  v = extract_metric($0, "LMEM")
  if (v >= 0) { if (v > cur_lmem) cur_lmem = v; cur_seen = 1 }

  v = extract_metric($0, "STACK")
  if (v >= 0) { if (v > cur_stack) cur_stack = v; cur_seen = 1 }
}

END {
  flush_func()
  printf "__SUMMARY__ %d %d %d %d %d %d %d %d %d\n", kernels, max_reg, max_smem, max_stack, max_lmem_obs, max_spill_obs, violations, lmem_violations, stack_violations
}
'

TOTAL_FILES=0
TOTAL_KERNELS=0
GLOBAL_MAX_REG=0
MAX_SMEM=0
MAX_STACK_OBS=0
MAX_LMEM_OBS=0
GLOBAL_MAX_SPILL=0
TOTAL_VIOLATIONS=0
TOTAL_LMEM_VIOLATIONS=0
TOTAL_STACK_VIOLATIONS=0
FAILED_FILES=0

audit_stream() {
  local label="$1"
  local content="$2"
  local f_cnt=0 f_reg=0 f_smem=0 f_stack=0 f_lmem=0 f_spill=0 f_viol=0 f_lmem_viol=0 f_stack_viol=0
  local line

  TOTAL_FILES=$((TOTAL_FILES + 1))

  while IFS= read -r line; do
    if [[ "${line}" == __SUMMARY__* ]]; then
      read -r _ f_cnt f_reg f_smem f_stack f_lmem f_spill f_viol f_lmem_viol f_stack_viol <<< "${line}"
    else
      printf '%s\n' "${line}"
    fi
  done < <(printf '%s\n' "${content}" | awk \
    -v max_lmem_limit="${MAX_LMEM}" \
    -v max_stack_limit="${MAX_STACK}" \
    -v max_spill_limit="${EFFECTIVE_MAX_SPILL}" \
    -v verbose="${VERBOSE}" \
    "${AWK_PARSER}")

  TOTAL_KERNELS=$((TOTAL_KERNELS + f_cnt))
  if (( f_reg > GLOBAL_MAX_REG )); then GLOBAL_MAX_REG="${f_reg}"; fi
  if (( f_smem > MAX_SMEM )); then MAX_SMEM="${f_smem}"; fi
  if (( f_stack > MAX_STACK_OBS )); then MAX_STACK_OBS="${f_stack}"; fi
  if (( f_lmem > MAX_LMEM_OBS )); then MAX_LMEM_OBS="${f_lmem}"; fi
  if (( f_spill > GLOBAL_MAX_SPILL )); then GLOBAL_MAX_SPILL="${f_spill}"; fi
  TOTAL_VIOLATIONS=$((TOTAL_VIOLATIONS + f_viol))
  TOTAL_LMEM_VIOLATIONS=$((TOTAL_LMEM_VIOLATIONS + f_lmem_viol))
  TOTAL_STACK_VIOLATIONS=$((TOTAL_STACK_VIOLATIONS + f_stack_viol))

  if [[ "${f_cnt}" -eq 0 ]]; then
    echo "[FAIL] ${label}: 0 CUDA kernels parsed from cuobjdump output" >&2
    FAILED_FILES=$((FAILED_FILES + 1))
    return 1
  fi

  local status="PASS"
  if [[ "${f_viol}" -gt 0 ]]; then
    status="FAIL"
    FAILED_FILES=$((FAILED_FILES + 1))
  fi
  printf '[%s] %s | kernels=%d | max_reg=%d | max_smem=%d B | max_stack=%d B | max_lmem=%d B | max_spill=%d B | lmem_violations=%d | stack_violations=%d | violations=%d\n' \
    "${status}" "${label}" "${f_cnt}" "${f_reg}" "${f_smem}" "${f_stack}" "${f_lmem}" "${f_spill}" "${f_lmem_viol}" "${f_stack_viol}" "${f_viol}"
}

if [[ "${READ_STDIN}" -eq 1 ]]; then
  STDIN_DATA="$(cat)"
  audit_stream "<stdin>" "${STDIN_DATA}" || true
fi

for target in "${TARGETS[@]}"; do
  if [[ ! -f "${target}" ]]; then
    echo "[FAIL] ${target}: file not found" >&2
    TOTAL_FILES=$((TOTAL_FILES + 1))
    FAILED_FILES=$((FAILED_FILES + 1))
    continue
  fi
  if ! DUMP_OUT="$(cuobjdump --dump-resource-usage "${target}" 2>&1)"; then
    echo "[FAIL] ${target}: cuobjdump --dump-resource-usage failed:" >&2
    printf '%s\n' "${DUMP_OUT}" >&2
    TOTAL_FILES=$((TOTAL_FILES + 1))
    FAILED_FILES=$((FAILED_FILES + 1))
    continue
  fi
  audit_stream "${target}" "${DUMP_OUT}" || true
done

echo "--------------------------------------------------------------------------------"
printf '[TOTAL] files=%d | TOTAL_KERNELS=%d | max_reg=%d | MAX_SMEM=%d B | MAX_STACK=%d B (limit=%d B) | MAX_LMEM=%d B (limit=%d B) | max_spill=%d B (limit=%d B) | lmem_violations=%d | stack_violations=%d | violations=%d\n' \
  "${TOTAL_FILES}" "${TOTAL_KERNELS}" "${GLOBAL_MAX_REG}" "${MAX_SMEM}" "${MAX_STACK_OBS}" "${MAX_STACK}" \
  "${MAX_LMEM_OBS}" "${MAX_LMEM}" "${GLOBAL_MAX_SPILL}" "${EFFECTIVE_MAX_SPILL}" \
  "${TOTAL_LMEM_VIOLATIONS}" "${TOTAL_STACK_VIOLATIONS}" "${TOTAL_VIOLATIONS}"

if [[ "${FAILED_FILES}" -gt 0 || "${TOTAL_VIOLATIONS}" -gt 0 || "${TOTAL_KERNELS}" -eq 0 ]]; then
  echo "[GATE FAIL] SM75 LMEM+STACK audit failed (${TOTAL_VIOLATIONS} violation(s): LMEM=${TOTAL_LMEM_VIOLATIONS}, STACK=${TOTAL_STACK_VIOLATIONS}, ${FAILED_FILES} failed artifact(s))." >&2
  exit 1
fi

echo "[GATE PASS] All ${TOTAL_KERNELS} kernel(s) across ${TOTAL_FILES} artifact(s) satisfy LMEM <= ${MAX_LMEM} B, STACK <= ${MAX_STACK} B, and LMEM+STACK <= ${EFFECTIVE_MAX_SPILL} B."
exit 0
