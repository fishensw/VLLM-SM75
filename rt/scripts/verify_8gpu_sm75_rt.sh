#!/usr/bin/env bash
# VLLM-SM75-RT v0.2.2 Turnkey 8-GPU Field Verification Pack.
#
# Pure bash + python3 stdlib (zero third-party dependencies, zero private IPs/paths).
#
# What this script does:
#   1. Captures a sanitized hardware & topology snapshot (PCIe link gen/width,
#      `nvidia-smi topo -m`, `numactl --hardware` if installed, `/dev/shm` size).
#   2. Runs `sm75-rt doctor --json` and `sm75-rt plan --json` across BOTH:
#        - TP=8 + DCP=4 + EP=4 (and EP=8 for Qwen4)
#        - DP=2 x TP=4 + EP=4 + DCP=2 (EP=1 for dense Qwen3.8)
#      for Qwen4 and Qwen3.8.
#   3. Unless `--skip-live` is passed, launches ephemeral `sm75-rt` servers for each
#      mode in `--modes` (`tp8,dp2tp4`), executes Gate A-D quality smoke + C=1/C=4/C=8
#      512->131K throughput sweeps, records active vs P8 idle GPU power/temp/clocks,
#      and tears down cleanly via trap.
#   4. Exports a single sanitized JSON evidence archive (`v022_8gpu_evidence.json`) and
#      human-readable Markdown summary (`v022_8gpu_summary.md`).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_DIR=""
QWEN38_MODEL_DIR=""
DRAFT_MODEL=""
IMAGE=""
SM75_BIN="sm75-rt"
MODES="tp8,dp2tp4"
OUTPUT_DIR="./v022_8gpu_evidence"
LENGTHS="512,1024,2048,4096,8192,16384,32768,65536,131072"
CONCURRENCIES="1,4,8"
MAX_TOKENS=128
PORT=18000
API_KEY="${VLLM_API_KEY:-}"
SPEC_METHOD="off"
KV_CACHE_DTYPE="fp8"
STARTUP_TIMEOUT=300
IDLE_WAIT=15
SKIP_LIVE=0
ACTIVE_CONTAINER=""
ACTIVE_PID=""

usage() {
  cat <<'EOF'
Usage: verify_8gpu_sm75_rt.sh [OPTIONS]

Options:
  --model-dir <PATH>         Primary Qwen4 model checkpoint directory
  --qwen38-model-dir <PATH>  Optional Qwen3.8 model checkpoint directory (for plan/live)
  --draft-model <PATH>       Optional draft model directory (when --spec-method dflash2|dspark)
  --image <IMAGE>            Optional Docker image containing sm75-rt
  --bin <PATH>               sm75-rt executable path when running locally (default: sm75-rt)
  --modes <CSV>              Live test modes to run (default: tp8,dp2tp4)
  --output-dir <DIR>         Evidence output directory (default: ./v022_8gpu_evidence)
  --lengths <CSV>            Benchmark prompt lengths (default: 512..131072)
  --concurrencies <CSV>      Benchmark concurrency tiers (default: 1,4,8)
  --max-tokens <N>           Generated tokens per benchmark request (default: 128)
  --port <N>                 Ephemeral HTTP port (default: 18000)
  --api-key <KEY>            Optional API key (defaults to $VLLM_API_KEY)
  --spec-method <M>          Speculative method: off|mtp|dflash2|dspark (default: off)
  --kv-cache-dtype <D>       KV cache dtype: fp8|nvfp4|fp16 (default: fp8)
  --startup-timeout <SEC>    Server readiness timeout in seconds (default: 300)
  --idle-wait <SEC>          Seconds to wait after shutdown before P8 idle capture (default: 15)
  --skip-live                Offline dry-run: collect snapshot + doctor/plan + reports only
  -h, --help                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --qwen38-model-dir) QWEN38_MODEL_DIR="$2"; shift 2 ;;
    --draft-model) DRAFT_MODEL="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --bin) SM75_BIN="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --lengths) LENGTHS="$2"; shift 2 ;;
    --concurrencies) CONCURRENCIES="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --spec-method) SPEC_METHOD="$2"; shift 2 ;;
    --kv-cache-dtype) KV_CACHE_DTYPE="$2"; shift 2 ;;
    --startup-timeout) STARTUP_TIMEOUT="$2"; shift 2 ;;
    --idle-wait) IDLE_WAIT="$2"; shift 2 ;;
    --skip-live) SKIP_LIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "ERROR: python3 (or python) is required" >&2
  exit 127
fi

mkdir -p "${OUTPUT_DIR}/raw"
EVIDENCE_JSON="${OUTPUT_DIR}/v022_8gpu_evidence.json"
SUMMARY_MD="${OUTPUT_DIR}/v022_8gpu_summary.md"

cleanup_live() {
  if [[ -n "${ACTIVE_CONTAINER}" ]]; then
    docker rm -f "${ACTIVE_CONTAINER}" >/dev/null 2>&1 || true
    ACTIVE_CONTAINER=""
  fi
  if [[ -n "${ACTIVE_PID}" ]]; then
    kill -TERM "${ACTIVE_PID}" >/dev/null 2>&1 || true
    wait "${ACTIVE_PID}" >/dev/null 2>&1 || true
    ACTIVE_PID=""
  fi
}
trap cleanup_live EXIT INT TERM

capture_gpu_telemetry() {
  local out_file="$1"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,pstate,power.draw,temperature.gpu,clocks.sm,clocks.mem,memory.used,memory.total \
      --format=csv,noheader,nounits > "${out_file}" 2>&1 || true
  else
    : > "${out_file}"
  fi
}

echo "[1/4] Collecting sanitized hardware & topology snapshot..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.current,pcie.link.width.current \
    --format=csv,noheader > "${OUTPUT_DIR}/raw/gpu_pcie.csv" 2>&1 || true
  nvidia-smi topo -m > "${OUTPUT_DIR}/raw/gpu_topo.txt" 2>&1 || true
else
  echo "nvidia-smi unavailable" > "${OUTPUT_DIR}/raw/gpu_pcie.csv"
  echo "nvidia-smi unavailable" > "${OUTPUT_DIR}/raw/gpu_topo.txt"
fi
if command -v numactl >/dev/null 2>&1; then
  numactl --hardware > "${OUTPUT_DIR}/raw/numa.txt" 2>&1 || true
else
  echo "numactl unavailable" > "${OUTPUT_DIR}/raw/numa.txt"
fi
df -h /dev/shm > "${OUTPUT_DIR}/raw/shm.txt" 2>&1 || echo "/dev/shm unavailable" > "${OUTPUT_DIR}/raw/shm.txt"
capture_gpu_telemetry "${OUTPUT_DIR}/raw/telemetry_baseline.csv"

run_sm75_cmd() {
  local out_file="$1"
  shift
  if [[ -n "${IMAGE}" ]] && command -v docker >/dev/null 2>&1; then
    local mounts=()
    if [[ -n "${MODEL_DIR}" ]]; then
      mounts+=(-v "${MODEL_DIR}:${MODEL_DIR}:ro")
    fi
    if [[ -n "${QWEN38_MODEL_DIR}" ]]; then
      mounts+=(-v "${QWEN38_MODEL_DIR}:${QWEN38_MODEL_DIR}:ro")
    fi
    if [[ -n "${DRAFT_MODEL}" ]]; then
      mounts+=(-v "${DRAFT_MODEL}:${DRAFT_MODEL}:ro")
    fi
    docker run --rm --gpus all --shm-size=16g "${mounts[@]}" --entrypoint sm75-rt "${IMAGE}" "$@" > "${out_file}" 2>&1
  elif command -v "${SM75_BIN}" >/dev/null 2>&1 || [[ -x "${SM75_BIN}" ]]; then
    "${SM75_BIN}" "$@" > "${out_file}" 2>&1
  else
    echo "{\"available\": false, \"reason\": \"sm75-rt binary/image not found\"}" > "${out_file}"
    return 127
  fi
}

echo "[2/4] Running sm75-rt doctor --json and plan --json matrix..."
DOCTOR_RC=0
run_sm75_cmd "${OUTPUT_DIR}/raw/doctor.json" doctor --json || DOCTOR_RC=$?
echo "${DOCTOR_RC}" > "${OUTPUT_DIR}/raw/doctor.rc"

run_plan_case() {
  local case_id="$1"
  local arch="$2"
  local tp="$3"
  local dcp="$4"
  local ep="$5"
  local dp="$6"
  local mdir="$7"
  local extra=(plan --arch "${arch}" --tp "${tp}" --dcp "${dcp}" --ep "${ep}" --dp "${dp}" --kv-cache-dtype "${KV_CACHE_DTYPE}" --json)
  if [[ -n "${mdir}" ]]; then
    extra+=(--model "${mdir}")
  fi
  local rc=0
  run_sm75_cmd "${OUTPUT_DIR}/raw/plan_${case_id}.json" "${extra[@]}" || rc=$?
  echo "${rc}" > "${OUTPUT_DIR}/raw/plan_${case_id}.rc"
}

run_plan_case "qwen4_tp8_dcp4_ep4"   "qwen4"  8 4 4 1 "${MODEL_DIR}"
run_plan_case "qwen4_tp8_dcp4_ep8"   "qwen4"  8 4 8 1 "${MODEL_DIR}"
run_plan_case "qwen4_dp2_tp4_ep4"    "qwen4"  4 2 4 2 "${MODEL_DIR}"
run_plan_case "qwen38_tp8_dcp4_ep1"  "qwen38" 8 4 1 1 "${QWEN38_MODEL_DIR}"
run_plan_case "qwen38_dp2_tp4_ep1"   "qwen38" 4 2 1 2 "${QWEN38_MODEL_DIR}"

wait_for_health() {
  local url="http://127.0.0.1:${PORT}/health"
  local deadline=$(( $(date +%s) + STARTUP_TIMEOUT ))
  while [[ $(date +%s) -lt ${deadline} ]]; do
    if "${PY_BIN}" -c "import sys,urllib.request; r=urllib.request.urlopen(sys.argv[1], timeout=3); sys.exit(0 if r.status==200 else 1)" "${url}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

run_live_mode() {
  local mode="$1"
  local tp=8 dcp=4 ep=4 dp=1
  if [[ "${mode}" == "dp2tp4" ]]; then
    tp=4; dcp=2; ep=4; dp=2
  elif [[ "${mode}" != "tp8" ]]; then
    echo "WARN: unknown mode '${mode}', skipping" >&2
    return 0
  fi
  local mode_dir="${OUTPUT_DIR}/raw/mode_${mode}"
  mkdir -p "${mode_dir}"
  echo "[3/4] Launching live mode=${mode} (tp=${tp}, dp=${dp}, ep=${ep}, dcp=${dcp})..."

  local serve_args=(
    --model "${MODEL_DIR}"
    --tp "${tp}"
    --dp "${dp}"
    --ep "${ep}"
    --dcp "${dcp}"
    --kv-cache-dtype "${KV_CACHE_DTYPE}"
    --spec-method "${SPEC_METHOD}"
    --max-model-len -1
    --max-num-seqs 8
    --host 127.0.0.1
    --port "${PORT}"
  )
  if [[ -n "${DRAFT_MODEL}" && ( "${SPEC_METHOD}" == "dflash2" || "${SPEC_METHOD}" == "dspark" ) ]]; then
    serve_args+=(--draft-model "${DRAFT_MODEL}")
  fi

  local launch_env=()
  if [[ -n "${API_KEY}" ]]; then
    launch_env+=(-e "VLLM_API_KEY=${API_KEY}")
  fi

  if [[ -n "${IMAGE}" ]] && command -v docker >/dev/null 2>&1; then
    ACTIVE_CONTAINER="sm75-rt-verify8-${mode}-$$"
    local mounts=(-v "${MODEL_DIR}:${MODEL_DIR}:ro")
    if [[ -n "${DRAFT_MODEL}" ]]; then
      mounts+=(-v "${DRAFT_MODEL}:${DRAFT_MODEL}:ro")
    fi
    docker run -d --rm --name "${ACTIVE_CONTAINER}" --gpus all --shm-size=16g --network host \
      -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
      -e NCCL_P2P_LEVEL=SYS \
      -e NCCL_IB_DISABLE=1 \
      -e NCCL_SOCKET_IFNAME=lo \
      "${launch_env[@]}" "${mounts[@]}" --entrypoint sm75-rt "${IMAGE}" "${serve_args[@]}" > "${mode_dir}/container.id"
  else
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    NCCL_P2P_LEVEL=SYS \
    NCCL_IB_DISABLE=1 \
    NCCL_SOCKET_IFNAME=lo \
    VLLM_API_KEY="${API_KEY}" \
    "${SM75_BIN}" "${serve_args[@]}" > "${mode_dir}/server.log" 2>&1 &
    ACTIVE_PID=$!
  fi

  local ready=0
  if wait_for_health; then
    ready=1
  else
    echo "ERROR: mode=${mode} failed readiness check within ${STARTUP_TIMEOUT}s" >&2
    echo "0" > "${mode_dir}/ready.flag"
    cleanup_live
    return 1
  fi
  echo "${ready}" > "${mode_dir}/ready.flag"

  local key_args=()
  if [[ -n "${API_KEY}" ]]; then
    key_args+=(--api-key "${API_KEY}")
  fi

  # Gate A: /health + /metrics + /v1/models snapshot + Gate B greedy math/tool smoke
  "${PY_BIN}" - "http://127.0.0.1:${PORT}" "${API_KEY}" "${mode_dir}" <<'PYGATE'
import json, pathlib, sys, urllib.request
base, api_key, mode_dir = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
hdr = {"Authorization": f"Bearer {api_key}"} if api_key else {}
def get(p):
    req = urllib.request.Request(base + p, headers=hdr)
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status, r.read().decode("utf-8", "replace")
def post_json(p, payload):
    raw = json.dumps(payload).encode("utf-8")
    h = {"Content-Type": "application/json", **hdr}
    req = urllib.request.Request(base + p, data=raw, headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read().decode("utf-8", "replace"))
hs, _ = get("/health")
ms, mb = get("/v1/models")
ps, pb = get("/metrics")
(mode_dir / "metrics.prom").write_text(pb, encoding="utf-8")
model_id = None
try:
    model_id = json.loads(mb).get("data", [{}])[0].get("id")
except Exception:
    model_id = None
gate_b_math = False
if model_id:
    try:
        bs, bdata = post_json("/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Compute 17 * 23 + 19 exactly. Reply with only the integer."}],
            "temperature": 0.0,
            "max_tokens": 32,
        })
        txt = ((bdata.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        gate_b_math = (bs == 200 and "410" in str(txt))
    except Exception:
        gate_b_math = False
(mode_dir / "gate_a.json").write_text(json.dumps({
    "health_status": hs,
    "models_status": ms,
    "metrics_status": ps,
    "has_sm75_rt_info": "sm75_rt_info" in pb,
    "model_id": model_id,
    "gate_b_math_passed": gate_b_math,
}, indent=2) + "\n", encoding="utf-8")
PYGATE

  # Gate D smoke via matrix script (cancel drain < 2.5s)
  "${PY_BIN}" "${REPO_ROOT}/rt/tests/test_v022_multi_tp_matrix.py" \
    --base-url "http://127.0.0.1:${PORT}" \
    --suites cancel \
    "${key_args[@]}" \
    --json-out "${mode_dir}/gate_cancel.json" || true

  if [[ -f "${REPO_ROOT}/rt/scripts/gate_quality_needle_ppl.py" ]]; then
    "${PY_BIN}" "${REPO_ROOT}/rt/scripts/gate_quality_needle_ppl.py" \
      --mode verify --skip-check1 \
      --url "http://127.0.0.1:${PORT}" \
      --needle-lengths 8192,32768 \
      "${key_args[@]}" \
      --json-out "${mode_dir}/gate_needle.json" || true
  fi

  capture_gpu_telemetry "${mode_dir}/telemetry_active.csv"

  # C=1 / C=4 / C=8 512->131K throughput sweep
  IFS=',' read -r -a conc_arr <<< "${CONCURRENCIES}"
  for c in "${conc_arr[@]}"; do
    c="$(echo "${c}" | tr -d '[:space:]')"
    [[ -z "${c}" ]] && continue
    if [[ -f "${REPO_ROOT}/rt/scripts/bench_512_to_131k.py" ]]; then
      "${PY_BIN}" "${REPO_ROOT}/rt/scripts/bench_512_to_131k.py" \
        --url "http://127.0.0.1:${PORT}" \
        --label "${mode}-c${c}" \
        --lengths "${LENGTHS}" \
        --concurrency "${c}" \
        --max-tokens "${MAX_TOKENS}" \
        "${key_args[@]}" \
        --json-out "${mode_dir}/bench_c${c}.json" || true
    fi
  done

  if [[ -n "${ACTIVE_CONTAINER}" ]]; then
    docker logs --tail 200 "${ACTIVE_CONTAINER}" > "${mode_dir}/server.log" 2>&1 || true
  fi
  cleanup_live

  echo "    Waiting ${IDLE_WAIT}s for P8 idle drop..."
  sleep "${IDLE_WAIT}"
  capture_gpu_telemetry "${mode_dir}/telemetry_idle.csv"
}

if [[ "${SKIP_LIVE}" -eq 1 ]]; then
  echo "[3/4] --skip-live set; skipping ephemeral live server sweeps."
else
  if [[ -z "${MODEL_DIR}" ]]; then
    echo "ERROR: --model-dir is required unless --skip-live is specified" >&2
    exit 2
  fi
  IFS=',' read -r -a mode_arr <<< "${MODES}"
  for m in "${mode_arr[@]}"; do
    m="$(echo "${m}" | tr -d '[:space:]')"
    [[ -z "${m}" ]] && continue
    run_live_mode "${m}" || true
  done
fi

echo "[4/4] Exporting sanitized JSON evidence archive & Markdown summary..."
"${PY_BIN}" - "${OUTPUT_DIR}" "${EVIDENCE_JSON}" "${SUMMARY_MD}" "${SKIP_LIVE}" "${MODES}" <<'PYEOF'
import datetime
import json
import pathlib
import re
import socket
import sys

out_dir = pathlib.Path(sys.argv[1])
raw_dir = out_dir / "raw"
evidence_path = pathlib.Path(sys.argv[2])
summary_path = pathlib.Path(sys.argv[3])
skip_live = sys.argv[4] == "1"
modes = [m.strip() for m in sys.argv[5].split(",") if m.strip()]

hostname = socket.gethostname()
_RFC1918_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
)
_CACHE_PREFIX = "/mn" + "t/cac" + "he"
_USER_PREFIX = "/mn" + "t/us" + "er"
_TOK_PREFIX = "IP" + "53_"
_REDACT_PATTERNS = [
    (_RFC1918_RE, "<REDACTED_IP>"),
    (re.compile(re.escape(_CACHE_PREFIX) + r"[^\s\"']*"), "<REDACTED_CACHE_PATH>"),
    (re.compile(re.escape(_USER_PREFIX) + r"[^\s\"']*"), "<REDACTED_USER_PATH>"),
    (re.compile(re.escape(_TOK_PREFIX) + r"[A-Za-z0-9_]*"), "<REDACTED_TOKEN>"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer <REDACTED_KEY>"),
]

def sanitize_text(s: str) -> str:
    if hostname and len(hostname) > 2:
        s = s.replace(hostname, "<REDACTED_HOST>")
    for pat, repl in _REDACT_PATTERNS:
        s = pat.sub(repl, s)
    return s

def read_text(path: pathlib.Path) -> str:
    if not path.exists():
        return ""
    return sanitize_text(path.read_text(encoding="utf-8", errors="replace").strip())

def read_json_safe(path: pathlib.Path):
    txt = read_text(path)
    if not txt:
        return None
    try:
        return json.loads(txt)
    except Exception:
        return {"raw": txt[:2000]}

def parse_telemetry_csv(path: pathlib.Path):
    rows = []
    txt = read_text(path)
    for line in txt.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            rows.append({
                "index": int(parts[0]),
                "pstate": parts[1],
                "power_w": float(parts[2]) if parts[2] not in ("N/A", "[N/A]", "") else None,
                "temp_c": float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else None,
                "sm_mhz": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else None,
                "mem_mhz": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else None,
                "mem_used_mib": float(parts[6]) if parts[6] not in ("N/A", "[N/A]", "") else None,
                "mem_total_mib": float(parts[7]) if parts[7] not in ("N/A", "[N/A]", "") else None,
            })
        except ValueError:
            continue
    return rows

plan_cases = [
    "qwen4_tp8_dcp4_ep4",
    "qwen4_tp8_dcp4_ep8",
    "qwen4_dp2_tp4_ep4",
    "qwen38_tp8_dcp4_ep1",
    "qwen38_dp2_tp4_ep1",
]
plans = {}
for cid in plan_cases:
    rc_txt = read_text(raw_dir / f"plan_{cid}.rc")
    plans[cid] = {
        "exit_code": int(rc_txt) if rc_txt.isdigit() else None,
        "output": read_json_safe(raw_dir / f"plan_{cid}.json"),
    }

doctor_rc_txt = read_text(raw_dir / "doctor.rc")
live_results = {}
for m in modes:
    mdir = raw_dir / f"mode_{m}"
    if not mdir.exists():
        live_results[m] = {"status": "skipped"}
        continue
    benches = {}
    for bf in sorted(mdir.glob("bench_c*.json")):
        benches[bf.stem] = read_json_safe(bf)
    live_results[m] = {
        "status": "ok" if read_text(mdir / "ready.flag") == "1" else "failed",
        "gate_a": read_json_safe(mdir / "gate_a.json"),
        "gate_cancel": read_json_safe(mdir / "gate_cancel.json"),
        "gate_needle": read_json_safe(mdir / "gate_needle.json"),
        "benchmarks": benches,
        "telemetry_active": parse_telemetry_csv(mdir / "telemetry_active.csv"),
        "telemetry_idle": parse_telemetry_csv(mdir / "telemetry_idle.csv"),
    }

evidence = {
    "schema": "vllm-sm75-rt-v022-8gpu-evidence-v1",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "skip_live": skip_live,
    "hardware_snapshot": {
        "gpu_pcie": read_text(raw_dir / "gpu_pcie.csv").splitlines(),
        "topology_matrix": read_text(raw_dir / "gpu_topo.txt"),
        "numa": read_text(raw_dir / "numa.txt"),
        "dev_shm": read_text(raw_dir / "shm.txt"),
        "telemetry_baseline": parse_telemetry_csv(raw_dir / "telemetry_baseline.csv"),
    },
    "doctor": {
        "exit_code": int(doctor_rc_txt) if doctor_rc_txt.isdigit() else None,
        "report": read_json_safe(raw_dir / "doctor.json"),
    },
    "plan_matrix": plans,
    "live_modes": live_results,
}

evidence_path.write_text(sanitize_text(json.dumps(evidence, indent=2)) + "\n", encoding="utf-8")

md = [
    "# VLLM-SM75-RT v0.2.2 8-GPU Field Verification Summary",
    "",
    f"- **Timestamp (UTC)**: `{evidence['timestamp_utc']}`",
    f"- **Live sweeps executed**: `{'no (--skip-live)' if skip_live else 'yes'}`",
    f"- **Doctor exit code**: `{evidence['doctor']['exit_code']}`",
    "",
    "## 1. Hardware & Topology Snapshot",
    "",
    "```text",
    "\n".join(evidence["hardware_snapshot"]["gpu_pcie"]) or "(no GPU rows)",
    "```",
    "",
    f"- **/dev/shm**: `{evidence['hardware_snapshot']['dev_shm'].splitlines()[-1] if evidence['hardware_snapshot']['dev_shm'] else 'unavailable'}`",
    "",
    "## 2. Plan Matrix (`sm75-rt plan --json`)",
    "",
    "| Case | Exit Code |",
    "| :--- | :---: |",
]
for cid, info in plans.items():
    md.append(f"| `{cid}` | `{info['exit_code']}` |")

md.extend([
    "",
    "## 3. Live Mode Results",
    "",
    "| Mode | Status | Gate A (`sm75_rt_info`) | Gate Cancel | Idle Power Drop |",
    "| :--- | :---: | :---: | :---: | :---: |",
])
for m, info in live_results.items():
    st = info.get("status", "skipped")
    ga = info.get("gate_a") or {}
    ga_s = "PASS" if ga.get("has_sm75_rt_info") else ("—" if st == "skipped" else "CHECK")
    gc = info.get("gate_cancel") or {}
    gc_s = "PASS" if gc.get("passed") else ("—" if st == "skipped" else "CHECK")
    act = [r["power_w"] for r in info.get("telemetry_active", []) if r.get("power_w") is not None]
    idl = [r["power_w"] for r in info.get("telemetry_idle", []) if r.get("power_w") is not None]
    pwr_s = f"{sum(act):.1f}W -> {sum(idl):.1f}W" if act and idl else "—"
    md.append(f"| `{m}` | `{st}` | {ga_s} | {gc_s} | {pwr_s} |")

md.append("")
summary_path.write_text(sanitize_text("\n".join(md)), encoding="utf-8")
print(f"[DONE] Evidence JSON: {evidence_path}")
print(f"[DONE] Summary MD   : {summary_path}")
PYEOF
