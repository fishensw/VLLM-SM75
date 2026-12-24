# VLLM-SM75-RT Container Delivery & Tier 0–3 Lossless Gate Guide

This directory packages the pure-Rust + AOT CUDA (`sm_75`-only) inference runtime (`sm75-rt`) into three progressive delivery images and documents the release-blocking Tier 0–3 lossless verification gates.

---

## 1. Image Matrix

| Image | Dockerfile | Target Size | Default Engine | Python / PyTorch / vLLM | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `vllm-sm75-rt:v0.2.0.0-standard` | [`Dockerfile.rt-standard`](./Dockerfile.rt-standard) | **~1.0 GB** | `sm75-rt` | **ZERO** | Minimal headless inference runtime + `nvidia-pstated` + `cuobjdump` (`doctor`/`plan`/`audit-ptx`) |
| `vllm-sm75-rt:v0.2.0.0-ultra` | [`Dockerfile.rt-ultra`](./Dockerfile.rt-ultra) | **~4.0 GB** | `sm75-rt` | **ZERO vLLM / PyTorch** | Full Ultra Console + DSH `0.2.2-rc.5` + BenchLocal + Go `host-broker` + `nvidia-pstated` |

---

## 2. Building Images

All commands MUST be executed from the **repository root** (`.` build context):

```bash
# 1. Pure-RT Standard Image (v0.2.0.0, ~1.03 GB, ZERO Python/PyTorch/vLLM)
docker build -f rt/docker/Dockerfile.rt-standard \
  -t vllm-sm75-rt:v0.2.0.0-standard .

# 2. Pure-RT Ultra Workbench Image (v0.2.0.0, ~4.00 GB, extends rt-standard)
docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.0.0-standard \
  -t vllm-sm75-rt:v0.2.0.0-ultra .
```

### Runtime Conventions

- **Ports**: `1616` (Ultra Workbench Console, `SM75_CONSOLE_PORT`), `8000` (OpenAI-compatible Inference API).
- **Persistent State**: mount `/data` (`SM75_CONSOLE_ROOT=/data`) for profiles, BenchLocal reports, speedtest SQLite history, and auth keys.
- **Secrets**: pass `VLLM_API_KEY` strictly via environment variable (`-e VLLM_API_KEY=...`), never CLI argv.
- **P-State Idle Power**: `nvidia-pstated` (`v1.0.9`) + `/opt/vllm-sm75/pstate-supervisor.sh` are pre-installed in all three images. For `rt-standard` standalone with P8 supervision, pass `--entrypoint /opt/vllm-sm75/rt-pstate-entrypoint.sh`.

```bash
# Example: Run v0.2.0.0 Pure-RT Standard (Qwen4-35B-A3B NVFP4, 4x T10, auto-max context)
docker run --rm --gpus all --ipc=host --shm-size=16g \
  -p 8000:8000 \
  -v /models:/models:ro \
  -v /var/cache/sm75-pack:/var/cache/sm75-pack \
  -e VLLM_API_KEY="your-secret-key" \
  vllm-sm75-rt:v0.2.0.0-standard \
    --model /models/Qwen4-35B-A3B-NVFP4 \
    --arch qwen4 --quant nvfp4 --kv-cache-dtype nvfp4 \
    --spec-method dflash2 --draft-model /models/Qwen4-DFlash2 --num-spec-tokens 7 \
    --tp 4 --ep 4 --dcp 2 --max-model-len -1
```

---

## 3. Tier 0–3 Lossless Release Gate Playbook

### Tier 0 — Static, Binary & 18-Profile Config Gate (`rt/tests/tier0_gate.py`)

Runs automatically during Docker builds and locally before every release:

```bash
# Offline parser / matrix / hygiene self-test (no GPU or nvcc required)
python3 -B rt/tests/tier0_gate.py --self-test

# Full binary + 18-profile --check-config + source hygiene audit
python3 -B rt/tests/tier0_gate.py \
  --aot-so /usr/local/lib/libvllm_sm75_aot.so \
  --humming-so /usr/local/lib/libhumming_sm75_aot.so \
  --sm75-rt-bin /usr/local/bin/sm75-rt \
  --json-report /tmp/tier0_report.json
```

Pass criteria (exit code `0` only if ALL pass):
1. `cuobjdump --list-elf` strictly equals `["sm_75"]` on both `.so` libraries.
2. `cuobjdump --dump-resource-usage` verifies `LOCAL == 0 B` on every hand-written kernel in `libvllm_sm75_aot.so` and `LOCAL <= 64 B` on Humming kernels in `libhumming_sm75_aot.so`.
3. `ldd` on both `.so` libraries and `sm75-rt` has ZERO `libtorch`, `libc10`, `libpython`, or `libaten`.
4. All 18 production `--check-config` profiles pass JSON validation, Watch Your Norms (`moe_norm_calibration`) strong coupling (`k=4/16 -> true`, `k=8 -> false`), auto-max `-1` KV sizing, and Ultra stderr capacity regexes.
5. Zero CRLF (`\r\n`) and zero `__pycache__` inside `rt/`.

### Tier 1 — SM75 GPU Kernel Numerical Parity

```bash
python3 -B rt/tests/test_phase0_aot_parity.py
python3 -B rt/tests/test_wave1_kernels_parity.py
```

### Tier 2 — Lossless Quality & Dual-Engine A/B Gate (`rt/tests/tier2_ab_harness.py`)

```bash
# Offline self-test of all Tier 2 calculators, PNG generator, BenchLocal comparator, and parsers
python3 -B rt/tests/tier2_ab_harness.py --self-test

# Live A/B comparison: vLLM baseline (:8000) vs sm75-rt candidate (:8001)
python3 -B rt/tests/tier2_ab_harness.py \
  --baseline-url http://127.0.0.1:8000 \
  --candidate-url http://127.0.0.1:8001 \
  --api-key "${VLLM_API_KEY}" \
  --gates greedy-50,ppl-kl,needle,vision-8img,metrics-contract \
  --lengths 1K,32K,128K,512K,1M \
  --json-report /tmp/tier2_live.json

# BenchLocal A/B comparison (requires matching fixtureId)
python3 -B rt/tests/tier2_ab_harness.py \
  --gates benchlocal-ab \
  --baseline-bench /data/benchlocal/vllm_report.json \
  --candidate-bench /data/benchlocal/sm75_rt_report.json \
  --json-report /tmp/tier2_benchlocal.json

# Post-idle P8 power verification (all GPUs P8 & <= 15 W)
python3 -B rt/tests/tier2_ab_harness.py \
  --gates p8-idle \
  --idle-wait-sec 65 \
  --p8-max-watts 15.0
```

Tier 2 release thresholds:
- `greedy-50`: deterministic `temperature=0, max_tokens=64` exact match & edit similarity parity.
- `ppl-kl`: `|delta_PPL| < 0.001` and forward `KL < 0.001`.
- `needle`: `100%` passkey retrieval across `1K / 32K / 128K / 512K / 1M`.
- `vision-8img`: HTTP 200 valid multimodal response on 8 distinct synthetic RGB PNGs + healthy `/health`.
- `benchlocal-ab`: identical `fixtureId`, deterministic suites `delta == 0`, and `HermesAgent-20 >= baseline`.
- `metrics-contract`: all Ultra `vllm:*` series + `sm75_rt_info` on `/metrics` and valid `/monitor/spec_decode` via `x-api-key-hash: sha256(api_key)`.
- `p8-idle`: all GPUs in `P8` with `power.draw <= 15.0 W`.

### Tier 3 — Soak, Throughput & Production Shadow Gate

1. Run 24-hour mixed workload (long-context prefill + concurrent decode + 8-image VLM + tool-call/reasoning traffic) under `v0.1.9-ultra` with `sm75-rt` enabled.
2. Verify zero OOM, zero CUDA illegal memory access, zero KV leak (`kv_cache_usage_perc` returns to `0.0` at idle), and `sm75-rt` decode throughput >= `vllm` baseline across all 18 production matrix topologies.
3. Verify automatic P8 power-down (`<= 15 W`/GPU) after idle timeout and sub-second wake-up on next request.

---

## 4. Pure-RT `v0.2.0.0` Rollout & Rollback Protocol

1. **Pre-Flight Hardware & VRAM Audit**:
   - Run `docker run --rm --gpus all vllm-sm75-rt:v0.2.0.0-standard doctor --json` to verify CUDA driver, SM75 compute capability, and P2P silicon read/write health.
   - Run `docker run --rm -v /models:/models:ro vllm-sm75-rt:v0.2.0.0-standard plan --model /models/Qwen4-35B-A3B-NVFP4 --json` for zero-GPU-allocation VRAM & KV budget estimation.
2. **Deploy Pure-RT `v0.2.0.0`**:
   - Deploy `vllm-sm75-rt:v0.2.0.0-standard` (~1.03 GB, headless API) or `vllm-sm75-rt:v0.2.0.0-ultra` (~4.00 GB, full Ultra Workbench defaulting to `SM75_ENGINE_RUNTIME=sm75-rt`), optionally mounting `/var/cache/sm75-pack` for 4x faster `.sm75pack` v2 warm starts.
   - Keep a dedicated `/data` volume separate from legacy Python `v0.1.8` containers for clean side-by-side rollback.
