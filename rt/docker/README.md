# VLLM-SM75-RT `v0.2.1` Container Delivery & Gate Guide

This directory packages the standalone SM75 inference engine (`sm75-rt 0.2.1`) into two delivery images (`standard` and `ultra`) and documents the Tier 0–3 verification gates.

---

## 1. Image Matrix

| Image | Dockerfile | Verified Local Size | Default Engine | Python / PyTorch / vLLM | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `vllm-sm75-rt:v0.2.1-standard` | [`Dockerfile.rt-standard`](./Dockerfile.rt-standard) | **1.26 GB** | `sm75-rt` | **ZERO** | Headless inference API (OpenAI + Anthropic) + native image/video (`ffmpeg 6.1.1`) + Tier-2 CPU KV offload + optional V5 `O_DIRECT` SSD prefix cache + `nvidia-pstated` + `doctor`/`plan`/`pcie-throughput` |
| `vllm-sm75-rt:v0.2.1-ultra` | [`Dockerfile.rt-ultra`](./Dockerfile.rt-ultra) | **4.30 GB** | `sm75-rt` | **ZERO vLLM / PyTorch** | Full Ultra Web Workbench + DSH `0.2.2-rc.5` + BenchLocal 9/9 on-demand Go `host-broker` + live PCIe RX/TX + `nvidia-pstated` |

---

## 2. Building Images

All commands MUST be executed from the **repository root** (`.` build context):

```bash
# 1. VLLM-SM75-RT Standard Image (v0.2.1, ~1.26 GB, ZERO Python/PyTorch/vLLM)
docker build -f rt/docker/Dockerfile.rt-standard \
  -t vllm-sm75-rt:v0.2.1-standard .

# 2. VLLM-SM75-RT Ultra Workbench Image (v0.2.1, ~4.30 GB, extends rt-standard)
docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.1-standard \
  -t vllm-sm75-rt:v0.2.1-ultra .
```

### Runtime Conventions

- **Default KV Precision**: All runtime profiles default to **`--kv-cache-dtype fp8`**; **`nvfp4` KV** remains an optional user selection on Qwen4 and Muse-Glimmer.
- **Default Prefix Cache Tiering**: Tier-2 **CPU KV offload (`--cpu-kv-offload-gib 16`) is enabled by default**; L3 V5 `O_DIRECT` **SSD prefix caching is disabled by default** and opt-in only when `--ssd-cache-dir /var/cache/sm75-ssd` is explicitly configured.
- **Stock Clocks by Default**: Images never apply GPU overclocking or undervolting. Any frequency tuning is left strictly to the host administrator.
- **Ports**: `1616` (Ultra Workbench Console, configurable via `SM75_CONSOLE_PORT`, e.g. `1615`), `8000` (OpenAI + Anthropic Inference API).
- **Persistent State & Caches**:
  - `/data` (`SM75_CONSOLE_ROOT=/data`): profiles, BenchLocal reports, speedtest SQLite history, and auth keys.
  - `/var/cache/sm75-pack` (`SM75_PACK_CACHE_DIR`): `.sm75pack` v2 warm-start weight cache (5.8x faster startup).
  - `/var/cache/sm75-ssd`: optional L3 V5 `O_DIRECT` NVMe/SSD persistent prefix cache (disabled by default; opt in via `--ssd-cache-dir /var/cache/sm75-ssd`).
- **Secrets**: pass `VLLM_API_KEY` strictly via environment variable (`-e VLLM_API_KEY=...`), never CLI argv.
- **P-State Idle Power**: `nvidia-pstated` (`v1.0.9`) + `/opt/vllm-sm75/pstate-supervisor.sh` are pre-installed. For `rt-standard` standalone with P8 supervision, pass `--entrypoint /opt/vllm-sm75/rt-pstate-entrypoint.sh`.

```bash
# Example: Run VLLM-SM75-RT v0.2.1 Standard (Qwen4-35B-A3B NVFP4, 4x T10, default FP8 KV + CPU KV offload)
docker run --rm --gpus all --ipc=host --shm-size=16g \
  -p 8000:8000 \
  -v /models:/models:ro \
  -v /var/cache/sm75-pack:/var/cache/sm75-pack \
  -e VLLM_API_KEY="your-secret-key" \
  vllm-sm75-rt:v0.2.1-standard \
    --model /models/Qwen4-35B-A3B-NVFP4 \
    --arch qwen4 --quant nvfp4 --kv-cache-dtype fp8 \
    --cpu-kv-offload-gib 16 \
    --spec-method dflash2 --draft-model /models/Qwen4-DFlash2 --num-spec-tokens 7 \
    --tp 4 --ep 4 --dcp 2 --max-model-len -1
# Optional: mount -v /srv/sm75-ssd:/var/cache/sm75-ssd and add
#   --ssd-cache-dir /var/cache/sm75-ssd --ssd-cache-max-gb 256
# to enable persistent L3 V5 O_DIRECT SSD prefix caching across restarts.
```

---

## 3. Tier 0–3 Verification Gate Playbook

### Tier 0 — Static, Binary & Config Gate (`rt/tests/tier0_gate.py`)

```bash
# Offline self-test (no GPU or nvcc required)
python3 -B rt/tests/tier0_gate.py --self-test

# Full binary + profile --check-config + source hygiene audit
python3 -B rt/tests/tier0_gate.py \
  --aot-so /usr/local/lib/libvllm_sm75_aot.so \
  --humming-so /usr/local/lib/libhumming_sm75_aot.so \
  --sm75-rt-bin /usr/local/bin/sm75-rt \
  --strict \
  --json-report /tmp/tier0_report.json
```

Pass criteria:
1. `cuobjdump --list-elf` strictly equals `["sm_75"]` on both `.so` libraries.
2. `cuobjdump --dump-resource-usage` verifies `LOCAL == 0 B` and `STACK == 0 B` on every hand-written kernel in `libvllm_sm75_aot.so` (833/833 kernels) and `LOCAL == 0 B, STACK <= 96 B` on Humming kernels.
3. `ldd` on both `.so` libraries and `sm75-rt` has ZERO `libtorch`, `libc10`, `libpython`, or `libaten`.
4. All `--check-config` profiles pass JSON validation, Watch Your Norms coupling, auto-max `-1` KV sizing, and Ultra stderr capacity regexes.
5. Zero CRLF (`\r\n`) and zero `__pycache__` inside `rt/`.

### Tier 1–3 — Prefill, Multimodal, V5 SSD & 8-GPU Validation

```bash
# Lossless Prefill & Decode gate benchmark
python3 -B rt/scripts/bench_qwen4_prefill_10k.py --self-test

# Native V5 O_DIRECT SSD Prefix Cache verifier (32K -> 1M + needle recall)
python3 -B rt/scripts/bench_v5_ssd_prefix_cache.py --self-test

# Native video + configurable multi-image + P8-safe PCIe verifier
python3 -B rt/scripts/verify_multimodal_video_and_pcie.py --self-test

# 8-GPU topology offline/live verification script
bash rt/scripts/verify_8gpu_sm75_rt.sh --image vllm-sm75-rt:v0.2.1-standard --models /srv/models/modelscope
```

---

## 4. Rollout & BenchLocal Host-Broker Note

1. **Pre-Flight Hardware Audit**:
   - `docker run --rm --gpus all vllm-sm75-rt:v0.2.1-standard doctor --json`
   - `docker run --rm --gpus all vllm-sm75-rt:v0.2.1-standard pcie-throughput --json`
   - `docker run --rm -v /models:/models:ro vllm-sm75-rt:v0.2.1-standard plan --model /models/Qwen4-35B-A3B-NVFP4 --json`
2. **Upgrading Ultra with BenchLocal On-Demand Execution**:
   - After upgrading the Ultra container name or image ID, re-bind the host `host-broker` instance config to the new container name and Image ID so `SO_PEERCRED` verification succeeds for all 9/9 BenchLocal suites.

## 5. Acknowledgements

- Special thanks to [`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797) for the SM75 Prefill optimization insights (merged Prefill GEMM/MoE, chunked prefill sizing, and QSA/GDN latency improvements) that inspired our 100% lossless SM75 Prefill acceleration in `v0.2.1`.
