# VLLM-SM75-RT `v0.2.2` Container Delivery & Multi-TP Guide

This directory packages the standalone SM75 inference engine (`sm75-rt v0.2.2`) into two 100% public, reproducible delivery images (`standard` and `ultra`) and documents zero-hidden-env multi-TP deployment and verification gates.

---

## 1. Image Matrix

| Image | Size | CUDA / Host Driver | Dockerfile | Default Engine / Entrypoint | Python / PyTorch / vLLM | Purpose |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| `vllm-sm75-rt:v0.2.2-standard` *(default)* | `1.19 GB` | CUDA `12.4` (Driver `>= 550`) | [`Dockerfile.rt-standard`](./Dockerfile.rt-standard) | `sm75-rt` | **ZERO** | Headless OpenAI + Anthropic inference API, AOT `sm_75` CUDA + Humming kernels (`-cudart shared`), native image/video (`ffmpeg`/`ffprobe`), unified 3-tier KV cache (L1 GPU / L2 pinned Host RAM / optional L3 V5 `O_DIRECT` SSD), `.sm75pack` v3 warm-start cache, `nvidia-pstated`, `doctor --preflight` / `plan` / `pcie-throughput`, `/opt/sm75/build-manifest.json` |
| `vllm-sm75-rt:v0.2.2-ultra` *(default)* | `3.97 GB` | CUDA `12.4` (Driver `>= 550`) | [`Dockerfile.rt-ultra`](./Dockerfile.rt-ultra) | `sm75-console` | **ZERO vLLM / PyTorch** | Modern 8-page Ultra Web UI (`console-assets/`), embedded DSH `0.4.0-rc.2` isolated worker pool, BenchLocal Go `host-broker` (protocol v2), native SpeedTest v3.5.0, live PCIe RX/TX & P8 idle power |
| `vllm-sm75-rt:v0.2.2-cu13-standard` | `1.22 GB` | CUDA `13.0` (Driver `>= 580`) | [`Dockerfile.rt-standard`](./Dockerfile.rt-standard) | `sm75-rt` | **ZERO** | Same as `v0.2.2-standard`, compiled with `nvidia/cuda:13.0.0-devel-ubuntu24.04` (`libcudart.so.13` / `libcublas*.so.13` / `+cuda13` NCCL) |
| `vllm-sm75-rt:v0.2.2-cu13-ultra` | `4.01 GB` | CUDA `13.0` (Driver `>= 580`) | [`Dockerfile.rt-ultra`](./Dockerfile.rt-ultra) | `sm75-console` | **ZERO vLLM / PyTorch** | Same as `v0.2.2-ultra`, built directly on top of `vllm-sm75-rt:v0.2.2-cu13-standard` |

---

## 2. Building Images (100% Public Fresh-Machine Source Build)

Requires Docker BuildKit. Execute from the **repository root** (`.` build context; root `/.dockerignore` is authoritative):

### Option A: One-Command Buildx Bake ([`docker-bake.hcl`](./docker-bake.hcl))

```bash
# Default: CUDA 12.4 (Driver >= 550) -> builds standard + ultra automatically
docker buildx bake -f rt/docker/docker-bake.hcl cu12

# CUDA 13.0 flavor (Driver >= 580) -> builds cu13-standard + cu13-ultra automatically
docker buildx bake -f rt/docker/docker-bake.hcl cu13

# Build both CUDA 12.4 and CUDA 13.0 flavors (all 4 images)
docker buildx bake -f rt/docker/docker-bake.hcl all
```

### Option B: Plain 2-Step `docker build`

```bash
# --- CUDA 12.4 (Default, Driver >= 550) ---
docker build -f rt/docker/Dockerfile.rt-standard \
  -t vllm-sm75-rt:v0.2.2-standard .

docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.2-standard \
  -t vllm-sm75-rt:v0.2.2-ultra .

# --- CUDA 13.0 Flavor (Driver >= 580) ---
docker build -f rt/docker/Dockerfile.rt-standard \
  --build-arg AOT_BASE_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04 \
  --build-arg VERSION_TAG=v0.2.2-cu13-standard \
  -t vllm-sm75-rt:v0.2.2-cu13-standard .

docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.2-cu13-standard \
  --build-arg VERSION_TAG=v0.2.2-cu13-ultra \
  -t vllm-sm75-rt:v0.2.2-cu13-ultra .
```

Optional mirror build args (`APT_MIRROR`, `PIP_INDEX_URL`, `PYTORCH_CPU_INDEX_URL`, `CARGO_REGISTRY_MIRROR`, `NPM_REGISTRY`, `NODE_BASE_URL`) accelerate public builds without altering SHA-256 verification or reproducibility.

### Runtime Conventions & Defaults

- **Zero Hidden `SM75_*` Tuning Env Vars**: `sm75-console` spawns `sm75-rt` strictly with explicit CLI arguments emitted by `sm75-core::tuning`. Only secrets (`VLLM_API_KEY`) and logging (`RUST_LOG`) use environment variables. Any non-default internal debug override logs a startup `WARN` and sets `active_debug_overrides` in `GET /v1/runtime/config` and `debug_overrides="1"` in `/metrics`.
- **Default Precision & KV Invariants**:
  - Primary KV cache defaults to `--kv-cache-dtype fp8`.
  - Dense / LM-Head default to **strictly lossless `FP16`** quality mode (`--precision-mode int8_speed` is opt-in).
  - Speculative decoding (`DFlash2` / `MTP`) is **optional and mutually exclusive**.
  - Unified Tier-2 pinned host KV cache uses `--kv-offloading-size auto` (`0 B` locked at startup, lazy pinned allocation bounded by host RAM / `DP`).
  - L3 V5 `O_DIRECT` SSD prefix cache is **OFF by default** and opt-in via `--ssd-cache-dir /var/cache/sm75-ssd`.
- **Stock Clocks by Default**: Containers never overclock or undervolt GPUs. (Reference benchmarks were measured on **X299 PCIe 3.0×8 · 4×Tesla T10 16 GiB**.)
- **Ports**: `1616` (Ultra Console, configurable via `SM75_CONSOLE_PORT`), `8000` (OpenAI + Anthropic inference API).
- **Persistent Volumes**:
  - `/data` (`SM75_CONSOLE_ROOT=/data`): SQLite multi-tenant DB, profiles, BenchLocal reports, SpeedTest/SQL histories, API keys.
  - `/var/cache/sm75-pack`: `.sm75pack` v3 content-addressed warm-start weight cache (MTP sidecar decoupled).
  - `/var/cache/sm75-ssd`: optional persistent L3 V5 `O_DIRECT` SSD prefix cache.

---

## 3. Out-of-the-Box & Multi-TP Recipes

### Host Preflight Check (9 Checks)

```bash
docker run --rm --gpus all --ipc=host --shm-size=4g \
  vllm-sm75-rt:v0.2.2-standard doctor --preflight
```

### 4×T10 (`16 GiB`) Peak Default — Zero Extra Tuning Flags

```bash
docker run --rm --gpus all --ipc=host --shm-size=16g \
  -p 8000:8000 \
  -v /models:/models:ro \
  -v /var/cache/sm75-pack:/var/cache/sm75-pack \
  -e VLLM_API_KEY="your-secret-key" \
  vllm-sm75-rt:v0.2.2-standard \
    --model /models/Qwen4-35B-A3B-NVFP4 \
    --arch qwen4 --quant nvfp4 \
    --spec-method dflash2 --draft-model /models/Qwen4-DFlash2 --num-speculative-tokens 7
```

### Multi-TP / DP / VRAM Presets (`--preset`)

| Preset | Topology | Key Auto-Scaled Behaviors |
| :--- | :--- | :--- |
| `--preset auto` | Auto (`floor_pow2(gpus)`) | On `4×T10` hits peak defaults (`TP=4, EP=4, DCP=2, 12K prefill, 800 MiB WS`) |
| `--preset 2xt10` | `2×T10` (`TP=2`) | `EP=2, DCP=1`, `prefill_chunk=5120`, balanced KV budget |
| `--preset 4xt10-peak` | `4×T10` (`TP=4`) | Explicit `4×T10` peak profile |
| `--preset 4xt10-dp2tp2` | `4×T10` (`DP=2×TP=2`) | Dual low-latency replica islands |
| `--preset 8xt10-tp8` | `8×T10` (`TP=8`) | `EP=4, DCP=4`, auto-enables `Skinny MoE NVFP4` |
| `--preset 8xt10-dp2tp4` | `8×T10` (`DP=2×TP=4`) | Dual peak islands with queue-imbalance DP router |
| `--preset 11g` | `11 GiB` (`RTX 2080 Ti`) | Safe `2048/5120` chunking & workspace, Dual-FP16 off |
| `--preset 24g` | `24 GiB` (`Titan RTX / RTX 6000`) | Auto-enables Dual-FP16 cache & `Skinny MoE NVFP4` |

```bash
# Example: 8xT10 dual-island DP=2 x TP=4
docker run --rm --gpus all --ipc=host --shm-size=32g \
  -p 8000:8000 -v /models:/models:ro \
  -e VLLM_API_KEY="your-secret-key" \
  vllm-sm75-rt:v0.2.2-standard \
    --model /models/Qwen4-35B-A3B-NVFP4 \
    --arch qwen4 --quant nvfp4 --preset 8xt10-dp2tp4

# Example: Run exported WebUI JSON config directly
docker run --rm --gpus all --ipc=host --shm-size=16g \
  -p 8000:8000 -v /models:/models:ro -v ./sm75-config.json:/etc/sm75/config.json:ro \
  -e VLLM_API_KEY="your-secret-key" \
  vllm-sm75-rt:v0.2.2-standard --config-json /etc/sm75/config.json
```

---

## 4. Introspection Reference (`--print-effective-config` & `/v1/runtime/config`)

- **CLI offline introspection**:
  ```bash
  docker run --rm vllm-sm75-rt:v0.2.2-standard \
    --print-effective-config --preset 8xt10-dp2tp4 --arch qwen4 --quant nvfp4
  ```
  Prints detected/synthetic hardware, requested vs effective parameter values, resolution provenance (`cli|config_json|preset|env|hw_auto|default`), KV capacity estimate, and pure `reproducible_cli` commands.
- **Live HTTP introspection**:
  - `GET /v1/runtime/config`: live redacted `EffectiveRuntimeConfig`, `config_fingerprint`, and `active_debug_overrides`.
  - `GET /health`: includes `effective_config` and `config_fingerprint`.
  - `GET /metrics`: exposes `sm75_runtime_config_info{...,debug_overrides="0|1"}`, startup stage durations, prefill stage breakdowns, unified 3-tier KV counters, and full 54-group Prometheus v3 metrics.

---

## 5. Verification Gates (`v0.2.2`)

```bash
# Tier 0 static, ELF, zero-spill, -cudart shared & hygiene gate
python3 -B rt/tests/tier0_gate.py --hygiene-only --strict --rt-root rt

# Tier 0 self-test (offline parser & contract validator tests)
python3 -B rt/tests/tier0_gate.py --self-test

# Tier 0 Standard-image contract check (also executed inside Dockerfile.rt-standard tier0-verify)
python3 -B rt/tests/tier0_gate.py --contracts-v022-only --rt-root rt

# Inspect build reproducibility manifest inside the built image
docker run --rm --entrypoint cat vllm-sm75-rt:v0.2.2-standard /opt/sm75/build-manifest.json
```
