# VLLM-SM75-RT (`rt/`) — `v0.2.2`

Standalone Rust + AOT CUDA (`sm_75`-only) inference engine (`sm75-rt`) and Ultra Web Workbench (`sm75-console`) for `fishensw/VLLM-SM75`, targeting `Qwen4-35B-A3B` (FP8 / NVFP4), `Qwen3.8-27B` (FP8 / NVFP4), and `Muse-Glimmer-1.5-30B` (NVFP4) across 1 / 2 / 4 / 8 NVIDIA Turing (SM75) GPUs (Tesla T10, Tesla T4, RTX 2080 Ti 11G/22G, Titan RTX).

## `v0.2.2` Highlights

- **100% Public, Self-Contained Source Builds**: Builds cleanly from public `nvidia/cuda:12.4.1-devel-ubuntu22.04` + pinned Rust `1.89.0` (`rt/rust-toolchain.toml`) + `ubuntu:24.04` (Ultra defaults to `ULTRA_ASSET_IMAGE=scratch` with SHA-256 verified binary downloads), emitting `/opt/sm75/build-manifest.json` with toolchain versions, AOT kernel counts, and SHA-256 digests.
- **Opt-In Turing INT8 Speed Mode (Lossless FP16 Quality Default)**: Default execution keeps Dense & LM-Head in strictly lossless **FP16**; `--precision-mode int8_speed` enables SM75 INT8 W8A8 Group128 kernels, INT8 prefill AllReduce compression, and QSA10 INT8 indexer kernels. Inspired by and crediting [`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797).
- **Native Unified 3-Tier KV Cache (`L1 GPU VRAM` / `L2 Shared Host RAM` / `L3 NVMe O_DIRECT SSD`)**: Zero external LMCache / Python KVConnector dependencies. Single-authority lazy-pinned (`CUDA_HOST_ALLOC_PORTABLE`) `L2HostSlabPool` (`0 B` pinned at boot), anti-inversion `--kv-offloading-size auto` sizing, `L1HotMirrored` zero-D2H evictions, TinyLFU admission filter, V5 `O_DIRECT` SSD prefill (`K_FORMAT_VERSION == 1`), universal per-block multimodal prefix hashing (`MmBlockExtraKey` v2), non-blocking async KV load, and opt-in PIX cross-DP `L1.5` KV P2P (`--dp-kv-p2p auto|off|on`).
- **`.sm75pack` v3 Zero-Churn & Zero-Orphan Governance**: Content-only `SM75PACK_CACHE_KEY_V3` (DCP-invariant, canonical FP16 normalization, decoupled MTP sidecar `.mtp.sm75pack`), serialized `.pack-gc.lock`, automatic orphan `.lock`/`.tmp` sweeping, and deadlock-free smart quota (`auto` / `manual` / `unlimited`).
- **Ultra Web Workbench (`sm75-console` + React/Vite + DSH `0.4.0-rc.2`)**: Non-destructive live pre-flight gate before stopping any running model, deterministic stderr failure banner, mutually exclusive `[ DFlash2 | MTP ]` quick-toggle with local draft auto-discovery, 3-tier `CacheEngineStrip` telemetry (`PROMETHEUS_METRIC_GROUP_COUNT == 54`), anti-spike decode telemetry (`MissedTickBehavior::Delay` + sampling window floors), lossless BenchLocal event streaming, and 9-check host preflight (`sm75-rt doctor --preflight [--json]`).
- **Zero-Shadow Config & Dynamic `HostTopology` NCCL**: Explicit CLI flags always override `--preset`, sterile child engine env, real `query_device_props` SM counts, and `HostTopology::recommended_nccl_env()`.

## Default Invariants & Benchmark Footnote

- **Project Defaults**: Main KV cache = **`FP8`**; L3 SSD KV cache = **`OFF`**; Dense / LM-Head = **`FP16` quality mode** (INT8 speed mode is opt-in via `--precision-mode int8_speed`); Speculative decoding (**DFlash2 / MTP**) = **optional and mutually exclusive**.
- **Reference Topology & Clocks**: Reference tuning and validation numbers are measured on **X299 PCIe 3.0×8 · 4×Tesla T10 (16 GiB)**. Local experimental GPU overclocking is **NOT** a project default and is not applied by default images or presets.

## Directory Layout

- `rt/rust-toolchain.toml`, `rt/Cargo.toml`, `rt/Cargo.lock`: Pinned Rust `1.89.0` toolchain and `0.2.2` workspace.
- `rt/csrc/include/sm75_aot.h`: Frozen `extern "C"` C-ABI v1 contract (zero PyTorch / Python headers).
- `rt/csrc/kernels/`: Hand-written CUDA `sm_75` kernels compiled into `libvllm_sm75_aot.so` + `libhumming_sm75_aot.so` with strict `cuobjdump` `sm_75`-only & `0 B` local/stack spill gates.
- `rt/crates/sm75-core/src/{hw.rs, config.rs, tuning.rs}`: Single-source `HostTopology`, typed `DebugOverrides`, `RtTuningConfig`, named `--preset` definitions, deterministic `auto` resolver, and `CliEmitMode::Minimal`.
- `rt/crates/`: 13-crate `sm75-rt` workspace (`sm75-rt`, `sm75-console`, engine, CUDA/NVML FFI, KV/V5 `O_DIRECT` SSD cache, multimodal image/video pipeline, OpenAI + Anthropic HTTP server, `doctor --preflight`, `plan --manifest`, `pcie-throughput`).
- `rt/docker/`: Public self-contained `Dockerfile.rt-standard`, `Dockerfile.rt-ultra`, declarative `docker-bake.hcl` (`cu12`/`cu13`/`all`), and T10-gated `rt-pstate-entrypoint.sh`.
- `rt/deploy/`: Reproducible Docker Compose & `.env` profiles (`4xT10`, `8xT10-G292-DP2TP4`, `8xT10-G292-TP8`, `2x2080Ti-22G`, `4xT4`).
- `rt/ultra/`: React/Vite Ultra Web Workbench, DSH `0.4.0-rc.2` isolated worker pool, BenchLocal Go `host-broker`, SpeedTest v3.5.0 proxy, and P8 idle power management.

## Public Self-Contained Build

Enable Docker BuildKit and run from the **repository root** (CUDA 12.4 is default for Driver `>= 550`; CUDA 13.0 `cu13` targets Driver `>= 580`):

```bash
# One-command Buildx Bake (recommended)
docker buildx bake -f rt/docker/docker-bake.hcl cu12   # Default: v0.2.2-standard + v0.2.2-ultra (CUDA 12.4)
docker buildx bake -f rt/docker/docker-bake.hcl cu13   # CUDA 13.0: v0.2.2-cu13-standard + v0.2.2-cu13-ultra

# Or plain 2-step docker build (CUDA 12.4 default)
docker build -f rt/docker/Dockerfile.rt-standard -t vllm-sm75-rt:v0.2.2-standard .
docker build -f rt/docker/Dockerfile.rt-ultra -t vllm-sm75-rt:v0.2.2-ultra .

# Plain 2-step docker build (CUDA 13.0 flavor)
docker build -f rt/docker/Dockerfile.rt-standard \
  --build-arg AOT_BASE_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04 \
  --build-arg VERSION_TAG=v0.2.2-cu13-standard -t vllm-sm75-rt:v0.2.2-cu13-standard .
docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.2-cu13-standard \
  --build-arg VERSION_TAG=v0.2.2-cu13-ultra -t vllm-sm75-rt:v0.2.2-cu13-ultra .
```

Optional mirrors (`--build-arg APT_MIRROR=...`, `--build-arg PIP_INDEX_URL=...`, `--build-arg PYTORCH_CPU_INDEX_URL=...`, `--build-arg CARGO_REGISTRY_MIRROR=...`, `--build-arg NPM_REGISTRY=...`, `--build-arg NODE_BASE_URL=...`) and local cache base overrides remain fully supported. See [`rt/docker/README.md`](./docker/README.md) for advanced build flags.

## Preflight & Reproducible Deploy (`rt/deploy/`)

See [`rt/deploy/README.md`](./deploy/README.md) for full `preflight -> deploy -> verify -> upgrade` instructions.

```bash
# 1. Run 9-check host preflight
docker run --rm --gpus all --ipc=host --shm-size=4g \
  vllm-sm75-rt:v0.2.2-standard doctor --preflight

# 2. Deploy with a hardware profile (Ultra or Standard)
docker compose --env-file rt/deploy/4xT10.env -f rt/deploy/docker-compose.yml --profile ultra up -d
```

### Multi-GPU & Multi-VRAM Recipes (Zero-Shadow CLI)

| Topology / VRAM | Profile / Flag | Auto-Resolved Summary |
| :--- | :--- | :--- |
| `1×GPU` (`16G`) | `--tp auto` | `TP=1, DP=1, EP=1, DCP=1`, Ping-Pong off, zero P2P buffer |
| `2×RTX 2080 Ti 22G` | `rt/deploy/2x2080Ti-22G.env` | `TP=2`, real `68 SM` & `22 GiB` detection, skips `nvidia-pstated` |
| `4×Tesla T4` (`16G`) | `rt/deploy/4xT4.env` | `TP=4`, real `40 SM` detection, skips `nvidia-pstated` |
| `4×Tesla T10` (`16G` Peak) | `rt/deploy/4xT10.env` (`--preset 4xt10-peak`) | `TP=4, DP=1, EP=4, DCP=2`, FP8 KV, FP16 dense default, `--kv-offloading-size auto` |
| `8×Tesla T10` (`DP=2×TP=4`) | `rt/deploy/8xT10-G292-DP2TP4.env` *(recommended)* | Dual intra-NUMA 4-GPU islands with cost-aware DP prefix routing + shared L2 host pool + opt-in PIX `--dp-kv-p2p` |
| `8×Tesla T10` (`TP=8`) | `rt/deploy/8xT10-G292-TP8.env` | `TP=8, DP=1, EP=4, DCP=4`, dynamic NUMA-safe NCCL (`PXB`/`PIX`) |
| `Muse-Glimmer-1.5-30B` | `--arch muse_glimmer` | Unified `L1`/`L2` SWA-2048 prefix cache with per-block multimodal media hashing (`MmBlockExtraKey` v2) |

## Transparency & Verification CLI / HTTP

```bash
# 9-check host preflight (human table or JSON)
sm75-rt doctor --preflight --json

# Inspect effective resolved configuration (zero GPU required)
sm75-rt --print-effective-config --preset 4xt10-peak --arch qwen4 --quant nvfp4

# Print reproducibility manifest (GPU props, HostTopology, build-manifest SHA-256, config fingerprint)
sm75-rt plan --model /models/Qwen4-35B-A3B-NVFP4 --arch qwen4 --quant nvfp4 --manifest

# Query live running configuration (redacts API keys; includes active_debug_overrides & fingerprint)
curl -fsS http://127.0.0.1:8000/v1/runtime/config

# Offline AOT build & contract gates
python3 rt/csrc/build_aot.py --out /tmp/libvllm_sm75_aot.so
python3 -B rt/tests/tier0_gate.py --contracts-v022-only
node --test rt/ultra/web-ui/tests/test_v022_beta12_contract.mjs
```
