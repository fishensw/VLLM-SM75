<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>vLLM inference engine and local workbench for NVIDIA Turing (SM75) GPUs</b><br>Run Qwen4 and Qwen3.8 on 4-GPU and 8-GPU Tesla T10, T4, RTX 2080 Ti, and other SM75 cards.</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta"><img alt="pre-release v0.1.8-beta" src="https://img.shields.io/badge/pre--release-v0.1.8--beta-d97706?style=flat-square"></a>
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7"><img alt="stable v0.1.7" src="https://img.shields.io/badge/stable-v0.1.7-2ea44f?style=flat-square"></a>
  <img alt="vLLM 0.35.0" src="https://img.shields.io/badge/vLLM-0.35.0-0969da?style=flat-square">
  <img alt="FlashInfer 0.7.6.post1" src="https://img.shields.io/badge/FlashInfer-0.7.6.post1-c26700?style=flat-square">
  <img alt="CUDA 13.2.1" src="https://img.shields.io/badge/CUDA-13.2.1-76B900?style=flat-square">
  <img alt="NVIDIA SM75" src="https://img.shields.io/badge/GPU-Turing%20%7C%20SM75-76B900?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555?style=flat-square"></a>
  <a href="#community"><img alt="QQ Group 878924874" src="https://img.shields.io/badge/QQ-878924874-15749a?style=flat-square"></a>
</p>

<p align="center">
  <a href="README.md"><b>简体中文</b></a> ·
  <a href="#tldr"><b>TL;DR</b></a> ·
  <a href="#editions"><b>Editions</b></a> ·
  <a href="#results"><b>4×T10 Benchmarks</b></a> ·
  <a href="#profiles"><b>Models &amp; Profiles</b></a> ·
  <a href="#start"><b>Quick Start</b></a> ·
  <a href="#changes"><b>Changes</b></a> ·
  <a href="#docs"><b>Docs</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases"><b>Releases</b></a>
</p>

<a id="tldr"></a>
## TL;DR

**vLLM-SM75** builds on official `vllm/vllm-openai:v0.35.0` to bring 6 native `sm_75` CUDA extensions, adaptive TP4/TP8 parallelism, NVFP4 KV, unified Humming FP8 Dense+MoE acceleration, fused MoE `token_alpha` calibration, and a standalone web workbench to NVIDIA Turing (SM75).

**Pre-release: [v0.1.8-beta](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta)** (`vllm-sm75:v0.1.8-beta` / `vllm-sm75:v0.1.8-ultra-beta`) · **Stable: [v0.1.7](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7)**

| **2.38×** | **223.6 tok/s** | **TP8 + DCP=4** | **Zero Overhead** |
| :---: | :---: | :---: | :---: |
| `GDN_TC` 4096-tok prefill<br>1.012 ms vs 2.413 ms (v0.35 checkpoints) | 4×T10 true 4-way non-spec output<br>Qwen4 NVFP4 + NVFP4 KV (2.21M pool) | Native 8-GPU QSA + Direct DCP=4<br>Auto GPU detection &amp; preset linkage | Single-launch `sm75_topk_softmax`<br>Dynamic `top-k` + `token_alpha` |

- **Engine stack & 6 `sm_75` extensions**: vLLM `0.35.0`, FlashInfer `0.7.6.post1`, CUDA `13.2.1`, featuring `GDN_TC`, `QSA FP8/NVFP4 WMMA`, `Direct DCP`, fused `QSA Indexer FP16` scoring (1.49×, 99.97% top-128 recall), `Humming FP8 Dense+MoE`, and `sm75_topk_softmax`.
- **Models & unrestricted combinations**: **Qwen4-35B-A3B** (all combinations of FP8/NVFP4 weights × Off/MTP4/DFlash2 × FP8/NVFP4 main KV unlocked, dynamic `top-k` 4/6/8/12/16, native 1M context) and **Qwen3.8-27B** (FP8/NVFP4, DFlash2-7 / DSpark-7 / MTP3).
- **4-GPU & 8-GPU adaptation**: unified `VLLM_SM75_PROFILE=auto`; Qwen4 `TP4+DCP2` / `TP8+DCP4` and Qwen3.8 `TP4+DCP1` / `TP8+DCP1` with automatic `NCCL_P2P_LEVEL=SYS`, FlashInfer PCIe-IPC, and `PIX`/`EP=8` guardrails.
- **Workbench (Ultra)**: DeepSeek Harness `0.2.2-rc.5`, Node.js `24.24.0`, native `/metrics` telemetry, 4×2 8-GPU monitoring grid, power management, and self-contained BenchLocal runtimes.

<a id="editions"></a>
## Editions

**Pick [Standard](#standard) for the OpenAI-compatible API only. Pick [Ultra](#ultra) for browser model management, chat, DSH workspace, and BenchLocal.**

| Feature | Standard (`vllm-sm75:v0.1.8-beta`) | Ultra (`vllm-sm75:v0.1.8-ultra-beta`) |
| --- | --- | --- |
| Inference core & speed | Same (vLLM 0.35.0 + 6 SM75 extensions) | Same (built directly on Standard) |
| Default ports | `8000` (OpenAI API) | `1615` (Web Workbench) + `8000` (OpenAI API) |
| Configuration | `VLLM_SM75_PROFILE=auto` / CLI | 4 profile cards + auto 4/8-GPU + dynamic `top-k` |
| Chat & agent tools | External clients | Built-in quick chat + DeepSeek Harness (`0.2.2-rc.5`) |
| Monitoring & eval | Engine `/metrics` | Native `/metrics` trends, CPU KV telemetry, 4/8-GPU grid, `pstated`, self-contained BenchLocal |
| Local verified image size | 25.9 GB | 28.4 GB |

<a id="results"></a>
## 4× Tesla T10 Benchmarks

### 1. Core Kernel Regressions (`v0.1.8-beta`)

| Kernel / Operator | Parity / Recall | Measured Speed |
| --- | --- | --- |
| `GDN_TC` v0.35 shared prefix checkpoints | `out=1.91e-6`, FP32/FP16 checkpoints verified | 4096-tok prefill `1.012 ms` vs `2.413 ms` (**2.38×**) |
| `QSA Indexer` FP16 fused scoring | **99.97%** top-128 recall | `256×4096` block `0.215 ms` vs `0.319 ms` (**1.49×**), 8-way TP8 sharding |
| `sm75_topk_softmax` fused `token_alpha` | `1.5e-8` weight error, zero host sync | Single launch, `k=4/6/8/12/16` + `alpha_max` overflow guard |
| 4-GPU `Direct DCP=4` | `<1e-4` vs FP32 reference (`T=1/8/32`) | `world=4, heads_per_rank=2, dim=256`, `T=8` **`46.3 µs`** |

### 2. Qwen4-35B-A3B-NVFP4 + NVFP4 KV End-to-End (4×T10 16 GiB)

Configuration: TP4 / DCP2, NVFP4 main KV, non-speculative, total KV pool **2,209,484 tokens** (**551,808 tokens** per client at true 4-way concurrency).

| Prompt Length | `seq=1` TTFT / Prefill / Decode | `seq=4` TTFT / Total Prefill / Total Decode |
| ---: | --- | --- |
| 1024 | 294.5 ms / 3,477.2 / 78.8 tok/s | 952.2 ms / 3,485.3 / **223.6 tok/s** |
| 2048 | 547.7 ms / 3,739.4 / 78.4 tok/s | 1,829.1 ms / 3,637.5 / **208.2 tok/s** |
| 4096 | 1,345.0 ms / 3,045.3 / 78.2 tok/s | 4,709.5 ms / 3,349.3 / **213.2 tok/s** |
| 8192 | 2,440.4 ms / 3,356.9 / 78.1 tok/s | 9,280.2 ms / 3,316.7 / **168.6 tok/s** |
| 16384 | 5,338.4 ms / 3,069.1 / 77.5 tok/s | 19,218.6 ms / 3,230.0 / **190.7 tok/s** |

<sub>For 32K/64K FP8 KV vs NVFP4 KV speculative comparisons, see [v0.1.7 Validation](docs/validation/v0.1.7.md) and [kv-four.csv](docs/validation/v0.1.7/kv-four.csv). Full `v0.1.8-beta` checks and 8-GPU test checklist: [v0.1.8-beta Validation](docs/validation/v0.1.8-beta.md).</sub>

<a id="profiles"></a>
## Models and Profile Cards

Ultra provides 4 editable cards that auto-detect 4-GPU / 8-GPU hosts and synchronize TP, DCP, batch budgets, GPU bindings, and `pstated`. Qwen4 unlocks every weight × speculative × main KV combination and links MoE `top-k` directly to `token_alpha`.

| Model | Card | Default seq | 4-GPU (TP4) | 8-GPU (TP8 Auto) | Speculative &amp; KV |
| --- | --- | ---: | --- | --- | --- |
| **Qwen4-35B-A3B** | Long context | 1 | TP4 / DCP2 / batch 5120 | TP8 / **DCP4** / batch 9216 | Unrestricted NVFP4/FP8 KV · DFlash2 / MTP4 / Off |
| **Qwen4-35B-A3B** | Concurrency | 4 | TP4 / DCP2 / batch 5376 | TP8 / **DCP4** / batch 10240 | Unrestricted NVFP4/FP8 KV · `top-k` 4/6/8/12/16 |
| **Qwen3.8-27B** | Long context | 1 | TP4 / DCP1 / batch 5120 | TP8 / DCP1 / batch 8192 | FP8 KV · DFlash2-7 / DSpark-7 / MTP3 / Off |
| **Qwen3.8-27B** | Concurrency | 2 | TP4 / DCP1 / batch 5120 | TP8 / DCP1 / batch 8192 | FP8 KV · DFlash2-7 / DSpark-7 / MTP3 / Off |

<sub>Model cache layout and profile details: [Configuration guide](docs/configuration-v0.1.7.md#models).</sub>

<a id="start"></a>
## Quick Start

> **Requirements**: Linux x86_64, CUDA 13.2-compatible NVIDIA driver, Docker BuildKit, NVIDIA Container Toolkit, Python 3.10+. Upgrading an existing deployment? Check [Upgrade and rollback](docs/configuration-v0.1.7.md#upgrade).

From the repository root, point `MODEL_CACHE` to the directory containing `hub/models/` and generate an API key:

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="ultra"></a>
### Path A: Ultra (Web Workbench + Chat + DSH + Self-Contained BenchLocal)

```bash
# 1. Pull upstream base and build v0.1.7 base -> v0.1.8-beta Standard -> Ultra
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
python3 docker/v0.1.8/build.py ultra

# 2. Launch Ultra (set SM75_TP=8 on 8-GPU hosts for --shm-size=64g and GPUs 0..7)
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.8/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

Open `http://<host-ip>:1615`, sign in with the token, pick a profile card (select `8 GPUs · TP8` on 8-GPU hosts), and click Apply & Restart.

> Optional mirror acceleration for Ultra builds (all downloads are SHA-256 verified):
> ```bash
> python3 docker/v0.1.8/build.py ultra \
>   --build-arg NODE_BASE_URL=https://mirrors.tuna.tsinghua.edu.cn/nodejs-release \
>   --build-arg NPM_REGISTRY=https://registry.npmmirror.com
> ```

<a id="standard"></a>
### Path B: Standard (OpenAI API only)

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard

# 4-GPU launch (pass SM75_TP=8 for TP8 / DCP4 / batch 10240 / shm 64g)
bash docker/v0.1.8/run.sh standard
```

Verify the endpoint:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

<a id="build"></a>
### Offline Gate & GPU Kernel Regression

```bash
# Offline check (for Ultra, pass vllm-sm75:v0.1.8-ultra-beta and ultra)
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.8-beta \
  -B /opt/sm75-release/release_v018.py standard --verify

# Single-GPU kernel regression (GDN_TC / QSA WMMA / FP16 Indexer / sm75_topk_softmax)
docker run --rm --gpus device=0 --entrypoint python3 vllm-sm75:v0.1.8-beta \
  /opt/sm75-release/test_v018_kernels.py
```

<a id="changes"></a>
## Changes from v0.1.7 to v0.1.8-beta

| Area | Summary |
| --- | --- |
| **Unified config & kernels** | `VLLM_SM75_PROFILE=auto` with zero unknown env warnings; `GDN_TC` (2.38× prefill), fused `QSA Indexer FP16` scoring (1.49×), and unified `Humming FP8 Dense+MoE` |
| **Unrestricted Qwen4 & concurrency** | All weight × speculative × FP8/NVFP4 KV combinations unlocked; fixed hidden concurrency rollbacks and 4K–16K prefill dip |
| **8-GPU TP8 + DCP=4** | Removed all TP4/DCP2 hardcodes; Qwen4 `TP8+DCP4` (Direct DCP4 + 8-way Indexer) and Qwen3.8 `TP8+DCP1`; auto 4/8-GPU workbench rules blocking `PIX`/`EP=8` |
| **Dynamic MoE `top-k`** | Single-launch `sm75_topk_softmax.so` fusing `token_alpha` calibration with read-only coupled UI (`k=4/6` faster, `k=12/16` higher quality) |
| **Ultra telemetry & BenchLocal** | Native vLLM `/metrics` top bar & trends, CPU KV transfer diagnostics, and self-contained Go/Rust/Chrome/agent-browser/Hermes sandboxes |

<a id="docs"></a>
## Documentation

| Topic | Links |
| --- | --- |
| v0.1.8-beta Pre-release | [v0.1.8-beta release notes](docs/releases/v0.1.8-beta.en.md) · [Build guide](docker/v0.1.8/README.md) · [Validation record](docs/validation/v0.1.8-beta.md) · [Release manifest](docs/releases/v0.1.8-beta-manifest.json) |
| v0.1.7 Stable | [v0.1.7 release notes](docs/releases/v0.1.7.en.md) · [Build guide](docker/v0.1.7/README.md) · [Validation record](docs/validation/v0.1.7.md) · [Raw CSV](docs/validation/v0.1.7/kv-four.csv) |
| Configuration & memory | [Configuration guide](docs/configuration-v0.1.7.md) · [Upgrade & rollback](docs/configuration-v0.1.7.md#upgrade) · [NVFP4 & prefix reuse](docs/architecture-v0.1.7.md) |
| Base & licenses | [Inference base](docker/vllm-main-sm75/README.md) · [Third-party notices](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## Community and License

- **QQ Group**: `878924874`
- **Issues & Releases**: [GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **License**: [Apache-2.0](LICENSE) · Third-party attributions in [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md).
