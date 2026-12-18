<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>vLLM inference engine and local workbench for NVIDIA Turing (SM75) GPUs</b><br>Run Qwen4 and Qwen3.8 on 4-GPU and 8-GPU Tesla T10, T4, RTX 2080 Ti, and other SM75 cards.</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta2"><img alt="pre-release v0.1.8-beta2" src="https://img.shields.io/badge/pre--release-v0.1.8--beta2-d97706?style=flat-square"></a>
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

**vLLM-SM75** builds on official `vllm/vllm-openai:v0.35.0` to bring 6 native `sm_75` CUDA extensions, adaptive TP4/EP4 and TP8/DCP4 parallelism, NVFP4 KV, unified Humming FP8 Dense+MoE acceleration, fused MoE `token_alpha` calibration, and a standalone web workbench to NVIDIA Turing (SM75).

**Pre-release: [v0.1.8-beta2](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta2)** (`vllm-sm75:v0.1.8-beta2` / `vllm-sm75:v0.1.8-ultra-beta2`) · **Stable: [v0.1.7](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7)**

| **4,632 tok/s** | **-13% to -36%** | **TP4+EP4 / TP8+DCP4** | **Universal Auto-Max Context** |
| :---: | :---: | :---: | :---: |
| Peak 4×T10 Qwen4 prefill<br>+17% to +55% over beta1 | Lower DFlash2 step latency<br>WMMA Decode + Direct DCP + BSS | Default EP4 on 4-GPU Qwen4 (106 s boot)<br>Auto pure TP8 + DCP=4 on 8-GPU | Off / MTP / DFlash2 / DSpark<br>all default to `--max-model-len -1` |

- **Engine stack & 6 deep optimizations**: vLLM `0.35.0`, FlashInfer `0.7.6.post1`, CUDA `13.2.1`; disables PCIe-congesting `symm_hc`, enables Direct DCP2/4 in speculative verification, restores Humming `w13` Stream-K, unlocks SM75 WMMA QSA in decode CUDA Graph, adds draft local argmax + batch-sharded sampling, and keeps Humming `indexed` for SM75 EP4.
- **Models & unrestricted combinations**: **Qwen4-35B-A3B** (all FP8/NVFP4 × Off/MTP4/DFlash2 × FP8/NVFP4 KV combinations with universal `--max-model-len -1` auto-fit and dynamic `top-k` 4/6/8/12/16) and **Qwen3.8-27B** (FP8/NVFP4 with `GDN_TC` enabled by default).
- **Workbench (Ultra)**: DeepSeek Harness `0.2.2-rc.5`, Node.js `24.24.0`; simplified 10-control cards, personal template CRUD, SQLite speedtest history, DSH-unified quick-chat composer, 4 browser OOM root causes resolved (>90% smaller tiered metrics), and self-contained BenchLocal runtimes.

<a id="editions"></a>
## Editions

**Pick [Standard](#standard) for the OpenAI-compatible API only. Pick [Ultra](#ultra) for browser model management, chat, DSH workspace, and BenchLocal.**

| Feature | Standard (`vllm-sm75:v0.1.8-beta2`) | Ultra (`vllm-sm75:v0.1.8-ultra-beta2`) |
| --- | --- | --- |
| Inference core & speed | Same (vLLM 0.35.0 + 6 SM75 extensions + Opt 1–6) | Same (2-stage cacheable build on Standard) |
| Default ports | `8000` (OpenAI API) | `1615` (Web Workbench) + `8000` (OpenAI API) |
| Configuration | `VLLM_SM75_PROFILE=auto` / CLI | 4 simplified cards + personal template CRUD + auto 4/8-GPU + dynamic `top-k` |
| Chat & agent tools | External clients | DSH-aligned quick chat (paste/drop up to 8 images) + DeepSeek Harness (`0.2.2-rc.5`) |
| Monitoring & eval | Engine `/metrics` | Tiered `/metrics` dashboard, SQLite speedtest history, `pstated`, self-contained BenchLocal |
| Local verified image size | 25.9 GB | 28.4 GB |

<a id="results"></a>
## 4× Tesla T10 Benchmarks

### 1. Qwen4-35B-A3B-NVFP4 + DFlash2-7 (NVFP4 KV, TP4 + DCP=2)

| Configuration | s1 10.5K Prefill | s1 41.8K Prefill | s4 41.8K Prefill | s1 Step `ITL×acc` | s4 41.8K Step `ITL×acc` | Cold Start |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1.8-beta` Baseline | 2,709 tok/s | 3,222 tok/s | 3,345 tok/s | 24.57–25.09 ms | 68.81 ms | ~125 s |
| `v0.1.8-beta2` (EP1) | 4,109 (+51.7%) | 4,385 (+36.1%) | 4,466 (+33.5%) | **21.68–22.60 ms** | 52.04 ms (-24.4%) | 124 s |
| **`v0.1.8-beta2` (EP4 default)** | **4,209 (+55.4%)** | **4,523 (+40.4%)** | **4,605 (+37.7%)** | **21.81–23.06 ms** | **46.57 ms (-32.3%)** | **106 s** |

### 2. Deterministic Non-Speculative & FP8 Results (4×T10 16 GiB)

| Scenario | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| **Qwen4-NVFP4 No-Spec (`acc=1.00`)** | 41.8K 4-way **`4,598 tok/s`** (+37.0%) | s1 `79.1` / 4-way **`209–239 tok/s`** (+8.8%) | Pure deterministic Opt 1–6 speedup |
| **Qwen4-FP8 + DFlash2-7 (EP4)** | 2.7K **`4,632`** / 41.8K 4-way **`4,473 tok/s`** | 41.8K 4-way peak **`362.5 tok/s`** | Cold start `135 s` (was `165 s`) |
| **Qwen4-NVFP4 Off-Spec + `seqs=4` + FP8 KV** | 6.11 GiB available KV / GPU | Auto-fit **`312,192`** tokens × `4.01x` | **1,250,455** GPU KV tokens, 81.2% prefix hit |

<sub>Full 21-run comparison tables and 8-GPU checklist: [v0.1.8-beta2 Validation](docs/validation/v0.1.8-beta2.md).</sub>

<a id="profiles"></a>
## Models and Profile Cards

Ultra exposes 10 hardware/workload controls on 4 profile cards with all SM75 optimizations enabled by default. Switching TP, concurrency, or KV automatically updates optimal batch budgets and long-prefill thresholds, while every speculative mode defaults to `--max-model-len -1` auto-fit.

| Model | Card | Default seq | 4-GPU (TP4) | 8-GPU (TP8 Auto) | Speculative &amp; KV |
| --- | --- | ---: | --- | --- | --- |
| **Qwen4-35B-A3B** | Long context | 1 | TP4 / **EP4** / DCP2 / batch 5120 / thresh 0 | TP8 / pure TP / **DCP4** / batch 10240 / thresh 0 | Universal `-1` auto-max · NVFP4 weight auto-prefers NVFP4 KV |
| **Qwen4-35B-A3B** | Concurrency | 4 | TP4 / **EP4** / DCP2 / batch 5120 / thresh 1920 | TP8 / pure TP / **DCP4** / batch 9216 / thresh 2560 | Universal `-1` auto-max · `top-k` 4/6/8/12/16 |
| **Qwen3.8-27B** | Long context | 1 | TP4 / DCP1 / `GDN_TC` / batch 4096 / thresh 0 | TP8 / DCP1 / `GDN_TC` / batch 8192 / thresh 0 | FP8 KV · `-1` auto-max · DFlash2 / DSpark / MTP3 / Off |
| **Qwen3.8-27B** | Concurrency | 2 | TP4 / DCP1 / `GDN_TC` / batch 4096 / thresh 2048 | TP8 / DCP1 / `GDN_TC` / batch 8192 / thresh 2048 | FP8 KV · `-1` auto-max · DFlash2 / DSpark / MTP3 / Off |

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
### Path A: Ultra (Web Workbench + DSH Quick Chat + Self-Contained BenchLocal)

```bash
# 1. Pull upstream base and build v0.1.7 base -> v0.1.8-beta2 Standard -> Ultra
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
>   --build-arg NODE_BASE_URL=https://npmmirror.com/mirrors/node \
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
# Offline check (for Ultra, pass vllm-sm75:v0.1.8-ultra-beta2 and ultra)
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.8-beta2 \
  -B /opt/sm75-release/release_v018.py standard --verify

# Single-GPU kernel regression (GDN_TC / QSA WMMA / FP16 Indexer / sm75_topk_softmax)
docker run --rm --gpus device=0 --entrypoint python3 vllm-sm75:v0.1.8-beta2 \
  /opt/sm75-release/test_v018_kernels.py
```

<a id="changes"></a>
## Changes from v0.1.8-beta to v0.1.8-beta2

| Area | Summary |
| --- | --- |
| **Six engine optimizations** | Disable PCIe-congesting `symm_hc`, enable Direct DCP2/4 in speculative verification, restore Humming `w13` Stream-K, unlock QSA WMMA in decode CUDA Graph, add draft local argmax + batch-sharded sampling, and default SM75 EP4 to `indexed` (+17%–+55% prefill, -10%–-36% decode step) |
| **Running-card fix & universal auto-context** | Fixed P0 `server.mjs` `profile(id)` bug returning stale running snapshot on Apply & Restart; unlocked `--max-model-len -1` auto-max context & NVFP4 KV preference across all speculative modes |
| **Optimal defaults & workbench overhaul** | Enabled SM75 optimizations globally (including Qwen3.8 `GDN_TC`), auto-linked optimal batch/threshold matrix (removing `5376/1280`), simplified cards to 10 core controls, added personal template CRUD & SQLite speedtest history |
| **Browser OOM fixes & DSH quick chat** | Resolved 4 browser OOM root causes (zero `setItem` recursion, zero body observer storm, >90% smaller tiered `/data/metrics` JSON), rebuilt quick-chat composer to match DSH with 8-image paste/drop & lightbox, and converted `Dockerfile.ultra` to 2-stage cacheable builds |

<a id="docs"></a>
## Documentation

| Topic | Links |
| --- | --- |
| v0.1.8-beta2 Pre-release | [v0.1.8-beta2 release notes](docs/releases/v0.1.8-beta2.en.md) · [Build guide](docker/v0.1.8/README.md) · [Validation record](docs/validation/v0.1.8-beta2.md) · [Release manifest](docs/releases/v0.1.8-beta2-manifest.json) |
| v0.1.8-beta Archive | [v0.1.8-beta release notes](docs/releases/v0.1.8-beta.en.md) · [v0.1.8-beta validation](docs/validation/v0.1.8-beta.md) |
| v0.1.7 Stable | [v0.1.7 release notes](docs/releases/v0.1.7.en.md) · [Build guide](docker/v0.1.7/README.md) · [Validation record](docs/validation/v0.1.7.md) · [Raw CSV](docs/validation/v0.1.7/kv-four.csv) |
| Configuration & memory | [Configuration guide](docs/configuration-v0.1.7.md) · [Upgrade & rollback](docs/configuration-v0.1.7.md#upgrade) · [NVFP4 & prefix reuse](docs/architecture-v0.1.7.md) |
| Base & licenses | [Inference base](docker/vllm-main-sm75/README.md) · [Third-party notices](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## Community and License

- **QQ Group**: `878924874`
- **Issues & Releases**: [GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **License**: [Apache-2.0](LICENSE) · Third-party attributions in [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md).
