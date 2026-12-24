<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>vLLM inference engine and local workbench for NVIDIA Turing (SM75) GPUs</b><br>Run Qwen4 and Qwen3.8 on 4-GPU and 8-GPU Tesla T10, T4, RTX 2080 Ti and other SM75 cards.</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><img alt="release v0.1.8" src="https://img.shields.io/badge/release-v0.1.8-2ea44f?style=flat-square"></a>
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
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><b>Releases</b></a>
</p>

<a id="tldr"></a>
## TL;DR

**vLLM-SM75** builds on official `vllm/vllm-openai:v0.35.0` to bring multi-GPU SM75 acceleration, NVFP4 KV, unrestricted speculative decoding combinations, 4/8-GPU auto-tuning, and a standalone web workbench to NVIDIA Turing GPUs.

**Python stable release: [v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)** · `vllm-sm75:v0.1.8` (Standard) / `vllm-sm75:v0.1.8-ultra` (Ultra)

| **4,632 tok/s** | **-32.3%** | **106 s** | **TP4+EP4 / TP8+DCP4** |
| :---: | :---: | :---: | :---: |
| Peak Qwen4 prefill on 4×T10<br>+37%–+55% over previous release | 4-way DFlash2 step latency<br>+8.8% non-spec 4-way decode | 4-GPU Qwen4 cold start<br>Auto-tuned defaults out of the box | 4/8-GPU auto-adaptation<br>Auto max context in every mode |

- **Faster inference**: vLLM `0.35.0`, FlashInfer `0.7.6.post1`, and CUDA `13.2.1` deliver **+37%–+55%** higher Qwen4 prefill and **2.38×** faster Qwen3.8 4K prefill on 4×T10.
- **Unrestricted models & configs**: Free combinations of Qwen4 weights (FP8 / NVFP4) × speculation (Off / MTP4 / DFlash2) × main KV (FP8 / NVFP4) plus lossless `top-k` tuning; full FP8 / NVFP4 and DFlash2 / DSpark / MTP3 support for Qwen3.8-27B.
- **Two editions**: Standard provides the OpenAI API; Ultra builds on Standard to add the web workbench, quick chat, DSH workspace, and BenchLocal.
- **Production stability**: Eliminates 300-second disconnects on long requests and browser OOMs, supports loopback container health checks under strict LAN allowlists, and drops all idle GPUs to P8 (`9.5–12 W`).

<a id="editions"></a>
## Editions

**Pick [Standard](#standard) if you only need an OpenAI-compatible API. Pick [Ultra](#ultra) for browser model management, chat, and the DSH workspace.**

| Feature | Standard (`vllm-sm75:v0.1.8`) | Ultra (`vllm-sm75:v0.1.8-ultra`) |
| --- | --- | --- |
| Inference core & speed | Same (vLLM 0.35.0 + SM75 acceleration) | Same (built directly on Standard) |
| Default ports | `8000` (OpenAI API) | `1615` (Web Workbench) + `8000` (OpenAI API) |
| Configuration | CLI flags / environment variables | 4 simplified profile cards + personal templates + 4/8-GPU auto-tuning |
| Chat & agent tools | External clients | DSH-style quick chat (8 images) + DeepSeek Harness (`0.2.2-rc.5`) |
| Monitoring & power | Engine `/metrics` | Live throughput trends, GPU power management, SQLite speedtest history, BenchLocal |
| Local image size | 25.86 GB | 28.59 GB |

<a id="results"></a>
## 4× Tesla T10 Benchmarks

4× Tesla T10 16 GiB (125 W cap/card), TP4 / DCP2, Qwen4-35B-A3B with default EP4:

| Workload | Prefill (tok/s) | Decode / Step Latency | Notes |
| --- | ---: | --- | --- |
| **Qwen4 NVFP4 + DFlash2-7 (4× 41.8K)** | **4,605** (+37.7%) | **46.57 ms** norm. step (-32.3%) | **106 s** cold start; +55.4% at 10.5K s1 |
| **Qwen4 NVFP4 No-Spec (4× 41.8K)** | **4,598** (+37.0%) | **209–239 tok/s** total (+8.8%) | Deterministic net speedup |
| **Qwen4 FP8 + DFlash2-7 (EP4)** | **4,632** (peak) | Up to **362.5 tok/s** total | 135 s cold start |
| **Qwen4 No-Spec 4-way (FP8 KV auto-max)** | — | **312,192** × 4 auto-fit | 1,250,455 KV pool; idle P8 on all GPUs |

<sub>Full validation records: [v0.1.8 Validation](docs/validation/v0.1.8.md).</sub>

<a id="profiles"></a>
## Models and Profile Cards

Ultra ships with 4 simplified profile cards that enable optimal SM75 defaults and automatic VRAM-based context sizing across 4-GPU and 8-GPU servers, plus personal template CRUD.

| Model | Card | Default seq | 4-GPU default | 8-GPU auto | Speculation & KV |
| --- | --- | ---: | --- | --- | --- |
| **Qwen4-35B-A3B** | Long context | 1 | TP4 / EP4 / DCP2 | TP8 / DCP4 | DFlash2-7 / MTP4 / Off; free FP8 / NVFP4 KV |
| **Qwen4-35B-A3B** | Concurrency | 4 | TP4 / EP4 / DCP2 | TP8 / DCP4 | Same, plus `top-k` 4/6/8/12/16 tuning |
| **Qwen3.8-27B** | Long context | 1 | TP4 / DCP1 | TP8 / DCP1 | DFlash2-7 / DSpark-7 / MTP3 / Off; FP8 KV |
| **Qwen3.8-27B** | Concurrency | 2 | TP4 / DCP1 | TP8 / DCP1 | Same |

<sub>Model paths and editor steps: [Configuration guide](docs/configuration-v0.1.7.md#models).</sub>

<a id="start"></a>
## Quick Start

> **Requirements**: Linux x86_64, CUDA 13.2-compatible NVIDIA driver, Docker BuildKit, NVIDIA Container Toolkit, Python 3.10+. Upgrading? Read [Upgrade and rollback](docs/configuration-v0.1.7.md#upgrade) first.

From the repository root, point `MODEL_CACHE` to the directory containing `hub/models/` and generate an API key:

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="ultra"></a>
### Path A: Ultra (Web Workbench + Chat + DSH)

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
python3 docker/v0.1.8/build.py ultra

export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.8/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

Open `http://<host-ip>:1615`, sign in with the printed token, choose a profile card under Run Configuration, and click Apply & Restart.

<a id="standard"></a>
### Path B: Standard (OpenAI API only)

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
bash docker/v0.1.8/run.sh standard
```

<a id="changes"></a>
## Changes from v0.1.7 to v0.1.8

| Area | Outcome |
| --- | --- |
| **Inference speed** | Qwen4 prefill **+37%–+55%** (up to **4,632 tok/s**), 4-way DFlash2 step **-32.3%**, non-spec 4-way decode **+8.8%**, cold start **106 s**; Qwen3.8 4K prefill **2.38×** |
| **Flexibility & 4/8-GPU** | Free Qwen4 weight × speculation × KV combinations with auto max context in every mode; automatic 4-GPU EP4, native 8-GPU TP8 + DCP4, and lossless MoE `top-k` switching |
| **Workbench UX** | Simplified cards with personal templates, DSH-style floating quick chat (8 images), native `/metrics` dashboard with SQLite speedtest history, and self-contained BenchLocal |
| **Stability** | No 300-second disconnects on long requests, zero browser OOMs, strict-allowlist-safe health checks, relaxed admin account rules, and reliable idle P8 power saving |

<a id="docs"></a>
## Documentation

| Topic | Links |
| --- | --- |
| Release & upgrade | [v0.1.8 release notes](docs/releases/v0.1.8.en.md) · [Release manifest](docs/releases/v0.1.8-manifest.json) · [Upgrade & rollback](docs/configuration-v0.1.7.md#upgrade) |
| Build & validation | [v0.1.8 build guide](docker/v0.1.8/README.md) · [v0.1.8 validation](docs/validation/v0.1.8.md) · [v0.1.7 validation](docs/validation/v0.1.7.md) |
| Configuration & memory | [Configuration guide](docs/configuration-v0.1.7.md) · [NVFP4 & prefix reuse](docs/architecture-v0.1.7.md) |
| Base & licenses | [Inference base](docker/vllm-main-sm75/README.md) · [Third-party notices](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## Community and License

- **QQ Group**: `878924874`
- **Issues & Releases**: [GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **License**: [Apache-2.0](LICENSE) · Third-party attributions in [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md).
