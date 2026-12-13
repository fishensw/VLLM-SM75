<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>vLLM inference engine and local workbench for NVIDIA Turing (SM75) GPUs</b><br>Run Qwen4 and Qwen3.8 on Tesla T10, T4, RTX 2080 Ti and other SM75 cards.</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7"><img alt="release v0.1.7" src="https://img.shields.io/badge/release-v0.1.7-2ea44f?style=flat-square"></a>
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
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7"><b>Releases</b></a>
</p>

<a id="tldr"></a>
## TL;DR

**vLLM-SM75** builds on official `vllm/vllm-openai:v0.35.0` to add FlashQLA-SM75 GDN, NVFP4 KV, DFlash2 / DSpark / MTP speculative decoding, and a standalone web workbench for NVIDIA Turing (SM75).

**Latest release: [v0.1.7](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7)** · `vllm-sm75:v0.1.7` (Standard, 25.9 GB) / `vllm-sm75:v0.1.7-ultra` (Ultra, 27.0 GB, standalone source build)

| **418,560 tokens** | **2,912 tok/s** | **188.31 tok/s** | **58.55 ms** |
| :---: | :---: | :---: | :---: |
| Per-request KV capacity (4 seq)<br>+81.7% over FP8 KV | 4-way 64K cold prefill total<br>4× Tesla T10 16 GiB | 4-way output with prefix reuse<br>Qwen4-35B NVFP4 + DFlash2-7 | Mean 64K cold stream interval<br>Batch 5376 · TP4 / DCP2 |

- **Engine stack**: vLLM `0.35.0`, FlashInfer `0.7.6.post1`, CUDA `13.2.1`, FlashQLA shared prefix checkpoints, and GDS / Leaf-Last eviction.
- **Models**: **Qwen4-35B-A3B** (FP8 / NVFP4, DFlash2-7 / MTP4, native 1M context, NVFP4 KV) and **Qwen3.8-27B** (FP8 / NVFP4, DFlash2-7 / DSpark-7 / MTP3).
- **Zero beta-image dependency**: Standard builds from `vllm/vllm-openai:v0.35.0`; Ultra builds directly from Standard (`vllm-sm75:v0.1.7`) from source.
- **Workbench & telemetry (Ultra)**: DeepSeek Harness `0.2.2-rc.5`, Node.js `24.24.0`, full `pstated` P8/sleep controls, 1s peak plain-integer topbar rates, and on-demand BenchLocal execution.

<a id="editions"></a>
## Editions

**Pick [Standard](#standard) if you only need an OpenAI-compatible API. Pick [Ultra](#ultra) for browser model management, chat, and the DSH workspace.**

| Feature | Standard (`vllm-sm75:v0.1.7`) | Ultra (`vllm-sm75:v0.1.7-ultra`) |
| --- | --- | --- |
| Inference core & speed | Same (vLLM 0.35.0 + SM75 extensions) | Same (built directly on Standard) |
| Default ports | `8000` (OpenAI API) | `1615` (Web Workbench) + `8000` (OpenAI API) |
| Configuration | CLI flags / environment variables | 4 profile cards + custom profiles + advanced panel |
| Chat & agent tools | External clients | Built-in quick chat + DeepSeek Harness (`0.2.2-rc.5`) |
| Monitoring & power | Engine metrics | 1s peak topbar, trend chart, PCIe `KiB/s → GiB/s`, `pstated` UI, BenchLocal |
| Local image size | 25.9 GB | 27.0 GB |

<a id="results"></a>
## 4× Tesla T10 Benchmarks (FP8 KV vs NVFP4 KV)

Hardware & workload: 4× Tesla T10 16 GiB (125 W cap per card), Qwen4-35B-A3B NVFP4 weights, DFlash2-7, TP4 / DCP2, `--gpu-memory-utilization 0.91`, 16 GiB native CPU KV, batch budget 5376. Four concurrent clients, 512 output tokens each, changing only main KV dtype.

| Input / client | Main KV | Est. capacity / client (tokens) | 4-way cold prefill (tok/s) | Cold wall time (s) | 4-way output with reuse (tok/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | FP8 | 230,400 | 3,412.48 | 48.33 | 213.56 |
| 32K | NVFP4 | **418,560** | 3,361.64 | 49.31 | 206.86 |
| 64K | FP8 | 230,400 | 2,937.74 | 99.95 | 182.27 |
| 64K | NVFP4 | **418,560** | 2,911.85 | 100.37 | **188.31** |

<sub>With identical weights, NVFP4 KV increases per-request capacity by **81.7%** while adding **0.42 s** to a 4×64K cold run. Lowering the batch budget to 4096 raises estimated capacity to **436,480 tokens** per client. Each point was measured once; capacity is computed from the allocated KV pool and checked via API. Full 20-case data: [Validation](docs/validation/v0.1.7.md) · [kv-four.csv](docs/validation/v0.1.7/kv-four.csv).</sub>

<a id="profiles"></a>
## Models and Profile Cards

Ultra includes 4 editable cards supporting `1 / 2 / 4` or custom concurrency and automatic VRAM-based context sizing. DCP, GPU memory utilization, CPU KV, LMCache, and `pstated` settings live in the Advanced section.

| Model | Card | Default seq | Default weights | Default main KV | Speculative options | Reference context on 4×T10 |
| --- | --- | ---: | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | Long context | 1 | NVFP4 | NVFP4 | DFlash2-7 / MTP4 / Off | Up to 1M (1 seq) / ~942K (2 seq) |
| **Qwen4-35B-A3B** | Concurrency | 4 | FP8 | FP8 | DFlash2-7 / MTP4 / Off | 256K (FP8); ~418K–436K/seq with NVFP4 KV |
| **Qwen3.8-27B** | Long context | 1 | NVFP4 | FP8 | DFlash2-7 / DSpark-7 / MTP3 / Off | Start at 256K |
| **Qwen3.8-27B** | Concurrency | 2 | FP8 | FP8 | DFlash2-7 / DSpark-7 / MTP3 / Off | 192K for DSpark-7; 256K otherwise |

<sub>Model paths and editor steps: [Configuration guide](docs/configuration-v0.1.7.md#models).</sub>

<a id="start"></a>
## Quick Start

> **Requirements**: Linux x86_64, CUDA 13.2-compatible NVIDIA driver, Docker BuildKit, NVIDIA Container Toolkit, Python 3.10+. Upgrading an existing instance? Read [Upgrade and rollback](docs/configuration-v0.1.7.md#upgrade) first.

From the repository root, point `MODEL_CACHE` to the directory containing `hub/models/` and generate an API key:

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="ultra"></a>
### Path A: Ultra (Web Workbench + Chat + DSH)

```bash
# 1. Pull upstream base and build Standard -> Ultra from source
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.7/build.py ultra

# 2. Launch Ultra (set PSTATE_NVAPI_LIB to your host library path) and print login token
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.7/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

Open `http://<host-ip>:1615`, sign in with the printed token, choose a profile card under Run Configuration, and click Apply & Restart.

> Optional mirror acceleration for Ultra builds (all downloads are SHA-256 verified):
> ```bash
> python3 docker/v0.1.7/build.py ultra \
>   --build-arg NODE_BASE_URL=https://mirrors.tuna.tsinghua.edu.cn/nodejs-release \
>   --build-arg NPM_REGISTRY=https://registry.npmmirror.com
> ```

<a id="standard"></a>
### Path B: Standard (OpenAI API only)

Launches a 4-seq preset using `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (pass `SM75_BATCH=4096` for capacity-priority mode):

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
bash docker/v0.1.7/run.sh standard
```

Check health and loaded model:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

<a id="build"></a>
### Offline Image Verification (no model load)

```bash
# Standard check (for Ultra, use vllm-sm75:v0.1.7-ultra and ultra)
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7 \
  -B /opt/sm75-release/release.py standard --verify
```

<a id="changes"></a>
## Changes from v0.1.6 to v0.1.7

| Area | Summary |
| --- | --- |
| **Inference engine** | vLLM `0.30.0 → 0.35.0`, FlashInfer `0.6.18 → 0.7.6.post1`, CUDA `12.9 → 13.2.1` |
| **Qwen4 support** | Qwen4-35B-A3B FP8 / NVFP4, native tool calling & reasoning parser, DFlash2-7 / MTP4, **NVFP4 KV** (+81.7% capacity), native 1M context |
| **Prefix reuse & Qwen3.8** | FlashQLA shared prefix checkpoints with GDS / Leaf-Last eviction; Qwen3.8-27B NVFP4 & DSpark-7 |
| **Standalone Ultra build** | Removed all `beta*` parent image dependencies; builds cleanly from `vllm-sm75:v0.1.7` (27.0 GB, -1.3 GB); multi-stage Go build of `host-broker` (`executorImage` support) |
| **Workbench, power & metrics** | DSH `0.1.7-alpha.2 → 0.2.2-rc.5`, Node `22.23.2 → 24.24.0`; editable concurrency & full `pstated` controls on all 4 cards; 1s plain-integer peak topbar, fixed dashboard trend/stale header, PCIe `KiB/s → MiB/s → GiB/s` scaling |

<a id="docs"></a>
## Documentation

| Topic | Links |
| --- | --- |
| Release & upgrade | [v0.1.7 release notes](docs/releases/v0.1.7.en.md) · [Release manifest](docs/releases/v0.1.7-manifest.json) · [Upgrade & rollback](docs/configuration-v0.1.7.md#upgrade) |
| Configuration & memory | [Configuration guide](docs/configuration-v0.1.7.md) · [Capacity & batch budgets](docs/configuration-v0.1.7.md#capacity) · [Metrics definitions](docs/configuration-v0.1.7.md#metrics) |
| Build & validation | [Build guide](docker/v0.1.7/README.md) · [Validation record](docs/validation/v0.1.7.md) · [Raw CSV](docs/validation/v0.1.7/kv-four.csv) |
| Internals & licenses | [NVFP4 & prefix reuse](docs/architecture-v0.1.7.md) · [Inference base](docker/vllm-main-sm75/README.md) · [Third-party notices](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## Community and License

- **QQ Group**: `878924874`
- **Issues & Releases**: [GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **License**: [Apache-2.0](LICENSE) · Third-party attributions in [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md).
