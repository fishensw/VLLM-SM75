<h1 align="center">VLLM-SM75</h1>
<p align="center"><b>vLLM inference for NVIDIA Turing GPUs</b><br>Run Qwen4 and Qwen3.8 on SM75 GPUs including Tesla T10, T4 and RTX 2080 Ti.</p>
<p align="center">
  <a href="docs/releases/v0.1.7.en.md"><img alt="v0.1.7" src="https://img.shields.io/badge/version-v0.1.7-217346?style=flat-square"></a>
  <img alt="vLLM 0.35.0" src="https://img.shields.io/badge/vLLM-0.35.0-0969da?style=flat-square">
  <img alt="FlashInfer 0.7.6.post1" src="https://img.shields.io/badge/FlashInfer-0.7.6.post1-c26700?style=flat-square">
  <img alt="CUDA 13.2.1" src="https://img.shields.io/badge/CUDA-13.2.1-46742a?style=flat-square">
  <img alt="SM75" src="https://img.shields.io/badge/NVIDIA-SM75-527812?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555?style=flat-square"></a>
  <img alt="QQ group 878924874" src="https://img.shields.io/badge/QQ-878924874-15749a?style=flat-square">
</p>
<p align="center"><a href="README.md"><b>简体中文</b></a> · <a href="#changes"><b>Changes</b></a> · <a href="#start"><b>Start</b></a> · <a href="#profiles"><b>Profiles</b></a> · <a href="#results"><b>Benchmarks</b></a> · <a href="#editions"><b>Editions</b></a> · <a href="#build"><b>Build</b></a> · <a href="#docs"><b>Docs</b></a></p>

**Choose [Standard](#standard) for the OpenAI-compatible API or [Ultra](#ultra) for model management, chat and the tool workspace.**

| **418,560 tokens** | **2,912 tok/s** | **58.55 ms** | **188.31 tok/s** |
| :---: | :---: | :---: | :---: |
| Estimated capacity per request | Cold prefill, total | Mean cold stream interval | Output with prefix reuse, total |

4 × Tesla T10 16 GiB, Qwen4-35B-A3B with NVFP4 weights and main KV, DFlash2-7. Each of four clients supplied 64K tokens and generated 512. Capacity comes from the allocated KV pool. [Test conditions](#results)

<a id="changes"></a>
## Changes from v0.1.6 to v0.1.7

- **Inference engine** — Standard and Ultra upgrade vLLM (0.30.0 → 0.35.0), FlashInfer (0.6.18 → 0.7.6.post1) and CUDA (12.9 → 13.2.1).
- **Qwen4 support** — Run Qwen4-35B-A3B with FP8 or NVFP4 weights, native tool calling and reasoning parsing. Choose DFlash2-7 or MTP4 for speculative decoding.
- **Long context and prefix reuse** — Qwen4 with NVFP4 weights and DFlash2-7 can use NVFP4 KV. Qwen4 has a native 1M context window. Auto mode sizes the KV allocation using available GPU memory and concurrency. FlashQLA checkpoints let later turns reuse shared prefixes. GDS and Leaf-Last manage eviction.
- **Ultra workbench** — DeepSeek Harness (DSH) moves from `0.1.7-alpha.2` to [`0.2.2-rc.5`](https://github.com/deepseek-ai/deepseek-harness/releases/tag/dsh-v0.2.2-rc.5), the latest npm release at build time. Node.js moves from `22.23.2` to `24.24.0`. Choose a long-context or concurrency preset and adjust concurrency and context length in the workbench.

<a id="start"></a>
## Quick start

These fresh-install examples use four GPUs. Use Linux x86_64, an NVIDIA driver compatible with CUDA 13.2, Docker BuildKit, NVIDIA Container Toolkit, Python 3.10+ and OpenSSL. For an existing deployment, see [upgrade and rollback](docs/configuration-v0.1.7.md#upgrade).

Run from the repository root. Set `MODEL_CACHE` to the ModelScope directory containing `hub/models/` and prepare the [model files](docs/configuration-v0.1.7.md#models). Choose one edition. Skip the pull and build steps if the matching image is already available.

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="standard"></a>
### Standard · Serve the API

The launcher uses a 4-sequence preset with `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2`.

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
bash docker/v0.1.7/run.sh standard
```

After loading and compilation finish, check service health and the active context length.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

<a id="ultra"></a>
### Ultra · Open the workbench

Ultra requires a [compatible workbench base image](docker/v0.1.7/README.md#ultra). Point `PSTATE_NVAPI_LIB` to the NVIDIA power management library on the host.

```bash
python3 docker/v0.1.7/build.py ultra
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.7/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

Open the [local workbench](http://127.0.0.1:1615/) and sign in with the token from the last command. Select a card under Run Configuration, review the settings and apply them to start the engine.

<a id="profiles"></a>
## Choose a profile

| Model | Card | Default sequences | Default weights | Default main KV |
| --- | --- | ---: | --- | --- |
| Qwen4-35B-A3B | Long context | 1 | NVFP4 | NVFP4 |
| Qwen4-35B-A3B | Concurrency | 4 | FP8 | FP8 |
| Qwen3.8-27B | Long context | 1 | NVFP4 | FP8 |
| Qwen3.8-27B | Concurrency | 2 | FP8 | FP8 |

**Customize your settings** — The Qwen4 concurrency card defaults to four sequences. In Ultra, open Run Configuration → My Configurations to edit maximum concurrency and context length.

- **Qwen4-35B-A3B** — Select NVFP4 weights, DFlash2-7 and Auto for main KV. In the 4 × T10 test with four sequences, the allocated KV pool yielded an estimated **436,480 tokens** per request in capacity mode and **418,560 tokens** in streaming mode.
- **Qwen3.8-27B** — This release adds NVFP4 weights and DSpark-7 alongside DFlash2-7 and MTP3. With FP8 weights and DSpark-7, start at **196,608 tokens** and adjust for GPU memory and concurrency.

Advanced settings include DCP, GPU memory utilization, CPU KV and LMCache. [Workbench configuration steps](docs/configuration-v0.1.7.md#editor)

<a id="results"></a>
## 4 × T10 benchmarks · FP8 vs. NVFP4 KV

Pre-release tests used four 16 GiB Tesla T10 GPUs, Qwen4-35B-A3B NVFP4 weights, DFlash2-7, TP4 / DCP2 and a 5376-token batch budget. Only main KV precision changed. Four concurrent requests generated 512 tokens each.

| Input per client | Main KV | Estimated capacity per client (tokens) | Cold prefill (tok/s) | Cold wall time (s) | Output with reuse (tok/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | FP8 | 230,400 | 3,412.48 | 48.33 | 213.56 |
| 32K | NVFP4 | 418,560 | 3,361.64 | 49.31 | 206.86 |
| 64K | FP8 | 230,400 | 2,937.74 | 99.95 | 182.27 |
| 64K | NVFP4 | 418,560 | 2,911.85 | 100.37 | 188.31 |

In this setup, estimated capacity per request was **81.7%** higher with NVFP4 KV than with FP8 KV. At 64K per client, the cold run took **0.42 seconds** longer. We calculated capacity from the allocated KV blocks and checked it against the model API. Each case ran once. The longest prompt was 64K per client.

Prefill and output rates are totals across all four requests. Output with reuse is timed from the first output token. [End-to-end rates, time to first token and capacity](docs/validation/v0.1.7.md) · [CSV data](docs/validation/v0.1.7/kv-four.csv)

<a id="editions"></a>
## Standard or Ultra

| Feature | Standard | Ultra |
| --- | --- | --- |
| OpenAI-compatible API | Included | Included |
| Models, decoding and cache | CLI flags | Profile cards and advanced settings |
| Chat and tool workspace | External client | Built-in quick chat and DSH |
| Performance monitoring | Engine metrics | Toolbar rates, cache hits and BenchLocal |
| Build prerequisite | Official vLLM 0.35.0 image | Compatible base with the workbench installed |

<a id="build"></a>
## Build from source

The repository provides build recipes. Supply the model weights and base images separately. After building the chosen edition in [Quick start](#start), check its versions and SM75 extensions without loading a model. The example checks Standard. For Ultra, use the `v0.1.7-ultra` tag and replace the `standard` argument with `ultra`.

```bash
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7 \
  -B /opt/sm75-release/release.py standard --verify
```

[Build guide](docker/v0.1.7/README.md) · [Build manifest](docs/releases/v0.1.7-manifest.json) · [Third-party components and licenses](docker/vllm-main-sm75/notices/SOURCES.md)

<a id="docs"></a>
## Documentation

| Topic | Start here |
| --- | --- |
| Changes and upgrades | [v0.1.7 release notes](docs/releases/v0.1.7.en.md) · [Upgrade and rollback](docs/configuration-v0.1.7.md#upgrade) |
| Weights, concurrency and memory | [Configuration guide](docs/configuration-v0.1.7.md) · [Context and batch budgets](docs/configuration-v0.1.7.md#capacity) |
| Four-GPU performance and test coverage | [Validation](docs/validation/v0.1.7.md) · [Workbench metrics](docs/configuration-v0.1.7.md#metrics) |
| Kernels and caching | [NVFP4 and prefix reuse](docs/architecture-v0.1.7.md) · [Inference base](docker/vllm-main-sm75/README.md) |
