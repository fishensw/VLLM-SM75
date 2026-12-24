<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>Standalone pure-Rust inference engine (Pure-RT) and vLLM local workbench for NVIDIA Turing (SM75) GPUs</b><br>Run Qwen4 and Qwen3.8 on 1 / 2 / 4 / 8 Tesla T10, T4, RTX 2080 Ti and other SM75 cards.</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.0.0"><img alt="Pure-RT v0.2.0.0" src="https://img.shields.io/badge/Pure--RT-v0.2.0.0-0969da?style=flat-square"></a>
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><img alt="vLLM v0.1.8" src="https://img.shields.io/badge/vLLM-v0.1.8-2ea44f?style=flat-square"></a>
  <img alt="CUDA 13.2.1" src="https://img.shields.io/badge/CUDA-13.2.1-76B900?style=flat-square">
  <img alt="NVIDIA SM75" src="https://img.shields.io/badge/GPU-Turing%20%7C%20SM75-76B900?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555?style=flat-square"></a>
  <a href="#community"><img alt="QQ Group 878924874" src="https://img.shields.io/badge/QQ-878924874-15749a?style=flat-square"></a>
</p>

<p align="center">
  <a href="README.md"><b>简体中文</b></a> ·
  <a href="#tldr"><b>TL;DR</b></a> ·
  <a href="#editions"><b>Editions</b></a> ·
  <a href="#results"><b>4×T10 Comparison</b></a> ·
  <a href="#start"><b>Quick Start</b></a> ·
  <a href="#changes"><b>Highlights</b></a> ·
  <a href="#docs"><b>Docs</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases"><b>Releases</b></a>
</p>

<a id="tldr"></a>
## TL;DR

**vLLM-SM75** delivers two stable release lines for NVIDIA Turing (SM75) GPUs: the **Pure-RT standalone Rust engine (`v0.2.0.0`)** and the **Python vLLM 0.35.0 line (`v0.1.8`)**.

**Stable releases: [Pure-RT v0.2.0.0](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.0.0)** (`1.03 GB` / `4.00 GB`) · **[Python v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)** (`25.86 GB` / `28.59 GB`)

| **+42.2% / +43%** | **376.6 tok/s (2.01×)** | **18.1 s (5.8×)** | **3.72M (+68%)** |
| :---: | :---: | :---: | :---: |
| C=1 / 4-way decode speedup<br>vs `v0.1.8` (112.5 / 314 tok/s) | 4×T10 `DP=2 × TP=2` output<br>Linear 2.01× over single TP2 | 4×T10 warm startup<br>86%–96% smaller images | NVFP4 KV pool capacity<br>502K context · idle P8 |

- **Major decode & concurrency gains**: Over `v0.1.8` on 4×T10, Qwen4 NVFP4 C=1 no-spec decode rises to **112.5 tok/s (+42.2%)**, 4-way output climbs to **299–314 tok/s (+31%–+43%)**, and `DP=2 × TP=2` 8-way reaches **376.6 tok/s**.
- **96% smaller images, 5.8× faster start & +68% KV**: Pure-RT drops the Python ML stack (`1.03 / 4.00 GB`), cuts startup from `106 s` to **18.1 s (5.8×)**, and grows the NVFP4 KV pool from `2.21M` to **3.72M tokens (+68%)**.
- **FP8 speedups & 1 / 2 / 4 / 8-GPU scaling**: Qwen3.8 FP8 16K prefill gains **+43.3%** (**+63.5%** max mode), Qwen4 FP8 C=1 decode hits **107.1 tok/s**, and topology scales across 1 / 2 / 4 / 8 GPUs with subset isolation and non-P2P fallback.
- **Dual APIs & dual-track repo**: Native OpenAI (`/v1/responses`) and Anthropic APIs with **5–6 ms** 26K cancellation and idle **P8 (9.4–12.0 W)**, while keeping Python `v0.1.8` stable in the same repository.

<a id="editions"></a>
## Editions

**Pick [Pure-RT v0.2.0.0](#rt) for higher decode speed, larger KV capacity, 5.8× faster warm starts, DP scaling, and dual protocols. Pick [Python v0.1.8](#py) for the native vLLM Python ecosystem.**

| Feature | Pure-RT Standard (`v0.2.0.0-standard`) | Pure-RT Ultra (`v0.2.0.0-ultra`) | Python Ultra (`v0.1.8-ultra`) |
| --- | --- | --- | --- |
| Inference core | Standalone pure-Rust engine | Same (built on Standard) | Python vLLM `0.35.0` |
| Python ML stack | None | None | Full stack |
| Multi-GPU | 1 / 2 / 4 / 8 GPUs (TP × DP) | Same + VRAM tier auto-tuning | 4 / 8 GPUs (TP4+EP4 / TP8+DCP4) |
| APIs & tools | OpenAI + Anthropic | Same + Web Workbench / DSH / BenchLocal | OpenAI + Web Workbench / DSH / BenchLocal |
| Default ports | `8000` | `1616` (or `1615`) + `8000` | `1615` + `8000` |
| Local image size | **1.03 GB** | **4.00 GB** | 28.59 GB (Standard 25.86 GB) |

<a id="results"></a>
## 4× Tesla T10 Comparison (v0.1.8 vs v0.2.0.0)

4× Tesla T10 16 GiB (125 W cap/card):

| Metric | `v0.1.8` (Python) | `v0.2.0.0` (Pure-RT) | Gain |
| --- | ---: | ---: | ---: |
| **Qwen4 NVFP4 C=1 no-spec decode** | 79.1 tok/s | **112.5 tok/s** | **+42.2%** |
| **Qwen4 NVFP4 4-way no-spec total** | 209–239 tok/s | **299–314 tok/s** | **+31%–+43%** |
| **Qwen4 NVFP4 8-way (DP=2 × TP=2)** | No DP | **376.6 tok/s** | **2.01× vs TP2** |
| **Qwen4 NVFP4 KV pool capacity** | 2.21M tokens | **3.72M tokens** | **+68%** |
| **4×T10 startup time** | 106 s | **18.1 s** (warm) / 73 s | **5.8× faster** |
| **Standard / Ultra image size** | 25.86 / 28.59 GB | **1.03 / 4.00 GB** | **-96% / -86%** |

<sub>FP8 highlights: Qwen3.8-27B FP8 16K prefill **+43.3%** (**+63.5%** max mode, 1,323.7 tok/s); Qwen4-35B FP8 C=1 decode **107.1 tok/s**. Full data: [v0.2.0.0 Validation](docs/validation/v0.2.0.0.md) · [v0.1.8 Validation](docs/validation/v0.1.8.md).</sub>

<a id="start"></a>
## Quick Start

> **Requirements**: Linux x86_64, CUDA 13.2-compatible NVIDIA driver, Docker BuildKit, NVIDIA Container Toolkit.

<a id="rt"></a>
### Path A: Pure-RT `v0.2.0.0` (Recommended)

```bash
# 1. Build Pure-RT Standard (~1.03 GB) and Ultra (~4.00 GB)
docker build -f rt/docker/Dockerfile.rt-standard -t vllm-sm75-rt:v0.2.0.0-standard .
docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.0.0-standard \
  -t vllm-sm75-rt:v0.2.0.0-ultra .

# 2. Launch Ultra workbench and print the login token
docker run -d --name vllm-sm75-rt-ultra --gpus all --shm-size=32g \
  -p 1615:1615 -p 8000:8000 \
  -e SM75_CONSOLE_HOST=0.0.0.0 -e SM75_CONSOLE_PORT=1615 \
  -v /srv/models/modelscope:/root/.cache/modelscope:rw \
  -v /srv/sm75-rt-data:/data:rw \
  -v /srv/sm75-pack:/var/cache/sm75-pack:rw \
  -v /usr/lib64/libnvidia-api.so.1:/usr/local/nvidia/lib64/libnvidia-api.so.1:ro \
  vllm-sm75-rt:v0.2.0.0-ultra

docker exec vllm-sm75-rt-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

Open `http://<host-ip>:1615` in your browser. On 8-GPU servers, run the one-shot validation script:

```bash
bash rt/scripts/verify_8gpu_sm75_rt.sh --image vllm-sm75-rt:v0.2.0.0-standard --models /srv/models/modelscope
```

<a id="py"></a>
### Path B: Python vLLM `v0.1.8`

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
python3 docker/v0.1.8/build.py ultra
```

<a id="changes"></a>
## Highlights

| Area | Gains over `v0.1.8` |
| --- | --- |
| **Decode & concurrency** | Qwen4 NVFP4 C=1 no-spec decode **+42.2%** (112.5 tok/s), 4-way output **+31%–+43%** (299–314 tok/s), `DP=2 × TP=2` 8-way **376.6 tok/s (2.01×)**; FP8 16K prefill **+43.3% / +63.5%** |
| **Size, startup & VRAM** | Standard / Ultra images **-96% / -86%** (1.03 / 4.00 GB), startup **5.8× faster** (18.1 s), NVFP4 KV pool **+68%** (3.72M tokens + 0.96 GiB/GPU saved in text-only mode), 502K context verified |
| **Multi-GPU & protocols** | Native 1 / 2 / 4 / 8-GPU scaling, subset isolation, non-P2P fallback; native OpenAI + Anthropic APIs, **5–6 ms** 26K cancel, 10-min soak 0 errors (**-42%** tail latency), idle P8 |
| **Python `v0.1.8` parity** | Retains full Python vLLM 0.35.0 (+37%–+55% prefill over `v0.1.7`, unrestricted combinations, 8-GPU TP8 + DCP4) with zero 300-second disconnects or browser OOMs |

<a id="docs"></a>
## Documentation

| Topic | Links |
| --- | --- |
| Pure-RT `v0.2.0.0` | [v0.2.0.0 release notes](docs/releases/v0.2.0.0.en.md) · [Build guide](rt/docker/README.md) · [Validation](docs/validation/v0.2.0.0.md) · [Release manifest](docs/releases/v0.2.0.0-manifest.json) · [8-GPU script](rt/scripts/verify_8gpu_sm75_rt.sh) |
| Python `v0.1.8` | [v0.1.8 release notes](docs/releases/v0.1.8.en.md) · [Build guide](docker/v0.1.8/README.md) · [Validation](docs/validation/v0.1.8.md) · [Release manifest](docs/releases/v0.1.8-manifest.json) |
| History & config | [v0.1.7 release notes](docs/releases/v0.1.7.en.md) · [Configuration & upgrade](docs/configuration-v0.1.7.md) · [Third-party notices](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## Community and License

- **QQ Group**: `878924874`
- **Issues & Releases**: [GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **License**: [Apache-2.0](LICENSE) · Third-party attributions in [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md).
