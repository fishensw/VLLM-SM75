<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>Standalone SM75 inference engine (VLLM-SM75-RT) and vLLM local workbench for NVIDIA Turing (SM75) GPUs</b><br>Run Qwen4, Qwen3.8, and Muse-Glimmer on 1 / 2 / 4 / 8 Tesla T10, T4, RTX 2080 Ti and other SM75 cards.</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.1"><img alt="VLLM-SM75-RT v0.2.1" src="https://img.shields.io/badge/VLLM--SM75--RT-v0.2.1-0969da?style=flat-square"></a>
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
  <a href="#results"><b>4×T10 Results</b></a> ·
  <a href="#start"><b>Quick Start</b></a> ·
  <a href="#changes"><b>Highlights</b></a> ·
  <a href="#docs"><b>Docs</b></a> ·
  <a href="#acknowledgements"><b>Acknowledgements</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases"><b>Releases</b></a>
</p>

<a id="tldr"></a>
## TL;DR

**vLLM-SM75** delivers two stable release lines for NVIDIA Turing (SM75) GPUs: the **VLLM-SM75-RT standalone engine (`v0.2.1`)** and the **Python vLLM 0.35.0 line (`v0.1.8`)**.

**Stable releases: [VLLM-SM75-RT v0.2.1](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.1)** (`1.26 GB` / `4.30 GB`) · **[Python v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)** (`25.86 GB` / `28.59 GB`)

| **+70%–+97%** | **8.4×–9.9× / 28.5×** | **Video + Up to 128 Images** | **FP8 KV + CPU Offload Default** |
| :---: | :---: | :---: | :---: |
| X299 PCIe 3.0 ×8 · 4×T10 stock lossless prefill<br>7,639–8,386 tok/s (zero 4K/64K cliff) | Optional V5 `O_DIRECT` SSD cache<br>1M / 131K restore · 24/24 needle | Native video + configurable image limits<br>O(1) VRAM delta 2.0 MiB | FP8 KV & CPU KV offload on by default<br>NVFP4 KV & SSD cache opt-in |

- **Flat-curve lossless SM75 prefill leap**: Inspired by [`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797), while staying **100% lossless (no lossy compressed AllReduce, FP32 MoE accumulation)** and at **factory stock clocks (no GPU overclocking by default)**, on **X299 PCIe 3.0 ×8 with 4×T10 (non-Switch)** Qwen4-35B-A3B NVFP4 4K–131K prefill reaches a flat **7,639–8,386 tok/s (+70%–+97%, `4K/2K = 1.018×` — zero 4K or 64K cliff)** and FP8 reaches **7,279–7,795 tok/s (+70%–+91%, `4K/2K = 1.046×`)**. PIX PCIe Switch hosts automatically engage lossless P2P routing past **11,000+ tok/s**.
- **Zero-TTFT-tax optional V5 SSD cache & Muse-Glimmer**: Tier-2 **CPU KV offload (`16 GiB`) is enabled by default**, while **L3 V5 `O_DIRECT` SSD prefix caching is disabled by default (opt-in)**. When enabled, post-finish async export and lock-free checkpoint snapshots keep 4K–131K first-token TTFT delta within **`≤ 1.78%`** with zero decode stall, cutting cold-restart 1M TTFT from `149.74 s` (`177.01 s` in `v0.2.0.0`) to **17.85 s (8.4×–9.9×, `24/24` needle recall across 4K–1M)** and Muse 131K from `86.28 s` to **3.03 s (28.5×)**; adds native `Muse-Glimmer-1.5-30B` (NVFP4, 2.51M KV pool, `DFlash-2` C=1 `156.3 tok/s`).
- **Native video understanding & configurable multi-image limits**: Full Qwen4 / Qwen3.8 video inference across OpenAI, Responses, and Anthropic APIs plus workbench video upload (offline `ffmpeg 6.1.1` bundled, `2.0 MiB` O(1) VRAM delta); lifts the 8-image cap with OOM-safe hardware defaults and user-configurable **1–128 images** and **0–8 videos / 4–128 frames**.
- **FP8 KV default & workbench polish**: All profiles default to **`FP8 KV`** (`NVFP4 KV` optional) with L3 SSD cache disabled by default; preset cards start collapsed with one-click Switch & Edit actions; GPU monitor reports live P8-safe **PCIe RX/TX**; fixes BenchLocal on-demand `ECONNRESET` after image upgrades with clear diagnostics.

<a id="editions"></a>
## Editions

**Pick [VLLM-SM75-RT v0.2.1](#rt) for flat-curve high prefill & decode speed, native video/multi-image multimodal, tiered CPU/SSD prefix caching, and the lightweight workbench. Pick [Python v0.1.8](#py) for the native vLLM Python ecosystem.**

| Feature | VLLM-SM75-RT Standard (`v0.2.1-standard`) | VLLM-SM75-RT Ultra (`v0.2.1-ultra`) | Python Ultra (`v0.1.8-ultra`) |
| --- | --- | --- | --- |
| Inference core | Standalone `sm75-rt` (zero Python ML stack) | Same (built on Standard) | Python vLLM `0.35.0` |
| Models | Qwen4-35B-A3B / Qwen3.8-27B / Muse-Glimmer-1.5-30B | Same (6 preset cards) | Qwen4 / Qwen3.8 |
| Multimodal | 1–128 images + native video (offline `ffmpeg`) | Same + browser frame extraction & limit UI | Image multimodal |
| Default KV & cache | **FP8 KV + CPU offload (default)**; NVFP4 KV / SSD opt-in | **FP8 KV + CPU offload (default)**; NVFP4 KV / SSD opt-in | FP8 / NVFP4 |
| Multi-GPU & telemetry | 1 / 2 / 4 / 8 GPUs (TP × DP) + live PCIe RX/TX CLI | Same + Web Workbench / DSH / BenchLocal 9/9 + live PCIe RX/TX | 4 / 8 GPUs + Web Workbench |
| Default ports | `8000` | `1616` (or `1615`) + `8000` | `1615` + `8000` |
| Local image size | **1.26 GB** | **4.30 GB** | 28.59 GB (Standard 25.86 GB) |

<a id="results"></a>
## X299 PCIe 3.0 ×8 · 4× Tesla T10 Stock-Clock Results (v0.2.0.0 vs v0.2.1)

> **Testbed Note**: All benchmarks below were measured on **X299 PCIe 3.0 ×8 with 4× NVIDIA Tesla T10 16 GiB** (non-Switch, stock **6300 MHz** memory clock, default `FP8 KV`, 100% lossless). This project runs strictly at **factory stock clocks by default and includes no GPU overclocking**.

| Metric | `v0.2.0.0` (stock) | `v0.2.1` (stock) | Gain |
| --- | ---: | ---: | ---: |
| **Qwen4-35B-A3B NVFP4 prefill (4K / 16K / 32K / 131K)** | 4,260–4,506 tok/s | **7,881 / 8,329 / 8,386 / 7,639 tok/s** | **+70%–+97%** (`4K/2K = 1.018×`) |
| **Qwen4-35B-A3B FP8 prefill (4K / 16K / 32K / 131K)** | 4,085–4,283 tok/s | **7,279 / 7,728 / 7,795 / 7,459 tok/s** | **+70%–+91%** (`4K/2K = 1.046×`) |
| **Optional V5 SSD ON vs OFF TTFT delta (4K–131K)** | N/A | **`-3.98%` to `+1.78%`** (131K Decode `106.3 tok/s`) | **Zero TTFT tax / zero decode stall** |
| **Qwen4 NVFP4 plain decode (C=1 / C=4)** | 112.5 / 299–314 tok/s | **103–108 (FP8 KV) / 309–317 tok/s** | **Flat across 131K / C=4 +1%–+6%** |
| **Qwen4 DFlash2-7 `@131K` prefill / chunk ITL** | ~4,300 tok/s / 20.1–21.4 ms | **7,926 tok/s / 20.79 ms** | **~1.8× 131K prefill** |
| **1M cold-restart TTFT (optional V5 SSD cache)** | 177.01 s (recompute) | **17.85 s** (`56,481 tok/s`, **24/24 needle**) | **8.4×–9.9× faster** |
| **Muse-Glimmer 131K TTFT (optional V5 SSD cache)** | N/A | **3.03 s** (vs 86.28 s) | **28.5× faster** |
| **Per-request image / video capacity** | Fixed 8 images / none | **1–128 images (64/32 default) + video** | **2.0 MiB O(1) delta** |

<sub>Full `512→131K` curves, 833/833 zero-spill kernels, 534/534 Rust tests, `tier0_gate` 11/11, 24/24 needle restore, and P8 PCIe telemetry in [v0.2.1 Validation](docs/validation/v0.2.1.md).</sub>

<a id="start"></a>
## Quick Start

> **Requirements**: Linux x86_64, CUDA 13.2-compatible NVIDIA driver, Docker BuildKit, NVIDIA Container Toolkit.

<a id="rt"></a>
### Path A: VLLM-SM75-RT `v0.2.1` (Recommended)

```bash
# 1. Build VLLM-SM75-RT Standard (~1.26 GB) and Ultra (~4.30 GB)
docker build -f rt/docker/Dockerfile.rt-standard -t vllm-sm75-rt:v0.2.1-standard .
docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.1-standard \
  -t vllm-sm75-rt:v0.2.1-ultra .

# 2. Launch Ultra workbench (Tier-2 CPU KV offload on by default; mount /var/cache/sm75-ssd only if opting into L3 V5 SSD cache)
docker run -d --name vllm-sm75-rt-ultra --gpus all --shm-size=32g \
  -p 1615:1615 -p 8000:8000 \
  -e SM75_CONSOLE_HOST=0.0.0.0 -e SM75_CONSOLE_PORT=1615 \
  -v /srv/models/modelscope:/root/.cache/modelscope:rw \
  -v /srv/sm75-rt-data:/data:rw \
  -v /srv/sm75-pack:/var/cache/sm75-pack:rw \
  -v /usr/lib64/libnvidia-api.so.1:/usr/local/nvidia/lib64/libnvidia-api.so.1:ro \
  vllm-sm75-rt:v0.2.1-ultra

docker exec vllm-sm75-rt-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

Open `http://<host-ip>:1615` in your browser (to opt into persistent L3 V5 SSD prefix caching across restarts, mount `-v /srv/sm75-ssd:/var/cache/sm75-ssd:rw` and set `/var/cache/sm75-ssd` in the card's advanced settings). On 8-GPU servers, run the one-shot validation script:

```bash
bash rt/scripts/verify_8gpu_sm75_rt.sh --image vllm-sm75-rt:v0.2.1-standard --models /srv/models/modelscope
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
## Highlights (v0.2.1 over v0.2.0.0)

| Area | Gains and New Capabilities |
| --- | --- |
| **Flat-curve lossless SM75 prefill** | Fused FP8/NVFP4 2-CTA FP32 MoE, auto Chunk-12K, GDN 2-CTA, CE-DMA Q-AllGather, local `index_qk_proj` (eliminating 40 AllGathers), 96 MiB single-shot Dense, and Direct BQ=4 sparse QSA deliver **+70%–+97%** flat stock-clock throughput on X299 PCIe 3.0 ×8 4×T10 (NVFP4 `7,639–8,386` / FP8 `7,279–7,795 tok/s`, eliminating 4K & 64K cliffs; PIX Switch hosts auto-route lossless P2P past **11K+ tok/s**) |
| **Zero-TTFT-tax optional V5 SSD & Muse** | Tier-2 CPU KV offload (`16 GiB`) enabled by default, L3 V5 `O_DIRECT` SSD cache disabled by default (opt-in); when enabled, post-finish async export & lock-free snapshots keep TTFT delta **`≤ 1.78%`** with **24/24 needle** across `4K→1M` (**`17.85 s`** 8.4×–9.9× at 1M, **28.5×** on Muse 131K); native `Muse-Glimmer-1.5-30B` (2.51M KV, ephemeral ViT + 2 GiB embed cache `2.0×`) |
| **Video & configurable images** | Native Qwen4 / Qwen3.8 video across all 3 APIs + workbench frame extraction (offline `ffmpeg 6.1.1`, `2.0 MiB` O(1) VRAM); OOM-safe defaults + customizable **1–128 images** and **0–8 videos / 4–128 frames** |
| **FP8 KV default & UX** | Unified **`FP8 KV`** default across all profiles (`NVFP4` optional) with SSD cache off by default; collapsed preset cards with in-card quick-switch; live P8-safe **PCIe RX/TX** telemetry; BenchLocal on-demand `ECONNRESET` fix |

<a id="docs"></a>
## Documentation

| Topic | Links |
| --- | --- |
| VLLM-SM75-RT `v0.2.1` | [v0.2.1 release notes](docs/releases/v0.2.1.en.md) · [Build guide](rt/docker/README.md) · [Validation](docs/validation/v0.2.1.md) · [Release manifest](docs/releases/v0.2.1-manifest.json) · [8-GPU script](rt/scripts/verify_8gpu_sm75_rt.sh) |
| VLLM-SM75-RT `v0.2.0.0` | [v0.2.0.0 release notes](docs/releases/v0.2.0.0.en.md) · [Validation](docs/validation/v0.2.0.0.md) |
| Python `v0.1.8` | [v0.1.8 release notes](docs/releases/v0.1.8.en.md) · [Build guide](docker/v0.1.8/README.md) · [Validation](docs/validation/v0.1.8.md) |
| History & notices | [v0.1.7 release notes](docs/releases/v0.1.7.en.md) · [Configuration & upgrade](docs/configuration-v0.1.7.md) · [Third-party notices](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="acknowledgements"></a>
## Acknowledgements

- Special thanks to **[`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797)** for the SM75 prefill optimization insights that enabled the major 100% lossless flat-curve prefill leap in `VLLM-SM75-RT v0.2.1`.

<a id="community"></a>
## Community and License

- **QQ Group**: `878924874`
- **Issues & Releases**: [GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **License**: [Apache-2.0](LICENSE) · Third-party attributions in [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md).
