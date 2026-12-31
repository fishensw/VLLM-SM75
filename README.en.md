<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>Standalone SM75 inference engine (VLLM-SM75-RT) and vLLM local workbench for NVIDIA Turing (SM75) GPUs</b><br>Run Qwen4, Qwen3.8, and Muse-Glimmer on 1 / 2 / 4 / 8 Tesla T10, T4, RTX 2080 Ti and other SM75 cards.</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.2"><img alt="VLLM-SM75-RT v0.2.2" src="https://img.shields.io/badge/VLLM--SM75--RT-v0.2.2-0969da?style=flat-square"></a>
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><img alt="vLLM v0.1.8" src="https://img.shields.io/badge/vLLM-v0.1.8-2ea44f?style=flat-square"></a>
  <img alt="CUDA 12.4+ / 13.0" src="https://img.shields.io/badge/CUDA-12.4%2B%20%7C%2013.0-76B900?style=flat-square">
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

**vLLM-SM75** delivers two stable release lines for NVIDIA Turing (SM75) GPUs: the **VLLM-SM75-RT standalone engine (`v0.2.2`)** and the **Python vLLM 0.35.0 line (`v0.1.8`)**.

**Stable releases: [VLLM-SM75-RT v0.2.2](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.2)** (`1.19 GB` / `3.97 GB`) · **[Python v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)** (`25.86 GB` / `28.59 GB`)

| **1.19 GB / Public Build** | **8,089 / 9,255 tok/s** | **1.81 ms / 77× / 28.5×** | **Unified 3-Tier KV · FP8 Default** |
| :---: | :---: | :---: | :---: |
| Standard zero Python / PyTorch<br>CUDA 12.4 / 13.0 public source builds | X299 PCIe 3.0 ×8 · 4×T10 measured<br>Native lossless + single INT8 toggle | Lazy L2 init · Muse 77× prefix<br>Optional V5 SSD 1M / 131K restore | `FP8 KV` + lazy L2 host RAM default<br>SSD OFF · Native lossless default |

- **100% public reproducible source builds & multi-GPU deploy**: `v0.2.2` Standard builds cleanly from public `nvidia/cuda:12.4.1` (and opt-in CUDA 13.0) + pinned Rust `1.89.0` (`1.19 GB` / `1.22 GB`), and Ultra builds with zero private base dependencies (`3.97 GB` / `4.01 GB`, SHA-256 verified toolchains); includes 9-check host preflight (`sm75-rt doctor --preflight`), topology-aware dynamic NCCL tuning, and reproducible [`rt/deploy/`](rt/deploy/README.md) Compose profiles (`4xT10` / `8xT10` / `2x2080Ti-22G` / `4xT4`).
- **Flat-curve lossless prefill, native 1-byte FP8 & single-toggle INT8 speed**: Inspired by [`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797), defaults keep **native lossless precision** (lossless Dense / LM-Head, with `Qwen3.8-27B-FP8` running native 1-byte Humming FP8 at `7.6 GiB/GPU`, `737K` KV pool, `43.7 tok/s` decode, MTP `51.2` / DFlash2 `49.6 tok/s`) and **factory stock clocks as the strict project default (no built-in overclocking)**. On **X299 PCIe 3.0 ×8 · 4×T10 (non-Switch)**, `v0.2.2` lossless defaults reach **7,683 / 7,825 / 8,089 tok/s** at 4K/32K/128K (Qwen4-NVFP4, `2.05M` KV) and **7,527 / 7,365 / 7,358 tok/s** (Qwen4-FP8, **`1.74×–1.95×`** vs same-host FastLLM PR #797 lossless); enabling the single `⚡ 极速 INT8` toggle (`--precision-mode int8_speed`) reaches **`9,142 / 9,255 / 9,134 tok/s`** on Qwen4-NVFP4 (150K `9,293`, **`2.60M`** KV), **`8,704 / 8,618 / 8,341 tok/s`** on Qwen4-FP8 (**`1.23M`** KV), **`1,773 / 1,475 / 876 tok/s`** on Qwen3.8-NVFP4 (**`50.6 tok/s`** decode), and **`1,584 / 1,344 / 837 tok/s`** on Qwen3.8-FP8 (`+64.2%` @ 4K).
- **Native unified 3-tier KV cache, `.sm75pack` v3 & multimodal**: Eliminates external LMCache dependencies across GPU L1, `1.81 ms` zero-boot-footprint shared host RAM L2 (`--kv-offloading-size auto`), and opt-in L3 V5 `O_DIRECT` SSD caching (124K E2E **`8,826 tok/s`**, 1M resume `17.85 s`, Muse 131K `3.03 s`); `.sm75pack` v3 decouples MTP weights for 100% cache reuse across speculative switches and sweeps orphan locks; native `Muse-Glimmer-1.5-30B` (7.9K prefix `77×`), Qwen4/Qwen3.8 video, and **1–128 images** with per-block prefix reuse.
- **Strict default invariants & modern Ultra workbench**: Defaults preserve **`FP8 KV`** (`NVFP4 KV` opt-in), **SSD cache OFF**, **native lossless default (`⚡ 极速 INT8` single toggle OFF by default)**, **optional mutually exclusive `DFlash2` / `MTP`**, and `30s` idle P8 timeout; Ultra upgrades to Rust `sm75-console` + React UI + `DSH 0.4.0-rc.2` (`1.31 s` cold / `0.58 s` warm workbench open) + BenchLocal + SpeedTest v3.5.0.

<a id="editions"></a>
## Editions

**Pick [VLLM-SM75-RT v0.2.2](#rt) for flat-curve high prefill & decode speed, 100% public source builds, native unified 3-tier KV caching, native video/multi-image multimodal, and the lightweight workbench. Pick [Python v0.1.8](#py) for the native vLLM Python ecosystem.**

| Feature | VLLM-SM75-RT Standard (`v0.2.2-standard`) | VLLM-SM75-RT Ultra (`v0.2.2-ultra`) | Python Ultra (`v0.1.8-ultra`) |
| --- | --- | --- | --- |
| Inference core | Standalone `sm75-rt` (zero Python / PyTorch) | Same (built on Standard) | Python vLLM `0.35.0` |
| Models | Qwen4-35B-A3B / Qwen3.8-27B / Muse-Glimmer-1.5-30B | Same (preset cards + auto-discovery) | Qwen4 / Qwen3.8 |
| Multimodal | 1–128 images + native video (offline `ffmpeg`) | Same + browser frame extraction & block reuse | Image multimodal |
| Default KV & cache | **`FP8 KV` + lazy L2 host RAM (default)**; `NVFP4 KV` / `SSD` opt-in | **`FP8 KV` + lazy L2 host RAM (default)**; `NVFP4 KV` / `SSD` opt-in | FP8 / NVFP4 |
| Multi-GPU & telemetry | 1 / 2 / 4 / 8 GPUs (TP × DP) + `doctor --preflight` | Same + Rust console / `DSH 0.4.0-rc.2` / BenchLocal / PCIe telemetry | 4 / 8 GPUs + Web Workbench |
| Default ports | `8000` | `1616` + `8000` | `1615` + `8000` |
| Local image size | **1.19 GB** (`cu13`: `1.22 GB`) | **3.97 GB** (`cu13`: `4.01 GB`) | 28.59 GB (Standard 25.86 GB) |

<a id="results"></a>
## X299 PCIe 3.0 ×8 · 4× Tesla T10 Measured Performance (v0.2.1 → v0.2.2)

> **Testbed & Clock Note**: All numbers below were measured on **X299 PCIe 3.0 ×8 with 4× NVIDIA Tesla T10 16 GiB** (non-Switch, default `FP8 KV`). This project runs strictly at **factory stock clocks (`6300 MHz`) by default** and local experimental GPU overclocking is **NOT** a project default. The `v0.2.1` column used stock clocks (`6300 MHz`) with legacy default `Dense INT8 + LM Head W8A16` (comparing apples-to-apples against `v0.2.2` `int8_speed` at **`+10%–+20%`** across every length), while `v0.2.2` upgrades the default to full native lossless `FP16` (still beating `v0.2.1` at 128K: `8,089` vs `7,639`; measured on the same host's local `P0` profile alongside same-clock `+15.8%` A/B and FastLLM PR #797 comparisons).

| Metric (`4K / 32K / 128K`) | `v0.2.1` (Stock · Legacy Dense INT8) | **`v0.2.2` default lossless (`fp16_quality`)** | **`v0.2.2` single-toggle (`int8_speed`)** |
| --- | ---: | ---: | ---: |
| **Qwen4-NVFP4 prefill (4K / 32K / 128K)** | 7,881 / 8,386 / 7,639 tok/s | **7,683 / 7,825 / 8,089 tok/s** *(decode `98.2→95.8` · KV `2.05M`)* | **9,142 / 9,255 / 9,134 tok/s** *(150K `9,293` · decode `113.8→110.2` · KV `2.60M`)* |
| **Qwen4-FP8 prefill (4K / 32K / 128K)** | 7,279 / 7,795 / 7,459 tok/s | **7,527 / 7,365 / 7,358 tok/s** *(**`1.74×–1.95×`** vs FastLLM lossless · decode `95.2→94.2` · KV `871K`)* | **8,704 / 8,618 / 8,341 tok/s** *(8K peak `8,736` · MTP `126.5` · KV `1.23M`)* |
| **Muse-Glimmer-1.5-30B-NVFP4 (4K / 32K / 128K)** | — | **2,006 / 1,917 / 1,422 tok/s** *(8K peak `2,178` · decode `58.7→51.4` · KV `2.70M`)* | Native NVFP4 locked |
| **Qwen3.8-27B-NVFP4 (4K / 32K / 128K)** | — | **1,518 / 1,252 / 805 tok/s** *(2K peak `1,608` · decode `42.0→32.1` · KV `813K`)* | **1,773 / 1,475 / 876 tok/s** *(decode `50.6→36.1` · KV `1.00M`)* |
| **Qwen3.8-27B-FP8 (4K / 32K / 128K)** | — | **965 / 880 / 645 tok/s** *(native 1-byte `7.6 GiB/GPU` · decode `43.7` / MTP `51.2` / DFlash2 `49.6` · KV `737K`)* | **1,584 / 1,344 / 837 tok/s** *(+64.2% @ 4K · decode `43.1→32.7` · KV `748K`)* |
| **Plain decode & speculative (DFlash2 / MTP)** | 102–108 tok/s / `131K ITL 20.8 ms` | Qwen4 `94–98 tok/s` · DFlash2 HTML **`298–326 tok/s`** (`3.35×`) | NVFP4 **`110–114 tok/s`** · FP8 MTP **`120–126.5 tok/s`** |
| **L2 host RAM init / cold model load** | `6,872–7,517 ms` / `82.8–87.4 s` | **`1.81 ms` (`~3,800×`)** / cold **`59.7 s`** (Pack **`34 s`**) | Same (**100%** base-pack hit across `Off/DFlash2/MTP`) |
| **Prefix reuse & optional V5 SSD restore** | 1M `17.85 s` (`24/24`) · Muse 131K `3.03 s` | Muse 7.9K Radix **`51.8 ms` (`77.0×`)** · 1M **`17.85 s`** | 124K V5 SSD E2E **`8,826 tok/s`** · Turn-2 hit **`1.26 s` (`11.2×`)** |
| **Agent workbench first open (`DSH 0.4.0-rc.2`)** | `10–18.5 s` | Cold cache **`1.31 s`** / warm cache **`0.58 s`** | Same (`/dsh/ensure` `1.0 ms`) |

<sub>Full `v0.2.2` multi-mode benchmarks and same-host FastLLM PR #797 comparison in [v0.2.2 Validation](docs/validation/v0.2.2.md); full `v0.2.1` stock-clock `512→131K` curves in [v0.2.1 Validation](docs/validation/v0.2.1.md).</sub>

<a id="start"></a>
## Quick Start

> **Requirements**: Linux x86_64, **CUDA 12.4+ / 13.0**-compatible NVIDIA driver (CUDA 12.4 default requires Driver `>= 550`; CUDA 13.0 flavor requires Driver `>= 580`; Python `v0.1.8` requires CUDA 13.2), Docker BuildKit, NVIDIA Container Toolkit.

<a id="rt"></a>
### Path A: VLLM-SM75-RT `v0.2.2` (Recommended, 100% Public Source Build)

```bash
# 1. Build default CUDA 12.4 Standard (1.19 GB) and Ultra (3.97 GB) with BuildKit from repo root
docker build -f rt/docker/Dockerfile.rt-standard -t vllm-sm75-rt:v0.2.2-standard .
docker build -f rt/docker/Dockerfile.rt-ultra -t vllm-sm75-rt:v0.2.2-ultra .
# Optional: one-command CUDA 13.0 flavor (Standard 1.22 GB / Ultra 4.01 GB, Driver >= 580)
docker buildx bake -f rt/docker/docker-bake.hcl cu13

# 2. Run 9-check host preflight and deploy via rt/deploy/ Compose profiles (4xT10 / 8xT10 / 2x2080Ti-22G / 4xT4)
docker run --rm --gpus all --ipc=host --shm-size=4g vllm-sm75-rt:v0.2.2-standard doctor --preflight
docker compose --env-file rt/deploy/4xT10.env -f rt/deploy/docker-compose.yml --profile ultra up -d
```

Open `http://<host-ip>:1616` in your browser (`FP8 KV` + lazy L2 host RAM on by default; L3 V5 `O_DIRECT` SSD cache opt-in; mirror build-args and optional BenchLocal host-broker setup in [`rt/docker/README.md`](rt/docker/README.md) and [`rt/deploy/README.md`](rt/deploy/README.md)). On 8-GPU servers, run the one-shot validation script:

```bash
bash rt/scripts/verify_8gpu_sm75_rt.sh --image vllm-sm75-rt:v0.2.2-standard --models /srv/models/modelscope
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
## Highlights (v0.2.2 over v0.2.1)

| Area | Gains and New Capabilities |
| --- | --- |
| **100% public reproducible builds** | Single `Dockerfile` + `rt/docker/docker-bake.hcl` supports CUDA 12.4 (`1.19 GB` / `3.97 GB`) and CUDA 13.0 (`1.22 GB` / `4.01 GB`), pinned Rust `1.89.0`, zero private base, with `APT_MIRROR`/`PIP_INDEX_URL`/`PYTORCH_CPU_INDEX_URL`/`CARGO_REGISTRY_MIRROR`/`NPM_REGISTRY` mirror support |
| **Lossless prefill, native 1-byte FP8 & single INT8 toggle** | Defaults keep native lossless precision (fused FP16 HC + reverse-32K indexer, Qwen4-NVFP4 `7,683–8,089 tok/s` / `2.05M` KV, `Qwen3.8-27B-FP8` native 1-byte Humming FP8 at `7.6 GiB/GPU`, `737K` KV, `43.7` / MTP `51.2` / DFlash2 `49.6 tok/s`); single `⚡ 极速 INT8` toggle (`--precision-mode int8_speed`) enables W8A8/INT8-AR/QSA10 INT8 (Qwen4-NVFP4 `9,142–9,255` / 150K `9,293` / `2.60M` KV, Qwen3.8-NVFP4 `1,773` / `50.6 tok/s`, Qwen3.8-FP8 `1,584 tok/s` `+64.2%`) |
| **Native 3-tier KV & `.sm75pack` v3** | Unifies GPU L1, `1.81 ms` lazy shared host RAM L2 (`--kv-offloading-size auto`), and opt-in `O_DIRECT` SSD L3 with per-block multimodal prefix reuse, non-blocking async KV load, and opt-in PIX cross-DP KV transfer; `.sm75pack` v3 decouples MTP weights and sweeps orphan locks |
| **Preflight, deploy suite & workbench** | Adds `sm75-rt doctor --preflight` (9 checks), dynamic PCIe/NUMA NCCL tuning, `30s` default idle P8 timeout, and 5 `rt/deploy/` hardware profiles; Ultra upgrades to Rust `sm75-console` + React UI + `DSH 0.4.0-rc.2` (`1.31 s` cold open) with non-destructive switch preflight, single `⚡ 极速 INT8` ON/OFF toggle, and mutually exclusive `DFlash2/MTP` toggle |

<a id="docs"></a>
## Documentation

| Topic | Links |
| --- | --- |
| VLLM-SM75-RT `v0.2.2` | [v0.2.2 release notes](docs/releases/v0.2.2.en.md) · [v0.2.2 validation](docs/validation/v0.2.2.md) · [`rt/README.md`](rt/README.md) · [Deploy profiles `rt/deploy/`](rt/deploy/README.md) · [Build guide](rt/docker/README.md) · [8-GPU script](rt/scripts/verify_8gpu_sm75_rt.sh) |
| VLLM-SM75-RT `v0.2.1` | [v0.2.1 release notes](docs/releases/v0.2.1.en.md) · [Validation](docs/validation/v0.2.1.md) · [Release manifest](docs/releases/v0.2.1-manifest.json) |
| VLLM-SM75-RT `v0.2.0.0` | [v0.2.0.0 release notes](docs/releases/v0.2.0.0.en.md) · [Validation](docs/validation/v0.2.0.0.md) |
| Python `v0.1.8` & notices | [v0.1.8 release notes](docs/releases/v0.1.8.en.md) · [v0.1.8 build guide](docker/v0.1.8/README.md) · [v0.1.8 validation](docs/validation/v0.1.8.md) · [v0.1.7 release notes](docs/releases/v0.1.7.en.md) · [Third-party notices](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="acknowledgements"></a>
## Acknowledgements

- Special thanks to **[`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797)** for the SM75 prefill and INT8 optimization insights that enabled the lossless flat-curve prefill leap and opt-in Turing INT8 speed mode in `VLLM-SM75-RT` (`v0.2.1–v0.2.2`).

<a id="community"></a>
## Community and License

- **QQ Group**: `878924874`
- **Issues & Releases**: [GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **License**: [Apache-2.0](LICENSE) · Third-party attributions in [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md).
