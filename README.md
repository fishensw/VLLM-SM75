<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing（SM75）显卡的独立推理引擎（VLLM-SM75-RT）与 vLLM 本地工作台</b><br>在 1 / 2 / 4 / 8 卡 Tesla T10、T4、RTX 2080 Ti 等 SM75 显卡上运行 Qwen4、Qwen3.8 与 Muse-Glimmer。</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.2"><img alt="VLLM-SM75-RT v0.2.2" src="https://img.shields.io/badge/VLLM--SM75--RT-v0.2.2-0969da?style=flat-square"></a>
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><img alt="vLLM v0.1.8" src="https://img.shields.io/badge/vLLM-v0.1.8-2ea44f?style=flat-square"></a>
  <img alt="CUDA 12.4+ / 13.0" src="https://img.shields.io/badge/CUDA-12.4%2B%20%7C%2013.0-76B900?style=flat-square">
  <img alt="NVIDIA SM75" src="https://img.shields.io/badge/GPU-Turing%20%7C%20SM75-76B900?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555?style=flat-square"></a>
  <a href="#community"><img alt="QQ 群 878924874" src="https://img.shields.io/badge/QQ%E7%BE%A4-878924874-15749a?style=flat-square"></a>
</p>

<p align="center">
  <a href="README.en.md"><b>English</b></a> ·
  <a href="#tldr"><b>摘要</b></a> ·
  <a href="#editions"><b>版本对比</b></a> ·
  <a href="#results"><b>4×T10 实测</b></a> ·
  <a href="#start"><b>快速开始</b></a> ·
  <a href="#changes"><b>核心特性</b></a> ·
  <a href="#docs"><b>文档</b></a> ·
  <a href="#acknowledgements"><b>致谢</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases"><b>下载发布版</b></a>
</p>

<a id="tldr"></a>
## 摘要

**vLLM-SM75** 提供面向 SM75 显卡的双轨正式版：**VLLM-SM75-RT 独立推理引擎（`v0.2.2`）** 与 **Python vLLM 0.35.0 正式版（`v0.1.8`）**。

**双轨正式版：[VLLM-SM75-RT v0.2.2](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.2)**（`1.19 GB` / `3.97 GB`） · **[Python v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)**（`25.86 GB` / `28.59 GB`）

| **1.19 GB / 公开构建** | **8,089 / 9,255 tok/s** | **1.81 ms / 77× / 28.5×** | **统一三级缓存 · FP8 KV 默认** |
| :---: | :---: | :---: | :---: |
| Standard 零 Python / PyTorch<br>CUDA 12.4 / 13.0 全公开源码构建 | X299 PCIe 3.0 ×8 · 4×T10 实测<br>原生无损默认 + 单开关 INT8 极速 | 懒分配 L2 秒启 · Muse 77× 前缀<br>可选 V5 SSD 1M / 131K 冷启恢复 | 默认 `FP8 KV` + 懒分配 L2 主机内存<br>SSD 默认关 · 原生无损默认 |

- **100% 公开可复现源码构建与多卡编排**：`v0.2.2` Standard 基于公开 `nvidia/cuda:12.4.1`（及可选 CUDA 13.0）+ 锁定 Rust `1.89.0` 自包含构建（`1.19 GB` / `1.22 GB`），Ultra 零私有基座构建（`3.97 GB` / `4.01 GB`，全程 SHA-256 校验）；内置 9 项宿主机预检（`sm75-rt doctor --preflight`）、按真实 PCIe/NUMA 拓扑动态调优 NCCL 及开箱即用的 [`rt/deploy/`](rt/deploy/README.md) Compose 模板（`4xT10` / `8xT10` / `2x2080Ti-22G` / `4xT4`）。
- **全长度无损预填充、原生 1-byte FP8 与单开关 INT8 加速**：借鉴并致谢 [`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797)，默认保持模型**原生无损精度**（Dense / LM Head 默认无损、`Qwen3.8-27B-FP8` 原生 1-byte Humming FP8 仅 `7.6 GiB/卡`、`737K` KV、解码 `43.7` / MTP `51.2` / DFlash2 `49.6 tok/s`）、**出厂默频为项目默认（不含超频）**。在 **X299 PCIe 3.0 ×8 · 4×T10（无 Switch）**上，`v0.2.2` 无损默认 4K/32K/128K 实测 **7,683 / 7,825 / 8,089 tok/s**（Qwen4-NVFP4，KV `2.05M`）与 **7,527 / 7,365 / 7,358 tok/s**（Qwen4-FP8，领先同机 FastLLM PR #797 无损版 **`1.74×–1.95×`**）；开启工作台单开关 `⚡ 极速 INT8`（`--precision-mode int8_speed`）后，Qwen4-NVFP4 达 **`9,142 / 9,255 / 9,134 tok/s`**（150K `9,293`，KV **`2.60M`**）、Qwen4-FP8 达 **`8,704 / 8,618 / 8,341 tok/s`**（KV **`1.23M`**）、Qwen3.8-NVFP4 达 **`1,773 / 1,475 / 876 tok/s`**（解码 **`50.6 tok/s`**）、Qwen3.8-FP8 达 **`1,584 / 1,344 / 837 tok/s`**（4K `+64.2%`）。
- **原生统一三级 KV 缓存、`.sm75pack` v3 与原生多模态**：无需外部 LMCache，统一管理显存 L1、启动 `1.81 ms` 零预占的共享主机内存 L2（`--kv-offloading-size auto`）与默认关闭按需开启的 L3 V5 `O_DIRECT` SSD 缓存（124K E2E **`8,826 tok/s`**，1M 冷启 `17.85 s`、Muse 131K `3.03 s`）；`.sm75pack` v3 解耦 MTP 权重实现切投机 100% 复用并清扫孤儿锁；原生支持 `Muse-Glimmer-1.5-30B`（7.9K 前缀 `77×` 提速）、Qwen4/Qwen3.8 原生视频与 **1–128 图**块级前缀复用。
- **严格默认不变式与现代 Ultra 工作台**：默认 **`FP8 KV`**（`NVFP4 KV` 可选）、**SSD 缓存默认关闭**、**原生无损默认（`⚡ 极速 INT8` 单开关默认关闭）**、**`DFlash2` / `MTP` 均可选且互斥**、P8 空闲降频默认 `30s`；Ultra 升级至 Rust `sm75-console` + React 前端 + `DSH 0.4.0-rc.2`（工作台冷首开 `1.31 s` / 热开 `0.58 s`）+ BenchLocal + SpeedTest v3.5.0。

<a id="editions"></a>
## 选哪个版本

**追求全长度高预填充与高解码速度、公开源码一键构建、原生统一三级缓存、原生视频/多图多模态与轻量化工作台，选 [VLLM-SM75-RT v0.2.2](#rt)；偏好原生 vLLM Python 生态，选 [Python v0.1.8](#py)。**

| 项目 | VLLM-SM75-RT Standard（`v0.2.2-standard`） | VLLM-SM75-RT Ultra（`v0.2.2-ultra`） | Python Ultra（`v0.1.8-ultra`） |
| --- | --- | --- | --- |
| 推理核心 | 独立 `sm75-rt` 引擎（零 Python / PyTorch） | 同左（基于 Standard 构建） | Python vLLM `0.35.0` |
| 主力模型 | Qwen4-35B-A3B / Qwen3.8-27B / Muse-Glimmer-1.5-30B | 同左（内置多场景预设与自发现） | Qwen4 / Qwen3.8 |
| 多模态 | 1–128 图 + 原生视频（离线 `ffmpeg`） | 同左 + 浏览器视频抽帧与块级前缀复用 | 图像多模态 |
| 默认 KV 与缓存 | **`FP8 KV` + 懒分配 L2 主机内存（默认）**；`NVFP4 KV` / `SSD` 可选 | **`FP8 KV` + 懒分配 L2 主机内存（默认）**；`NVFP4 KV` / `SSD` 可选 | FP8 / NVFP4 |
| 多卡与监控 | 1 / 2 / 4 / 8 卡（TP × DP）+ `doctor --preflight` | 同左 + Rust 控制台 / `DSH 0.4.0-rc.2` / BenchLocal / PCIe 监控 | 4 / 8 卡 + Web 工作台 |
| 默认端口 | `8000` | `1616` + `8000` | `1615` + `8000` |
| 本地镜像体积 | **1.19 GB**（CUDA 13.0：`1.22 GB`） | **3.97 GB**（CUDA 13.0：`4.01 GB`） | 28.59 GB（Standard 25.86 GB） |

<a id="results"></a>
## X299 PCIe 3.0 ×8 · 4× Tesla T10 实测性能（v0.2.1 → v0.2.2）

> **测试平台与频率说明**：下表数据均在 **X299 平台 PCIe 3.0 ×8 · 4× NVIDIA Tesla T10 16 GiB**（无 PCIe Switch、默认 `FP8 KV`）实测取得。本项目默认严格按**显卡出厂默频（`6300 MHz`）**运行，本地实验性超频**非**项目默认；`v0.2.1` 列为默频 `6300 MHz` 且旧版默认开启 `Dense INT8 + LM Head W8A16`（同口径对应 `v0.2.2` `int8_speed`，全长度提升 **`+10%–+20%`**），`v0.2.2` 将默认档升级为严格全链路原生无损（128K 仍反超 `v0.2.1`：`8,089` vs `7,639`；同机 `P0` 档案，含同频 A/B `+15.8%` 与 FastLLM PR #797 对照）。

| 指标（`4K / 32K / 128K`） | `v0.2.1`（默频 · 旧默认 Dense INT8） | **`v0.2.2` 默认原生无损 (`fp16_quality`)** | **`v0.2.2` 单开关极速 (`int8_speed`)** |
| --- | ---: | ---: | ---: |
| **Qwen4-NVFP4 预填充（4K / 32K / 128K）** | 7,881 / 8,386 / 7,639 tok/s | **7,683 / 7,825 / 8,089 tok/s** *(解码 `98.2→95.8` · KV `2.05M`)* | **9,142 / 9,255 / 9,134 tok/s** *(150K `9,293` · 解码 `113.8→110.2` · KV `2.60M`)* |
| **Qwen4-FP8 预填充（4K / 32K / 128K）** | 7,279 / 7,795 / 7,459 tok/s | **7,527 / 7,365 / 7,358 tok/s** *(领先 FastLLM 无损 **`1.74×–1.95×`** · 解码 `95.2→94.2` · KV `871K`)* | **8,704 / 8,618 / 8,341 tok/s** *(8K 峰 `8,736` · MTP `126.5` · KV `1.23M`)* |
| **Muse-Glimmer-1.5-30B-NVFP4（4K / 32K / 128K）** | — | **2,006 / 1,917 / 1,422 tok/s** *(8K 峰 `2,178` · 解码 `58.7→51.4` · KV `2.70M`)* | 原生 NVFP4 锁定 |
| **Qwen3.8-27B-NVFP4（4K / 32K / 128K）** | — | **1,518 / 1,252 / 805 tok/s** *(2K 峰 `1,608` · 解码 `42.0→32.1` · KV `813K`)* | **1,773 / 1,475 / 876 tok/s** *(解码 `50.6→36.1` · KV `1.00M`)* |
| **Qwen3.8-27B-FP8（4K / 32K / 128K）** | — | **965 / 880 / 645 tok/s** *(原生 1-byte `7.6 GiB/卡` · 解码 `43.7` / MTP `51.2` / DFlash2 `49.6` · KV `737K`)* | **1,584 / 1,344 / 837 tok/s** *(+64.2% @ 4K · 解码 `43.1→32.7` · KV `748K`)* |
| **单路解码 & 投机解码（DFlash2 / MTP）** | 102–108 tok/s / `131K ITL 20.8 ms` | Qwen4 `94–98 tok/s` · DFlash2 HTML **`298–326 tok/s`** (`3.35×`) | NVFP4 **`110–114 tok/s`** · FP8 MTP **`120–126.5 tok/s`** |
| **L2 主机内存初始化 / 冷启加载** | `6,872–7,517 ms` / `82.8–87.4 s` | **`1.81 ms` (`~3,800×`)** / 冷启 **`59.7 s`**（Pack 热载 **`34 s`**） | 同左（切 `Off/DFlash2/MTP` **100% 复用基础包**） |
| **前缀复用与可选 V5 SSD 冷重启** | 1M `17.85 s` (`24/24`) · Muse 131K `3.03 s` | Muse 7.9K Radix **`51.8 ms` (`77.0×`)** · 1M **`17.85 s`** | 124K V5 SSD E2E **`8,826 tok/s`** · 二轮命中 **`1.26 s` (`11.2×`)** |
| **智能体工作台首次打开（DSH `0.4.0-rc.2`）** | `10–18.5 s` | 冷缓存 **`1.31 s`** / 热缓存 **`0.58 s`** | 同左（`/dsh/ensure` `1.0 ms`） |

<sub>完整 `v0.2.2` 多模式与同机 FastLLM PR #797 对比明细见 [v0.2.2 验收记录](docs/validation/v0.2.2.md)；`v0.2.1` 出厂默频 `512→131K` 完整曲线见 [v0.2.1 验收记录](docs/validation/v0.2.1.md)。</sub>

<a id="start"></a>
## 快速开始

> **环境要求**：Linux x86_64、支持 **CUDA 12.4+ / 13.0** 的 NVIDIA 驱动（CUDA 12.4 默认需驱动 `>= 550`；CUDA 13.0 规格需驱动 `>= 580`；Python `v0.1.8` 需 CUDA 13.2）、Docker BuildKit、NVIDIA Container Toolkit。

<a id="rt"></a>
### 路线 A：VLLM-SM75-RT `v0.2.2`（推荐，100% 公开源码构建）

```bash
# 1. 在仓库根目录启用 BuildKit 构建 CUDA 12.4 默认镜像（Standard 1.19 GB / Ultra 3.97 GB）
docker build -f rt/docker/Dockerfile.rt-standard -t vllm-sm75-rt:v0.2.2-standard .
docker build -f rt/docker/Dockerfile.rt-ultra -t vllm-sm75-rt:v0.2.2-ultra .
# 可选：一键构建 CUDA 13.0 规格（Standard 1.22 GB / Ultra 4.01 GB，需驱动 >= 580）
docker buildx bake -f rt/docker/docker-bake.hcl cu13

# 2. 运行 9 项宿主机预检并使用 rt/deploy/ 编排部署（支持 4xT10 / 8xT10 / 2x2080Ti-22G / 4xT4）
docker run --rm --gpus all --ipc=host --shm-size=4g vllm-sm75-rt:v0.2.2-standard doctor --preflight
docker compose --env-file rt/deploy/4xT10.env -f rt/deploy/docker-compose.yml --profile ultra up -d
```

浏览器打开 `http://<服务器IP>:1616` 即可使用（默认 `FP8 KV` + 懒分配 L2 主机内存，L3 V5 `O_DIRECT` SSD 缓存默认关闭按需开启；镜像源加速参数与可选 BenchLocal 宿主代理安装见 [`rt/docker/README.md`](rt/docker/README.md) 与 [`rt/deploy/README.md`](rt/deploy/README.md)）；8 卡环境可直接运行一键验收脚本：

```bash
bash rt/scripts/verify_8gpu_sm75_rt.sh --image vllm-sm75-rt:v0.2.2-standard --models /srv/models/modelscope
```

<a id="py"></a>
### 路线 B：Python vLLM `v0.1.8`

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
python3 docker/v0.1.8/build.py ultra
```

<a id="changes"></a>
## 核心特性（v0.2.2 相对 v0.2.1）

| 模块 | 最终提升与新增能力 |
| --- | --- |
| **100% 公开可复现构建** | 一套 `Dockerfile` + `rt/docker/docker-bake.hcl` 支持 CUDA 12.4（`1.19 GB` / `3.97 GB`）与 CUDA 13.0（`1.22 GB` / `4.01 GB`），锁定 Rust `1.89.0`、零私有基座，支持 `APT_MIRROR`/`PIP_INDEX_URL`/`PYTORCH_CPU_INDEX_URL`/`CARGO_REGISTRY_MIRROR`/`NPM_REGISTRY` 加速 |
| **无损预填、原生 1-byte FP8 与单开关 INT8** | 默认原生无损（融合 FP16 HC + 逆序 32K 索引，Qwen4-NVFP4 `7,683–8,089 tok/s` / KV `2.05M`，`Qwen3.8-27B-FP8` 原生 1-byte Humming FP8 `7.6 GiB/卡`、`737K` KV、解码 `43.7` / MTP `51.2` / DFlash2 `49.6 tok/s`）；单开关 `⚡ 极速 INT8`（`--precision-mode int8_speed`）启用 W8A8/INT8-AR/QSA10 INT8（Qwen4-NVFP4 `9,142–9,255` / 150K `9,293` / KV `2.60M`，Qwen3.8-NVFP4 `1,773` / 解码 `50.6`，Qwen3.8-FP8 `1,584 tok/s` `+64.2%`） |
| **原生统一三级 KV 与 `.sm75pack` v3** | 统一管理显存 L1、启动 `1.81 ms` 懒分配共享主机内存 L2（`--kv-offloading-size auto`）与可选 `O_DIRECT` SSD L3，支持多模态块级前缀复用、非阻塞异步加载与可选 PIX 跨 DP KV 直传；`.sm75pack` v3 解耦 MTP 权重并消除孤儿锁 |
| **多卡预检、部署套件与工作台** | 新增 `sm75-rt doctor --preflight` 9 项预检、动态 PCIe/NUMA NCCL 调优、P8 空闲降频默认 `30s` 与 `rt/deploy/` 5 套硬件编排模板；Ultra 升级至 Rust `sm75-console` + React 工作台 + `DSH 0.4.0-rc.2`（冷首开 `1.31 s`），内置无损切模预检、单开关 `⚡ 极速 INT8` 与 `DFlash2/MTP` 互斥快捷开关 |

<a id="docs"></a>
## 文档导航

| 主题 | 文档 |
| --- | --- |
| VLLM-SM75-RT `v0.2.2` | [v0.2.2 发布说明](docs/releases/v0.2.2.zh-CN.md) · [v0.2.2 验收记录](docs/validation/v0.2.2.md) · [`rt/README.md`](rt/README.md) · [部署模板 `rt/deploy/`](rt/deploy/README.md) · [构建指南](rt/docker/README.md) · [8 卡验收脚本](rt/scripts/verify_8gpu_sm75_rt.sh) |
| VLLM-SM75-RT `v0.2.1` | [v0.2.1 发布说明](docs/releases/v0.2.1.zh-CN.md) · [验收记录](docs/validation/v0.2.1.md) · [发布清单 JSON](docs/releases/v0.2.1-manifest.json) |
| VLLM-SM75-RT `v0.2.0.0` | [v0.2.0.0 发布说明](docs/releases/v0.2.0.0.zh-CN.md) · [验收记录](docs/validation/v0.2.0.0.md) |
| Python `v0.1.8` 与许可 | [v0.1.8 发布说明](docs/releases/v0.1.8.zh-CN.md) · [v0.1.8 构建指南](docker/v0.1.8/README.md) · [v0.1.8 验收记录](docs/validation/v0.1.8.md) · [v0.1.7 发布说明](docs/releases/v0.1.7.zh-CN.md) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="acknowledgements"></a>
## 特别致谢

- 特别感谢 **[`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797)** 对 SM75 预填充与 INT8 加速方向的关键开源启发，助力 `VLLM-SM75-RT`（`v0.2.1–v0.2.2`）在坚持默认 100% 无损精度与出厂默频的前提下实现全长度预填充跃升，并提供可选的 Turing INT8 加速模式。

<a id="community"></a>
## 交流与许可

- **QQ 交流群**：`878924874`（SM75 部署答疑、模型参数与版本反馈）
- **问题与贡献**：[GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **开源许可**：[Apache-2.0](LICENSE)，第三方组件与补丁来源见 [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md)。
