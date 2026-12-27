<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing（SM75）显卡的独立推理引擎（VLLM-SM75-RT）与 vLLM 本地工作台</b><br>在 1 / 2 / 4 / 8 卡 Tesla T10、T4、RTX 2080 Ti 等 SM75 显卡上运行 Qwen4、Qwen3.8 与 Muse-Glimmer。</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.1"><img alt="VLLM-SM75-RT v0.2.1" src="https://img.shields.io/badge/VLLM--SM75--RT-v0.2.1-0969da?style=flat-square"></a>
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><img alt="vLLM v0.1.8" src="https://img.shields.io/badge/vLLM-v0.1.8-2ea44f?style=flat-square"></a>
  <img alt="CUDA 13.2.1" src="https://img.shields.io/badge/CUDA-13.2.1-76B900?style=flat-square">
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

**vLLM-SM75** 提供面向 SM75 显卡的双轨正式版：**VLLM-SM75-RT 独立推理引擎（`v0.2.1`）** 与 **Python vLLM 0.35.0 正式版（`v0.1.8`）**。

**双轨正式版：[VLLM-SM75-RT v0.2.1](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.1)**（`1.26 GB` / `4.30 GB`） · **[Python v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)**（`25.86 GB` / `28.59 GB`）

| **+70%～+97%** | **8.4×～9.9× / 28.5×** | **视频 + 最高 128 图** | **FP8 KV + CPU 卸载默认** |
| :---: | :---: | :---: | :---: |
| X299 PCIe 3.0 ×8 · 4×T10 默频无损预填充<br>7,639–8,386 tok/s（零 4K/64K 断崖） | 可选 V5 `O_DIRECT` SSD 缓存<br>1M / 131K 冷启恢复 · 24/24 Needle | 原生视频理解 + 可配多图上限<br>O(1) 显存增量仅 2.0 MiB | 默认 FP8 KV 与 CPU KV 卸载<br>NVFP4 KV / SSD 缓存按需开启 |

- **全长度平直无损预填充跃升**：借鉴并致谢 [`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797) 的 SM75 Prefill 优化思路，在 **100% 无损（严禁有损压缩集合通信、MoE 默认 FP32 累加）** 与 **出厂默认频率（无超频）** 下，**X299 平台 PCIe 3.0 ×8 4×T10（无 PCIe Switch）**上 Qwen4-35B-A3B NVFP4 4K–131K 全段预填充达 **7,639–8,386 tok/s（+70%～+97%，`4K/2K = 1.018×` 彻底消除 4K 与 64K 断崖）**，FP8 达 **7,279–7,795 tok/s（+70%～+91%，`4K/2K = 1.046×`）**；PIX PCIe Switch 宿主机自动启用无损 P2P 路由进一步冲破 **11,000+ tok/s**。
- **零首字税可选 L3 V5 SSD 缓存与原生 Muse-Glimmer 支持**：引擎默认开启 **Tier-2 CPU KV 卸载（16 GiB）**，**L3 V5 `O_DIRECT` SSD 持久化前缀缓存默认关闭**、作为可选配置按需开启；开启后通过首字后异步导出与无锁索引快照实现 4K–131K 首次 TTFT 偏差 **`≤ 1.78%`** 且 131K 解码零卡顿，冷重启 `4K→1M` **24/24 Needle 全中**（1M 耗时 **`17.85 s`**、较重算快 **8.4×～9.9×**，Muse 131K **`3.03 s`**、快 **28.5×**）；原生支持 `Muse-Glimmer-1.5-30B`（NVFP4，2.51M KV 池、`DFlash-2` 单路 `156.3 tok/s`）。
- **原生多模态视频与可配多图上限**：完整支持 Qwen4 / Qwen3.8 原生视频理解（OpenAI / Responses / Anthropic 三协议与工作台视频上传抽帧，内置离线 `ffmpeg 6.1.1`，O(1) 显存增量 `2.0 MiB`）；解除 8 图硬限制并按卡数与显存自动推荐无 OOM 默认值，支持按需自定义 **1–128 图** 与 **0–8 视频 / 4–128 帧**。
- **默认 FP8 KV 与工作台体验全面升级**：全部运行配置与卡片默认统一采用 **`FP8 KV`**（`NVFP4 KV` 保留为可选项按需切换）且 **SSD 缓存默认关闭**；场景卡片默认折叠并内置一键「切换并启动 / 编辑配置」；修复 GPU 监控 **PCIe RX / TX 实时吞吐**（P8 空载零唤醒）；修复 BenchLocal 按需执行器跨版本升级后的 `ECONNRESET` 断连问题。

<a id="editions"></a>
## 选哪个版本

**追求全长度高预填充与高解码速度、原生视频/多图多模态、CPU/SSD 分层缓存与轻量化工作台，选 [VLLM-SM75-RT v0.2.1](#rt)；偏好原生 vLLM Python 生态，选 [Python v0.1.8](#py)。**

| 项目 | VLLM-SM75-RT Standard（`v0.2.1-standard`） | VLLM-SM75-RT Ultra（`v0.2.1-ultra`） | Python Ultra（`v0.1.8-ultra`） |
| --- | --- | --- | --- |
| 推理核心 | 独立 `sm75-rt` 引擎（零 Python 推理栈） | 同左（基于 Standard 构建） | Python vLLM `0.35.0` |
| 支持模型 | Qwen4-35B-A3B / Qwen3.8-27B / Muse-Glimmer-1.5-30B | 同左（6 张场景预设卡） | Qwen4 / Qwen3.8 |
| 多模态能力 | 1–128 图 + 原生视频（内置离线 `ffmpeg`） | 同左 + 浏览器视频抽帧与多图上限配置 | 图像多模态 |
| 默认 KV 与缓存 | **FP8 KV + CPU 卸载（默认）**；NVFP4 KV / V5 SSD 可选 | **FP8 KV + CPU 卸载（默认）**；NVFP4 KV / V5 SSD 可选 | FP8 / NVFP4 |
| 多卡与监控 | 1 / 2 / 4 / 8 卡（TP × DP）+ 实时 PCIe RX/TX CLI | 同左 + Web 工作台 / DSH / BenchLocal 9/9 + 实时 PCIe RX/TX | 4 / 8 卡 + Web 工作台 |
| 默认端口 | `8000` | `1616`（可配 `1615`）+ `8000` | `1615` + `8000` |
| 本地实测镜像体积 | **1.26 GB** | **4.30 GB** | 28.59 GB（Standard 25.86 GB） |

<a id="results"></a>
## X299 PCIe 3.0 ×8 · 4× Tesla T10 默频对比实测（v0.2.0.0 vs v0.2.1）

> **实测平台说明**：以下实测成绩均采集于 **X299 平台 PCIe 3.0 ×8、4× NVIDIA Tesla T10 16 GiB**（无 PCIe Switch、显存出厂默频 **6300 MHz**、默认 `FP8 KV`、100% 无损推理）。本项目**默认按显卡出厂默频运行，不包含也不启用任何 GPU 超频配置**。

| 实测指标 | `v0.2.0.0`（默频） | `v0.2.1`（默频） | 相对提升 |
| --- | ---: | ---: | ---: |
| **Qwen4-35B-A3B NVFP4 预填充（4K / 16K / 32K / 131K）** | 4,260–4,506 tok/s | **7,881 / 8,329 / 8,386 / 7,639 tok/s** | **+70%～+97%**（`4K/2K = 1.018×`） |
| **Qwen4-35B-A3B FP8 预填充（4K / 16K / 32K / 131K）** | 4,085–4,283 tok/s | **7,279 / 7,728 / 7,795 / 7,459 tok/s** | **+70%～+91%**（`4K/2K = 1.046×`） |
| **可选 V5 SSD 开启 vs 关闭 TTFT 偏差（4K–131K）** | 未支持 | **`-3.98%` ～ `+1.78%`**（131K Decode `106.3 tok/s`） | **零首字税 / 解码零卡顿** |
| **Qwen4 NVFP4 无投机解码（C=1 / C=4）** | 112.5 / 299–314 tok/s | **103–108（FP8 KV） / 309–317 tok/s** | **长文平直 / C=4 +1%～+6%** |
| **Qwen4 DFlash2-7 `@131K` 预填充 / 单轮 ITL** | ~4,300 tok/s / 20.1–21.4 ms | **7,926 tok/s / 20.79 ms** | **131K 预填充近翻倍** |
| **1M 上下文冷启 TTFT（可选 V5 SSD 缓存）** | 177.01 s（重算） | **17.85 s**（`56,481 tok/s`, **24/24 Needle**） | **快 8.4×～9.9×** |
| **Muse-Glimmer 131K TTFT（可选 V5 SSD 缓存）** | 未支持 | **3.03 s**（原 86.28 s） | **快 28.5×** |
| **单请求图像 / 视频能力** | 固定 8 图 / 无视频 | **1–128 图（默认 64/32）+ 原生视频** | **O(1) 增量 2.0 MiB** |

<sub>全档位 `512→131K` 实测、833/833 核零溢出、534/534 Rust 单测、`tier0_gate` 11/11、24/24 Needle 6 档冷重启与 PCIe RX/TX 空载 P8 实测见 [v0.2.1 验收记录](docs/validation/v0.2.1.md)。</sub>

<a id="start"></a>
## 快速开始

> **环境要求**：Linux x86_64、支持 CUDA 13.2 的 NVIDIA 驱动、Docker BuildKit、NVIDIA Container Toolkit。

<a id="rt"></a>
### 路线 A：VLLM-SM75-RT `v0.2.1`（推荐）

```bash
# 1. 构建 VLLM-SM75-RT Standard (~1.26 GB) 与 Ultra (~4.30 GB)
docker build -f rt/docker/Dockerfile.rt-standard -t vllm-sm75-rt:v0.2.1-standard .
docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.1-standard \
  -t vllm-sm75-rt:v0.2.1-ultra .

# 2. 启动 Ultra 工作台（默认开启 Tier-2 CPU KV 卸载；如需可选 L3 V5 SSD 缓存，额外挂载 /var/cache/sm75-ssd）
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

浏览器打开 `http://<服务器IP>:1615` 即可使用（如需跨重启持久化百万上下文，可额外挂载 `-v /srv/sm75-ssd:/var/cache/sm75-ssd:rw` 并在高级配置中填写 `/var/cache/sm75-ssd` 启用可选 L3 V5 SSD 缓存）；8 卡环境可直接运行一键验收脚本：

```bash
bash rt/scripts/verify_8gpu_sm75_rt.sh --image vllm-sm75-rt:v0.2.1-standard --models /srv/models/modelscope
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
## 核心特性（v0.2.1 相对 v0.2.0.0）

| 模块 | 最终提升与新增能力 |
| --- | --- |
| **SM75 全长度平直无损预填充** | 融合 FP8/NVFP4 2-CTA FP32 MoE、Chunk-12K 自动调优、GDN 2-CTA、CE-DMA Q-AllGather、本地 `index_qk_proj`（消 40 次 AllGather）、96 MiB 单次 Dense 与 Direct BQ=4 稀疏核，X299 PCIe 3.0 ×8 4×T10 默频 4K–131K 平直无损提速 **+70%～+97%**（NVFP4 `7,639–8,386` / FP8 `7,279–7,795 tok/s`，消除 4K 与 64K 断崖；PIX Switch 宿主机自动冲破 **11K+ tok/s**） |
| **零首字税可选 V5 SSD 与 Muse** | 默认开启 Tier-2 CPU KV 卸载（16 GiB），L3 V5 `O_DIRECT` SSD 缓存默认关闭按需启用；启用后首字后异步导出 + 无锁索引快照实现 4K–131K 首次 TTFT 偏差 **`≤ 1.78%`**、冷启 `4K→1M` **24/24 Needle**（1M **`17.85 s`** 快 **8.4×～9.9×**、Muse 131K **28.5×**）；原生支持 `Muse-Glimmer-1.5-30B`（2.51M KV、按需视觉 + 2 GiB 图像缓存 `2.0×`） |
| **原生视频与可配多图** | 补齐 Qwen4 / Qwen3.8 原生视频理解（三协议 + 工作台抽帧 + 离线 `ffmpeg 6.1.1`，O(1) 增量 `2.0 MiB`）；解除 8 图上限，按显存自动推荐无 OOM 默认值并支持自定义 **1–128 图** / **0–8 视频 / 4–128 帧** |
| **默认 FP8 KV 与工作台升级** | 全运行配置默认统一 **`FP8 KV`**（`NVFP4` 保留可选项）且 SSD 默认关闭；配置卡默认折叠 + 卡片内一键切换；修复 GPU 监控 **PCIe RX / TX 实时吞吐**（P8 空载零唤醒）；修复 BenchLocal 跨版本 `ECONNRESET` 断连与清晰提示 |

<a id="docs"></a>
## 文档导航

| 主题 | 文档 |
| --- | --- |
| VLLM-SM75-RT `v0.2.1` | [v0.2.1 发布说明](docs/releases/v0.2.1.zh-CN.md) · [构建指南](rt/docker/README.md) · [验收记录](docs/validation/v0.2.1.md) · [发布清单 JSON](docs/releases/v0.2.1-manifest.json) · [8 卡验收脚本](rt/scripts/verify_8gpu_sm75_rt.sh) |
| VLLM-SM75-RT `v0.2.0.0` | [v0.2.0.0 发布说明](docs/releases/v0.2.0.0.zh-CN.md) · [验收记录](docs/validation/v0.2.0.0.md) |
| Python `v0.1.8` | [v0.1.8 发布说明](docs/releases/v0.1.8.zh-CN.md) · [构建指南](docker/v0.1.8/README.md) · [验收记录](docs/validation/v0.1.8.md) |
| 历史与许可 | [v0.1.7 发布说明](docs/releases/v0.1.7.zh-CN.md) · [配置速查与升级](docs/configuration-v0.1.7.md) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="acknowledgements"></a>
## 特别致谢

- 特别感谢 **[`ztxz16/fastllm#797`](https://github.com/ztxz16/fastllm/pull/797)** 对 SM75 Prefill 大幅提速的关键优化启发，助力 `VLLM-SM75-RT v0.2.1` 在坚持 100% 无损精度与默认出厂频率的前提下实现全长度平直预填充性能跨越式提升。

<a id="community"></a>
## 交流与许可

- **QQ 交流群**：`878924874`（SM75 部署答疑、模型参数与版本反馈）
- **问题与贡献**：[GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **开源许可**：[Apache-2.0](LICENSE)，第三方组件与补丁来源见 [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md)。
