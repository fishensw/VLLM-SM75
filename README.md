<h1 align="center">VLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing 显卡的 vLLM 推理引擎</b><br>在 Tesla T10、T4 和 RTX 2080 Ti 等 SM75 显卡上运行 Qwen4 和 Qwen3.8。</p>
<p align="center">
  <a href="docs/releases/v0.1.7.zh-CN.md"><img alt="v0.1.7" src="https://img.shields.io/badge/version-v0.1.7-217346?style=flat-square"></a>
  <img alt="vLLM 0.35.0" src="https://img.shields.io/badge/vLLM-0.35.0-0969da?style=flat-square">
  <img alt="FlashInfer 0.7.6.post1" src="https://img.shields.io/badge/FlashInfer-0.7.6.post1-c26700?style=flat-square">
  <img alt="CUDA 13.2.1" src="https://img.shields.io/badge/CUDA-13.2.1-46742a?style=flat-square">
  <img alt="SM75" src="https://img.shields.io/badge/NVIDIA-SM75-527812?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555?style=flat-square"></a>
  <img alt="QQ 交流群 878924874" src="https://img.shields.io/badge/QQ-878924874-15749a?style=flat-square">
</p>
<p align="center"><a href="README.en.md"><b>English</b></a> · <a href="#changes"><b>更新</b></a> · <a href="#start"><b>快速上手</b></a> · <a href="#profiles"><b>选配置</b></a> · <a href="#results"><b>四卡实测</b></a> · <a href="#editions"><b>版本对比</b></a> · <a href="#build"><b>构建</b></a> · <a href="#docs"><b>文档</b></a></p>

**只需 OpenAI 兼容 API，选 [Standard](#standard)。需要管理模型、对话和工具工作区，选 [Ultra](#ultra)。**

| **418,560 tokens** | **2,912 tok/s** | **58.55 ms** | **188.31 tok/s** |
| :---: | :---: | :---: | :---: |
| 四路测试每路参考容量 | 四路冷预填充总速度 | 冷请求平均流式间隔 | 复用前缀后四路总输出 |

4 × Tesla T10 16 GiB，Qwen4-35B-A3B，NVFP4 权重与主 KV，DFlash2-7。每路输入 64K、生成 512 tokens。容量按实际 KV 池计算。[查看测试条件](#results)

<a id="changes"></a>
## v0.1.7 相比 v0.1.6 的更新

- **推理引擎**　Standard 和 Ultra 同步升级 vLLM（0.30.0 → 0.35.0）、FlashInfer（0.6.18 → 0.7.6.post1）和 CUDA（12.9 → 13.2.1）。
- **Qwen4 适配**　新增 Qwen4-35B-A3B 的 FP8 和 NVFP4 权重支持，适配原生工具调用与思考解析。推测解码可选 DFlash2-7 或 MTP4。
- **长上下文与前缀复用**　Qwen4 使用 NVFP4 权重和 DFlash2-7 时可启用 NVFP4 KV。Qwen4 原生支持 1M 上下文，自动模式按可用显存和并发数分配 KV 空间。FlashQLA 共享前缀检查点可复用多轮对话的计算结果，支持 GDS 和 Leaf-Last 淘汰策略。
- **Ultra 工作台**　DeepSeek Harness（DSH）从 `0.1.7-alpha.2` 升至构建时的最新版 [`0.2.2-rc.5`](https://github.com/deepseek-ai/deepseek-harness/releases/tag/dsh-v0.2.2-rc.5)，Node.js 从 `22.23.2` 升至 `24.24.0`。提供“长上下文”和“多并发”快捷配置，可在界面中按需调整并发数和上下文长度。

<a id="start"></a>
## 快速上手

以下示例用于四卡新装。请准备 Linux x86_64、兼容 CUDA 13.2 的 NVIDIA 驱动、Docker BuildKit、NVIDIA Container Toolkit、Python 3.10+ 和 OpenSSL。已有部署请先看[升级与回退](docs/configuration-v0.1.7.md#upgrade)。

从仓库根目录执行。将 `MODEL_CACHE` 改为包含 `hub/models/` 的 ModelScope 缓存目录，按[模型清单](docs/configuration-v0.1.7.md#models)准备权重。任选一个版本，已有对应镜像可跳过拉取和构建。

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="standard"></a>
### Standard · 启动推理 API

启动脚本采用 4 seq 快捷配置，默认加载 `RadixArk/Qwen4-35B-A3B-NVFP4` 和 `RadixArk/Qwen4-35B-A3B-Dflash2`。

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
bash docker/v0.1.7/run.sh standard
```

首次加载和编译完成后，确认服务状态和本次启动的上下文长度。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

<a id="ultra"></a>
### Ultra · 打开本地工作台

Ultra 需要[兼容的工作台基础镜像](docker/v0.1.7/README.md#ultra)。将 `PSTATE_NVAPI_LIB` 改为宿主机的 NVIDIA 电源管理库路径。

```bash
python3 docker/v0.1.7/build.py ultra
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.7/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

打开[本机工作台](http://127.0.0.1:1615/)，用最后一条命令显示的令牌登录。在“运行配置”中选卡，检查参数后点击“应用并重启”。

<a id="profiles"></a>
## 四张配置卡怎么选

| 模型 | 场景 | 默认并发（seq） | 默认权重 | 默认主 KV |
| --- | --- | ---: | --- | --- |
| Qwen4-35B-A3B | 长上下文 | 1 | NVFP4 | NVFP4 |
| Qwen4-35B-A3B | 多并发 | 4 | FP8 | FP8 |
| Qwen3.8-27B | 长上下文 | 1 | NVFP4 | FP8 |
| Qwen3.8-27B | 多并发 | 2 | FP8 | FP8 |

**按需调整**　4 seq 是 Qwen4 多并发卡的默认值。在 Ultra 的“运行配置 → 我的配置”中，可以按需调整“最大并发请求”和“最大上下文长度”。

- **Qwen4-35B-A3B**　选择 NVFP4 权重、DFlash2-7 和“自动”主 KV。以 4 × T10、4 seq 为例，按启动时 KV 池估算，容量优先时每路约 **436,480 tokens**，流式优先时约 **418,560 tokens**。
- **Qwen3.8-27B**　新增 NVFP4 权重和 DSpark-7，推测解码也可选 DFlash2-7 或 MTP3。搭配 FP8 权重和 DSpark-7 时，建议从 **196,608 tokens** 起步，再按可用显存和并发需求调整。

DCP、显存比例、CPU KV 和 LMCache 可在高级设置中调整。[查看界面配置步骤](docs/configuration-v0.1.7.md#editor)

<a id="results"></a>
## 4 × T10 实测 · FP8 KV 与 NVFP4 KV

v0.1.7 发布前在 4 × Tesla T10 16 GiB 上测试。固定 Qwen4-35B-A3B NVFP4 权重、DFlash2-7、TP4 / DCP2 和 5376 批预算，仅切换主 KV。四路同时请求，每路生成 512 tokens。

| 每路输入 | 主 KV | 每路参考容量（tokens） | 冷预填充（tok/s） | 冷请求总耗时（s） | 复用前缀总输出（tok/s） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | FP8 | 230,400 | 3,412.48 | 48.33 | 213.56 |
| 32K | NVFP4 | 418,560 | 3,361.64 | 49.31 | 206.86 |
| 64K | FP8 | 230,400 | 2,937.74 | 99.95 | 182.27 |
| 64K | NVFP4 | 418,560 | 2,911.85 | 100.37 | 188.31 |

这组测试中，NVFP4 KV 的每路参考容量比 FP8 KV 高 **81.7%**。四路各输入 64K 时，整组冷请求多用 **0.42 秒**。容量根据启动时的 KV 块池计算，并通过模型 API 核对。每组测一次，实发最长为每路 64K。

预填充和输出均为四路合计。复用前缀的输出速度从首个回复开始计时。[查看端到端速度、首字时间与容量计算](docs/validation/v0.1.7.md) · [原始数据 CSV](docs/validation/v0.1.7/kv-four.csv)

<a id="editions"></a>
## Standard 与 Ultra 怎么选

| 功能 | Standard | Ultra |
| --- | --- | --- |
| OpenAI 兼容 API | 支持 | 支持 |
| 模型、解码与缓存 | 命令行参数 | 工作台配置卡与高级设置 |
| 对话与工具工作区 | 接入外部客户端 | 内置快速会话和 DSH |
| 性能监控 | 引擎指标 | 顶栏速度、缓存命中、BenchLocal |
| 构建起点 | 官方 vLLM 0.35.0 镜像 | 已集成工作台的兼容基础镜像 |

<a id="build"></a>
## 从源码构建

仓库提供构建配方，模型权重和基础镜像需单独准备。运行[快速上手](#start)对应的构建命令后，可在不加载模型的情况下核对版本和 SM75 扩展。下例验证 Standard，验证 Ultra 时将镜像标签改为 `v0.1.7-ultra`，最后的版本参数改为 `ultra`。

```bash
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7 \
  -B /opt/sm75-release/release.py standard --verify
```

[构建指南](docker/v0.1.7/README.md) · [构建清单](docs/releases/v0.1.7-manifest.json) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md)

<a id="docs"></a>
## 文档导航

| 想了解 | 从这里开始 |
| --- | --- |
| 本版更新与升级 | [v0.1.7 发布说明](docs/releases/v0.1.7.zh-CN.md) · [升级与回退](docs/configuration-v0.1.7.md#upgrade) |
| 权重、并发和显存 | [配置速查](docs/configuration-v0.1.7.md) · [上下文与批预算](docs/configuration-v0.1.7.md#capacity) |
| 四卡性能与验证范围 | [验收记录](docs/validation/v0.1.7.md) · [工作台指标](docs/configuration-v0.1.7.md#metrics) |
| 内核与缓存实现 | [NVFP4 与前缀复用](docs/architecture-v0.1.7.md) · [推理基础层](docker/vllm-main-sm75/README.md) |
