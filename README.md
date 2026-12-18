<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing（SM75）显卡的 vLLM 推理引擎与本地工作台</b><br>在 4 卡 / 8 卡 Tesla T10、T4、RTX 2080 Ti 等 SM75 显卡上运行 Qwen4 与 Qwen3.8。</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta2"><img alt="pre-release v0.1.8-beta2" src="https://img.shields.io/badge/pre--release-v0.1.8--beta2-d97706?style=flat-square"></a>
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7"><img alt="stable v0.1.7" src="https://img.shields.io/badge/stable-v0.1.7-2ea44f?style=flat-square"></a>
  <img alt="vLLM 0.35.0" src="https://img.shields.io/badge/vLLM-0.35.0-0969da?style=flat-square">
  <img alt="FlashInfer 0.7.6.post1" src="https://img.shields.io/badge/FlashInfer-0.7.6.post1-c26700?style=flat-square">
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
  <a href="#profiles"><b>模型与配置</b></a> ·
  <a href="#start"><b>快速开始</b></a> ·
  <a href="#changes"><b>v0.1.8-beta2 更新</b></a> ·
  <a href="#docs"><b>文档</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases"><b>下载发布版</b></a>
</p>

<a id="tldr"></a>
## 摘要

**vLLM-SM75** 基于官方 `vllm/vllm-openai:v0.35.0`，为 NVIDIA Turing（SM75）补齐 6 个原生 `sm_75` CUDA 扩展、TP4/EP4 与 TP8/DCP4 自适应并行、NVFP4 KV、Humming FP8 Dense+MoE 统一加速、融合 MoE `token_alpha` 范数校准与独立本地工作台。

**当前预发布：[v0.1.8-beta2](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta2)**（`vllm-sm75:v0.1.8-beta2` / `vllm-sm75:v0.1.8-ultra-beta2`） · **稳定版：[v0.1.7](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7)**

| **4,632 tok/s** | **-13%～-36%** | **TP4+EP4 / TP8+DCP4** | **全方式自动最大上下文** |
| :---: | :---: | :---: | :---: |
| 4×T10 Qwen4 实测 Prefill 峰值<br>较 beta1 再涨 +17%～+55% | DFlash2 归一化单步耗时直降<br>WMMA Decode + Direct DCP + 分片采样 | 4 卡 Qwen4 默认开 EP4（冷启动 106 s）<br>8 卡自动切纯 TP8 + DCP=4 | 关闭 / MTP / DFlash2 / DSpark<br>统一默认 `--max-model-len -1` |

- **引擎基座与 6 项深度优化**：vLLM `0.35.0` + FlashInfer `0.7.6.post1` + CUDA `13.2.1`；在 `GDN_TC`、`QSA WMMA`、`Direct DCP`、`FP16 Indexer`、`Humming` 与 `sm75_topk_softmax` 基础上，新增 PCIe Ring 通信默认化、投机验证步 Direct DCP、Humming `w13` Stream-K、QSA WMMA Decode CUDA Graph、草稿本地 Argmax + 目标分片采样及 SM75 EP4 `indexed` 支持。
- **主力模型与自由组合**：**Qwen4-35B-A3B**（FP8 / NVFP4 权重 × 关闭 / MTP4 / DFlash2 × FP8 / NVFP4 主 KV 全部自由组合，均支持 `--max-model-len -1` 自动按显存适配与 `top-k` 4/6/8/12/16 动态切换）与 **Qwen3.8-27B**（FP8 / NVFP4，全线默认启用 `GDN_TC`）。
- **工作台（Ultra）**：DeepSeek Harness `0.2.2-rc.5`、Node.js `24.24.0`；极简 10 项核心配置卡 + 个人模板全生命周期 + SQLite 测速历史；DSH 统一快速会话卡片；原生 `/metrics` 分层裁剪与 4 项浏览器 OOM 根治；自包含 BenchLocal 沙箱运行时。

<a id="editions"></a>
## 选哪个版本

**只要 OpenAI API，选 [Standard](#standard)；需要浏览器管理模型、切换配置、对话和工作台，选 [Ultra](#ultra)。**

| 项目 | Standard（`vllm-sm75:v0.1.8-beta2`） | Ultra（`vllm-sm75:v0.1.8-ultra-beta2`） |
| --- | --- | --- |
| 推理核心与性能 | 相同（vLLM 0.35.0 + 6 个 SM75 扩展 + Opt 1–6） | 相同（两阶段可缓存构建，直接基于 Standard） |
| 默认端口 | `8000`（OpenAI API） | `1615`（Web 工作台）+ `8000`（OpenAI API） |
| 模型与并行管理 | `VLLM_SM75_PROFILE=auto` / CLI | 4 张精简场景卡 + 个人模板 CRUD + 4/8 卡自适应 + 动态 `top-k` |
| 对话与 Agent 工具 | 接外部客户端 | DSH 统一风格快速会话（支持粘贴/拖拽 8 图）+ DeepSeek Harness（`0.2.2-rc.5`） |
| 监控、电源与测评 | 引擎 `/metrics` | 原生 `/metrics` 分层裁剪看板、SQLite 测速历史、`pstated`、自包含 BenchLocal |
| 本地实测镜像体积 | 25.9 GB | 28.4 GB |

<a id="results"></a>
## 4× Tesla T10 实测数据

### 1. Qwen4-35B-A3B-NVFP4 + DFlash2-7（NVFP4 KV，TP4 + DCP=2）

| 配置组 | s1 10.5K Prefill | s1 41.8K Prefill | s4 41.8K Prefill | s1 单步 `ITL×acc` | s4 41.8K 单步 `ITL×acc` | 冷启动 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1.8-beta` 基线 | 2,709 tok/s | 3,222 tok/s | 3,345 tok/s | 24.57–25.09 ms | 68.81 ms | ~125 s |
| `v0.1.8-beta2` (EP1) | 4,109 (+51.7%) | 4,385 (+36.1%) | 4,466 (+33.5%) | **21.68–22.60 ms** | 52.04 ms (-24.4%) | 124 s |
| **`v0.1.8-beta2` (EP4 默认)** | **4,209 (+55.4%)** | **4,523 (+40.4%)** | **4,605 (+37.7%)** | **21.81–23.06 ms** | **46.57 ms (-32.3%)** | **106 s** |

### 2. 无投机确定性对照 & FP8 实测（4×T10 16 GiB）

| 场景 | Prefill 实测 | Decode 实测 | 说明 |
| --- | --- | --- | --- |
| **Qwen4-NVFP4 无投机（`acc=1.00`）** | `41.8K` 四路 **`4,598 tok/s`**（+37.0%） | 单路 `79.1` / 4 路总 **`209–239 tok/s`**（+8.8%） | Opt 1–6 纯确定性净提速 |
| **Qwen4-FP8 + DFlash2-7（EP4）** | `2.7K` **`4,632`** / `41.8K` 四路 **`4,473 tok/s`** | `41.8K` 四路峰值 **`362.5 tok/s`** | 冷启动 `135 s`（原 `165 s`） |
| **Qwen4-NVFP4 关闭投机 + `seqs=4` + FP8 KV** | 单卡可用 KV **6.11 GiB** | 自动适配 **`312,192`** tokens × `4.01x` | 总 KV 池 **1,250,455 tokens**，前缀命中 81.2% |

<sub>完整三轮 21 组实测对照、算子微基准与 8 卡待测项见 [v0.1.8-beta2 验收记录](docs/validation/v0.1.8-beta2.md)。</sub>

<a id="profiles"></a>
## 支持模型与内置配置卡

Ultra「运行配置」内置 4 张精简场景卡，主面板仅保留 10 项硬件/场景参数，所有 SM75 性能优化默认开启；切换 TP / 并发 / KV 自动联动最优批预算与长预填充阈值，全部推理方式默认 `--max-model-len -1` 自动按显存适配。

| 模型 | 内置场景卡 | 默认并发 | 4 卡（TP4） | 8 卡（TP8 自动联动） | 投机与主 KV |
| --- | --- | ---: | --- | --- | --- |
| **Qwen4-35B-A3B** | 长上下文 | 1 | TP4 / **EP4** / DCP2 / 批 5120 / 阈值 0 | TP8 / 纯 TP / **DCP4** / 批 10240 / 阈值 0 | 全方式 `-1` 自动最大 · NVFP4 权重自动优选 NVFP4 KV |
| **Qwen4-35B-A3B** | 多并发 | 4 | TP4 / **EP4** / DCP2 / 批 5120 / 阈值 1920 | TP8 / 纯 TP / **DCP4** / 批 9216 / 阈值 2560 | 全方式 `-1` 自动最大 · `top-k` 4/6/8/12/16 |
| **Qwen3.8-27B** | 长上下文 | 1 | TP4 / DCP1 / `GDN_TC` / 批 4096 / 阈值 0 | TP8 / DCP1 / `GDN_TC` / 批 8192 / 阈值 0 | FP8 KV · `-1` 自动最大 · DFlash2 / DSpark / MTP3 / 关 |
| **Qwen3.8-27B** | 多并发 | 2 | TP4 / DCP1 / `GDN_TC` / 批 4096 / 阈值 2048 | TP8 / DCP1 / `GDN_TC` / 批 8192 / 阈值 2048 | FP8 KV · `-1` 自动最大 · DFlash2 / DSpark / MTP3 / 关 |

<sub>详细模型目录与自定义配置说明见 [配置速查](docs/configuration-v0.1.7.md#models)。</sub>

<a id="start"></a>
## 快速开始

> **环境要求**：Linux x86_64、支持 CUDA 13.2 的 NVIDIA 驱动、Docker BuildKit、NVIDIA Container Toolkit、Python 3.10+。老版本升级请先看 [升级与回退](docs/configuration-v0.1.7.md#upgrade)。

在仓库根目录设置模型缓存目录（含 `hub/models/`）和 API Key：

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="ultra"></a>
### 路线 A：Ultra（Web 管理 + DSH 快速会话 + 自包含 BenchLocal）

```bash
# 1. 拉取官方基座，构建 v0.1.7 基座 -> v0.1.8-beta2 Standard -> Ultra
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
python3 docker/v0.1.8/build.py ultra

# 2. 启动 Ultra（8 卡加 SM75_TP=8 自动切换 --shm-size=64g 与 0..7 GPU）
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.8/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

浏览器打开 `http://<服务器IP>:1615`，用令牌登录后在「运行配置」选卡（8 卡机点击 `8 卡 · TP8`）并「应用并重启」即可。

> 国内网络构建 Ultra 可加镜像源加速（所有下载均做 SHA-256 校验）：
> ```bash
> python3 docker/v0.1.8/build.py ultra \
>   --build-arg NODE_BASE_URL=https://npmmirror.com/mirrors/node \
>   --build-arg NPM_REGISTRY=https://registry.npmmirror.com
> ```

<a id="standard"></a>
### 路线 B：Standard（仅 OpenAI 推理 API）

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard

# 4 卡启动（8 卡加 SM75_TP=8 自动切 TP8 / DCP4 / batch 10240 / shm 64g）
bash docker/v0.1.8/run.sh standard
```

验证服务：

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

<a id="build"></a>
### 离线门禁与真机核函数校验

```bash
# 离线结构校验（Ultra 将标签与参数改为 v0.1.8-ultra-beta2 和 ultra）
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.8-beta2 \
  -B /opt/sm75-release/release_v018.py standard --verify

# 单卡 GPU 核函数回归（GDN_TC / QSA WMMA / FP16 Indexer / sm75_topk_softmax）
docker run --rm --gpus device=0 --entrypoint python3 vllm-sm75:v0.1.8-beta2 \
  /opt/sm75-release/test_v018_kernels.py
```

<a id="changes"></a>
## v0.1.8-beta2 相对 v0.1.8-beta 的主要变更

| 模块 | 变更内容 |
| --- | --- |
| **引擎 6 项深度优化** | 关闭 PCIe 拥塞 `symm_hc`、Direct DCP2/4 进投机验证步、Humming `w13` 恢复 Stream-K、QSA WMMA 进 Decode CUDA Graph、草稿本地 Argmax + 目标分片采样、SM75 EP4 默认走 `indexed`；4×T10 Prefill 再涨 **+17%～+55%**，Decode 步长降 **10%～36%** |
| **运行中卡片修复与全方式自动上下文** | 修复 `server.mjs` `profile(id)` 优先返回旧运行快照导致关闭 DFlash2/改参不生效的 P0 Bug；全模型全投机方式开放 `--max-model-len -1` 自动最大上下文与 NVFP4 KV 优选 |
| **最优调度默认与卡片重构** | 全配置默认开启 SM75 优化（含 Qwen3.8 全线 `GDN_TC`）；按卡数/并发自动联动最优批预算与阈值（去除 `5376/1280` 负优化）；主卡片精简至 10 项核心参数，新增个人模板 CRUD 与 SQLite 测速历史 |
| **浏览器 OOM 根治与快速会话升级** | 根治 `setItem` 无限递归、`doc.body` 监听风暴与 Prometheus 体积膨胀（降 >90%）；快速会话 1:1 对齐 DSH 浮层卡片并支持 8 图粘贴/拖拽与灯箱预览；`Dockerfile.ultra` 升级为两阶段可缓存构建 |

<a id="docs"></a>
## 文档导航

| 主题 | 文档 |
| --- | --- |
| v0.1.8-beta2 预发布 | [v0.1.8-beta2 发布说明](docs/releases/v0.1.8-beta2.zh-CN.md) · [构建指南](docker/v0.1.8/README.md) · [验收记录](docs/validation/v0.1.8-beta2.md) · [发布清单 JSON](docs/releases/v0.1.8-beta2-manifest.json) |
| v0.1.8-beta 归档 | [v0.1.8-beta 发布说明](docs/releases/v0.1.8-beta.zh-CN.md) · [v0.1.8-beta 验收记录](docs/validation/v0.1.8-beta.md) |
| v0.1.7 正式版 | [v0.1.7 发布说明](docs/releases/v0.1.7.zh-CN.md) · [构建指南](docker/v0.1.7/README.md) · [验收记录](docs/validation/v0.1.7.md) · [原始数据 CSV](docs/validation/v0.1.7/kv-four.csv) |
| 配置与显存 | [配置速查与模型路径](docs/configuration-v0.1.7.md) · [升级与回退](docs/configuration-v0.1.7.md#upgrade) · [NVFP4 与前缀复用架构](docs/architecture-v0.1.7.md) |
| 基础层与许可 | [推理基础层](docker/vllm-main-sm75/README.md) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## 交流与许可

- **QQ 交流群**：`878924874`（SM75 部署答疑、模型参数与版本反馈）
- **问题与贡献**：[GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **开源许可**：[Apache-2.0](LICENSE)，第三方组件与补丁来源见 [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md)。
