<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing（SM75）显卡的 vLLM 推理引擎与本地工作台</b><br>在 4 卡 / 8 卡 Tesla T10、T4、RTX 2080 Ti 等 SM75 显卡上运行 Qwen4 与 Qwen3.8。</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta"><img alt="pre-release v0.1.8-beta" src="https://img.shields.io/badge/pre--release-v0.1.8--beta-d97706?style=flat-square"></a>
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
  <a href="#changes"><b>v0.1.8-beta 更新</b></a> ·
  <a href="#docs"><b>文档</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases"><b>下载发布版</b></a>
</p>

<a id="tldr"></a>
## 摘要

**vLLM-SM75** 基于官方 `vllm/vllm-openai:v0.35.0`，为 NVIDIA Turing（SM75）补齐 6 个原生 `sm_75` CUDA 扩展、TP4 / TP8 自适应并行、NVFP4 KV、Humming FP8 Dense+MoE 统一加速、融合 MoE `token_alpha` 范数校准与独立本地工作台。

**当前预发布：[v0.1.8-beta](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8-beta)**（`vllm-sm75:v0.1.8-beta` / `vllm-sm75:v0.1.8-ultra-beta`） · **稳定版：[v0.1.7](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7)**

| **2.38×** | **223.6 tok/s** | **TP8 + DCP=4** | **0 额外开销** |
| :---: | :---: | :---: | :---: |
| `GDN_TC` 4096-tok 预填充<br>1.012 ms vs 2.413 ms（v0.35 原生检查点） | 4×T10 真 4 并发无投机总输出<br>Qwen4 NVFP4 + NVFP4 KV（2.21M 池） | 原生 8 卡满宽 QSA + Direct DCP=4<br>工作台自动探测与参数联动 | `sm75_topk_softmax` 单核融合<br>动态 `top-k` + `token_alpha` 范数校准 |

- **引擎基座与 6 个 `sm_75` 扩展**：vLLM `0.35.0` + FlashInfer `0.7.6.post1` + CUDA `13.2.1`，含 `GDN_TC`、`QSA FP8/NVFP4 WMMA`、`Direct DCP`、`QSA Indexer FP16 融合打分`（1.49×，99.97% Top-128 召回）、`Humming FP8 Dense+MoE` 与 `sm75_topk_softmax`。
- **主力模型与自由组合**：**Qwen4-35B-A3B**（FP8 / NVFP4 权重 × 关闭 / MTP4 / DFlash2 任意草稿数 × FP8 / NVFP4 主 KV 全部自由组合，支持 `top-k` 4/6/8/12/16 动态切换与 1M 原生上下文）与 **Qwen3.8-27B**（FP8 / NVFP4，DFlash2-7 / DSpark-7 / MTP3）。
- **4 卡与 8 卡原生适配**：统一配置入口 `VLLM_SM75_PROFILE=auto`；支持 Qwen4 `TP4+DCP2` / `TP8+DCP4` 与 Qwen3.8 `TP4+DCP1` / `TP8+DCP1`，8 卡自动切 `NCCL_P2P_LEVEL=SYS` 与 FlashInfer PCIe-IPC 并拦截 `PIX` / `EP=8`。
- **工作台（Ultra）**：DeepSeek Harness `0.2.2-rc.5`、Node.js `24.24.0`，原生 `/metrics` 实时监控、4×2 自适应 8 卡网格、电源管理与自包含 BenchLocal 沙箱运行时。

<a id="editions"></a>
## 选哪个版本

**只要 OpenAI API，选 [Standard](#standard)；需要浏览器管理模型、切换配置、对话和工作台，选 [Ultra](#ultra)。**

| 项目 | Standard（`vllm-sm75:v0.1.8-beta`） | Ultra（`vllm-sm75:v0.1.8-ultra-beta`） |
| --- | --- | --- |
| 推理核心与性能 | 相同（vLLM 0.35.0 + 6 个 SM75 扩展） | 相同（直接基于 Standard 构建） |
| 默认端口 | `8000`（OpenAI API） | `1615`（Web 工作台）+ `8000`（OpenAI API） |
| 模型与并行管理 | `VLLM_SM75_PROFILE=auto` / CLI | 4 张场景卡 + 自动识别 4/8 卡 + 动态 `top-k` |
| 对话与 Agent 工具 | 接外部客户端 | 内置快速会话 + DeepSeek Harness（`0.2.2-rc.5`） |
| 监控、电源与测评 | 引擎 `/metrics` | 原生 `/metrics` 趋势、CPU KV 诊断、4/8 卡监控、`pstated`、自包含 BenchLocal |
| 本地实测镜像体积 | 25.9 GB | 28.4 GB |

<a id="results"></a>
## 4× Tesla T10 实测数据

### 1. 核心算子回归（`v0.1.8-beta`）

| 算子 / 核函数 | 正确性 / 精度 | 实测性能 |
| --- | --- | --- |
| `GDN_TC` v0.35 共享前缀检查点 | `out=1.91e-6`，FP32/FP16 检查点对齐 | 4096-tok Prefill `1.012 ms` vs `2.413 ms`（**2.38×**） |
| `QSA Indexer` FP16 融合打分 | Top-128 召回率 **99.97%** | `256×4096` 块 `0.215 ms` vs `0.319 ms`（**1.49×**），TP8 8 分片并行 |
| `sm75_topk_softmax` 融合 `token_alpha` | 权重误差 `1.5e-8`，零 Host 同步 | 单 Launch，支持 `k=4/6/8/12/16` 与 `alpha_max` 防溢出 |
| 4 卡真机 `Direct DCP=4` | `T=1/8/32` 相对 FP32 参考 `<1e-4` | `world=4, heads_per_rank=2, dim=256`，`T=8` **`46.3 µs`** |

### 2. Qwen4-35B-A3B-NVFP4 + NVFP4 KV 端到端实测（4×T10 16 GiB）

测试配置：TP4 / DCP2、NVFP4 主 KV、无投机、总 KV 池 **2,209,484 tokens**（真 4 并发每路独立 **551,808 tokens**）。

| 提示词长度 | `seq=1` TTFT / Prefill / Decode | `seq=4` TTFT / 聚合 Prefill / 4 路总 Decode |
| ---: | --- | --- |
| 1024 | 294.5 ms / 3,477.2 / 78.8 tok/s | 952.2 ms / 3,485.3 / **223.6 tok/s** |
| 2048 | 547.7 ms / 3,739.4 / 78.4 tok/s | 1,829.1 ms / 3,637.5 / **208.2 tok/s** |
| 4096 | 1,345.0 ms / 3,045.3 / 78.2 tok/s | 4,709.5 ms / 3,349.3 / **213.2 tok/s** |
| 8192 | 2,440.4 ms / 3,356.9 / 78.1 tok/s | 9,280.2 ms / 3,316.7 / **168.6 tok/s** |
| 16384 | 5,338.4 ms / 3,069.1 / 77.5 tok/s | 19,218.6 ms / 3,230.0 / **190.7 tok/s** |

<sub>FP8 KV vs NVFP4 KV 32K/64K 投机对照见 [v0.1.7 验收记录](docs/validation/v0.1.7.md) 与 [kv-four.csv](docs/validation/v0.1.7/kv-four.csv)；`v0.1.8-beta` 全量门禁与 8 卡实机待测项见 [v0.1.8-beta 验收记录](docs/validation/v0.1.8-beta.md)。</sub>

<a id="profiles"></a>
## 支持模型与内置配置卡

Ultra「运行配置」内置 4 张可编辑场景卡，自动检测宿主机 4 卡 / 8 卡并联动 TP、DCP、批预算、GPU 绑定与 `pstated`；Qwen4 放开权重 × 投机 × 主 KV 全部自由组合，并支持 MoE 激活专家数 `top-k` 与 `token_alpha` 自动联动。

| 模型 | 内置场景卡 | 默认并发 | 4 卡（TP4） | 8 卡（TP8 自动联动） | 投机与主 KV |
| --- | --- | ---: | --- | --- | --- |
| **Qwen4-35B-A3B** | 长上下文 | 1 | TP4 / DCP2 / 批预算 5120 | TP8 / **DCP4** / 批预算 9216 | NVFP4 / FP8 KV 自由组合 · DFlash2 / MTP4 / 关 |
| **Qwen4-35B-A3B** | 多并发 | 4 | TP4 / DCP2 / 批预算 5376 | TP8 / **DCP4** / 批预算 10240 | NVFP4 / FP8 KV 自由组合 · `top-k` 4/6/8/12/16 |
| **Qwen3.8-27B** | 长上下文 | 1 | TP4 / DCP1 / 批预算 5120 | TP8 / DCP1 / 批预算 8192 | FP8 KV · DFlash2-7 / DSpark-7 / MTP3 / 关 |
| **Qwen3.8-27B** | 多并发 | 2 | TP4 / DCP1 / 批预算 5120 | TP8 / DCP1 / 批预算 8192 | FP8 KV · DFlash2-7 / DSpark-7 / MTP3 / 关 |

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
### 路线 A：Ultra（Web 管理 + 聊天 + DSH + 自包含 BenchLocal）

```bash
# 1. 拉取官方基座，构建 v0.1.7 基座 -> v0.1.8-beta Standard -> Ultra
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
>   --build-arg NODE_BASE_URL=https://mirrors.tuna.tsinghua.edu.cn/nodejs-release \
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
# 离线结构校验（Ultra 将标签与参数改为 v0.1.8-ultra-beta 和 ultra）
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.8-beta \
  -B /opt/sm75-release/release_v018.py standard --verify

# 单卡 GPU 核函数回归（GDN_TC / QSA WMMA / FP16 Indexer / sm75_topk_softmax）
docker run --rm --gpus device=0 --entrypoint python3 vllm-sm75:v0.1.8-beta \
  /opt/sm75-release/test_v018_kernels.py
```

<a id="changes"></a>
## v0.1.8-beta 相对 v0.1.7 的主要变更

| 模块 | 变更内容 |
| --- | --- |
| **统一配置与核心算子** | 新增 `VLLM_SM75_PROFILE=auto` 与零告警注册；集成 `GDN_TC`（2.38× Prefill）、`QSA Indexer FP16` 融合打分（1.49×）与 `Humming FP8 Dense+MoE` 统一加速 |
| **Qwen4 自由组合与并发修复** | 解锁权重 × 投机 × FP8/NVFP4 主 KV 全部组合；修复高并发回滚导致的假并发与 4K–16K Prefill 凹坑 |
| **8 卡 TP8 + DCP=4** | 解除引擎全部 TP4/DCP2 硬编码，支持 Qwen4 `TP8+DCP4`（Direct DCP4 + 8 分片 Indexer）与 Qwen3.8 `TP8+DCP1`；工作台自动识别卡数并拦截 `PIX`/`EP=8` |
| **MoE 动态 `top-k`** | 新增单 Launch `sm75_topk_softmax.so` 融合 `token_alpha` 范数校准，工作台强关联只读联动（`k=4/6` 提速、`k=12/16` 提质） |
| **Ultra 监控与 BenchLocal** | 顶栏与趋势图改用 vLLM 原生 `/metrics` 与 CPU KV 诊断；单镜像内置 Go/Rust/Chrome/agent-browser/Hermes 沙箱运行时 |

<a id="docs"></a>
## 文档导航

| 主题 | 文档 |
| --- | --- |
| v0.1.8-beta 预发布 | [v0.1.8-beta 发布说明](docs/releases/v0.1.8-beta.zh-CN.md) · [构建指南](docker/v0.1.8/README.md) · [验收记录](docs/validation/v0.1.8-beta.md) · [发布清单 JSON](docs/releases/v0.1.8-beta-manifest.json) |
| v0.1.7 正式版 | [v0.1.7 发布说明](docs/releases/v0.1.7.zh-CN.md) · [构建指南](docker/v0.1.7/README.md) · [验收记录](docs/validation/v0.1.7.md) · [原始数据 CSV](docs/validation/v0.1.7/kv-four.csv) |
| 配置与显存 | [配置速查与模型路径](docs/configuration-v0.1.7.md) · [升级与回退](docs/configuration-v0.1.7.md#upgrade) · [NVFP4 与前缀复用架构](docs/architecture-v0.1.7.md) |
| 基础层与许可 | [推理基础层](docker/vllm-main-sm75/README.md) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## 交流与许可

- **QQ 交流群**：`878924874`（SM75 部署答疑、模型参数与版本反馈）
- **问题与贡献**：[GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **开源许可**：[Apache-2.0](LICENSE)，第三方组件与补丁来源见 [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md)。
