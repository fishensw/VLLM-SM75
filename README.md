<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing（SM75）显卡的 vLLM 推理引擎与本地工作台</b><br>在 4 卡 / 8 卡 Tesla T10、T4、RTX 2080 Ti 等 SM75 显卡上运行 Qwen4 与 Qwen3.8。</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><img alt="release v0.1.8" src="https://img.shields.io/badge/release-v0.1.8-2ea44f?style=flat-square"></a>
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
  <a href="#changes"><b>v0.1.8 更新</b></a> ·
  <a href="#docs"><b>文档</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8"><b>下载发布版</b></a>
</p>

<a id="tldr"></a>
## 摘要

**vLLM-SM75** 基于官方 `vllm/vllm-openai:v0.35.0`，面向 NVIDIA Turing（SM75）提供原生多卡加速、NVFP4 KV、多投机解码自由组合、4/8 卡自适应与独立本地工作台。

**Python 正式版：[v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)** · `vllm-sm75:v0.1.8`（Standard） / `vllm-sm75:v0.1.8-ultra`（Ultra）

| **4,632 tok/s** | **-32.3%** | **106 s** | **TP4+EP4 / TP8+DCP4** |
| :---: | :---: | :---: | :---: |
| 4×T10 Qwen4 预填充峰值<br>较上版提升 +37%～+55% | 四并发 DFlash2 单步耗时<br>无投机四路输出 +8.8% | 4 卡 Qwen4 冷启动<br>开箱自动启用最优配置 | 4/8 卡自动自适应<br>全推理方式自动最大上下文 |

- **引擎加速**：vLLM `0.35.0` + FlashInfer `0.7.6.post1` + CUDA `13.2.1`，预填充提速 **+37%～+55%**，Qwen3.8 4K 预填充提速 **2.38×**。
- **模型与自由组合**：**Qwen4-35B-A3B** 放开权重（FP8 / NVFP4）× 投机（关 / MTP4 / DFlash2）× 主 KV（FP8 / NVFP4）全部组合与 `top-k` 调节；**Qwen3.8-27B** 支持 FP8 / NVFP4 与 DFlash2 / DSpark / MTP3。
- **两个版本**：Standard 提供 OpenAI API；Ultra 基于 Standard 构建，增加 Web 管理、快速会话、DSH 工作台与 BenchLocal。
- **生产长稳**：消除长请求 300 秒断连与浏览器内存溢出，支持严格网段白名单下的容器健康检查，空载 15 秒全卡自动回落 P8（`9.5–12 W`）。

<a id="editions"></a>
## 选哪个版本

**只要 OpenAI API，选 [Standard](#standard)；需要浏览器管理模型、切换配置、对话和工作台，选 [Ultra](#ultra)。**

| 项目 | Standard（`vllm-sm75:v0.1.8`） | Ultra（`vllm-sm75:v0.1.8-ultra`） |
| --- | --- | --- |
| 推理核心与速度 | 相同（vLLM 0.35.0 + SM75 加速） | 相同（基于 Standard 直接构建） |
| 默认端口 | `8000`（OpenAI API） | `1615`（Web 工作台）+ `8000`（OpenAI API） |
| 配置管理 | CLI 参数 / 环境变量 | 4 张精简场景卡 + 个人模板 + 4/8 卡自动联动 |
| 对话与 Agent 工具 | 接外部客户端 | DSH 风格快速会话（8 图）+ DeepSeek Harness（`0.2.2-rc.5`） |
| 监控、电源与测评 | 引擎 `/metrics` | 实时吞吐趋势、GPU 电源管理、SQLite 测速历史、自包含 BenchLocal |
| 本地实测镜像体积 | 25.86 GB | 28.59 GB |

<a id="results"></a>
## 4× Tesla T10 实测

4× Tesla T10 16 GiB（单卡限功耗 125 W），TP4 / DCP2，Qwen4-35B-A3B 默认开启 EP4：

| 场景 | 预填充速度（tok/s） | 输出 / 单步表现 | 备注 |
| --- | ---: | --- | --- |
| **Qwen4 NVFP4 + DFlash2-7（4 路 41.8K）** | **4,605**（+37.7%） | 归一化单步 **46.57 ms**（-32.3%） | 冷启动 **106 s**，10.5K 单路 +55.4% |
| **Qwen4 NVFP4 无投机（4 路 41.8K）** | **4,598**（+37.0%） | 4 路总输出 **209–239 tok/s**（+8.8%） | 确定性基线纯提速 |
| **Qwen4 FP8 + DFlash2-7（EP4）** | **4,632**（峰值） | 4 路总输出最高 **362.5 tok/s** | 冷启动 135 s |
| **Qwen4 关闭投机 4 路（FP8 KV 自动最大）** | — | 自动分配 **312,192** × 4 路 | 总 KV 池 1,250,455 tokens，空载全卡 P8 |

<sub>完整实测与验收记录见 [v0.1.8 验收记录](docs/validation/v0.1.8.md)。</sub>

<a id="profiles"></a>
## 模型与内置配置卡

Ultra 内置 4 张精简场景卡，默认启用全部 SM75 优化与自动最大上下文，支持按硬件自动联动 4/8 卡最优配置，并支持个人模板管理。

| 模型 | 内置场景卡 | 默认并发 | 4 卡默认 | 8 卡自动联动 | 可选投机与 KV |
| --- | --- | ---: | --- | --- | --- |
| **Qwen4-35B-A3B** | 长上下文 | 1 | TP4 / EP4 / DCP2 | TP8 / DCP4 | DFlash2-7 / MTP4 / 关；FP8 / NVFP4 KV 自由组合 |
| **Qwen4-35B-A3B** | 多并发 | 4 | TP4 / EP4 / DCP2 | TP8 / DCP4 | 同上，支持 `top-k` 4/6/8/12/16 切换 |
| **Qwen3.8-27B** | 长上下文 | 1 | TP4 / DCP1 | TP8 / DCP1 | DFlash2-7 / DSpark-7 / MTP3 / 关；FP8 KV |
| **Qwen3.8-27B** | 多并发 | 2 | TP4 / DCP1 | TP8 / DCP1 | 同上 |

<sub>模型路径与自定义配置说明见 [配置速查](docs/configuration-v0.1.7.md#models)。</sub>

<a id="start"></a>
## 快速开始

> **环境要求**：Linux x86_64、支持 CUDA 13.2 的 NVIDIA 驱动、Docker BuildKit、NVIDIA Container Toolkit、Python 3.10+。老版本升级请先看 [升级与回退](docs/configuration-v0.1.7.md#upgrade)。

在仓库根目录设置模型缓存目录（含 `hub/models/`）和 API Key：

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="ultra"></a>
### 路线 A：Ultra（Web 管理 + 快速会话 + DSH 工作台）

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
python3 docker/v0.1.8/build.py ultra

export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.8/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

浏览器打开 `http://<服务器IP>:1615`，用令牌登录后在「运行配置」选卡点击「应用并重启」即可。

<a id="standard"></a>
### 路线 B：Standard（仅 OpenAI 推理 API）

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.8/build.py standard
bash docker/v0.1.8/run.sh standard
```

<a id="changes"></a>
## v0.1.8 相对 v0.1.7 的主要变更

| 模块 | 最终效果 |
| --- | --- |
| **推理性能** | 4×T10 上 Qwen4 预填充提速 **+37%～+55%**（最高 **4,632 tok/s**），DFlash2 四并发单步降 **32.3%**，无投机四并发输出 **+8.8%**，冷启动缩至 **106 s**；Qwen3.8 4K 预填充 **2.38×** |
| **自由组合与 4/8 卡** | Qwen4 权重 × 投机 × 主 KV 全部自由组合且全方式支持自动最大上下文；4 卡自动 EP4、8 卡原生 TP8 + DCP4、MoE `top-k` 无损切换 |
| **工作台体验** | 精简配置卡与个人模板管理、DSH 统一悬浮快速会话（8 图）、原生指标监控与 SQLite 测速历史、自包含 BenchLocal 评测环境 |
| **长稳与可靠性** | 消除长请求 300 秒断连与浏览器 OOM，支持严格白名单下的容器健康检查、放宽管理员账号规则与空闲全卡自动回落 P8 |

<a id="docs"></a>
## 文档导航

| 主题 | 文档 |
| --- | --- |
| 发布与升级 | [v0.1.8 发布说明](docs/releases/v0.1.8.zh-CN.md) · [发布清单 JSON](docs/releases/v0.1.8-manifest.json) · [升级与回退](docs/configuration-v0.1.7.md#upgrade) |
| 构建与验证 | [v0.1.8 构建指南](docker/v0.1.8/README.md) · [v0.1.8 验收记录](docs/validation/v0.1.8.md) · [v0.1.7 验收记录](docs/validation/v0.1.7.md) |
| 配置与显存 | [配置速查与模型路径](docs/configuration-v0.1.7.md) · [NVFP4 与前缀复用架构](docs/architecture-v0.1.7.md) |
| 基础层与许可 | [推理基础层](docker/vllm-main-sm75/README.md) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## 交流与许可

- **QQ 交流群**：`878924874`（SM75 部署答疑、模型参数与版本反馈）
- **问题与贡献**：[GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **开源许可**：[Apache-2.0](LICENSE)，第三方组件与补丁来源见 [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md)。
