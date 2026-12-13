<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing（SM75）显卡的 vLLM 推理引擎与本地工作台</b><br>在 Tesla T10、T4、RTX 2080 Ti 等 SM75 显卡上运行 Qwen4 与 Qwen3.8。</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7"><img alt="release v0.1.7" src="https://img.shields.io/badge/release-v0.1.7-2ea44f?style=flat-square"></a>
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
  <a href="#changes"><b>v0.1.7 更新</b></a> ·
  <a href="#docs"><b>文档</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7"><b>下载发布版</b></a>
</p>

<a id="tldr"></a>
## 摘要

**vLLM-SM75** 基于官方 `vllm/vllm-openai:v0.35.0`，为 NVIDIA Turing（SM75）补齐 FlashQLA-SM75 GDN、NVFP4 KV、DFlash2 / DSpark / MTP 投机解码和独立本地工作台。

**当前正式版：[v0.1.7](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.7)** · `vllm-sm75:v0.1.7`（Standard，25.9 GB） / `vllm-sm75:v0.1.7-ultra`（Ultra，27.0 GB，全源码独立构建）

| **418,560 tokens** | **2,912 tok/s** | **188.31 tok/s** | **58.55 ms** |
| :---: | :---: | :---: | :---: |
| 4 路每路 KV 容量<br>NVFP4 KV 比 FP8 +81.7% | 4 路 64K 冷预填充总速度<br>4× Tesla T10 16 GiB | 4 路复用前缀总输出<br>Qwen4-35B NVFP4 + DFlash2-7 | 64K 冷请求平均流式间隔<br>批预算 5376 · TP4 / DCP2 |

- **引擎基座**：vLLM `0.35.0` + FlashInfer `0.7.6.post1` + CUDA `13.2.1`，含 FlashQLA 共享前缀检查点、GDS 与 Leaf-Last 淘汰策略。
- **主力模型**：**Qwen4-35B-A3B**（FP8 / NVFP4，DFlash2-7 / MTP4，原生 1M 上下文，NVFP4 KV）与 **Qwen3.8-27B**（FP8 / NVFP4，DFlash2-7 / DSpark-7 / MTP3）。
- **独立构建**：Standard 基于官方 `vllm/vllm-openai:v0.35.0`；Ultra 直接基于 Standard 从源码构建，不依赖任何历史 beta 镜像。
- **控制与监控（Ultra）**：DeepSeek Harness `0.2.2-rc.5`、Node.js `24.24.0`、内置 `pstated` 常驻 P8 省电/休眠配置、1 秒实时峰值顶栏（纯整数 P/D）与 BenchLocal 按需评测。

<a id="editions"></a>
## 选哪个版本

**只要 OpenAI API，选 [Standard](#standard)；需要浏览器管理模型、切换配置、对话和工作台，选 [Ultra](#ultra)。**

| 项目 | Standard（`vllm-sm75:v0.1.7`） | Ultra（`vllm-sm75:v0.1.7-ultra`） |
| --- | --- | --- |
| 推理核心与性能 | 相同（vLLM 0.35.0 + SM75 扩展） | 相同（直接基于 Standard 构建） |
| 默认端口 | `8000`（OpenAI API） | `1615`（Web 工作台）+ `8000`（OpenAI API） |
| 模型与参数管理 | 环境变量 / CLI 参数 | 4 张场景快捷卡 + 自定义配置 + 高级参数 |
| 对话与 Agent 工具 | 接外部客户端 | 内置快速会话 + DeepSeek Harness（DSH `0.2.2-rc.5`） |
| 监控与电源 | 引擎指标 | 1 秒峰值顶栏、吞吐趋势、GPU PCIe 动态换算、`pstated` UI、BenchLocal |
| 本地镜像体积 | 25.9 GB | 27.0 GB |

<a id="results"></a>
## 4× Tesla T10 实测（FP8 KV vs NVFP4 KV）

测试环境：4× Tesla T10 16 GiB（单卡限功耗 125 W）、Qwen4-35B-A3B NVFP4 权重、DFlash2-7、TP4 / DCP2、显存比例 0.91、原生 CPU KV 16 GiB、批预算 5376。四路并发，每路生成 512 tokens，仅切换主 KV。

| 每路输入 | 主 KV | 每路参考容量（tokens） | 4 路冷预填充（tok/s） | 冷请求总耗时（s） | 复用前缀 4 路总输出（tok/s） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | FP8 | 230,400 | 3,412.48 | 48.33 | 213.56 |
| 32K | NVFP4 | **418,560** | 3,361.64 | 49.31 | 206.86 |
| 64K | FP8 | 230,400 | 2,937.74 | 99.95 | 182.27 |
| 64K | NVFP4 | **418,560** | 2,911.85 | 100.37 | **188.31** |

<sub>同权重下 NVFP4 KV 每路容量比 FP8 KV 多 **81.7%**，四路 64K 冷请求总耗时仅增加 **0.42 s**；批预算调为 4096 时每路参考容量可达 **436,480 tokens**。每组实测一次，容量由启动时 KV 块池核算并与 API 核对。完整 20 组数据与首字时间见 [v0.1.7 验收记录](docs/validation/v0.1.7.md) 与 [kv-four.csv](docs/validation/v0.1.7/kv-four.csv)。</sub>

<a id="profiles"></a>
## 支持模型与四张内置配置卡

Ultra“运行配置”内置 4 张场景卡，均支持在界面直接切换 `1 / 2 / 4` 或手动输入并发数，并按可用显存自动规划上下文；DCP、显存比例、CPU KV、LMCache 与 `pstated` 参数在高级设置中修改。

| 模型 | 内置场景卡 | 默认并发 | 默认权重 | 默认主 KV | 可选投机解码 | 4×T10 参考上下文 |
| --- | --- | ---: | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | 长上下文 | 1 | NVFP4 | NVFP4 | DFlash2-7 / MTP4 / 关 | 单路最高 1M（双路约 942K） |
| **Qwen4-35B-A3B** | 多并发 | 4 | FP8 | FP8 | DFlash2-7 / MTP4 / 关 | FP8 256K；切 NVFP4 KV 约 418K–436K/路 |
| **Qwen3.8-27B** | 长上下文 | 1 | NVFP4 | FP8 | DFlash2-7 / DSpark-7 / MTP3 / 关 | 256K 起步 |
| **Qwen3.8-27B** | 多并发 | 2 | FP8 | FP8 | DFlash2-7 / DSpark-7 / MTP3 / 关 | DSpark-7 建议 192K，其余 256K 起步 |

<sub>详细模型仓库路径与自定义配置步骤见 [配置速查](docs/configuration-v0.1.7.md#models)。</sub>

<a id="start"></a>
## 快速开始

> **环境要求**：Linux x86_64、支持 CUDA 13.2 的 NVIDIA 驱动、Docker BuildKit、NVIDIA Container Toolkit、Python 3.10+。老版本升级请先看 [升级与回退](docs/configuration-v0.1.7.md#upgrade)。

在仓库根目录设置模型缓存目录（含 `hub/models/`）和 API Key：

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

<a id="ultra"></a>
### 路线 A：Ultra（Web 管理 + 聊天 + DSH 工作台）

```bash
# 1. 拉取官方基座并两步构建 Standard -> Ultra
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
python3 docker/v0.1.7/build.py ultra

# 2. 启动 Ultra（将 PSTATE_NVAPI_LIB 改为宿主机路径）并获取登录令牌
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.7/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

浏览器打开 `http://<服务器IP>:1615`，用令牌登录后在「运行配置」选卡点击「应用并重启」即可。

> 国内网络构建 Ultra 可加镜像源加速（所有下载均做 SHA-256 校验）：
> ```bash
> python3 docker/v0.1.7/build.py ultra \
>   --build-arg NODE_BASE_URL=https://mirrors.tuna.tsinghua.edu.cn/nodejs-release \
>   --build-arg NPM_REGISTRY=https://registry.npmmirror.com
> ```

<a id="standard"></a>
### 路线 B：Standard（仅 OpenAI 推理 API）

默认以 4 seq 启动 `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`（切换 4096 容量档加 `SM75_BATCH=4096`）：

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
bash docker/v0.1.7/run.sh standard
```

验证服务：

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

<a id="build"></a>
### 离线校验镜像完整性（不加载模型）

```bash
# Standard 校验（Ultra 将标签与参数改为 v0.1.7-ultra 和 ultra）
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7 \
  -B /opt/sm75-release/release.py standard --verify
```

<a id="changes"></a>
## v0.1.7 相对 v0.1.6 的主要变更

| 模块 | 变更内容 |
| --- | --- |
| **推理引擎** | vLLM `0.30.0 → 0.35.0`、FlashInfer `0.6.18 → 0.7.6.post1`、CUDA `12.9 → 13.2.1` |
| **Qwen4 支持** | 新增 Qwen4-35B-A3B FP8 / NVFP4、原生工具调用与思考解析、DFlash2-7 / MTP4、**NVFP4 KV**（+81.7% 容量）、原生 1M 上下文 |
| **前缀缓存与 Qwen3.8** | FlashQLA 共享前缀检查点（支持 GDS / Leaf-Last 淘汰）；Qwen3.8-27B 新增 NVFP4 与 DSpark-7 |
| **Ultra 独立构建** | 彻底移除对 `beta*` 基础镜像的依赖，从 `vllm-sm75:v0.1.7` 全源码构建（27.0 GB，瘦身 1.3 GB）；多阶段 Go 编译 `host-broker`（支持 `executorImage`） |
| **工作台、电源与监控** | DSH `0.1.7-alpha.2 → 0.2.2-rc.5`、Node `22.23.2 → 24.24.0`；四卡开放并发调整与 `pstated` 完整配置表单；顶栏/看板 1 秒采样纯整数峰值（去 `k` 缩写）、修复趋势图与“数据已过期”、PCIe `KiB/s → MiB/s → GiB/s` 自动换算 |

<a id="docs"></a>
## 文档导航

| 主题 | 文档 |
| --- | --- |
| 发布与升级 | [v0.1.7 发布说明](docs/releases/v0.1.7.zh-CN.md) · [发布清单 JSON](docs/releases/v0.1.7-manifest.json) · [升级与回退](docs/configuration-v0.1.7.md#upgrade) |
| 配置与显存 | [配置速查与模型路径](docs/configuration-v0.1.7.md) · [4 seq 容量与批预算](docs/configuration-v0.1.7.md#capacity) · [顶栏与监控口径](docs/configuration-v0.1.7.md#metrics) |
| 构建与验证 | [独立构建指南](docker/v0.1.7/README.md) · [v0.1.7 验收记录](docs/validation/v0.1.7.md) · [原始数据 CSV](docs/validation/v0.1.7/kv-four.csv) |
| 内核与许可 | [NVFP4 与前缀复用架构](docs/architecture-v0.1.7.md) · [推理基础层](docker/vllm-main-sm75/README.md) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## 交流与许可

- **QQ 交流群**：`878924874`（SM75 部署答疑、模型参数与版本反馈）
- **问题与贡献**：[GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **开源许可**：[Apache-2.0](LICENSE)，第三方组件与补丁来源见 [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md)。
