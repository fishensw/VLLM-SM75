<h1 align="center">vLLM-SM75</h1>
<p align="center"><b>面向 NVIDIA Turing（SM75）显卡的独立纯 Rust 推理引擎（Pure-RT）与 vLLM 本地工作台</b><br>在 1 / 2 / 4 / 8 卡 Tesla T10、T4、RTX 2080 Ti 等 SM75 显卡上运行 Qwen4 与 Qwen3.8。</p>

<p align="center">
  <a href="https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.0.0"><img alt="Pure-RT v0.2.0.0" src="https://img.shields.io/badge/Pure--RT-v0.2.0.0-0969da?style=flat-square"></a>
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
  <a href="#results"><b>4×T10 对比实测</b></a> ·
  <a href="#start"><b>快速开始</b></a> ·
  <a href="#changes"><b>核心特性</b></a> ·
  <a href="#docs"><b>文档</b></a> ·
  <a href="https://github.com/fishensw/VLLM-SM75/releases"><b>下载发布版</b></a>
</p>

<a id="tldr"></a>
## 摘要

**vLLM-SM75** 提供面向 SM75 显卡的双轨正式版：**Pure-RT 纯 Rust 独立引擎（`v0.2.0.0`）** 与 **Python vLLM 0.35.0 正式版（`v0.1.8`）**。

**双轨正式版：[Pure-RT v0.2.0.0](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.2.0.0)**（`1.03 GB` / `4.00 GB`） · **[Python v0.1.8](https://github.com/fishensw/VLLM-SM75/releases/tag/v0.1.8)**（`25.86 GB` / `28.59 GB`）

| **+42.2% / +43%** | **376.6 tok/s（2.01×）** | **18.1 s（5.8×）** | **3.72M（+68%）** |
| :---: | :---: | :---: | :---: |
| 单路 / 四路解码提速<br>对比 `v0.1.8`（112.5 / 314 tok/s） | 4×T10 `DP=2 × TP=2` 输出<br>较单 TP2 线性翻倍 | 4×T10 极速热启动<br>镜像缩减 86%–96% | NVFP4 可用 KV 池<br>502K 实测 · 空载全卡 P8 |

- **解码吞吐大幅跃升**：对比 `v0.1.8`，4×T10 上 Qwen4 NVFP4 单路无投机解码提至 **112.5 tok/s（+42.2%）**，四路并发提至 **299–314 tok/s（+31%～+43%）**，`DP=2 × TP=2` 八路直达 **376.6 tok/s**。
- **轻量化、极速热启与显存扩容**：Pure-RT 脱离 Python 推理栈，镜像仅 **1.03 / 4.00 GB（-96% / -86%）**，启动由 `106 s` 缩至 **18.1 s（5.8×）**，可用 KV 池由 `2.21M` 扩至 **3.72M tokens（+68%）**。
- **FP8 提速与 1 / 2 / 4 / 8 卡通用**：Qwen3.8 FP8 16K 预填充提速 **+43.3%**（极限 **+63.5%**），Qwen4 FP8 单路解码 **107.1 tok/s**；原生支持 1 / 2 / 4 / 8 卡、子集卡隔离与非 P2P 自动兼容。
- **双协议与双轨保留**：原生兼容 OpenAI（含 `/v1/responses`）与 Anthropic 协议，26K 断连取消 **5–6 ms**、空载全卡 **P8（9.4–12.0 W）**；同仓完整保留 Python `v0.1.8` 正式版。

<a id="editions"></a>
## 选哪个版本

**追求更高解码速度、更大 KV 显存、极速热启、多卡 DP 扩容与双协议，选 [Pure-RT v0.2.0.0](#rt)；偏好原生 vLLM Python 生态，选 [Python v0.1.8](#py)。**

| 项目 | Pure-RT Standard（`v0.2.0.0-standard`） | Pure-RT Ultra（`v0.2.0.0-ultra`） | Python Ultra（`v0.1.8-ultra`） |
| --- | --- | --- | --- |
| 推理核心 | 独立纯 Rust 引擎 | 同左（基于 Standard 构建） | Python vLLM `0.35.0` |
| Python ML 依赖 | 无 | 无 | 完整包含 |
| 多卡支持 | 1 / 2 / 4 / 8 卡（TP × DP） | 同左 + 显存档位自适应 | 4 / 8 卡（TP4+EP4 / TP8+DCP4） |
| API 与工具 | OpenAI + Anthropic 协议 | 同左 + Web 工作台 / DSH / BenchLocal | OpenAI API + Web 工作台 / DSH / BenchLocal |
| 默认端口 | `8000` | `1616`（可配 `1615`）+ `8000` | `1615` + `8000` |
| 本地实测镜像体积 | **1.03 GB** | **4.00 GB** | 28.59 GB（Standard 25.86 GB） |

<a id="results"></a>
## 4× Tesla T10 对比实测（v0.1.8 vs v0.2.0.0）

4× Tesla T10 16 GiB（单卡限功耗 125 W）：

| 实测指标 | `v0.1.8`（Python） | `v0.2.0.0`（Pure-RT） | 相对提升 |
| --- | ---: | ---: | ---: |
| **Qwen4 NVFP4 单路无投机解码** | 79.1 tok/s | **112.5 tok/s** | **+42.2%** |
| **Qwen4 NVFP4 四路无投机总输出** | 209–239 tok/s | **299–314 tok/s** | **+31%～+43%** |
| **Qwen4 NVFP4 八路并发（DP=2 × TP=2）** | 不支持 DP | **376.6 tok/s** | **2.01× 单 TP2** |
| **Qwen4 NVFP4 可用 KV 池容量** | 2.21M tokens | **3.72M tokens** | **+68%** |
| **4×T10 引擎启动耗时** | 106 s | **18.1 s**（热启）/ 73 s | **快 5.8×** |
| **Standard / Ultra 镜像体积** | 25.86 / 28.59 GB | **1.03 / 4.00 GB** | **-96% / -86%** |

<sub>FP8 实测：Qwen3.8-27B FP8 16K 预填充提速 **+43.3%**（极限 **+63.5%**，1,323.7 tok/s），Qwen4-35B FP8 单路纯解码达 **107.1 tok/s**。完整数据见 [v0.2.0.0 验收记录](docs/validation/v0.2.0.0.md) 与 [v0.1.8 验收记录](docs/validation/v0.1.8.md)。</sub>

<a id="start"></a>
## 快速开始

> **环境要求**：Linux x86_64、支持 CUDA 13.2 的 NVIDIA 驱动、Docker BuildKit、NVIDIA Container Toolkit。

<a id="rt"></a>
### 路线 A：Pure-RT `v0.2.0.0`（推荐，纯 Rust 引擎 + 工作台）

```bash
# 1. 构建 Pure-RT Standard (~1.03 GB) 与 Ultra (~4.00 GB)
docker build -f rt/docker/Dockerfile.rt-standard -t vllm-sm75-rt:v0.2.0.0-standard .
docker build -f rt/docker/Dockerfile.rt-ultra \
  --build-arg BASE_STANDARD_IMAGE=vllm-sm75-rt:v0.2.0.0-standard \
  -t vllm-sm75-rt:v0.2.0.0-ultra .

# 2. 启动 Ultra 工作台并获取登录令牌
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

浏览器打开 `http://<服务器IP>:1615` 即可使用；8 卡环境可直接运行一键验收脚本：

```bash
bash rt/scripts/verify_8gpu_sm75_rt.sh --image vllm-sm75-rt:v0.2.0.0-standard --models /srv/models/modelscope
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
## 双轨正式版核心特性

| 模块 | 相对 `v0.1.8` 的最终提升与能力 |
| --- | --- |
| **解码与并发跃升** | Qwen4 NVFP4 单路无投机解码 **+42.2%**（112.5 tok/s）、四路总输出 **+31%～+43%**（299–314 tok/s）、`DP=2 × TP=2` 八路直达 **376.6 tok/s（2.01×）**；FP8 16K 预填充 **+43.3% / +63.5%** |
| **体积、热启与显存** | Standard / Ultra 镜像缩减 **96% / 86%**（1.03 / 4.00 GB），启动快 **5.8×**（18.1 s），NVFP4 KV 池扩容 **+68%**（3.72M tokens，纯文本单卡再省 0.96 GiB），502K 上下文畅通 |
| **多卡通用与双协议** | 原生支持 1 / 2 / 4 / 8 卡、子集卡隔离与非 P2P 自动兼容；原生兼容 OpenAI 与 Anthropic 双协议，26K 断连取消 **5–6 ms**、10 分钟压测零错误（长尾延迟降 **42%**）、空载全卡 P8 |
| **Python `v0.1.8` 并轨** | 完整保留 Python vLLM 0.35.0 正式版（较 `v0.1.7` 预填充提速 **+37%～+55%**、支持全组合自由搭配与 8 卡 TP8+DCP4），并同步消除 300 秒长请求断连与浏览器内存溢出 |

<a id="docs"></a>
## 文档导航

| 主题 | 文档 |
| --- | --- |
| Pure-RT `v0.2.0.0` | [v0.2.0.0 发布说明](docs/releases/v0.2.0.0.zh-CN.md) · [构建指南](rt/docker/README.md) · [验收记录](docs/validation/v0.2.0.0.md) · [发布清单 JSON](docs/releases/v0.2.0.0-manifest.json) · [8 卡验收脚本](rt/scripts/verify_8gpu_sm75_rt.sh) |
| Python `v0.1.8` | [v0.1.8 发布说明](docs/releases/v0.1.8.zh-CN.md) · [构建指南](docker/v0.1.8/README.md) · [验收记录](docs/validation/v0.1.8.md) · [发布清单 JSON](docs/releases/v0.1.8-manifest.json) |
| 历史与配置 | [v0.1.7 发布说明](docs/releases/v0.1.7.zh-CN.md) · [配置速查与升级](docs/configuration-v0.1.7.md) · [第三方组件与许可](docker/vllm-main-sm75/notices/SOURCES.md) |

<a id="community"></a>
## 交流与许可

- **QQ 交流群**：`878924874`（SM75 部署答疑、模型参数与版本反馈）
- **问题与贡献**：[GitHub Issues](https://github.com/fishensw/VLLM-SM75/issues) · [Releases](https://github.com/fishensw/VLLM-SM75/releases)
- **开源许可**：[Apache-2.0](LICENSE)，第三方组件与补丁来源见 [SOURCES.md](docker/vllm-main-sm75/notices/SOURCES.md)。
