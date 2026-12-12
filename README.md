<h1 align="center">VLLM-SM75</h1>
<p align="center">在 NVIDIA Turing 显卡上运行 Qwen4 和 Qwen3.8，支持 OpenAI 兼容 API 与本地工作台。</p>
<p align="center">
  <a href="docs/releases/v0.1.7.zh-CN.md"><img alt="v0.1.7" src="https://img.shields.io/badge/version-v0.1.7-217346?style=flat-square"></a>
  <img alt="vLLM 0.35.0" src="https://img.shields.io/badge/vLLM-0.35.0-0969da?style=flat-square">
  <img alt="FlashInfer 0.7.6.post1" src="https://img.shields.io/badge/FlashInfer-0.7.6.post1-c26700?style=flat-square">
  <img alt="SM75" src="https://img.shields.io/badge/NVIDIA-SM75-527812?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555?style=flat-square"></a>
</p>
<p align="center"><a href="README.en.md">English</a> · <a href="#changes">版本更新</a> · <a href="#start">快速启动</a> · <a href="#profiles">模型选型</a> · <a href="#results">四卡实测</a> · <a href="#docs">文档</a></p>

| **418,560 tokens** | **2,912 tok/s** | **58.55 ms** | **188.31 tok/s** |
| :---: | :---: | :---: | :---: |
| 四路独立，每路上下文上限 | 4 × 64K 冷预填充 | 冷请求平均流式间隔 | 重复前缀时四路总输出 |

4 × Tesla T10 16 GiB，Qwen4-35B-A3B NVFP4 权重和主 KV，DFlash2-7，批预算 5376。上下文上限由实际 KV 池与引擎 API 确认。速度取自同配置的四路测试，每路生成 512 tokens。[测试方法与结果](docs/validation/v0.1.7.md)

<a id="changes"></a>
## v0.1.7 更新

- **长上下文**　Qwen4 的 NVFP4 KV 按显存和并发数自动取最大可用窗口，单路原生上限为 1,048,576 tokens。四路流式优先时，每路上限从 FP8 KV 的 230,400 提至 418,560，增加 81.7%。
- **并发与前缀复用**　按请求分窗预填充，预热四卡 PCIe 通信。FlashQLA 导出共享前缀检查点，支持 GDS 淘汰和 Leaf-Last。
- **模型适配**　修复 Qwen4 工具消息和思考解析，以及 DSpark 多 token 解码的异步拷贝。两版使用 vLLM 0.35.0 和 FlashInfer 0.7.6.post1。
- **Ultra 工作台**　14 个旧入口合并为 4 张卡，保留旧 ID 和个人模板。修复侧栏加载、顶栏 P/D 缺数及“对话 / 轨迹”重叠。快速会话显示缓存命中数和输入总数。

<a id="start"></a>
## 快速启动

Linux x86_64、Docker BuildKit、NVIDIA Container Toolkit，驱动需兼容镜像中的 CUDA 13.2。以下为四卡新装示例，两个版本选一个。仓库提供构建配方，模型和镜像需单独准备。

| 版本 | 本地镜像 | 适合 | 构建前提 |
| --- | --- | --- | --- |
| Standard | `vllm-sm75:v0.1.7` | 直接调用推理 API | 官方 vLLM 0.35.0 镜像 |
| Ultra | `vllm-sm75:v0.1.7-ultra` | API、模型管理、DSH 工作台、BenchLocal | 已安装四卡配置的 Ultra 基础镜像，见[构建指南](docker/v0.1.7/README.md) |

在仓库根目录执行。将模型缓存路径换成本机目录。已有部署先看[升级与回退](docs/configuration-v0.1.7.md#upgrade)。

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

### Standard

默认示例使用 `$MODEL_CACHE/hub/models/RadixArk/` 下的 `Qwen4-35B-A3B-NVFP4` 和 `Qwen4-35B-A3B-Dflash2`。首次加载和编译完成后再查询 API。

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
bash docker/v0.1.7/run.sh standard
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

### Ultra

指定宿主机的 NVIDIA 电源管理库。打开 [本机工作台](http://127.0.0.1:1615/)，用最后一条命令输出的首次登录令牌进入“运行配置”，选择模型并启动。

```bash
python3 docker/v0.1.7/build.py ultra
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.7/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

<a id="profiles"></a>
## 模型选型

| 模型 | 长上下文 | 多并发 | 推测解码 | 主 KV |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | 单路 | 双路、四路 | DFlash2-7、MTP4 | FP8，或 NVFP4 权重配 DFlash2-7 时选择 NVFP4 |
| Qwen3.8-27B | 单路 | 双路 | DFlash2-7、MTP3、DSpark-7 | FP8 |

四路使用 Qwen4 DFlash2-7。权重和主 KV 分开选择。DCP、显存比例、CPU KV 和 LMCache 在高级设置中调整。[配置速查](docs/configuration-v0.1.7.md)

<a id="results"></a>
## 四卡实测

固定 NVFP4 权重、TP4、DCP2 和 5376 批预算，仅切换主 KV。每路输入 65,536 tokens，四路共生成 2,048 tokens。

| 主 KV | 每路上限 | 冷预填充 | 冷请求整组完成 | 重复前缀总输出 |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 230,400 | 2,937.74 tok/s | 99.95 s | 182.27 tok/s |
| NVFP4 | 418,560 | 2,911.85 tok/s | 100.37 s | 188.31 tok/s |

两组冷请求完成时间相差 0.42 秒。Ultra 新选四路 NVFP4 KV 默认优先容量，批预算 4096、长预填充阈值 1920，每路上限为 **436,480 tokens**。实发最长为四路各 64K，每组一次，未做满窗口压测。

<a id="docs"></a>
## 文档

[发布说明](docs/releases/v0.1.7.zh-CN.md) · [镜像构建](docker/v0.1.7/README.md) · [运行参数与升级](docs/configuration-v0.1.7.md) · [验证记录](docs/validation/v0.1.7.md) · [内核与缓存实现](docs/architecture-v0.1.7.md) · [许可证](LICENSE)

QQ 交流群 `878924874`
