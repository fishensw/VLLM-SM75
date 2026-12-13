# vLLM-SM75 · Qwen4-35B-A3B 1M 单并发版（qwen4-v039）

[上游原项目 (fishensw/VLLM-SM75)](https://github.com/fishensw/VLLM-SM75) · [参数与实测详情](docs/qwen4-v039-1m.md) · [构建与启动文件](qwen4-sm75/) · [v0.1.6 说明（旧版）](docs/releases/v0.1.6-readme.zh-CN.md) · [English README (v0.1.6)](README.en.md)

## 1. 简介

本版面向 NVIDIA Turing / SM75（本仓库实测为 4x Tesla T10 16GB），在 vLLM 0.35 nightly 上运行 `darrellbest/Qwen4-35B-A3B-Heretic-FP8`（附官方 2026-12-07 MTP 权重），目标是 **1,048,576 token 单并发**下的最高 Prefill 速度。

主要做法是用手写的 SM75 CUDA 内核替换几个在 Turing 上效率很低的 Triton 内核。原内核虽然让 `nvidia-smi` 显示 GPU 利用率 97-100%，但 Tensor Core 几乎空转，功耗只有 85-99W。

上游原项目：[fishensw/VLLM-SM75](https://github.com/fishensw/VLLM-SM75)（vLLM 上游：[vllm-project/vllm](https://github.com/vllm-project/vllm)）

## 2. 本版更新

- **QSA Prefill 注意力内核** `qsa_prefill_union4_fp8`：把 4 个相邻 query 行与 4 个 GQA head 合成 16 行，直接使用 Turing 的 `mma.sync.m16n8k8` Tensor Core 指令，并改用 128-bit 合并访存。79 寄存器，无寄存器溢出。单算子 **14.96x**。
- **QSA Decode 注意力内核** `qsa_decode_splitk_fp8`：Split-K 合并访存，兼容 CUDA Graph。单算子 **4.22x-6.99x**。
- **QSA Indexer 四卡分片**：原实现在 4 张卡上重复计算同一份数据。改为按 query 行切分到 4 卡，用 cuBLAS FP16 Tensor Core 计算后 `all_gather`。64K 时每层 **95.6x**。
- **HiSparse 紧凑暂存** `qsa_compact_stage_hisparse`：长上下文 Prefill 时只从主机内存拉取被选中的 4-token 块，并按物理地址顺序读取；所有临时缓冲从一块预分配的显存（`ARENA_MB`）切出。消除了 v038 在 512K 时的 3,326 次显存分配 OOM 重试。
- **启动参数调整**：FlashQLA 单序列网格从 32 CTA 扩到 64 CTA（`FLASH_QLA_SM75_COLUMN_GROUPS_PER_BLOCK=2`）；修复 PLE 预热脚本误驱逐 `model-00011`（其中有 1.19 GiB PLE 词表）；`KV_CACHE_BYTES` 调到 1.30 GiB，1M 容量不变。

## 3. 实测对比

测试环境：4x Tesla T10 16GB（PCIe 3.0，两两挂在同一 PCIe 交换芯片下）、Xeon E5-2680 v4、31 GiB 内存、TP4、FP8 KV、MTP k=2、`max_num_seqs=1`。Prefill 吞吐 = prompt token 数 / 首 token 时间（含分词与 HTTP 开销）。原始数据与测试方法见 [参数与实测详情](docs/qwen4-v039-1m.md#4-原始实测数据)。

![Prefill 吞吐对比](docs/assets/qwen4-v039-prefill.svg)

| 场景 | v037（原 Triton 内核） | v038（SM75 内核初版） | v039（当前版本） |
| --- | ---: | ---: | ---: |
| 4K Prefill（热态） | 1,803 tok/s | 3,404 tok/s | **3,822 tok/s** |
| 16K Prefill | 1,496 tok/s | 3,997 tok/s | **3,953 tok/s** |
| 64K Prefill | 1,267 tok/s（42K） | 3,861 tok/s | **3,872 tok/s** |
| 204K Prefill | 156K 时超过 180 秒无输出 | 3,687 tok/s | **3,671 tok/s** |
| 512K 冷启动 Prefill | 不支持（4x262K 配置） | 2,858 tok/s，TTFT 178.46 s | **3,230 tok/s**，TTFT 157.90 s |
| 1.02M（1,019,761 token）冷启动 Prefill | 不支持 | 未测 | **2,879 tok/s**，TTFT 354.25 s |
| 1.02M 前缀缓存命中 | 不支持 | 未测 | **TTFT 0.54 s** |
| 单流 Decode（512 token，短上下文） | 111.2 tok/s | 115.3 tok/s | 113.7 tok/s |
| 512K / 1.02M 上下文下 Decode | - | - | 74.8 / 53.5 tok/s |
| 512K 显存分配 OOM 重试 | - | 3,326 次 | **0 次** |
| 峰值显存（每卡，共 16,384 MiB） | - | 15,936 MiB | **15,296-15,422 MiB** |
| 大海捞针（64K / 512K / 1.02M） | - | 64K 通过 | **全部通过** |
| 视觉、`qwen4` 工具调用 | 正常 | 正常 | 正常 |

说明：v039 的 4K-512K 在 `ARENA_MB=360` 下测得；1.02M 在当前默认值 `ARENA_MB=520` 下测得（`ARENA_MB=360` 时 1.02M 只有 2,274 tok/s，原因是 731K 之后暂存缓冲不够需要分段）。

![512K 对比](docs/assets/qwen4-v039-512k.svg)

![功耗](docs/assets/qwen4-v039-power.svg)

![内核加速比](docs/assets/qwen4-v039-kernels.svg)

## 4. 精度

- 内核交叉校验：在完整 1,048,576 token 上下文下，与原版全量暂存路径逐元素对比，`cos_sim = 0.9999998808`，`max_abs_err = 3.05e-5`，`mean_abs_err = 3.3e-7`。差异在 FP16 舍入级别，来自并行归并的累加顺序，**不是逐比特一致**。累加器保持 FP32，没有引入额外量化。
- 端到端：64K、512K、1.02M 大海捞针在冷启动和前缀缓存命中两种情况下都原样召回了目标字符串。

## 5. 构建与启动

需要 Linux x86_64、Docker 与 NVIDIA Container Toolkit。构建链为 `v035 -> v036 -> v037 -> v039`，底座为 `vllm/vllm-openai:nightly-x86_64`（vLLM 0.35 nightly，含 `qwen4_exp` 模型支持）。

```bash
git clone https://github.com/ks-lm-kf/VLLM-SM75.git
cd VLLM-SM75
MAX_JOBS=4 bash qwen4-sm75/build.sh
```

启动前把模型放到宿主 `/opt/models/Qwen4-35B-A3B-Heretic-FP8`，并按需修改脚本中的挂载路径（本机把 12-31 号权重分片软链到了 `/mnt/usb/models`，见 [模型文件布局](docs/qwen4-v039-1m.md#6-内存与模型文件布局)）：

```bash
sudo cp qwen4-sm75/scripts/start-qwen4-v039-1m.sh qwen4-sm75/scripts/prewarm_ple_cache.py /opt/models/
sudo API_KEY='replace-with-your-api-key' /opt/models/start-qwen4-v039-1m.sh restart
/opt/models/start-qwen4-v039-1m.sh status     # 首次启动约 5-6 分钟，Health HTTP: 200 即就绪
```

另附 4 并发 x 262K 配置：[start-qwen4-v037-4x262k.sh](qwen4-sm75/scripts/start-qwen4-v037-4x262k.sh)（使用 `vllm-sm75:qwen4-v037` 镜像）。

## 6. 主要参数

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `MAX_MODEL_LEN` | `1048576` | 单请求最大上下文 |
| `MAX_NUM_SEQS` | `1` | 单并发 |
| `MAX_BATCHED_TOKENS` | `8704` | 每步 Prefill 分块大小，取 HiSparse 块 1088 的整数倍；16384 会在 16K 时爆显存 |
| `KV_CACHE_BYTES` | `1395864371` | 每卡 GPU KV 预算（1.30 GiB），GPU+主机合计 1,057,277 token |
| `HOST_POOL_GIB` | `11.1` | HiSparse 主机 KV 池，GQA 两卡共享一份 |
| `ARENA_MB` | `520` | 紧凑暂存与 Indexer 共用的预分配显存，520 可让 1M 内全程不分段 |
| `DEV_BUF_SIZE` | `6528` | HiSparse 热缓存行数 |
| `MTP_K` | `2` | MTP 投机 token 数 |
| `HUMMING_MOE_TYPE` | `indexed` | Humming FP8 MoE GEMM 类型 |
| `REASONING_PARSER` | `qwen4` | 设为空可让思考内容直接进入 `content` 字段 |

全部参数、环境变量与内存预算见 [参数与实测详情](docs/qwen4-v039-1m.md#2-启动参数)。

## 7. 已知限制

- **底座会变**：`nightly` 标签持续更新，补丁脚本要求目标代码完全匹配，底座变化后可能需要调整补丁。
- **功耗**：持续平均功耗为 102-119W。超过 150W 的数值是 `nvidia-smi` 单次采样的瞬时尖峰，并非持续满载在 150W。
- **1M 吞吐低于短上下文**：1.02M 平均 2,879 tok/s，低于 16K-204K 的约 3,700-3,950 tok/s；该数值包含约百万 token 的分词时间。
- **重启后首个请求偏慢**：例如 `ARENA_MB=520` 重启后第一个 16K 请求为 2,701 tok/s。
- **硬件相关**：参数按 4x T10 16GB、31 GiB 内存调过；内存不足时 PLE 词表会更多走磁盘读取，内存小于 24 GiB 时无法容纳 11.1 GiB 主机 KV 池。
- **外部客户端测试连接**：部分客户端用 `max_tokens=1` 测试并只检查 `content`，开启 `qwen4` 推理解析时首 token 落在 `reasoning` 字段，会被判为无响应。用 `REASONING_PARSER=""` 启动即可。

---

[参数与实测详情](docs/qwen4-v039-1m.md) · [v0.1.6 说明](docs/releases/v0.1.6-readme.zh-CN.md) · [休眠与缓存](docs/sleep-and-cache.md) · [LICENSE](LICENSE)
