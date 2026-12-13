# Qwen4-35B-A3B 1M 单并发 SM75 参数与实测详情（qwen4-v039）

[返回首页](../README.md) · [上游原项目 (fishensw/VLLM-SM75)](https://github.com/fishensw/VLLM-SM75) · [构建目录](../qwen4-sm75/)

## 1. 硬件与软件环境

| 项目 | 实测配置 |
| --- | --- |
| GPU | 4x NVIDIA Tesla T10 16GB（SM75 / Turing，每卡 56 SM，15,938 MiB 可用显存，150W 功耗墙） |
| PCIe 拓扑 | `(GPU0, GPU1)` 共用 PCIe Switch 0（`PIX`），`(GPU2, GPU3)` 共用 PCIe Switch 1（`PIX`），Switch 间经 CPU Root Bridge（`PHB`） |
| CPU | 1x Intel Xeon E5-2680 v4（14C / 28T，调频器设为 `performance`） |
| 主机内存 | 31 GiB DDR4 + 31.3 GiB `zram0` Swap |
| 磁盘 | 本地 `/dev/sda1`（Colorful SL500 256GB SSD，存放 PLE 分片 `01..11` 与 `32..33`）；`/mnt/usb`（外接 SSD，软链存放纯 GPU 权重分片 `12..31`） |
| 模型 | `darrellbest/Qwen4-35B-A3B-Heretic-FP8` + 官方 2026-12-07 MTP 权重（`aeea6b31`） |
| 基础镜像与框架 | vLLM 0.35 nightly + PyTorch + Humming 0.1.20 + FlashQLA-SM75 + 自研 `qsa_sm75_ext` / `hisparse_resolve_sm75` |

---

## 2. 启动参数

脚本位置：[qwen4-sm75/scripts/start-qwen4-v039-1m.sh](../qwen4-sm75/scripts/start-qwen4-v039-1m.sh)

### 2.1 脚本可覆盖变量

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `IMG` | `vllm-sm75:qwen4-v039` | 推理容器镜像 |
| `PORT` | `8000` | 对外 OpenAI API 端口 |
| `API_KEY` | `replace-with-your-api-key` | 接口鉴权密钥（启动时请显式传入） |
| `SERVED_NAME` | `VLLM-Qwen4-35B-A3B` | 对外暴露的模型名 |
| `MAX_MODEL_LEN` | `1048576` | 单并发最大上下文（1M） |
| `MAX_NUM_SEQS` | `1` | 最大并发序列数 |
| `MAX_BATCHED_TOKENS` | `8704` | 每步 Chunked Prefill 批大小（`8 x 1088` 与 HiSparse 页大小对齐；设 16384 会在 16K 时 OOM） |
| `KV_CACHE_BYTES` | `1395864371` | 每卡 GPU KV 共享池预算（1.30 GiB，1,822 块，满足 `1,057,277` token / `1.01x @ 1M`） |
| `ARENA_MB` | `520` | Indexer 与 HiSparse 紧凑暂存共用的单块无碎片显存区（520 MiB 可覆盖全部 `262,208` 压缩块，1M 全程单次拉取不分段） |
| `HOST_POOL_GIB` | `11.1` | HiSparse 主机锁页 KV 池（GQA 两卡共享一份，每副本锁页 `5.55 GiB`，共 972 块 = `1,057,536` token） |
| `DEV_BUF_SIZE` | `6528` | HiSparse 设备端热缓存行数（`6 x 1088`） |
| `MTP_K` | `2` | MTP 投机解码步数（配合 `index_share_for_mtp_iteration=true`） |
| `HUMMING_MOE_TYPE` | `indexed` | Humming FP8 MoE GEMM 模式（`grouped` 未做完整 A/B 测试） |
| `REASONING_PARSER` | `qwen4` | 推理解析器；设为空字符串 `""` 可将 `<think>` 直接输出到 `content` 以兼容只检查 `content` 的单 token 连通性测试 |

### 2.2 核心环境变量

```bash
OMP_NUM_THREADS=1
MALLOC_ARENA_MAX=2
MALLOC_TRIM_THRESHOLD_=131072
PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9
NCCL_P2P_LEVEL=SYS
VLLM_USE_RUST_FRONTEND=1
VLLM_FIREFLY=0
VLLM_FIREFLY_AR=off
VLLM_SM75_PCIE_CUSTOM_AR=1
VLLM_SM75_CUSTOM_AR_MAX_SIZE=163840
FLASH_QLA_SM75_COLUMN_GROUPS_PER_BLOCK=2
VLLM_HUMMING_MOE_GEMM_TYPE=indexed
VLLM_SM75_QSA_CUDA=1
VLLM_SM75_FAST_INDEXER=1
VLLM_SM75_TP_SHARD_INDEXER=1
VLLM_SM75_COMPACT_HISPARSE=1
VLLM_SM75_ARENA_MB=520
VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_MARLIN_USE_ATOMIC_ADD=0
SM75_GDN_B1_METADATA=1
```

注：早期 `v038` 中 `PYTORCH_CUDA_ALLOC_CONF` 带有 `max_split_size_mb:128`，导致 PyTorch 拒绝复用 MoE 释放的 `272 MiB` 缓存块，在 512K 触发 3,326 次 OOM 重试；`v039` 已移除该项，并配合单块 Arena 彻底消除重试。

### 2.3 核心 vLLM 命令行参数

```bash
--tensor-parallel-size 4 \
--dtype float16 \
--kv-cache-dtype fp8_e4m3 \
--gdn-prefill-backend flashqla_sm75 \
--kernel-config '{"moe_backend":"humming","linear_backend":"humming"}' \
--engram-config '{"disk_offload": true}' \
--max-model-len 1048576 \
--max-num-seqs 1 \
--max-num-batched-tokens 8704 \
--no-enable-extensible-kv-cache \
--kv-cache-memory-bytes 1395864371 \
--scheduler-reserve-full-isl \
--attention-config '{"hisparse_config":{"device_buffer_size":6528}}' \
--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":11.1}}' \
--enable-prefix-caching \
--enable-mamba-shared-prefix-checkpoint \
--async-scheduling \
--enable-auto-tool-choice \
--tool-call-parser qwen4 \
--reasoning-parser qwen4 \
--enable-prompt-tokens-details \
--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
```

---

## 3. 内核改动与性能剖析

构建源码位于 [qwen4-sm75/build/](../qwen4-sm75/build/)：

1. **`qsa_sm75_kernels.cu`（SM75 专用 CUDA 扩展 `qsa_sm75_ext`，`nvcc -O3 -arch=sm_75`，全内核 0 栈帧、0 寄存器溢出）**
   - `qsa_prefill_union4_fp8`（79 寄存器，30.7 KB 共享内存，2 CTA/SM）：4 个相邻 Query 行做共享内存哈希并集后，拼成 16 行（4 token x 4 GQA head）喂入原生 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` 指令，配合 `uint4` 128-bit 合并访存与 6 指令 PTX `e4m3x4 -> half2x2` 解量化。单算子（11 层，`M=16384`）由 `7,005.7 ms` 降至 `468.2 ms`（**14.96x**）。
   - `qsa_decode_splitk_fp8`（121/125 寄存器，兼容 CUDA Graph）：每 warp 32 线程 `uint2` 合并读取 256 字节，同时支持逻辑常驻与 HiSparse 物理索引两种模式。单算子（11 层）由 `2.45 ms` 降至 `0.35-0.51 ms`（**4.22x-6.99x**）。
   - `qsa_gather_compressed_keys` + `qsa_relu_sum4_mask` + 四卡 TP 分片 `cuBLAS` Indexer：消除 4 卡重复计算与低效 Triton MQA 内核，64K 每层由 `164.4 ms` 降至 `1.72 ms`（**95.6x**），1M 下加速超 **110x**。
   - `qsa_compact_stage_hisparse`（6 个子核 15-25 寄存器）：在 256 KiB L2 驻留标记数组上执行两趟确定性前缀扫描，建立 `page_size=4` 的紧凑页表，仅从常驻显存或锁页主机内存按单调地址顺序拉取被选中的 4-token 压缩块，避免全表扫描与未选中行的 PCIe 传输。
2. **`hisparse_resolve_sm75.cu`（`v037` 层）**
   - L2 缓存全局暂存 CUDA 内核替代原版 HiSparse Residency 解析，解决长上下文下投机解码瓶颈。
3. **`flash_qla_sm75`（`v035` 层）**
   - SM75 专用 GDN Prefill 内核，单序列场景通过 `FLASH_QLA_SM75_COLUMN_GROUPS_PER_BLOCK=2` 将网格从 32 CTA 扩至 64 CTA 以覆盖 T10 全部 56 个 SM。
4. **`install_sm75_qwen4_v039.py`（补丁接线）**
   - 将上述内核接入 `ops/qsa.py`、`ops/qsa_indexer.py`、`qsa_hisparse.py`，并对 Indexer 与紧凑暂存统一采用单块 `uint8` Arena 切片，避免多次 `torch.empty` 引起显存碎片。

---

## 4. 原始实测数据

### 4.1 端到端单并发实测（4x Tesla T10 16GB）

| 版本与配置 | 测试项 | 输入 Token | TTFT | Prefill 吞吐 | Decode 吞吐 | GPU 活跃均值 / 峰值功耗 | 峰值显存 | 磁盘读取（sda） | OOM 重试 | 校验结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `v037` | 4K | ~4K | - | 1,803 tok/s | - | 约 93W | - | - | - | - |
| `v037` | 16K | ~16K | - | 1,496 tok/s | - | 约 98.7W | - | - | - | - |
| `v037` | 42K | ~42K | - | 1,267 tok/s | - | - | - | - | - | - |
| `v037` | 156K | ~156K | >180 s | <860 tok/s | - | - | - | - | - | 超时卡死 |
| `v038` | 4K_Warm | 4,224 | 1.24 s | 3,404 tok/s | - | 96.1W / 118.0W | 15,870 MiB | 15.2 MiB | 0 | - |
| `v038` | 16K_Warm | 16,824 | 4.21 s | 3,997 tok/s | - | 109.2W / 136.5W | 15,870 MiB | 7.7 MiB | 0 | - |
| `v038` | 64K_Cold | 64,524 | 16.71 s | 3,861 tok/s | - | - / 143.6W | - | - | - | 另测 64K 大海捞针命中 |
| `v038` | 204K_Cold | 204,024 | 55.34 s | 3,687 tok/s | - | 119.5W / 152.1W | - | - | - | - |
| `v038` | 512K_Cold | 510,024 | 178.46 s | 2,858 tok/s | - | 110.2W / 152.6W | 15,936 MiB | 1.5 MiB | 3,326 | - |
| `v039` (`ARENA=360`) | 4K_Warm | 4,226 | 1.11 s | 3,822 tok/s | - | 102.2W / 122.0W | 15,422 MiB | - | 0 | - |
| `v039` (`ARENA=360`) | 16K_Cold | 16,826 | 4.26 s | 3,953 tok/s | - | 108.5W / 142.1W | 15,422 MiB | 11.0 MiB | 0 | - |
| `v039` (`ARENA=360`) | 64K_Cold | 64,526 | 16.66 s | 3,872 tok/s | - | 112.6W / 149.6W | 15,422 MiB | 10.8 MiB | 0 | - |
| `v039` (`ARENA=360`) | 204K_Cold | 204,026 | 55.58 s | 3,671 tok/s | - | 119.2W / 171.5W | 15,422 MiB | 30.6 MiB | 0 | - |
| `v039` (`ARENA=360`) | 512K_Needle_Cold | 510,086 | 157.90 s | 3,230 tok/s | 74.8 tok/s | 114.3W / 166.5W | 15,422 MiB | 180.5 MiB | 0 | 命中 |
| `v039` (`ARENA=360`) | 512K_Needle_Warm | 510,077 | 6.06 s | - | 71.9 tok/s | - | 15,422 MiB | - | 0 | 命中 |
| `v039` (`ARENA=360`) | 1.02M_Needle_Cold | 1,019,761 | 448.42 s | 2,274 tok/s | 54.1 tok/s | 106.9W / 159.1W | 15,422 MiB | 374.2 MiB | 0 | 命中 |
| `v039` (`ARENA=520`) | 16K_Warmup | 16,826 | 6.23 s | 2,701 tok/s | - | 106.0W / 134.2W | 15,294 MiB | - | 0 | 重启首包 |
| `v039` (`ARENA=520`) | 1.02M_Needle_Cold | 1,019,761 | 354.25 s | 2,879 tok/s | 53.5 tok/s | 117.8W / 165.2W | 15,296 MiB | 21.9 MiB | 0 | 命中 |
| `v039` (`ARENA=520`) | 1.02M_Needle_Warm | 1,019,747 | 0.54 s | - | 54.4 tok/s | - | 15,296 MiB | - | 0 | 命中 |

### 4.2 功能与短上下文解码实测（`v039`）

| 测试项 | 指标 | 结果 |
| --- | --- | --- |
| 1x 512 token 中文+代码解码 | TTFT `215.5 ms`，Decode `113.7 tok/s` | 通过 |
| 64x64 绿色 PNG 视觉理解 | TTFT `298.0 ms`，输出 `'Green'` | 通过 |
| `qwen4` 工具调用（`run_ssh`） | TTFT `243.1 ms`，正确返回结构化 `tool_calls` | 通过 |

---

## 5. 精度校验详情

- **1,048,576 token 单元测试**（混合非连续交错布局 `resident_cache` 与 UVA 锁页 `host_rows`，`M=1025` 覆盖多子批次与 `<4` 尾部归并）：
  - 与原版 `hisparse_gather_plan` 全量暂存路径逐元素对比：`cos_sim = 0.9999998808`，`mean_abs_err = 3.3e-7`，`max_abs_err = 3.0517578125e-5`（`2^-15`，FP16 舍入级别），结果不是逐比特一致。
  - 误差来源（推测）：4 行并集使用原子操作插入，块的累加顺序与参考路径不同，浮点加法不满足结合律；中间点积与 Softmax 使用 FP32 累加器，未启用 FP16 累加。
- **端到端大海捞针**：
  - 512K（`510,086` token）：精确召回 `T10-V039-512K-EXACT-884422`。
  - 1.02M（`1,019,761` token）：冷启动与热缓存均精确召回 `T10-V039-1M-MILLION-993377`。

---

## 6. 内存与模型文件布局

- **显存分布（每卡 16,384 MiB，可用 15,938 MiB）**：
  - 模型权重（TP4，FP8）：`10.75 GiB`
  - GPU 共享 KV / Indexer / 热缓存池（`KV_CACHE_BYTES=1395864371`）：`1.30 GiB`（1,822 块）
  - CUDA Graph 捕获：`0.20 GiB`
  - 启动空闲态总占用：`13,659 - 13,674 MiB`；满载 1.02M 峰值占用：`15,296 MiB`（距上限留有 `642 MiB` 余量）。
- **主机内存（31 GiB DDR4）与 19.60 GiB PLE 词表**：
  - `HiSparse` 主机 KV 池锁页占用 `11.10 GiB`（2 组 GQA 副本，每副本 `5.55 GiB`）。
  - PLE / Engram N-gram 词表（`model-00001..00011-of-00033.safetensors`，共 `19.60 GiB`）存放于本地 SSD `/dev/sda1`，以 `--engram-config '{"disk_offload": true}'` 走只读 `mmap` 零拷贝映射，不占 GPU 显存。
  - 服务就绪后后台自动将约 `6 GiB` 容器冷初始化页回收进 `zram0`，并运行 [prewarm_ple_cache.py](../qwen4-sm75/scripts/prewarm_ple_cache.py) 驱逐 `12..31` 号纯 GPU 权重分片缓存、预热 `01..11` 号 PLE 分片；在 31 GiB 内存下约 `9.59 GiB`（`49.0%`）高频词表常驻 DDR4 Page Cache，1.02M 冷启动全过程磁盘读取仅 `21.9 MiB`。若整机内存升级至 48-64 GiB，全部 `19.60 GiB` 词表可完整常驻物理内存。
