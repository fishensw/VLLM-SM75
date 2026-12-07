# vLLM 0.33.0 + FlashStates + SM75 镜像构建与生产参数

本目录提供独立于现有生产 `docker/Dockerfile`（vLLM 0.30.0 / CUDA 12.9）的 **vLLM 0.33.0 + FlashStates + SM75** 构建与启动入口，在保持原 v0.1.6 镜像与测试完全隔离的同时，引入更新的引擎底座、更快的推理吞吐与更高效率的混合前缀缓存。

## 核心优势

1. **更新的后端栈**
   - 基于官方 `vllm/vllm-openai:v0.33.0`（PyTorch 2.14.0+cu130、CUDA 13.0）。
   - 叠加 FlashStates（vLLM `3cfd432`）62 文件 Python overlay，引入混合模型（Mamba/GDN + Attention）Frontier Checkpoint、Prefill 状态导出与 GDS 成本感知淘汰策略。
   - 重新按 vLLM 0.33.0 API 适配 31 文件 SM75 overlay（FlashInfer SM75、Marlin FP8、Firefly、自动休眠与监控）。
   - 扩展 SM75 专用 `flash_qla_sm75` CUDA 核函数（`csrc/gdn_forward.cu` / `fused_fwd.py`），在单次前向 prefill 中原生支持 mid-prefill checkpoint state 导出（`checkpoint_offsets` / `checkpoint_rows` / `checkpoint_state`），且默认参数向后兼容旧版调用。
2. **更快的推理速度**
   - 结合 `flashqla_sm75` GDN prefill、FlashInfer SM75 attention、FP8 KV cache（`fp8_e4m3`）与 MTP-5 投机解码（`truncate_acceptance_at_stop: true`、`disable_eagle_block_drop: true`）。
   - 在 4x Tesla T10 16GB（TP4，Qwen3.8-27B FP8，262,144 上下文窗口，249,999 token 长上下文已通过验证）上的实测数据：
     - 结构化输出：**128.7 tok/s**（MTP-5 接受率 **98.8%**）
     - 自由写作：**50.2 tok/s**（MTP-5 接受率 **25.2%**）
     - 262K 长 Prompt 预填充：**2,942 tok/s**
3. **更高的前缀缓存能力与稳定性**
   - 启用 `--enable-prefix-caching`、`--mamba-frontier-checkpoint`、`--mamba-prefill-export`，避免混合架构长上下文每次从头重算 GDN/Mamba 状态。
   - 启用 `--prefix-cache-eviction gds` 与实测拟合的 prefill 成本系数 `--prefill-cost-coefficients 2.230e-5 4.34e-6`，配合 `--prefix-cache-leaf-last --prefix-cache-leaf-idle-seconds 60` 优先保留高价值前缀与活跃会话叶子状态。
   - 全 GPU FP8 KV 缓存即可在 4x 16GB T10 上稳定支撑 262K 长上下文，无需依赖大内存 CPU KV offload（避免 32GB 主机内存 OOM）。

## 构建镜像

```bash
docker build -f docker/Dockerfile.flashstates-sm75 \
  --build-arg MAX_JOBS=1 \
  -t vllm-sm75:v0.33.0-flashstates-sm75 .
```

如需指定自定义镜像源作为基座，可通过 `--build-arg BASE=<your-v0.33.0-image>` 覆盖，默认使用官方固定摘要 `vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e`。

构建分三层：

1. 官方 vLLM `0.33.0` CUDA 13.0 基座与预编译 `sm_75` 的 `flash_qla_sm75_gdn.so`；
2. FlashStates vLLM `3cfd432` Python overlay（`docker/helpers/install_flashstates_overlay.py`）；
3. 按 vLLM `0.33.0` API 合并的 SM75 overlay（`docker/helpers/install_sm75_v033_overlay.py`）及构建期校验（`docker/helpers/verify_v033_flashstates_sm75.py`）。

## 启动服务（内置 4x T10 262K 实测参数）

使用配套启动脚本 [docker/run-flashstates.sh](../docker/run-flashstates.sh)：

```bash
export VLLM_API_KEY='replace-with-your-api-key'
export MODEL_ROOT=/srv/models
export MODEL=/models/Qwen3.8-27B-FP8
export SERVED_MODEL_NAME=VLLM-Qwen3.8-27B
export VLLM_SM75_CACHE_ROOT=/srv/vllm-sm75/cache

bash docker/run-flashstates.sh start
bash docker/run-flashstates.sh status
bash docker/run-flashstates.sh logs
```

脚本支持 `start | stop | restart | status | logs` 子命令，并在启动前校验可用主机内存（默认 `MIN_MEM_AVAIL_MB=6000`）与镜像存在性。

### 关键默认参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--tensor-parallel-size` | `4` | 4 卡 T10 TP4 并行，配合 `--disable-custom-all-reduce` 与 `NCCL_P2P_LEVEL=SYS` |
| `--max-model-len` | `262144` | 262K 上下文窗口（249,999 token 实测通过） |
| `--max-num-seqs` / `--max-num-batched-tokens` | `2` / `16384` | 平衡长上下文显存余量与 prefill 吞吐 |
| `--gpu-memory-utilization` | `0.90` | 配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 与 `--shm-size 24g` |
| `--attention-config` / `--gdn-prefill-backend` | `{"backend":"FLASHINFER"}` / `flashqla_sm75` | Turing SM75 最优注意力与 GDN prefill 内核 |
| `--kv-cache-dtype` / `--dtype` | `fp8_e4m3` / `float16` | FP8 KV 缓存倍增可用上下文容量 |
| `--enable-prefix-caching` | 开启 | 基础前缀缓存 |
| `--mamba-frontier-checkpoint --mamba-prefill-export` | 开启 | FlashStates 混合状态前沿检查点与 prefill 导出 |
| `--prefix-cache-eviction gds` | `gds` | 成本感知淘汰策略，默认系数 `2.230e-5 4.34e-6` |
| `--prefix-cache-leaf-last --prefix-cache-leaf-idle-seconds 60` | 开启 / `60` | 优先保留活跃请求叶子节点状态 |
| `--speculative-config` | MTP-5 | `{"method":"mtp","num_speculative_tokens":5,"truncate_acceptance_at_stop":true,"disable_eagle_block_drop":true}` |
| `--reasoning-parser` / `--tool-call-parser` | `qwen3` / `qwen3_xml` | 思考过程解析、effort 映射与工具调用支持 |

## 备注

- 该镜像暂不包含 FlashStates 的 Mooncake store 编译层；对于 32 GiB 主机内存的 T10 节点，建议优先使用本脚本的纯 GPU FP8 KV + FlashStates frontier checkpoint 方案。
- 生产 `docker/Dockerfile` 与 `docker/run.sh` 保持不变，互不影响。
