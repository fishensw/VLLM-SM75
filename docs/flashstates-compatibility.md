# vLLM 0.33.0 与 FlashStates SM75 兼容性说明

## 架构隔离原则

本仓库同时维护两条互不干扰的镜像路线：

1. **生产路线（`docker/Dockerfile`）**：固定使用 vLLM `0.30.0` + CUDA `12.9` + PyTorch `2.13.0+cu129` + FlashInfer `0.6.18`，供现有标准版与 Ultra 工作台继续使用。
2. **FlashStates 路线（`docker/Dockerfile.flashstates-sm75`）**：基于官方 vLLM `0.33.0` + CUDA `13.0` + PyTorch `2.14.0+cu130` 独立构建，叠加 FlashStates（`3cfd432`）Python overlay 与按 vLLM `0.33.0` API 重新适配的 SM75 overlay。

请勿直接修改生产 `docker/Dockerfile` 的镜像 tag 为 `v0.33.0`：vLLM `0.33.0` 仅提供 CUDA 13.0 ABI 且内部调度器、Worker 与 KV Cache Manager API 已演进，必须使用独立的 `docker/Dockerfile.flashstates-sm75` 及其专用安装器 `install_flashstates_overlay.py` 与 `install_sm75_v033_overlay.py`。

## FlashStates 关键适配点

FlashStates 修改了 vLLM `0.33.0` 的调度器、混合 KV Cache Manager、Mamba checkpoint 与前缀缓存淘汰策略。在 Turing / SM75（如 4x Tesla T10 16GB）上运行时，本分支完成了以下核心适配：

1. **`flash_qla_sm75` 原生 checkpoint 导出**：在 `vllm/third_party/flash_qla_sm75/csrc/gdn_forward.cu` 与 `fused_fwd.py` 中新增可选的 `checkpoint_offsets`、`checkpoint_rows`、`checkpoint_state` 参数，使 SM75 专用 GDN prefill 内核在单次前向中直接写出 frontier checkpoint 状态，无需退回慢速参考实现。
2. **vLLM 0.33.0 共享整合点合并**：在 `docker/flashstates-sm75/sm75-overlay/` 中将 SM75 改动按 vLLM `0.33.0` + FlashStates API 重新合并，包括 `gdn_attn.py`、`qwen_gdn_linear_attn.py`、`arg_utils.py`、`config/model.py`、`cuda_communicator.py`、`flashinfer.py`、Marlin/Firefly 路径与自动休眠/监控组件。
3. **Worker DFlash 兼容钩子与环境变量注入**：`install_sm75_v033_overlay.py` 自动补齐 `get_draft_attn_layer_names` 钩子、磁盘休眠后端注册与 `vllm.envs_sm75.apply()` 注入。
4. **32 GiB 主机内存适配**：当前镜像不包含 FlashStates 的 Mooncake host store 编译层；在 32 GiB 内存宿主上关闭大规模 CPU KV offload，直接通过 FP8 KV cache + FlashStates frontier checkpoint + GDS 淘汰即可稳定运行 262K 长上下文。

## 参数兼容性边界

以下 FlashStates 专属参数仅适用于 `docker/Dockerfile.flashstates-sm75` 构建的 vLLM `0.33.0` 镜像，不要在 v0.1.6（vLLM `0.30.0`）镜像中启用：

```text
--mamba-frontier-checkpoint
--mamba-prefill-export
--prefix-cache-eviction gds
--prefill-cost-coefficients 2.230e-5 4.34e-6
--prefix-cache-leaf-last
--prefix-cache-leaf-idle-seconds 60
```

完整的构建命令、启动脚本与 4x Tesla T10 实测数据见 [v033-flashstates-sm75.md](v033-flashstates-sm75.md)。
