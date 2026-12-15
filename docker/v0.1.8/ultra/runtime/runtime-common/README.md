# 27B 共用 GDN 元数据优化

这两个选项只减少元数据准备工作，FP8 与 NVFP4 共用。权重格式、GDN/卷积/普通 attention 算术、调度与投机实现保持原样。默认均关闭。

| 开关 | 行为 |
| --- | --- |
| `SM75_GDN_DECODE_STAGE=1` | A1：非投机 B1 decode 用一次整数 Triton kernel，直接写入原 `non_spec_state_indices_tensor` 和 `non_spec_query_start_loc`。 |
| `SM75_GDN_SKIP_UNUSED_CHUNKS=1` | A2：实际 backend 为 `flashqla_sm75` 时，省去该 backend 不消费的 FLA chunk 索引准备与两次 H2D。 |
| `SM75_GDN_COMMON_DIAGNOSTICS=1` | 输出命中、回退与固定地址计数，首调用及每 128 次 builder 调用输出一次。 |
| `SM75_GDN_COMMON_VERIFY=1` | A1 每个 builder 的首个非 capture 调用对比原实现整数结果，成功后不再重复；GPU stream 正处于 capture 时延后校验。 |

## 安装入口

将 `sm75_gdn_runtime.py` 与 `sm75_gdn_kernels.py` 放入 Python 模块搜索路径。在当前 V2 runner 现有 `_sm75_gdn_meta.install()` 后调用：

```python
import sm75_gdn_runtime
sm75_gdn_runtime.install()
```

安装器和原文件 SHA 校验由 beta3 统一安装流程管理。两个性能开关为 `0` 时，`install()` 直接返回，不导入 Torch，不替换任何 builder 方法；不改原有 B1 投机优化。

## A1 准入与回退

- 实际 SM75，V2，text `model_type` 为 `qwen3_5_text` / `qwen3_5`，实际 activation dtype 为 FP16。HF config 中 BF16 默认声明不代替运行 dtype。Flash Next 不准入。
- DCP/PCP 均为 1；无 speculative 配置；builder 支持 FULL graph 固定缓冲。`num_reqs=num_actual_tokens=max_query_len=1`，不扩展 padded batch、混合批次或 seq2/4。
- 整数 tensor 的 dtype、device、shape、stride 和 align 表宽满足既有合同；否则完整转回原 builder，原参数不变。
- `all` / `none` 仍选表首列；`align` 读取实际 GPU `seq_lens` 得到当前列。CPU `max_seq_len` 只用于界限检查，不代替 GPU 数据。0 长度 capture 行仍选第 0 列。
- 原 builder 缓冲地址必须稳定；原生 stage 错误或地址更换报错，不静默掩盖。实际计算没有新增 float 运算。

实际调用链为 `MambaHybridModelState.prepare_attn` → `build_attn_metadata` → `GDNAttentionMetadataBuilder.build`。A1 不移走 `MambaHybridModelState` 的原状态迁移，也不修改后续 attention kernel。

## A2 consumer 与异常回退

当前 `ChunkGatedDeltaRule.forward_flashqla_sm75` 的正常路径仅传递 `cu_seqlens`，不读取 `chunk_indices` / `chunk_offsets`。这两项元数据可为 `None`；其他 prefill 元数据，包括卷积 `nums_dict`、state/mask、query 与 initial state 均不动。

原 FlashQLA 的运行时 dtype/形状检查仍生效。遇到不支持的输入时，`forward_native` 把可空 metadata 交给原 FLA；其 cumsum、KKT、solve、WY、state 与 output 子路径均在值为 `None` 时重建 chunk 索引，state 路径还重建 offsets。正确性保留，但这种少见回退可能增加 GPU→CPU 索引准备等待。`triton`、`cutedsl`、`flashinfer` backend 的原准备方法保持不变。

## 诊断语义

`SM75_GDN_COMMON_INIT` 标记实际 builder、rank、量化、层名和准入情况。`SM75_GDN_COMMON_STATS` 包含：

```text
schema, pid, rank, model_type, quantization, layer_names, cache_mode,
eligible, reason, calls, decode_hits, capture_hits, runtime_hits,
fallback_calls, last_fallback, chunk_skips, chunk_fallbacks,
oracle_count, errors, buffer_reuses, pointers
```

`capture_hits` 由 `build_for_cudagraph_capture` 的范围识别；`runtime_hits` 表示其他 metadata build，也可能包含 warmup dummy，并不直接证明完整模型 CUDA graph replay。测试必须比对 API 请求期间的日志增量。A1 `SM75_GDN_COMMON_ORACLE` 记录 state/query 精确相等；正式采样前后 `oracle_count` 应不再增长。

## 验证

CPU 合同检查不需要 Torch，覆盖支持/回退条件、align 边界、权重格式独立、固定地址、有界 oracle，以及当前 runtime 的 A2 consumer 审计：

```bash
python tests/test_beta3_runtime_gdn.py
```

GPU 小型 oracle 由统一窗口运行，不加载模型、不连接网络：

```bash
python tests/test_beta3_gdn_gpu.py --device 0
```

它使用真实 Torch、Triton、原 GDN builder，对比三种 cache mode、跨块动态 seq/new-slot、混合和投机回退、4 次真实整数图重放；另外比较 FlashQLA 与原 FLA fallback 的小型注意力输出/末状态。`--metadata-only` 可只运行 metadata 部分，结果不会声称注意力等价已经验证。

小型 oracle 不是整模型验收。两种权重格式仍需各自在已有基线条件下确认真实命中、图重放、请求输出及性能。代码交付时不预设收益。
