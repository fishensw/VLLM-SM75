# v0.1.7 推理与工作台实现

## NVFP4 主 KV

[分页与物理布局](../docker/vllm-sm75-beta7/0007-nvfp4.patch)将 Qwen4 的 QSA 主 KV 接入混合缓存规划器。每个 K 或 V 行由 128 字节 E2M1 数据和 16 字节 E4M3 尺度组成。一对 K/V 的宽度由 FP8 的 512 字节降到 288 字节。Indexer 和 DFlash2 草稿保留 FP16，GDN 状态另行计入块预算。

[预填充分派](../docker/vllm-sm75-beta7/0008-prefill.patch)保留每个请求的查询区间和页表行。GPU 上的实际序列长度限制读取。[分窗内核](../docker/vllm-sm75-beta7/qsa_prefill_sm75.py)每次处理最多 16,384 行本地历史数据，复用每设备每流 16 MiB 的 FP16 K/V 工作区。窗口内使用 FlashInfer FA2，窗口间以 FP32 合并 LSE。短查询和图捕获保留直接分页路径。

## 并发与调度

- [FP8 窗口](../docker/vllm-sm75-beta7/0009-fp8-concurrency.patch)按层使用独立的 K、V 尺度。四路 DFlash2 验证最多产生 32 行。
- [4096 预算分配](../docker/vllm-sm75-beta7/0010-four-way.patch)在满足四槽、TP4、DCP2、640 行块等条件时分配整页。5376 预算使用原生阈值调度，允许四路各取 1280，保留 256 个 token 的余量。
- [PCIe IPC 预热](../docker/vllm-sm75-beta7/0011-ipc-warmup.patch)在调优完成后让各卡按相同顺序准备 1–32 行，覆盖图捕获档位之间的短请求。
- [FlashInfer 复制修复](../docker/vllm-sm75-beta7/cards/patch_flashinfer.py)为多 token 的非阻塞拷贝复用锁页偏移表，避免乘上验证步长后生成普通 CPU 内存。保留 GPU 同步检查。

## 前缀复用

[PR #16](https://github.com/fishensw/VLLM-SM75/pull/16) 的检查点和淘汰策略适配到 vLLM 0.35.0。[FlashQLA](../docker/vllm-main-sm75/flashqla-sm75/gdn_forward.cu)在预填充期间按偏移导出检查点，并限制写入容量。[GDS 淘汰](../docker/vllm-main-sm75/patches/gds_eviction.py)结合预填充成本选择回收块。Leaf-Last 用于减少活跃前缀末端被提前回收的情况。原生 CPU KV 为可回迁的独立存储层。

## 工作台

[共享规则](../docker/vllm-sm75-beta7/cards/card-rules.mjs)按模型和场景生成参数，并校验主 KV 精度、推测解码和并发数的组合。[配置存储](../docker/vllm-sm75-beta7/cards/card-store.mjs)分别记录下次启动参数和开机默认选择。工作台在切换模型时重新读取每卡显存。

[侧栏补丁](../docker/vllm-sm75-beta7/cards/patch_sidebar.py)把 DSH 的原生滚动控制器传给工作区插槽，同时更新已安装插件及源副本。验收覆盖真实登录与创建会话，详见[验证记录](validation/v0.1.7.md)。

[顶栏和监控页](../docker/v0.1.7/metrics/engine.js)共用请求阶段计数和采样增量。输入复用优先使用 `prompt_tokens_cached_total` 和 `prompt_tokens_total`，避免把设备和外部缓存的查询重复相加。[快速会话](../docker/v0.1.7/metrics/client.js)从流式 usage 合并 token 明细，当前请求和引擎窗口独立统计。
