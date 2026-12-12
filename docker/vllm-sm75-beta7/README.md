# SM75 KV 与工作台组件

[正式镜像构建](../v0.1.7/README.md) · [卡片和迁移](cards/README.md) · [配置选型](../../docs/configuration-v0.1.7.md) · [四卡实测](../../docs/validation/v0.1.7.md)

本目录保留原有路径，供 v0.1.7 构建和旧 ID 解析使用。正式版从仓库根目录运行 `python3 docker/v0.1.7/build.py standard` 或 `python3 docker/v0.1.7/build.py ultra`。

| 文件 | 作用 |
| --- | --- |
| [0007](0007-nvfp4.patch)、[NVFP4 内核](qsa_nvfp4_sm75.py) | 主 KV 物理布局、量化写入、分页读取与 DCP 归并 |
| [0008](0008-prefill.patch)、[预填充内核](qsa_prefill_sm75.py) | 按请求分窗解量化，按设备实际长度限制访问 |
| [0009](0009-fp8-concurrency.patch) | FP8 窗口与多请求验证 |
| [0010](0010-four-way.patch) | 长预填充按整页共享预算 |
| [0011](0011-ipc-warmup.patch) | 预热 PCIe IPC 的短请求形状 |
| [profiles](profiles/) | 14 个兼容模板，由[规则表](cards/card-rules.mjs)映射到四张卡 |
| [serve_four.py](serve_four.py) | 四路独立拟合入口，支持 `--batch 5376` 和 `--batch 4096` |

## 旧基础镜像的维护入口

本目录的 [build.sh](build.sh) 保留旧版增量构建能力，输出未打标签的 ID。使用前先确认父镜像完全匹配。

- 默认从验证过的 beta6 Ultra 基线应用完整 KV 和工作台补丁。使用独立复建的同版基线时，可用 `BASE_IMAGE`、`BASE_IID` 指定父镜像及其已核实的完整 ID。
- `FROM_PREFILL=1` 对应已含 0007、0008 的旧父镜像 `573dff722f42`。
- `FROM_FOURWAY=1` 对应已含四路内核、尚未合并卡片的父镜像 `0315ea08426f`。
- 已安装四张配置卡的 `1011ed113f0e` 直接走[正式版 Ultra 配方](../v0.1.7/Dockerfile.ultra)。不要重复执行卡片迁移安装器。

旧模板名称里的历史版本用于识别迁移来源。运行时精度以实际 CLI 的 `--kv-cache-dtype` 为准，容量以当次引擎 API 为准。
