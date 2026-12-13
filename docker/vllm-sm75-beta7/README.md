# SM75 KV 与工作台组件

[正式镜像构建](../v0.1.7/README.md) · [配置卡](cards/README.md) · [配置选型](../../docs/configuration-v0.1.7.md) · [四卡实测](../../docs/validation/v0.1.7.md)

正式版从仓库根目录运行 `python3 docker/v0.1.7/build.py standard` 或 `python3 docker/v0.1.7/build.py ultra`。

| 文件 | 作用 |
| --- | --- |
| [0007](0007-nvfp4.patch)、[NVFP4 内核](qsa_nvfp4_sm75.py) | 主 KV 物理布局、量化写入、分页读取与 DCP 归并 |
| [0008](0008-prefill.patch)、[预填充内核](qsa_prefill_sm75.py) | 按请求分窗解量化，按设备实际长度限制访问 |
| [0009](0009-fp8-concurrency.patch) | FP8 窗口与多请求验证 |
| [0010](0010-four-way.patch) | 长预填充按整页共享预算 |
| [0011](0011-ipc-warmup.patch) | 预热 PCIe IPC 的短请求形状 |
| [profiles](profiles/) | 内置模型参数，由[配置规则](cards/card-rules.mjs)按场景组合 |
| [serve_four.py](serve_four.py) | 4 seq 快捷配置入口，支持 `--batch 5376` 和 `--batch 4096` |

## 增量构建

维护基础镜像时可用 [build.sh](build.sh) 按已有功能选择增量构建范围。脚本读取 `BASE_IMAGE` 和 `BASE_IID` 校验父镜像，输出未打标签的镜像 ID。已有兼容工作台基础镜像时，直接使用[正式版 Ultra 配方](../v0.1.7/Dockerfile.ultra)。

启动后可从 `--kv-cache-dtype` 查看实际 KV 精度，从模型 API 读取本次启动的上下文长度。
