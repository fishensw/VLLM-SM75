# v0.1.7 配置速查

[快速启动](../README.md#start) · [镜像构建](../docker/v0.1.7/README.md) · [实测数据](validation/v0.1.7.md) · [升级回退](#upgrade)

## 按使用场景选配置

| 模型 | 场景 | 默认权重 | 默认主 KV | 默认并发 |
| --- | --- | --- | --- | ---: |
| Qwen4-35B-A3B | 长上下文 | NVFP4 | NVFP4 | 1 |
| Qwen4-35B-A3B | 多并发 | FP8 | FP8 | 4 |
| Qwen3.8-27B | 长上下文 | NVFP4 | FP8 | 1 |
| Qwen3.8-27B | 多并发 | FP8 | FP8 | 2 |

四张卡默认使用 DFlash2-7。Qwen4 多并发卡可切到双路。默认的 FP8 权重配置使用共享 KV 池，单请求上限为 262,144 tokens。需要四路各自拥有更长上下文时，选择 NVFP4 权重、DFlash2-7 和“自动”主 KV，启动后查看每路实际容量。

- **保存下次启动** 只写入当前卡的选择，不重启服务。**应用并重启** 会检查模型、GPU、缓存和在途请求。**设为开机默认** 锁定已保存的组合。
- Qwen4-35B-A3B 可选 DFlash2-7、MTP4 或关闭推测解码。四路要求 DFlash2-7。
- Qwen3.8-27B 可选 DFlash2-7、MTP3、DSpark-7 或关闭推测解码。DSpark-7 仅适用于此模型。FP8 权重搭配 DSpark 上限为 196,608，其余内置组合上限为 262,144。上限包含输入、模板和输出。

<a id="models"></a>
## 模型文件

`MODEL_CACHE` 指向 ModelScope 缓存根目录。下面是 `$MODEL_CACHE/hub/models/` 下的相对路径。只需准备所选组合的主模型与外置草稿，目录名区分大小写。

| 模型 | FP8 权重 | NVFP4 权重 |
| --- | --- | --- |
| Qwen4 | `Qwen/Qwen4-35B-A3B-FP8` | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| Qwen3.8 | `Qwen/Qwen3.8-27B-FP8` | `RadixArk/Qwen3.8-27B-NVFP4` |

| 解码方式 | Qwen4 | Qwen3.8 |
| --- | --- | --- |
| DFlash2 | `RadixArk/Qwen4-35B-A3B-Dflash2` | `incoai/Qwen3.8-27B-DFlash2` |
| DSpark-7 | 不支持 | `RadixArk/Qwen3.8-27B-DSpark` |
| MTP | 使用主权重中的 MTP4 | 使用主权重中的 MTP3 |

<a id="capacity"></a>
## 长上下文和四路预算

下表仅适用于 4 × T10、Qwen4 NVFP4 权重、DFlash2-7、TP4、PCP1、DCP2、显存比例 0.91。容量按每次启动的实际 KV 块计算，四张 GPU 的容量不可再相加。

| 使用重点 | 批预算 | 长预填充阈值 | FP8 KV 每路 | NVFP4 KV 每路 |
| --- | ---: | ---: | ---: | ---: |
| 四路容量 | 4096 | 1920 | 240,640 | 436,480 |
| 四路流式输出 | 5376 | 1280 | 230,400 | 418,560 |

使用 NVFP4 KV 时，5376 档在四路 64K 下将平均流式间隔从 97.34 降到 58.55 ms，平均首字多等 7.35 秒。Standard 四路入口默认 5376，执行 `SM75_BATCH=4096 bash docker/v0.1.7/run.sh standard` 可切换。Ultra 新选四路 NVFP4 KV 默认“自动最大 · 容量优先”，也可在“上下文”中切到“自动拟合 · 流式优先”。手动指定时，按权重、解码方式、KV 精度和并发数分别设置长度。

单路和双路使用独立的启动规划。Qwen4 NVFP4 KV 保持 `--max-model-len -1`，由引擎按各卡可用显存、空块预留和混合组需求计算。历史单路上限 1,048,576，双路每路 942,080。原生上限、历史参考、当前引擎可用长度为三个不同数值。实际运行看 `/v1/models` 的 `max_model_len`。共享池的单请求限制不保证每一路同时达到该值。重复前缀节省预填充计算，不增加独立请求的保证容量。

<a id="metrics"></a>
## 顶栏与会话统计

快速会话的 P 根据未命中输入量和首字时间估算，D 根据实际生成 token 与首字后耗时计算。会话底部给出本次命中量和输入总数。输出长度不参与输入缓存命中率计算。首次提问或前缀太短可能显示 0%，缺少统计时显示“—”。

其他页面的 P/D 优先采用引擎请求计时，缺少计时时使用采样窗口的吞吐，最近有效速率保留至多 60 秒。顶栏命中按该时段输入 token 加权。KV 表示引擎的缓存占用率。切换引擎或采样失效时清除旧值。

## 高级参数

| 参数 | 四卡内置建议 | 修改时注意 |
| --- | --- | --- |
| TP / PCP / DCP | Qwen4 四路为 4 / 1 / 2 | Qwen3.8 使用 DCP1。不要直接把 Qwen4 的并行参数复制给其他模型 |
| 显存比例 | `--gpu-memory-utilization 0.91` | 改动后重启再读容量。模型、批预算和图捕获都会占显存 |
| 主 KV | `--kv-cache-dtype fp8` 或 `nvfp4` | NVFP4 KV 当前限 Qwen4 NVFP4 权重 + DFlash2-7。Indexer 和外置草稿 KV 保持 FP16 |
| 前缀缓存 | GDS、Leaf-Last、共享检查点 | 关闭前缀缓存前先关依赖项。GDS 是前缀淘汰策略 |
| 原生 CPU KV | `--kv-offloading-backend native --kv-offloading-size 16` | 16 GiB 为可回迁的前缀缓存，不折算为 GPU 在途上下文 |
| LMCache | 默认关闭 | 须使用 FP8 主 KV，关闭推测解码及原生 CPU KV。切换前检查内存、磁盘、端口和电源模式 |
| 电源管理 | Ultra 内置卡使用 P-State | 指定匹配宿主驱动的 `PSTATE_NVAPI_LIB`，避免多个控制器管理同一张卡 |

少于四卡的主机应按实际模型、KV 头数及显存单独验证。Standard 支持直接传递 `vllm serve` 的模型名和参数。这里没有双卡容量或性能承诺。

<a id="upgrade"></a>
## 升级与回退

1. 保存原镜像 ID、启动参数和挂载。等待在途请求和工作台任务结束。停服务后成组备份 `/data`、`/data/cache`、`/dsh/home`、`/dsh/workspace`，包括配置、SQLite 和同代 WAL 文件。数据目录含凭据，不要上传。
2. 首次升级先用数据副本验证。旧 Ultra 沿用原卷、API 密钥和登录设置，不要套用首页生成新密钥的命令。DSH 会调整 home 和 workspace 目录所有者及权限，只挂载专用目录。
3. 核对默认卡、实际模型与并发数。登录工作台，检查侧栏、新会话、输入框和刷新。模型启动后确认 `/health`、`/v1/models`、普通及流式请求。
4. 需要回退时，停止新实例并单独保存新数据，用原镜像、原启动参数和整组备份恢复。只恢复 `profiles.json` 不会恢复数据库里的默认选择。
