# v0.1.7 本地构建

[使用说明](../../README.md#start) · [配置](../../docs/configuration-v0.1.7.md) · [验收](../../docs/validation/v0.1.7.md)

在仓库根目录使用 Linux x86_64、Docker BuildKit 和 Python 3.10+。Standard 与 Ultra 均支持**从源码完整独立构建**，不依赖任何历史测试镜像，不读取运行容器、用户配置、模型或登录信息，也不会启动或切换现网服务。

| 构建目标 | 父镜像 | 本地结果 |
| --- | --- | --- |
| Standard | 官方 `vllm/vllm-openai:v0.35.0` | `vllm-sm75:v0.1.7` |
| Ultra | 上一步构建的 `vllm-sm75:v0.1.7`（`e29a609693b4`） | `vllm-sm75:v0.1.7-ultra` |

<a id="standard"></a>
## 1. Standard（`vllm-sm75:v0.1.7`）

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7 \
  -B /opt/sm75-release/release.py standard --verify
```

验收时官方基础镜像的仓库摘要为 `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`。脚本比对本地镜像 ID，仓库摘要与本地镜像 ID 属于两个不同字段。

[基础层](../vllm-main-sm75/README.md)从源码编译 FlashQLA，核验 vLLM 扩展的 SM75 支持。[Standard 构建尾段](Dockerfile.standard)依次应用 0007–0011，安装分窗预填充、KV 规划和锁页复制修复。直接启动镜像时入口为 `vllm serve`。[run.sh](run.sh) 使用 `sm75-serve-four` 提供 Qwen4 NVFP4 的 4 seq 快捷配置。

<a id="ultra"></a>
## 2. Ultra（`vllm-sm75:v0.1.7-ultra`）

Ultra 直接以正式版 Standard 镜像（`vllm-sm75:v0.1.7`）为父镜像，在构建期完成全部工作台组件组装：
- 下载并校验 **Node.js `24.24.0` LTS**（SHA-256 强校验）与 **`nvidia-pstated v1.0.9`**（SHA-256 强校验）；
- 安装 **`@deepseek-ai/dsh@0.2.2-rc.5`** 与 **`pnpm@11.7.0`**，并恢复 `node-pty` `spawn-helper` 权限；
- 多阶段编译 **`host-broker`**（基于 Go 标准库源码 `ultra/workbench/benchlocal-verifiers/host-broker.go`，零预编译二进制入库）；
- 安装脱敏工作台源码（`ultra/workbench/` 与 `ultra/runtime/`），由 14 份基础模板自动生成 4 张场景卡（均支持 `1/2/4` 及手动并发与 `pstated` 电源管理）；
- 装配 DSH 原生侧栏、SM75 品牌与下载插件、1 秒峰值纯整数顶栏、吞吐趋势图修复与 PCIe `GiB/s` 换算，并写入 `io.sm75.benchlocal.execution=ondemand-v1` 标签。

```bash
python3 docker/v0.1.7/build.py ultra
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7-ultra \
  -B /opt/sm75-release/release.py ultra --verify
```

如需在镜像源环境下加速下载，可通过 `--build-arg` 指定镜像站（SHA-256 校验同样生效）：

```bash
python3 docker/v0.1.7/build.py ultra \
  --build-arg NODE_BASE_URL=https://mirrors.tuna.tsinghua.edu.cn/nodejs-release \
  --build-arg NPM_REGISTRY=https://registry.npmmirror.com
```

构建期自动运行全套门禁：`patch_sidebar.py`、`metrics/install_metrics.py`、`release.py ultra --verify`、[计数回归测试](metrics/test-metrics.mjs)（含看板 DOM ID 完整性校验）、四卡规则与 UI 测试（含 `1/2/4` 并发与 `pstated` 电源校验）、`node --check` 与 `verify-client-bundles.mjs`（90/90 客户端包）。

## 3. 隔离浏览器验收与发布校验流程

1. **隔离浏览器回归（不触碰现网数据与 GPU）**
   - 用空白临时目录启动 `vllm-sm75:v0.1.7-ultra`（仅监听 `127.0.0.1:19615`，`SM75_AUTO_START=0`）；
   - 运行 `SM75_TEST_TOOLBAR=1 node docker/vllm-sm75-beta7/cards/test-dsh.mjs <chromium> <token-file>`，验收真实登录、DSH 侧栏、六组窗口尺寸（900–1920px）、流式纯整数顶栏与四卡 1/2/4 并发容量预览。
2. **同步清单与校验摘要**
   - 核对 `docs/releases/v0.1.7-manifest.json` 中的 `local_image_id` 与 `context_hash`、`docs/validation/v0.1.7.md` 及中英文发布说明。
   - 若宿主机启用了 BenchLocal 按需执行，切换新镜像后需更新启动器绑定的目标镜像 ID 并重启宿主机启动器服务。

## 构建目录

| 文件 / 目录 | 用途 |
| --- | --- |
| [build.py](build.py) | 校验父镜像，生成白名单最小构建上下文并验证产物 |
| [Dockerfile.standard](Dockerfile.standard) · [Dockerfile.ultra](Dockerfile.ultra) | 分别独立构建推理服务与完整工作台镜像 |
| [run.sh](run.sh) | 用本地模型缓存启动 Standard 或 Ultra 四卡示例 |
| [release.py](release.py) · [engine.sha256](engine.sha256) | 核验运行时版本、16 个推理源码摘要与 SM75 cubin |
| [metrics/](metrics/) | 1 秒峰值顶栏、吞吐趋势图、PCIe `GiB/s`、布局与回归测试 |
| [ultra/](ultra/) | 独立构建 Ultra 所需的全部脱敏工作台、运行时脚本与 `host-broker.go` 源码 |

## 复核与候选构建

- 正式标签已存在时默认拒绝覆盖。使用 `python3 docker/v0.1.7/build.py ultra --iidfile ./candidate.iid` 可只输出待验收的镜像 ID；验证通过后再手动 `docker image tag`。
- 自行重建 `vllm-sm75:v0.1.7`（Standard）后，若其镜像 ID 变化，构建 Ultra 时传入 `--base-id "$(docker image inspect vllm-sm75:v0.1.7 --format '{{.Id}}')"`，后续核心源码、侧栏与客户端包校验仍全部生效。
- 使用 `python3 docker/v0.1.7/build.py standard --context ./ctx-standard` 或 `ultra --context ./ctx-ultra` 可仅导出最小构建目录用于独立构建机。
- [engine.sha256](engine.sha256) 覆盖两版共用的 16 个推理源码文件。[release.py](release.py) 还检查依赖版本和 CUDA cubin：本项目编译的 FlashQLA 扩展要求仅含 `sm_75`，官方通用扩展允许包含其他架构。
