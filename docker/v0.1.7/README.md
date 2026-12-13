# v0.1.7 本地构建

[使用说明](../../README.md#start) · [配置](../../docs/configuration-v0.1.7.md) · [验收](../../docs/validation/v0.1.7.md)

在仓库根目录使用 Linux x86_64、Docker BuildKit 和 Python 3.10+。构建脚本只复制清单中的文本文件，先按镜像 ID 验收，再添加本地标签。构建期间不读取运行容器、用户配置、模型或登录信息，也不会启动或切换现网服务。

| 构建目标 | 已验证父镜像 | 本地结果 |
| --- | --- | --- |
| Standard | `vllm/vllm-openai:v0.35.0` | `vllm-sm75:v0.1.7` |
| Ultra | 已整合四张卡片的 `vllm-sm75:v0.1.7-ultra-beta7`，ID 前缀 `1011ed113f0e` | `vllm-sm75:v0.1.7-ultra` |

<a id="standard"></a>
## Standard

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7 \
  -B /opt/sm75-release/release.py standard --verify
```

验收时官方基础镜像的仓库摘要为 `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`。脚本比对本地镜像 ID，仓库摘要与本地镜像 ID 属于两个不同字段。

[基础层](../vllm-main-sm75/README.md)从源码编译 FlashQLA，核验 vLLM 扩展的 SM75 支持。[Standard 构建尾段](Dockerfile.standard)依次应用 0007–0011，安装分窗预填充、KV 规划和锁页复制修复。直接启动镜像时入口为 `vllm serve`。[run.sh](run.sh) 使用 `sm75-serve-four` 提供 Qwen4 NVFP4 的 4 seq 快捷配置。

<a id="ultra"></a>
## Ultra

Ultra 走增量构建，需提前导入包含工作台的兼容基础镜像。Standard 不能代替这个输入。源码包不含旧镜像、Node 运行时、模型或第三方二进制包。

```bash
docker image inspect vllm-sm75:v0.1.7-ultra-beta7 --format '{{.Id}}'
python3 docker/v0.1.7/build.py ultra
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.7-ultra \
  -B /opt/sm75-release/release.py ultra --verify
```

[Ultra 配方](Dockerfile.ultra)直接在镜像层内更新 DSH 原生侧栏、已安装的 SM75 插件和插件源副本。工作台版本、镜像标签、BenchLocal 引擎标识和元数据一并更新。构建时检查三个前端文件的摘要、90 个客户端包和四张场景卡。[浏览器验收](../vllm-sm75-beta7/cards/README.md)另用临时实例完成。

[监控与布局安装器](metrics/install_metrics.py)安装顶栏统计、会话用量和标签适配。构建时运行[计数回归测试](metrics/test-metrics.mjs)。在隔离浏览器测试中设置 `SM75_TEST_TOOLBAR=1`，可额外检查六组窗口尺寸、两枚原生标签的点击、流式计数回放和单路至四路的容量预览。

## 构建目录

| 文件 | 用途 |
| --- | --- |
| [build.py](build.py) | 校验父镜像，生成最小构建目录并验证产物 |
| [Dockerfile.standard](Dockerfile.standard) · [Dockerfile.ultra](Dockerfile.ultra) | 分别组装推理服务和工作台镜像 |
| [run.sh](run.sh) | 用本地模型缓存启动四卡示例 |
| [release.py](release.py) · [engine.sha256](engine.sha256) | 核验运行时版本、推理源码与 GPU 架构 |
| [metrics](metrics/) | 顶栏与会话统计、布局和回归测试 |

## 复核与重建

- [build.py](build.py) 中列出已验证父镜像的完整 ID。镜像只是本地改名时传入 `--base`。自行重建的基础镜像需独立核对后指定 `--base-id sha256:…`，后续核心源码和侧栏摘要校验仍生效。
- 正式标签已存在时默认拒绝覆盖。使用 `python3 docker/v0.1.7/build.py ultra --iidfile ./candidate.iid` 可只输出待验收的镜像 ID。文件名必须是新路径。
- 使用 `python3 docker/v0.1.7/build.py standard --context ./context-standard` 可仅导出最小构建目录。将参数改为 `ultra` 也可导出 Ultra 目录。需要独立构建机时在导出目录运行 `docker build --network=none --iidfile ../candidate.iid .`。先按脚本核对父镜像 ID。
- [engine.sha256](engine.sha256) 覆盖两版共用的 16 个推理源码文件。[release.py](release.py) 还检查依赖版本和 CUDA cubin。只有本项目编译的 FlashQLA 扩展要求仅含 `sm_75`。官方通用扩展允许包含其他架构。
