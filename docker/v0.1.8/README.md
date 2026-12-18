# v0.1.8-beta2 本地构建

[使用说明](../../README.md#start) · [发布说明](../../docs/releases/v0.1.8-beta2.zh-CN.md) · [验收记录](../../docs/validation/v0.1.8-beta2.md)

在仓库根目录使用 Linux x86_64、Docker BuildKit 和 Python 3.10+。`v0.1.8-beta2` 在 `vllm-sm75:v0.1.7` 基础之上从源码编译全部 6 个 `sm_75` CUDA 扩展，并独立构建两阶段可缓存的自包含 Ultra 工作台。

| 步骤 | 构建目标 | 父镜像 | 本地结果 |
| --- | --- | --- | --- |
| 1 | `v0.1.7` 基座 | 官方 `vllm/vllm-openai:v0.35.0` | `vllm-sm75:v0.1.7` |
| 2 | Standard | `vllm-sm75:v0.1.7` | `vllm-sm75:v0.1.8-beta2` |
| 3 | Ultra | `vllm-sm75:v0.1.8-beta2` | `vllm-sm75:v0.1.8-ultra-beta2` |

## 1. 构建与校验

```bash
# 如本地尚未构建 vllm-sm75:v0.1.7，先执行：
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard

# 1. 构建并离线校验 Standard（编译 6 个 sm_75 扩展 + Opt 1-6 引擎优化）
python3 docker/v0.1.8/build.py standard
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.8-beta2 \
  -B /opt/sm75-release/release_v018.py standard --verify

# 2. 构建并离线校验 Ultra（两阶段缓存运行时层，内置 Node 24.24.0 / DSH 0.2.2-rc.5 / BenchLocal 运行时）
python3 docker/v0.1.8/build.py ultra
docker run --rm --network none --entrypoint python3 vllm-sm75:v0.1.8-ultra-beta2 \
  -B /opt/sm75-release/release_v018.py ultra --verify
```

国内镜像源加速构建 Ultra（所有下载均执行 SHA-256 校验）：

```bash
python3 docker/v0.1.8/build.py ultra \
  --build-arg NODE_BASE_URL=https://npmmirror.com/mirrors/node \
  --build-arg NPM_REGISTRY=https://registry.npmmirror.com
```

> 后续仅迭代工作台或版本标签时，`Dockerfile.ultra` 的两阶段结构会自动命中 `runtime` 阶段缓存（或可通过 `--build-arg RUNTIME_IMAGE=<本地运行时镜像>` 离线秒级复用），无需重复下载 Node / DSH / BenchLocal 运行时。

## 2. 真机 GPU 核回归

```bash
docker run --rm --gpus device=0 --entrypoint python3 vllm-sm75:v0.1.8-beta2 \
  /opt/sm75-release/test_v018_kernels.py
```

## 3. 快速启动（支持 TP4 / TP8）

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1

# 4 卡启动（默认）
bash docker/v0.1.8/run.sh ultra

# 8 卡启动（自动设置 --shm-size 64g、0..7 GPU、DCP=4 与大批预算）
SM75_TP=8 bash docker/v0.1.8/run.sh standard
```

## 构建目录

| 文件 / 目录 | 用途 |
| --- | --- |
| [build.py](build.py) | 导出白名单最小构建上下文并计算 SHA-256 哈希 |
| [Dockerfile.standard](Dockerfile.standard) · [Dockerfile.ultra](Dockerfile.ultra) | Standard（6 个 SM75 扩展）与两阶段可缓存自包含 Ultra 构建配方 |
| [build_extensions.py](build_extensions.py) | 统一编译 6 个仅含 `sm_75` 的 CUDA 扩展 |
| [apply_v018_sm75.py](apply_v018_sm75.py) · [sm75_config.py](sm75_config.py) | 统一配置源与上游适配逻辑 |
| [release_v018.py](release_v018.py) · [test_v018_kernels.py](test_v018_kernels.py) | 离线门禁与真机 GPU 核函数回归 |
| [run.sh](run.sh) | 4 卡 / 8 卡示例启动脚本 |
| [ultra/](ultra/) | 脱敏工作台源码、4/8 卡规则引擎、DSH 统一快速会话与 BenchLocal 运行时构建配方 |
