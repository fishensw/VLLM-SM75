# v0.1.7 推理基础层

正式版从仓库根目录运行 `python3 docker/v0.1.7/build.py standard`。该入口把本目录的基础适配与 [KV 和调度补丁](../vllm-sm75-beta7/README.md) 组合成一次构建。[两种镜像的构建与验证](../v0.1.7/README.md)

| 文件 | 用途 |
| --- | --- |
| [Dockerfile](Dockerfile) | 以官方 vLLM 0.35.0 为起点，核验 SM75 扩展，编译 FlashQLA，检查 FlashInfer 版本 |
| [flashqla-sm75](flashqla-sm75/) | GDN 预填充、检查点导出及容量保护 |
| [patches](patches/) | Qwen4 原生对话、DCP、FlashInfer、GDS 和推测解码适配 |
| [apply_main_sm75.py](apply_main_sm75.py) | 按源码锚点应用 SM75 适配 |
| [check_native_chat.py](check_native_chat.py) | 复核同步与异步工具消息、模板默认行为和思考解析 |
| [第三方说明](notices/SOURCES.md) | 补丁来源与许可 |

```bash
docker run --rm -i --network none --entrypoint python3 vllm-sm75:v0.1.7 \
  -B - < docker/vllm-main-sm75/check_native_chat.py
```

单独构建本目录只得到基础适配层。v0.1.7 的镜像名称、最终参数和产物以 [正式版构建目录](../v0.1.7/) 为准。
