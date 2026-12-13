# Third-party notices

The SM75 FlashQLA, FlashInfer and DFlash2 transport patches adapt [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/docker/sm75). Retain the [Apache license](weicj-LICENSE) and [FlashQLA MIT notice](flashqla-LICENSE) when redistributing the corresponding sources.

The v0.1.7 Standard build uses the native extensions in the official vLLM 0.35.0 base image. This source distribution does not include prebuilt extensions, compiled Go binaries, model weights or Docker images.

The standalone v0.1.7 Ultra build (`docker/v0.1.7/Dockerfile.ultra`) installs Node.js 24.24.0 LTS (MIT), `@deepseek-ai/dsh@0.2.2-rc.5` and `pnpm@11.7.0` from npm, and downloads the unmodified `nvidia-pstated v1.0.9` release binary (GPL-3.0-only, [sasha0552/nvidia-pstated](https://github.com/sasha0552/nvidia-pstated), see `docker/v0.1.7/ultra/runtime/nvidia-pstated.NOTICE`) at build time. Retain the BenchLocal (`LICENSE-BenchLocal`) and Moby seccomp profile (`LICENSE-Moby-profiles`) notices under `docker/v0.1.7/ultra/workbench/` when redistributing.
