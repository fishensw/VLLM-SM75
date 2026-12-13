<h1 align="center">VLLM-SM75</h1>
<p align="center">Run Qwen4 and Qwen3.8 on NVIDIA Turing GPUs with an OpenAI-compatible API and a local workbench.</p>
<p align="center">
  <a href="docs/releases/v0.1.7.en.md"><img alt="v0.1.7" src="https://img.shields.io/badge/version-v0.1.7-217346?style=flat-square"></a>
  <img alt="vLLM 0.35.0" src="https://img.shields.io/badge/vLLM-0.35.0-0969da?style=flat-square">
  <img alt="FlashInfer 0.7.6.post1" src="https://img.shields.io/badge/FlashInfer-0.7.6.post1-c26700?style=flat-square">
  <a href="https://github.com/deepseek-ai/deepseek-harness/releases/tag/dsh-v0.2.2-rc.5"><img alt="Ultra DSH 0.2.2-rc.5" src="https://img.shields.io/badge/Ultra_DSH-0.2.2--rc.5-5a46ad?style=flat-square"></a>
  <img alt="SM75" src="https://img.shields.io/badge/NVIDIA-SM75-527812?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555?style=flat-square"></a>
</p>
<p align="center"><a href="README.md">简体中文</a> · <a href="#changes">Changes</a> · <a href="#start">Quick start</a> · <a href="#profiles">Models</a> · <a href="#results">Benchmarks</a> · <a href="#docs">Docs</a></p>

| **418,560 tokens** | **2,912 tok/s** | **58.55 ms** | **188.31 tok/s** |
| :---: | :---: | :---: | :---: |
| Context per request at concurrency 4 | 4 × 64K cold prefill | Mean interval between cold stream events | Aggregate output with a reused prefix |

4 × Tesla T10 16 GiB, Qwen4-35B-A3B with NVFP4 weights and main KV, DFlash2-7, 5376-token batch budget. The KV pool and model API establish the context limit. The four-client benchmark generated 512 tokens per request. [Method and results](docs/validation/v0.1.7.md)

<a id="changes"></a>
## Changes from v0.1.6 to v0.1.7

- **Ultra workbench** — DeepSeek Harness (DSH) moves from `0.1.7-alpha.2` to [`0.2.2-rc.5`](https://github.com/deepseek-ai/deepseek-harness/releases/tag/dsh-v0.2.2-rc.5), tagged `latest` on npm at build time. Node.js moves from `22.23.2` to `24.24.0`. Ultra fixes the sign-in hang and overlapping Conversation and Trajectory tabs. The toolbar shows prefill and decode rates. Quick chat shows cached and total input tokens.
- **Ultra configuration** — Each model has a long-context card and a concurrency card. Select weights, speculative decoding and main KV precision within each card. Personal templates and 14 legacy profile IDs still work.
- **Qwen4-35B-A3B** — New support for FP8 and NVFP4 weights with DFlash2-7 or MTP4. With NVFP4 weights and DFlash2-7, choose FP8 or NVFP4 main KV and run up to four concurrent requests.
- **Qwen3.8-27B** — Adds NVFP4 weights and DSpark-7 alongside DFlash2-7 and MTP3. Main KV stays in FP8.
- **Context and prefix reuse** — With Qwen4 NVFP4 KV, the engine sizes each context at startup using available GPU memory and concurrency, up to 1,048,576 tokens for one client. FlashQLA shared-prefix checkpoints, GDS eviction and Leaf-Last are now available.
- **Inference engine** — Standard and Ultra upgrade vLLM (0.30.0 → 0.35.0), FlashInfer (0.6.18 → 0.7.6.post1) and CUDA (12.9 → 13.2.1).

<a id="start"></a>
## Quick start

Use Linux x86_64, Docker BuildKit, NVIDIA Container Toolkit and a driver compatible with CUDA 13.2. Choose one edition for these four-GPU examples. The repository ships build recipes. Supply the models and base images separately.

| Edition | Local image | Use case | Build prerequisite |
| --- | --- | --- | --- |
| Standard | `vllm-sm75:v0.1.7` | Inference API | Official vLLM 0.35.0 image |
| Ultra | `vllm-sm75:v0.1.7-ultra` | API, model management, DSH workbench, BenchLocal | Ultra base with the four-card update. See the [build guide](docker/v0.1.7/README.md) |

Run from the repository root and set your local model cache path. Existing deployments should follow [upgrade and rollback](docs/configuration-v0.1.7.md#upgrade).

```bash
export MODEL_CACHE=/srv/models/modelscope
export VLLM_API_KEY="$(openssl rand -hex 32)"
```

### Standard

The starter uses `Qwen4-35B-A3B-NVFP4` and `Qwen4-35B-A3B-Dflash2` under `$MODEL_CACHE/hub/models/RadixArk/`. Wait for model loading and first-run compilation to finish before calling the API.

```bash
docker pull vllm/vllm-openai:v0.35.0
python3 docker/v0.1.7/build.py standard
bash docker/v0.1.7/run.sh standard
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

### Ultra

Set the host NVIDIA power management library path. Open the [local workbench](http://127.0.0.1:1615/), sign in with the initial token printed by the last command, then select and start a model under Run Configuration.

```bash
python3 docker/v0.1.7/build.py ultra
export PSTATE_NVAPI_LIB=/usr/lib64/libnvidia-api.so.1
bash docker/v0.1.7/run.sh ultra
docker exec vllm-sm75-ultra node /opt/sm75-workbench/console/auth-cli.mjs show
```

<a id="profiles"></a>
## Models

| Model | Long context | Concurrent requests | Speculative decoding | Main KV |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | 1 | 2 or 4 | DFlash2-7, MTP4 | FP8, or NVFP4 with NVFP4 weights and DFlash2-7 |
| Qwen3.8-27B | 1 | 2 | DFlash2-7, MTP3, DSpark-7 | FP8 |

Four clients require Qwen4 DFlash2-7. Select weights and main KV independently. Advanced settings include DCP, GPU memory utilization, CPU KV and LMCache. [Configuration guide](docs/configuration-v0.1.7.md)

<a id="results"></a>
## v0.1.7 benchmarks · FP8 vs. NVFP4 KV

Only main KV changed. Both runs used NVFP4 weights, TP4, DCP2 and a 5376-token batch budget. Each client supplied 65,536 tokens. All four generated 2,048 tokens in total.

| Main KV | Limit per request | Cold prefill | Cold wall time | Aggregate output with prefix reuse |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 230,400 | 2,937.74 tok/s | 99.95 s | 182.27 tok/s |
| NVFP4 | 418,560 | 2,911.85 tok/s | 100.37 s | 188.31 tok/s |

At the same batch budget, NVFP4 KV provided **81.7%** more context per request than FP8 KV and took 0.42 seconds longer on the cold run. New four-client NVFP4 KV selections in Ultra prioritize capacity. The 4096-token budget and 1920-token threshold yielded **436,480 tokens per request**. Each case ran once. The largest input tested was 64K per client. Full-window stress testing remains outside this data set.

<a id="docs"></a>
## Documentation

[Release notes](docs/releases/v0.1.7.en.md) · [Build](docker/v0.1.7/README.md) · [Configuration and upgrades](docs/configuration-v0.1.7.md) · [Validation](docs/validation/v0.1.7.md) · [Kernels and cache](docs/architecture-v0.1.7.md) · [License](LICENSE)

QQ group `878924874`
