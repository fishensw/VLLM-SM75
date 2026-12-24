# Pure-RT Ultra Engine Integration Contract (`sm75-rt`)

This document defines the self-contained Pure-RT Ultra contract (`vllm-sm75-rt:v0.2.0.0-ultra`) between `rt/ultra/workbench/console/` and `/usr/local/bin/sm75-rt`, backed by [`dual_engine_adapter.mjs`](./dual_engine_adapter.mjs).

> **Pure-RT Invariant:** `vllm-sm75-rt:v0.2.0.0-ultra` contains ZERO Python ML inference packages (`torch`, `vllm`, `flashinfer`, `triton`, `humming`, `libtorch*`, `libc10*`, `libaten*`). `rt/docker/Dockerfile.rt-ultra` copies all workbench assets exclusively from `rt/ultra/`.

---

## 1. HTTP, SSE, Prometheus & Auth Contract

`sm75-server` implements the endpoints consumed by Ultra Console:

| Endpoint | Auth Contract | Response Contract | Ultra Consumer |
| :--- | :--- | :--- | :--- |
| `GET /health` | Open locally (also accepts Bearer) | `200 OK` JSON `{"status":"ok","engine_runtime":"sm75-rt","ready":true}` | `engine-ready.mjs` |
| `GET /v1/models` | `Authorization: Bearer <VLLM_API_KEY>` (when set) | OpenAI `list` containing `id`, positive `max_model_len` (even when `--max-model-len -1`), `engine_runtime: "sm75-rt"` | `engine-ready.mjs`, `server.mjs` |
| `GET /metrics` | Open locally (also accepts Bearer) | `text/plain; version=0.0.4; charset=utf-8` with `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, `vllm:spec_decode_num_accepted_tokens_per_pos_total`, `vllm:cpu_kv_offload_restored_bytes_total`, and `sm75_rt_info` | `telemetry.mjs`, `dashboard.html`, `live-summary.js` |
| `GET /monitor/spec_decode` | `x-api-key-hash: sha256(VLLM_API_KEY)` **OR** `Authorization: Bearer <VLLM_API_KEY>` | Flattened `SpecDecodeSnapshot` + `enabled`, `desired_enabled`, `pending`, `auth_required` | `server.mjs`, `dashboard.html` |
| `POST /monitor/spec_decode` | `x-api-key-hash: sha256(VLLM_API_KEY)` **OR** `Authorization: Bearer <VLLM_API_KEY>` | Toggles speculative decoding (`{"enabled": bool}`) and returns updated `SpecDecodeResponse` | `server.mjs`, `dashboard.html` |
| `POST /v1/chat/completions` | `Authorization: Bearer <VLLM_API_KEY>` (when set) | Streaming SSE & non-streaming JSON; supports `reasoning_content`, `content`, `tool_calls`, `chat_template_kwargs`, up to 8 base64 images | `server.mjs`, `benchmark-runner.mjs`, `benchlocal-proxy.mjs` |
| `POST /v1/completions` | `Authorization: Bearer <VLLM_API_KEY>` (when set) | Streaming SSE & non-streaming text completions | OpenAI clients |

### Startup Capacity Log Regex Contract

`standalone.mjs` (`markReady`) and `card-store.mjs` (`getRuntime`) parse engine logs with:

```regex
/GPU KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x/
```

---

## 2. Pure-RT CLI Flag Mapping (`Ultra Profile` -> `/usr/local/bin/sm75-rt`)

| Ultra Profile / Card Field | `sm75-rt` Flag | Default / Notes |
| :--- | :--- | :--- |
| `args[0]` | `--model <path>` | Local HF checkpoint directory |
| `--served-model-name` | `--served-model-name <name>` | Exposed in `/v1/models` and `/metrics` |
| `profile.modelFamily` | `--arch qwen4\|qwen38` | All 4 preset cards covered |
| `profile.format` | `--quant fp8\|nvfp4` | Decoupled from KV dtype & SpecMode |
| `profile.denseQuant` | `--dense-quant int8-group128\|w8a16\|fp16` | Default `int8-group128` |
| `profile.lmHeadQuant` | `--lm-head-quant w8a16\|fp16\|int8-group128` | Default `w8a16` |
| `--kv-cache-dtype` | `--kv-cache-dtype fp16\|fp8\|nvfp4` | Free matrix across all models & spec modes |
| `--max-model-len` | `--max-model-len -1\|N` | `-1` auto-max across ALL spec modes |
| `--max-num-seqs` | `--max-num-seqs <N>` | `[1, 64]` |
| `--max-num-batched-tokens` | `--max-num-batched-tokens <N>` | Chunked prefill token budget |
| `--long-prefill-token-threshold` | `--long-prefill-token-threshold <N>` | Mixed prefill/decode threshold |
| `--gpu-memory-utilization` | `--gpu-memory-utilization <F>` | `[0.2, 0.98]` |
| `--kv-offloading-size` | `--cpu-kv-offload-gib <F>` | Native Tier-2 pinned host KV offload |
| `--speculative-config` | `--spec-method off\|mtp\|dflash2\|dspark`, `--draft-model`, `--num-spec-tokens` | Full spec matrix |
| `--hf-overrides` (`num_experts_per_tok`) | `--moe-top-k <K>` | Strongly couples Watch Your Norms (`token_alpha`) when `K != 8` |
| `--tensor-parallel-size` / `--enable-expert-parallel` / `--decode-context-parallel-size` / `--data-parallel-size` | `--tp`, `--ep`, `--dcp`, `--dp` | Adaptive SM75 topology |
| `--tool-call-parser` | `--parser qwen4\|qwen3-coder` | Streaming JSON + XML tool parser |
| `VLLM_API_KEY` (env) | `VLLM_API_KEY` (env) | Strictly in env, never in `argv` |
