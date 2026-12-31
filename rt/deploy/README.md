# VLLM-SM75-RT `v0.2.2` Reproducible Deployment Suite (`rt/deploy/`)

Ready-to-run, zero-private-IP Docker Compose templates and environment profiles for NVIDIA Turing (`sm_75`) deployments across 2–8 GPUs.

## Available Profiles

| Profile | Hardware Target | Topology / Preset | `SHM_SIZE` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| [`4xT10.env`](./4xT10.env) | 4× Tesla T10 (16 GiB, 56 SM) | `4xt10-peak` (`TP=4, EP=4, DCP=2`) | `4g` | Default peak 4-GPU single-island profile; T10 P8 enabled |
| [`8xT10-G292-DP2TP4.env`](./8xT10-G292-DP2TP4.env) | 8× Tesla T10 Dual-Socket (e.g. G292) | `8xt10-dp2tp4` (`DP=2 × TP=4`) | `4g` | **Recommended** for dual-socket 8×T10: keeps each TP=4 island intra-NUMA |
| [`8xT10-G292-TP8.env`](./8xT10-G292-TP8.env) | 8× Tesla T10 Dual-Socket (e.g. G292) | `8xt10-tp8` (`TP=8`) | `4g` | Max single-request capacity; uses dynamic NUMA-safe NCCL (never `SYS`) |
| [`2x2080Ti-22G.env`](./2x2080Ti-22G.env) | 2× RTX 2080 Ti 22 GiB (68 SM) | `24g` (`TP=2`) | `2g` | Auto-detects 68 SM & 22 GiB VRAM; cleanly skips `nvidia-pstated` |
| [`4xT4.env`](./4xT4.env) | 4× Tesla T4 (16 GiB, 40 SM) | `4xt10-peak` (`TP=4`) | `4g` | Auto-detects 40 SM; cleanly skips `nvidia-pstated` |

All profiles preserve the `v0.2.2` invariants:
- Default **FP8 KV cache** (`KV_CACHE_DTYPE=fp8`)
- Default **FP16 dense & LM head** (`DENSE_QUANT=fp16`, `LM_HEAD_QUANT=fp16`; opt-in `--precision-mode int8_speed` available for Turing INT8 acceleration)
- Default **SSD KV cache OFF**
- Optional, mutually exclusive speculative decoding (**DFlash2 / MTP**, OFF by default)
- Default **`.sm75pack` cache cap**: `PACK_CACHE_MAX_GB=0` disables the hard GB cap in headless CLI presets (in Ultra Web Console, smart pack quota supports `auto` / `manual` / `unlimited` modes)
- **Zero static `NCCL_P2P_LEVEL=SYS` or `NCCL_IGNORE_CPU_AFFINITY=1`**: `sm75-rt` probes real `HostTopology` at startup and sets topology-safe NCCL variables dynamically.
- **No GPU overclocking**: local experimental overclocking is NOT a project default.

---

## Step 1: Host Preflight (`doctor --preflight`)

Run all **9 structured host preflight checks** before deploying (checks Driver/CUDA/SM75, PCIe/Switchtec/P2P/UVA, NUMA dual-root-complex + 8-GPU `DP2xTP4` vs `TP8` advice, `/dev/shm` sizing, cgroup v1/v2 RAM, `RLIMIT_MEMLOCK`/`RLIMIT_NOFILE`, dynamic NCCL env, storage/model/`.sm75pack` free space, and informational T10 NVAPI support):

```bash
docker run --rm --gpus all --ipc=host --shm-size=4g \
  -v /srv/models:/models:ro \
  -v /var/cache/sm75-pack:/var/cache/sm75-pack \
  vllm-sm75-rt:v0.2.2-standard \
  doctor --preflight --model-dir /models --pack-cache-dir /var/cache/sm75-pack
```

For machine-readable CI/automation output, append `--json`:

```bash
docker run --rm --gpus all --ipc=host --shm-size=4g \
  vllm-sm75-rt:v0.2.2-standard \
  doctor --preflight --json
```

> **Why `--shm-size=4g` matters**: Docker defaults `/dev/shm` to `64 MiB`, which triggers `ncclSystemError (status 2)` on multi-GPU collectives. `doctor --preflight` check #4 flags `/dev/shm < 2 GiB` immediately before engine startup.

---

## Step 2: Deploy

Copy the closest `.env` profile, set `MODEL_DIR`, `MODEL_PATH`, and a strong `VLLM_API_KEY`, then launch either **Ultra** (Web Console `:1616` + OpenAI/Anthropic API `:8000`) or **Standard** (headless API `:8000` only):

```bash
cp rt/deploy/4xT10.env ./my-sm75.env
# Edit MODEL_DIR, MODEL_PATH, VLLM_API_KEY in ./my-sm75.env

# Option A: Ultra (Web Console + Chat + Monitor + SpeedTest + DSH 0.4.0-rc.2 + BenchLocal)
docker compose --env-file ./my-sm75.env -f rt/deploy/docker-compose.yml --profile ultra up -d

# Option B: Standard (Headless API only, zero Python / PyTorch / vLLM)
docker compose --env-file ./my-sm75.env -f rt/deploy/docker-compose.yml --profile standard up -d
```

For Tesla T10 hosts that require `nvidia-pstated` idle P8 savings, bind-mount the host NVAPI library if it is not automatically injected by NVIDIA Container Toolkit:

```yaml
# Optional volume override for Tesla T10 hosts without auto-injected NVAPI:
- /usr/lib64/libnvidia-api.so.1:/usr/lib64/libnvidia-api.so.1:ro
```

Non-T10 GPUs (`RTX 2080 Ti`, `Tesla T4`, `Titan RTX`) automatically skip `nvidia-pstated` without errors.

### Optional: Enable BenchLocal On-Demand Verifier (`host-broker`)

To run sandboxed BenchLocal verification suites (`bugfind-15`, `cli-40`, `hermesagent-20`) without exposing `/var/run/docker.sock` inside Ultra, install the fixed host launcher from `rt/deploy/benchlocal.sh` (defaults to `CONTAINER_NAME=sm75-rt-ultra` and `IMAGE=vllm-sm75-rt:v0.2.2-ultra`):

```bash
# 1. Install and start the host-broker service (requires root on the host)
sudo bash rt/deploy/benchlocal.sh install

# 2. Print the host control socket directory (contains control.sock)
bash rt/deploy/benchlocal.sh path
```

Bind-mount that printed directory to `/run/sm75-benchlocal` in `sm75-rt-ultra` (see the commented optional volume line in [`rt/deploy/docker-compose.yml`](./docker-compose.yml)), then restart Ultra. `sm75-console` automatically connects to `/run/sm75-benchlocal/control.sock`.

### Optional: CUDA 13.0 Flavor (`v0.2.2-cu13-*`, Driver `>= 580`)

All 5 `.env` hardware profiles default to CUDA 12.4 (`v0.2.2-{standard,ultra}`, Driver `>= 550`). To deploy the CUDA 13.0 build instead, override the two image tags in `./my-sm75.env` and pass `IMAGE` when installing the optional BenchLocal `host-broker`:

```bash
# In ./my-sm75.env:
SM75_STANDARD_IMAGE=vllm-sm75-rt:v0.2.2-cu13-standard
SM75_ULTRA_IMAGE=vllm-sm75-rt:v0.2.2-cu13-ultra

# Optional BenchLocal host-broker bound to CUDA 13.0 Ultra:
sudo IMAGE=vllm-sm75-rt:v0.2.2-cu13-ultra bash rt/deploy/benchlocal.sh install
```

---

## Step 3: Verify & Capture Reproducibility Manifest

```bash
# 1. Health & effective runtime config
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer ${VLLM_API_KEY}" http://127.0.0.1:8000/v1/runtime/config

# 2. Export reproducibility manifest (GPU props, HostTopology, build-manifest SHA-256, config fingerprint)
docker exec sm75-rt-standard sm75-rt plan \
  --model /models/Qwen4-35B-A3B-NVFP4 --arch qwen4 --quant nvfp4 --manifest

# 3. Inspect container build provenance
docker exec sm75-rt-standard cat /opt/sm75/build-manifest.json
```

---

## Step 4: Upgrade (`v0.2.1` / `v0.2.2-beta*` → `v0.2.2`)

Upgrading an existing `v0.2.1` or `v0.2.2-beta*` deployment is non-destructive:

1. Keep your existing `/data` (`CONSOLE_DATA_DIR`) and `/var/cache/sm75-pack` (`PACK_CACHE_DIR`) volumes intact.
2. Pull or build `vllm-sm75-rt:v0.2.2-standard` and `vllm-sm75-rt:v0.2.2-ultra`.
3. Update `SM75_STANDARD_IMAGE` / `SM75_ULTRA_IMAGE` in your `.env` file, and remove any legacy static `NCCL_P2P_LEVEL=SYS` or `NCCL_IGNORE_CPU_AFFINITY=1` overrides.
4. Run `docker compose --env-file ./my-sm75.env -f rt/deploy/docker-compose.yml --profile ultra up -d`.
5. `sm75-console` automatically runs idempotent transactional `PRAGMA user_version` SQLite migrations on startup while preserving all existing users, API keys, chat history, profiles, and benchmark runs.
