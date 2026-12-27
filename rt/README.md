# VLLM-SM75-RT (`rt/`)

Standalone SM75 inference engine (`sm75-rt`) + AOT CUDA (`sm_75`-only) runtime subdirectory for `fishensw/VLLM-SM75`, targeting `Qwen4-35B-A3B` (FP8 / NVFP4), `Qwen3.8-27B` (FP8 / NVFP4), and `Muse-Glimmer-1.5-30B` (NVFP4) across 1 / 2 / 4 / 8 NVIDIA Turing (SM75) GPUs.

## Directory Layout

- `rt/csrc/include/sm75_aot.h`: Frozen `extern "C"` C-ABI v1 contract (zero PyTorch / Python headers).
- `rt/csrc/kernels/`: Hand-written CUDA `sm_75` kernels compiled into `libvllm_sm75_aot.so` with strict `cuobjdump` `sm_75`-only & zero local/stack memory spill gates.
- `rt/csrc/build_aot.py`: Bare-`nvcc` AOT builder + automatic ELF / `LOCAL_MEM == 0 B` / `STACK == 0 B` / `ldd` gate verifier.
- `rt/crates/`: 12-crate `sm75-rt` workspace (inference engine, CUDA/NVML FFI, KV/V5 `O_DIRECT` SSD cache, multimodal image/video pipeline, OpenAI + Anthropic HTTP server, CLI `doctor` / `plan` / `pcie-throughput`).
- `rt/ultra/`: Standalone Ultra Web Workbench, DSH `0.2.2-rc.5` integration, BenchLocal on-demand Go `host-broker`, and P8 idle power management.

## Build & Audit

```bash
python3 rt/csrc/build_aot.py --out /tmp/libvllm_sm75_aot.so
```
