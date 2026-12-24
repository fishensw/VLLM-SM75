# VLLM-SM75-RT (`rt/`)

Pure-Rust + AOT CUDA (`sm_75`-only) inference runtime subdirectory for `fishensw/VLLM-SM75`, targeting `Qwen4-35B-A3B` (FP8 / NVFP4) and `Qwen3.8-27B` (FP8 / NVFP4) across 2 / 4 / 8 NVIDIA Turing (SM75) GPUs.

## Directory Layout

- `rt/csrc/include/sm75_aot.h`: Frozen pure `extern "C"` C-ABI v1 contract (zero PyTorch / Python headers).
- `rt/csrc/kernels/`: Pure CUDA `sm_75` kernels compiled into `libvllm_sm75_aot.so` with strict `cuobjdump` `sm_75`-only & zero local-memory spill gates.
- `rt/csrc/build_aot.py`: Bare-`nvcc` AOT builder + automatic ELF / `LOCAL_MEM == 0 B` / `ldd` gate verifier.
- `rt/csrc/codegen_humming_aot_proto.py`: Build-time offline codegen & bit-exact GPU verification prototype for Apache-2.0 Humming SM75 C++ header templates.

## Phase 0 Build & Audit

```bash
python3 rt/csrc/build_aot.py --out /tmp/libvllm_sm75_aot.so
```
