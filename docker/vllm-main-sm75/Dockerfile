# VLLM-SM75 v0.1.7-beta6 Standard image
# Based on official vLLM v0.35.0 release (CUDA 13.2 + Python 3.14 + FlashInfer 0.7.6.post1)
ARG BASE_IMAGE=vllm/vllm-openai:v0.35.0
FROM ${BASE_IMAGE}
USER root

ARG MAX_JOBS=4
ARG FLASHINFER_VERSION=0.7.6.post1

LABEL org.opencontainers.image.title="vLLM-SM75 v0.1.7-beta6 Standard" \
      org.opencontainers.image.version="v0.1.7-beta6" \
      io.vllm-sm75.upstream-version="v0.35.0" \
      io.vllm-sm75.upstream-commit="4cc0dd4cb95e7cbe783e2532778520cfda95b914" \
      io.vllm-sm75.flashinfer-version="${FLASHINFER_VERSION}"

# 1. Verify official v0.35.0 native extensions already carry sm_75 cubins
RUN set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    test "$(cuobjdump --list-elf "$site/vllm/_C_stable_libtorch.abi3.so" | grep -c sm_75)" -ge 1; \
    test "$(cuobjdump --list-elf "$site/vllm/_moe_C_stable_libtorch.abi3.so" | grep -c sm_75)" -ge 1

# 2. Compile FlashQLA-SM75 GDN prefill extension (with PR #16 checkpoint export + bounds guard)
COPY flashqla-sm75/ /tmp/flashqla-sm75/
RUN set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$MAX_JOBS" python3 -c \
      'from torch.utils.cpp_extension import load; load(name="flash_qla_legacy_gdn", sources=["/tmp/flashqla-sm75/gdn_forward.cu"], build_directory="/tmp/flashqla-sm75", extra_cuda_cflags=["-O3"], extra_cflags=["-O3"])'; \
    cuobjdump --list-elf /tmp/flashqla-sm75/flash_qla_legacy_gdn.so > /tmp/flashqla-sm75/cuobjdump.txt; \
    cat /tmp/flashqla-sm75/cuobjdump.txt; \
    test "$(grep -Eo 'sm_[0-9]+' /tmp/flashqla-sm75/cuobjdump.txt | sort -u)" = "sm_75"; \
    install -m 0644 /tmp/flashqla-sm75/flash_qla_legacy_gdn.so "$site/flash_qla_legacy_gdn.so"; \
    install -m 0644 /tmp/flashqla-sm75/sm_legacy.py "$site/vllm_sm75_flashqla.py"; \
    python3 -c 'from vllm_sm75_flashqla import _validate_extension; import flash_qla_legacy_gdn; _validate_extension(flash_qla_legacy_gdn)'; \
    rm -rf /tmp/flashqla-sm75

# 3. Lock FlashInfer 0.7.6.post1 & strip unused SM80-SM120 JIT cache packages for SM75 footprint
RUN set -eux; \
    python3 -c "import importlib.metadata as m; \
      fi=m.version('flashinfer-python'); fc=m.version('flashinfer-cubin'); \
      assert fi=='${FLASHINFER_VERSION}', f'Expected flashinfer-python==${FLASHINFER_VERSION}, got {fi}'; \
      assert fc=='${FLASHINFER_VERSION}', f'Expected flashinfer-cubin==${FLASHINFER_VERSION}, got {fc}'; \
      print(f'[OK] FlashInfer locked: python={fi}, cubin={fc}')"; \
    uv pip uninstall --system \
      flashinfer-jit-cache \
      flashinfer-jit-cache-sm80 \
      flashinfer-jit-cache-sm89 \
      flashinfer-jit-cache-sm90a \
      flashinfer-jit-cache-sm100a \
      flashinfer-jit-cache-sm103a \
      flashinfer-jit-cache-sm120f || true; \
    python3 -c "import flashinfer; from flashinfer import single_prefill_with_kv_cache; from flashinfer.sampling import top_k_top_p_sampling_from_probs; print('[OK] FlashInfer SM75 API contract verified:', flashinfer.__version__)"

# 4. Apply SM75 patches for vLLM v0.35.0 (Qwen4 QSA/DCP/MTP + FlashQLA Checkpoint + Opt-in GDS + Qwen3 DSpark routing)
COPY patches/0001-sm75-flashqla.patch /tmp/patches/0001-sm75-flashqla.patch
COPY patches/0002-sm75-flashinfer.patch /tmp/patches/0002-sm75-flashinfer.patch
COPY patches/0005-sm75-dflash2-bf16-transport.patch /tmp/patches/0005-sm75-dflash2-bf16-transport.patch
COPY patches/qsa_dcp.py /tmp/patches/qsa_dcp.py
COPY patches/qsa_sm75_flashinfer_prefill.py /tmp/patches/qsa_sm75_flashinfer_prefill.py
COPY patches/gds_eviction.py /tmp/patches/gds_eviction.py
COPY patches/qwen4_renderer.py /tmp/patches/qwen4_renderer.py
COPY patches/0006-qwen4-native-chat.patch /tmp/patches/0006-qwen4-native-chat.patch
COPY apply_main_sm75.py /tmp/apply_main_sm75.py
RUN set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    install -m 0644 /tmp/patches/qsa_dcp.py "$site/vllm/models/qwen4_exp/nvidia/ops/qsa_dcp.py"; \
    install -m 0644 /tmp/patches/qsa_sm75_flashinfer_prefill.py "$site/vllm/models/qwen4_exp/nvidia/ops/qsa_sm75_flashinfer_prefill.py"; \
    install -m 0644 /tmp/patches/gds_eviction.py "$site/vllm/v1/core/gds_eviction.py"; \
    install -m 0644 /tmp/patches/qwen4_renderer.py "$site/vllm/renderers/qwen4.py"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /tmp/patches/0001-sm75-flashqla.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /tmp/patches/0002-sm75-flashinfer.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /tmp/patches/0006-qwen4-native-chat.patch; \
    python3 /tmp/apply_main_sm75.py; \
    python3 -m compileall -q \
      "$site/vllm/models/qwen4_exp" \
      "$site/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py" \
      "$site/vllm/model_executor/models/qwen3_dflash.py" \
      "$site/vllm/model_executor/models/qwen3_dflash2.py" \
      "$site/vllm/model_executor/models/qwen3_dspark.py" \
      "$site/vllm/model_executor/models/dflash2_sm75.py" \
      "$site/vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py" \
      "$site/vllm/v1/core/gds_eviction.py" \
      "$site/vllm/v1/core/block_pool.py" \
      "$site/vllm/v1/worker/utils.py" \
      "$site/vllm/v1/worker/extensible_kv_cache.py" \
      "$site/vllm/v1/worker/gpu/spec_decode/dspark"; \
    rm -rf /tmp/patches /tmp/apply_main_sm75.py
