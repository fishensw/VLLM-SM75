#!/usr/bin/env python3
"""Install SM75 extreme-speed overlay onto vLLM 0.35 nightly for Qwen4-35B-A3B."""
from __future__ import annotations

import py_compile
import shutil
from pathlib import Path


def patch_file(path: Path, replacements: list[tuple[str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(replacements):
        if new in text and old not in text:
            continue
        if old not in text:
            raise RuntimeError(f"Anchor #{idx} not found in {path}:\n{old[:200]}")
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    print(f"Patched OK: {path}")


FLASHQLA_FN = """

def flashqla_sm75_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    core_attn_out: torch.Tensor | None = None,
):
    from vllm.third_party.flash_qla_sm75 import (
        chunk_gated_delta_rule_fwd_sm70_vlk_varlen,
    )

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q)
        k = l2norm_fwd(k)
    if cu_seqlens is None:
        cu_seqlens = torch.tensor(
            [0, q.shape[1]], device=q.device, dtype=torch.int32
        )
    elif cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)

    output = None
    if core_attn_out is not None:
        candidate = core_attn_out[: q.shape[1]].unsqueeze(0)
        if candidate.shape == v.shape and candidate.is_contiguous():
            output = candidate

    return chunk_gated_delta_rule_fwd_sm70_vlk_varlen(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        cu_seqlens=cu_seqlens.contiguous(),
        initial_state=initial_state.contiguous(),
        scale=q.shape[-1] ** -0.5,
        output_final_state=output_final_state,
        validate_cu_seqlens=False,
        output=output,
    )
"""


def main() -> None:
    import vllm

    root = Path(vllm.__file__).resolve().parent
    src = Path("/tmp/sm75-qwen4-src")

    # 1. Copy third_party/flash_qla_sm75, firefly_allreduce, envs_sm75
    shutil.copytree(
        src / "flash_qla_sm75",
        root / "third_party/flash_qla_sm75",
        dirs_exist_ok=True,
    )
    for fn in ("firefly_allreduce.py", "firefly_allreduce.cu"):
        shutil.copy2(src / fn, root / "distributed/device_communicators" / fn)
    shutil.copy2(src / "envs_sm75.py", root / "envs_sm75.py")

    # Inject envs_sm75 into envs.py
    envs_file = root / "envs.py"
    envs_text = envs_file.read_text(encoding="utf-8")
    hook = (
        "\n# vllm-sm75 overlay: inject SM75 extension envs (idempotent).\n"
        "import vllm.envs_sm75\n"
        "vllm.envs_sm75.apply()\n"
    )
    if "vllm.envs_sm75.apply()" not in envs_text:
        envs_file.write_text(envs_text + hook, encoding="utf-8")
        py_compile.compile(str(envs_file), doraise=True)

    # 2. Patch Qwen4 QSA (nvidia/qsa.py) for float16 + fp8_e4m3 on SM75
    patch_file(
        root / "models/qwen4_exp/nvidia/qsa.py",
        [
            (
                "    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]",
                "    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]",
            ),
            (
                '    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [\n'
                '        "auto",\n'
                '        "bfloat16",\n'
                '        "fp8",\n'
                '        "fp8_e4m3",\n'
                '        "nvfp4",\n'
                "    ]",
                '    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [\n'
                '        "auto",\n'
                '        "bfloat16",\n'
                '        "float16",\n'
                '        "fp8",\n'
                '        "fp8_e4m3",\n'
                '        "nvfp4",\n'
                "    ]",
            ),
            (
                '        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"):',
                '        if kv_cache_dtype not in ("auto", "bfloat16", "float16", "fp8", "fp8_e4m3", "nvfp4"):',
            ),
            (
                "        if query.dtype != layer.q_dtype or key_cache.dtype not in (\n"
                "            torch.bfloat16,\n"
                "            torch.float8_e4m3fn,\n"
                "            torch.uint8,\n"
                "        ):",
                "        if query.dtype != layer.q_dtype or key_cache.dtype not in (\n"
                "            torch.bfloat16,\n"
                "            torch.float16,\n"
                "            torch.float8_e4m3fn,\n"
                "            torch.uint8,\n"
                "        ):",
            ),
            (
                '        if model_config.dtype != torch.bfloat16:\n'
                '            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")',
                '        if model_config.dtype not in (torch.bfloat16, torch.float16):\n'
                '            raise NotImplementedError("Qwen4Exp QSA currently requires BF16 or FP16")',
            ),
            (
                '        if cache_config.cache_dtype not in (\n'
                '            "auto",\n'
                '            "bfloat16",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "nvfp4",\n'
                "        ):",
                '        if cache_config.cache_dtype not in (\n'
                '            "auto",\n'
                '            "bfloat16",\n'
                '            "float16",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "nvfp4",\n'
                "        ):",
            ),
            (
                "        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (",
                "        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.float16, torch.uint8) or (",
            ),
            (
                "        self.q_dtype = (\n"
                "            torch.float8_e4m3fn\n"
                '            if self.kv_cache_dtype in ("fp8", "fp8_e4m3")\n'
                "            else torch.bfloat16\n"
                "        )",
                "        self.q_dtype = (\n"
                "            torch.float8_e4m3fn\n"
                '            if self.kv_cache_dtype in ("fp8", "fp8_e4m3")\n'
                "            else model_config.dtype\n"
                "        )",
            ),
        ],
    )

    # 3. Patch Qwen4 QSA Indexer (nvidia/qsa_indexer.py) for float16 on SM75
    patch_file(
        root / "models/qwen4_exp/nvidia/qsa_indexer.py",
        [
            (
                '        if vllm_config.model_config.dtype != torch.bfloat16:\n'
                '            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")',
                '        if vllm_config.model_config.dtype not in (torch.bfloat16, torch.float16):\n'
                '            raise NotImplementedError("Qwen4Exp QSA currently requires BF16 or FP16")',
            ),
            (
                '        elif self.indexer_kv_dtype == "bf16":\n'
                "            indexer_dtype = torch.bfloat16",
                '        elif self.indexer_kv_dtype in ("bf16", "fp16", "float16"):\n'
                "            indexer_dtype = (\n"
                "                torch.float16\n"
                '                if self.indexer_kv_dtype in ("fp16", "float16") or vllm_config.model_config.dtype == torch.float16\n'
                "                else torch.bfloat16\n"
                "            )",
            ),
            (
                "        self.raw_key_cache = QSARawKeyCache(\n"
                "            head_size=self.index_head_dim,\n"
                "            dtype=torch.bfloat16,",
                "        self.raw_key_cache = QSARawKeyCache(\n"
                "            head_size=self.index_head_dim,\n"
                "            dtype=vllm_config.model_config.dtype,",
            ),
        ],
    )

    # 4. Patch Qwen4 ops/qsa.py for float16 Q/out and sm<89 warmup
    patch_file(
        root / "models/qwen4_exp/nvidia/ops/qsa.py",
        [
            (
                "    is_fp8 = k_cache.dtype != torch.bfloat16",
                "    is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)",
            ),
            (
                "        assert q.dtype == torch.bfloat16",
                "        assert q.dtype in (torch.bfloat16, torch.float16)",
            ),
            (
                "    if out is None:\n"
                "        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)\n"
                "    if out.shape != q.shape:\n"
                '        raise ValueError("QSA sparse output must match its query")\n'
                "    assert out.dtype == torch.bfloat16 and out.device == q.device",
                "    if out is None:\n"
                "        out = torch.empty(q.shape, dtype=output_gate.dtype, device=q.device)\n"
                "    if out.shape != q.shape:\n"
                '        raise ValueError("QSA sparse output must match its query")\n'
                "    assert out.dtype in (torch.bfloat16, torch.float16) and out.device == q.device",
            ),
            (
                "    is_fp8 = k_cache.dtype != torch.bfloat16",
                "    is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)",
            ),
            (
                "    q_ptr = TritonWarmupTensor(\n"
                "        cache_dtype if is_fp8 else torch.bfloat16,",
                "    q_ptr = TritonWarmupTensor(\n"
                "        cache_dtype if is_fp8 else (torch.float16 if not current_platform.has_device_capability(80) else torch.bfloat16),",
            ),
            (
                "    output_ptr = TritonWarmupTensor(\n"
                "        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )\n"
                "    # The output gate is mandatory at runtime; warm the gated specialization.\n"
                "    output_gate_ptr = TritonWarmupTensor(\n"
                "        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )",
                "    _warmup_act_dtype = (\n"
                "        torch.float16 if not current_platform.has_device_capability(80) else torch.bfloat16\n"
                "    )\n"
                "    output_ptr = TritonWarmupTensor(\n"
                "        _warmup_act_dtype, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )\n"
                "    # The output gate is mandatory at runtime; warm the gated specialization.\n"
                "    output_gate_ptr = TritonWarmupTensor(\n"
                "        _warmup_act_dtype, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )",
            ),
            (
                "    num_tiles = triton.cdiv(num_columns, BLOCK_N)",
                "    if not current_platform.has_device_capability(80) and BLOCK_N > 32:\n"
                "        BLOCK_N, num_warps = 32, 2\n"
                "    num_tiles = triton.cdiv(num_columns, BLOCK_N)",
            ),
            (
                "        num_warps=partial_warps,\n"
                "        num_stages=2,\n"
                "        launch_pdl=use_pdl,",
                "        num_warps=partial_warps,\n"
                "        num_stages=1 if (block_n >= 64 and not current_platform.has_device_capability(80)) else 2,\n"
                "        launch_pdl=use_pdl,",
            ),
            (
                "            num_warps=warps,\n"
                "            num_stages=2,\n"
                "            launch_pdl=use_pdl,",
                "            num_warps=warps,\n"
                "            num_stages=1 if (block_n >= 64 and not current_platform.has_device_capability(80)) else 2,\n"
                "            launch_pdl=use_pdl,",
            ),
        ],
    )

    # 4a. Patch Qwen4 ops/qsa_fp8.py warmup output/gate dtype for SM75 (no BF16)
    patch_file(
        root / "models/qwen4_exp/nvidia/ops/qsa_fp8.py",
        [
            (
                "    output_ptr = TritonWarmupTensor(\n"
                "        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )\n"
                "    output_gate_ptr = TritonWarmupTensor(\n"
                "        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )",
                "    _warmup_act_dtype = (\n"
                "        torch.float16 if not current_platform.has_device_capability(80) else torch.bfloat16\n"
                "    )\n"
                "    output_ptr = TritonWarmupTensor(\n"
                "        _warmup_act_dtype, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )\n"
                "    output_gate_ptr = TritonWarmupTensor(\n"
                "        _warmup_act_dtype, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )",
            ),
        ],
    )

    # 4a2. Patch Qwen4 ops/qsa_prepare.py to avoid tl.bfloat16 casts on float16/SM75
    patch_file(
        root / "models/qwen4_exp/nvidia/ops/qsa_prepare.py",
        [
            (
                "    out_ty = dst.dtype.element_ty\n"
                "    x = x.to(tl.bfloat16)\n"
                "    if out_ty == tl.float8e4nv:",
                "    out_ty = dst.dtype.element_ty\n"
                "    x = x.to(tl.float16 if out_ty == tl.float16 else tl.bfloat16)\n"
                "    if out_ty == tl.float8e4nv:",
            ),
            (
                "        x1 = (x1 * inv_rms * w1).to(tl.bfloat16).to(tl.float32)\n"
                "        x2 = (x2 * inv_rms * w2).to(tl.bfloat16).to(tl.float32)",
                "        _src_ty = src.dtype.element_ty\n"
                "        x1 = (x1 * inv_rms * w1).to(_src_ty).to(tl.float32)\n"
                "        x2 = (x2 * inv_rms * w2).to(_src_ty).to(tl.float32)",
            ),
            (
                "            pooled = (\n"
                "                (tl.sum(source, axis=0) / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)\n"
                "            )",
                "            pooled = (\n"
                "                (tl.sum(source, axis=0) / COMPRESS_RATIO).to(source_base.dtype.element_ty).to(tl.float32)\n"
                "            )",
            ),
        ],
    )

    # 4b. Patch Qwen4 ops/qsa_indexer.py for SM75 64KB shared memory limit in prefill logits
    patch_file(
        root / "models/qwen4_exp/nvidia/ops/qsa_indexer.py",
        [
            (
                "    # tuned on GB300\n"
                "    if k_cache.dtype == torch.float8_e4m3fn:\n"
                "        TILE_R, STAGES, num_warps = 32, 2, 8\n"
                "    else:\n"
                "        TILE_R, STAGES, num_warps = 64, 2, 4\n"
                "    BLOCK_N = 64",
                "    # tuned on GB300; SM75 (Turing) has 64KB max shared memory per SM\n"
                "    if not current_platform.has_device_capability(80):\n"
                "        TILE_R, STAGES, num_warps = 16, 1, 4\n"
                "        BLOCK_N = 32\n"
                "    elif k_cache.dtype == torch.float8_e4m3fn:\n"
                "        TILE_R, STAGES, num_warps = 32, 2, 8\n"
                "        BLOCK_N = 64\n"
                "    else:\n"
                "        TILE_R, STAGES, num_warps = 64, 2, 4\n"
                "        BLOCK_N = 64",
            ),
        ],
    )

    # 5. Patch Qwen4 model.py & mtp.py HyperConnection params_dtype
    patch_file(
        root / "models/qwen4_exp/nvidia/model.py",
        [
            (
                "            hidden_size=config.hidden_size,\n"
                "            params_dtype=torch.bfloat16,",
                "            hidden_size=config.hidden_size,\n"
                "            params_dtype=vllm_config.model_config.dtype,",
            ),
            (
                "                hidden_size=config.hidden_size,\n"
                "                params_dtype=torch.bfloat16,",
                "                hidden_size=config.hidden_size,\n"
                "                params_dtype=vllm_config.model_config.dtype,",
            ),
        ],
    )
    patch_file(
        root / "models/qwen4_exp/nvidia/mtp.py",
        [
            (
                "            hidden_size=config.hidden_size,\n"
                "            params_dtype=torch.bfloat16,",
                "            hidden_size=config.hidden_size,\n"
                "            params_dtype=vllm_config.model_config.dtype,",
            ),
        ],
    )

    # 6. Patch arg_utils.py to accept flashqla_sm75 in --gdn-prefill-backend
    patch_file(
        root / "engine/arg_utils.py",
        [
            (
                'Literal["flashinfer", "triton", "cutedsl", "aiter_flydsl", "sycl", "hip"]',
                'Literal["flashinfer", "triton", "cutedsl", "aiter_flydsl", "sycl", "hip", "flashqla_sm75"]',
            ),
            (
                'choices=["flashinfer", "triton", "cutedsl", "aiter_flydsl", "sycl", "hip"],',
                'choices=["flashinfer", "triton", "cutedsl", "aiter_flydsl", "sycl", "hip", "flashqla_sm75"],',
            ),
        ],
    )

    # 7. Patch qwen_gdn_linear_attn.py to wire flashqla_sm75
    patch_file(
        root / "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        [
            (
                '    str, Literal["triton", "flashinfer", "cutedsl", "aiter_flydsl", "sycl", "hip"]',
                '    str, Literal["triton", "flashinfer", "cutedsl", "aiter_flydsl", "sycl", "hip", "flashqla_sm75"]',
            ),
            (
                '    if backend == "cutedsl" and supports_cutedsl:\n'
                '        return backend, "cutedsl"\n'
                '    return backend, "triton"',
                '    if backend == "cutedsl" and supports_cutedsl:\n'
                '        return backend, "cutedsl"\n'
                "    if (\n"
                '        backend in ("flashqla_sm75", "auto")\n'
                "        and current_platform.is_device_capability(75)\n"
                "        and head_k_dim == 128\n"
                "        and head_v_dim == 128\n"
                "    ):\n"
                '        return backend, "flashqla_sm75"\n'
                '    return backend, "triton"',
            ),
            (
                '        "triton": "Triton/FLA",\n'
                '        "sycl": "SYCL",\n'
                "    }[active_backend]",
                '        "triton": "Triton/FLA",\n'
                '        "sycl": "SYCL",\n'
                '        "flashqla_sm75": "FlashQLA-SM75",\n'
                "    }[active_backend]",
            ),
            (
                '@CustomOp.register("chunk_gated_delta_rule")',
                FLASHQLA_FN + '\n@CustomOp.register("chunk_gated_delta_rule")',
            ),
            (
                '        elif active_backend == "hip":\n'
                "            self._forward_method = self.forward_hip\n"
                "        else:\n"
                "            self._forward_method = self.forward_native",
                '        elif active_backend == "hip":\n'
                "            self._forward_method = self.forward_hip\n"
                '        elif active_backend == "flashqla_sm75":\n'
                "            self._forward_method = self.forward_flashqla_sm75\n"
                "        else:\n"
                "            self._forward_method = self.forward_native",
            ),
            (
                "    def forward_native(\n",
                "    def forward_flashqla_sm75(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        k: torch.Tensor,\n"
                "        v: torch.Tensor,\n"
                "        g: torch.Tensor,\n"
                "        beta: torch.Tensor,\n"
                "        initial_state: torch.Tensor,\n"
                "        output_final_state: bool,\n"
                "        cu_seqlens: torch.Tensor | None = None,\n"
                "        chunk_indices: torch.Tensor | None = None,\n"
                "        chunk_offsets: torch.Tensor | None = None,\n"
                "        use_qk_l2norm_in_kernel: bool = True,\n"
                "        core_attn_out: torch.Tensor | None = None,\n"
                "        aiter_prefill_metadata: object | None = None,\n"
                "    ):\n"
                "        if q.shape[-1] != 128 or v.shape[-1] != 128 or q.dtype not in (torch.float16, torch.bfloat16):\n"
                "            return self.forward_native(\n"
                "                q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state,\n"
                "                output_final_state=output_final_state, cu_seqlens=cu_seqlens,\n"
                "                chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,\n"
                "                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,\n"
                "                core_attn_out=core_attn_out, aiter_prefill_metadata=aiter_prefill_metadata,\n"
                "            )\n"
                "        return flashqla_sm75_chunk_gated_delta_rule(\n"
                "            q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state,\n"
                "            output_final_state=output_final_state, cu_seqlens=cu_seqlens,\n"
                "            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,\n"
                "            core_attn_out=core_attn_out,\n"
                "        )\n\n"
                "    def forward_native(\n",
            ),
            (
                '        assert self.gdn_prefill_backend in ("triton", "aiter_flydsl")',
                '        assert self.gdn_prefill_backend in ("triton", "aiter_flydsl", "flashqla_sm75")',
            ),
        ],
    )

    # 8. Patch cuda_communicator.py to wire FIREFLY_AR P2P AllReduce
    patch_file(
        root / "distributed/device_communicators/cuda_communicator.py",
        [
            (
                "            use_aiter_allreduce = False\n"
                "        else:",
                "            use_aiter_allreduce = False\n"
                "            use_firefly_ar = False\n"
                "        else:",
            ),
            (
                "        self.use_custom_allreduce = use_custom_allreduce",
                "            from .firefly_allreduce import firefly_ar_active, firefly_ar_world_ok\n"
                "            use_firefly_ar = firefly_ar_active() and firefly_ar_world_ok(self.world_size)\n\n"
                "        self.use_custom_allreduce = use_custom_allreduce",
            ),
            (
                "        self.aiter_ar_comm: AiterCustomAllreduce | None = None",
                "        self.aiter_ar_comm: AiterCustomAllreduce | None = None\n"
                "        self.firefly_ar_comm = None",
            ),
            (
                "        if self.world_size > 1:\n"
                "            self._log_all_reduce_backend_selection()",
                "        if use_firefly_ar:\n"
                "            from .firefly_allreduce import FireflyAllReduce\n"
                '            shm_name = "firefly_ar_" + "_".join(str(r) for r in sorted(self.ranks))\n'
                "            self.firefly_ar_comm = FireflyAllReduce(\n"
                "                rank_in_group=self.rank_in_group,\n"
                "                world_size=self.world_size,\n"
                "                device=self.device,\n"
                "                shm_name=shm_name,\n"
                "                group=self.cpu_group,\n"
                "            )\n\n"
                "        if self.world_size > 1:\n"
                "            self._log_all_reduce_backend_selection()",
            ),
            (
                '            "CUSTOM",\n'
                '            "SYMM_MEM",\n'
                '            "PYNCCL",',
                '            "CUSTOM",\n'
                '            "FIREFLY_AR",\n'
                '            "SYMM_MEM",\n'
                '            "PYNCCL",',
            ),
            (
                "        if self.symm_mem_comm is not None and not self.symm_mem_comm.disabled:",
                "        if self.firefly_ar_comm is not None and not self.firefly_ar_comm.disabled:\n"
                '            enabled_ar_backends.append("FIREFLY_AR")\n'
                "        if self.symm_mem_comm is not None and not self.symm_mem_comm.disabled:",
            ),
            (
                "        symm_mem_comm = self.symm_mem_comm",
                "        firefly_ar_comm = self.firefly_ar_comm\n"
                "        if (\n"
                "            firefly_ar_comm is not None\n"
                "            and not firefly_ar_comm.disabled\n"
                "            and firefly_ar_comm.should_firefly_ar(input_)\n"
                "        ):\n"
                "            out = firefly_ar_comm.all_reduce(input_)\n"
                "            assert out is not None\n"
                "            return out\n"
                "        symm_mem_comm = self.symm_mem_comm",
            ),
        ],
    )

    print("ALL SM75 Qwen4 v0.35 PATCHES APPLIED & VERIFIED!")


if __name__ == "__main__":
    main()
