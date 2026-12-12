#!/usr/bin/env python3
"""Apply the SM75, Qwen4 HC and DFlash2-7 adaptations to vLLM 0.35.0."""
import importlib.metadata
import pathlib
import py_compile
import subprocess
import sys


def apply_0005_partials(site: pathlib.Path, patch_path: pathlib.Path) -> None:
    if not patch_path.is_file():
        return
    text = patch_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    sections: list[str] = []
    cur: list[str] = []
    for ln in lines:
        if ln.startswith("--- ") and cur:
            sections.append("".join(cur))
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        sections.append("".join(cur))
    for sec in sections:
        header = "".join(sec.splitlines()[:2])
        if "qwen3_dflash.py" in header or "dflash2_sm75.py" in header:
            subprocess.run(
                ["patch", f"--directory={site}", "--strip=1", "--batch", "--forward", "--fuzz=0"],
                input=sec,
                text=True,
                check=True,
            )
            print(f"[PATCH OK] partial from 0005: {header.strip()}")


def patch_file(path: pathlib.Path, edits: list[tuple[str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(edits, 1):
        count = text.count(old)
        if count != 1:
            raise AssertionError(
                f"{path}: edit #{idx} expected 1 occurrence, found {count}\n--- OLD ---\n{old}"
            )
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    print(f"[PATCH OK] {path}")


def main() -> None:
    site = pathlib.Path(importlib.metadata.distribution("vllm").locate_file(""))
    print(f"Target site-packages: {site}")

    apply_0005_partials(site, pathlib.Path("/tmp/patches/0005-sm75-dflash2-bf16-transport.patch"))

    # 1. humming.py: route FP8 W8A16 on SM75 to Marlin instead of Humming
    patch_file(
        site / "vllm/model_executor/kernels/linear/scaled_mm/humming.py",
        [
            (
                'class HummingFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):\n'
                '    """Humming GEMM Kernel for FP8."""\n\n'
                '    @classmethod\n'
                '    def is_supported(\n'
                '        cls, compute_capability: int | None = None\n'
                '    ) -> tuple[bool, str | None]:\n'
                '        if not current_platform.is_cuda():\n'
                '            return False, "Humming only supported on CUDA"\n\n'
                '        if not has_humming():\n'
                '            return False, "Humming is not installed"\n\n'
                '        if not current_platform.has_device_capability(75):\n'
                '            return False, "Humming only supported on SM75+"',
                'class HummingFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):\n'
                '    """Humming GEMM Kernel for FP8."""\n\n'
                '    @classmethod\n'
                '    def is_supported(\n'
                '        cls, compute_capability: int | None = None\n'
                '    ) -> tuple[bool, str | None]:\n'
                '        if not current_platform.is_cuda():\n'
                '            return False, "Humming only supported on CUDA"\n\n'
                '        if not has_humming():\n'
                '            return False, "Humming is not installed"\n\n'
                '        # Use Marlin for FP8 weight-only layers on Turing (SM75).\n'
                '        if not current_platform.has_device_capability(80):\n'
                '            return False, "Humming FP8 W8A16 requires SM80+"',
            ),
        ],
    )

    # 2. qwen3_dflash2.py: SM75 BF16 residual/MLP transport (prevents FP16 overflow)
    patch_file(
        site / "vllm/model_executor/models/qwen3_dflash2.py",
        [
            (
                "from .qwen3_dflash import (\n"
                "    DFlashQwen3DecoderLayer,\n"
                "    DFlashQwen3ForCausalLM,\n"
                "    DFlashQwen3Model,\n"
                ")\n"
                "from .utils import maybe_prefix",
                "from vllm.logger import init_logger\n"
                "from .dflash2_sm75 import (\n"
                "    Sm75DFlash2MLP,\n"
                "    Sm75DFlash2ResidualNorm,\n"
                "    dflash2_sm75_residual_gain,\n"
                "    should_enable_dflash2_sm75,\n"
                ")\n"
                "from .qwen3_dflash import (\n"
                "    DFlashQwen3DecoderLayer,\n"
                "    DFlashQwen3ForCausalLM,\n"
                "    DFlashQwen3Model,\n"
                ")\n"
                "from .utils import maybe_prefix\n\n"
                "logger = init_logger(__name__)",
            ),
            (
                '    block_size: int,\n'
                '    group_size: int,\n'
                ') -> torch.Tensor:\n'
                '    """DFlash2 grouped convolution adapted from LightSeek TokenSpeed PR #1399."""\n'
                '    num_rows, num_channels = x.shape\n'
                '    output = torch.empty_like(x)',
                '    block_size: int,\n'
                '    group_size: int,\n'
                '    output_fp32: bool,\n'
                ') -> torch.Tensor:\n'
                '    """DFlash2 grouped convolution adapted from LightSeek TokenSpeed PR #1399."""\n'
                '    num_rows, num_channels = x.shape\n'
                '    output = torch.empty_like(x, dtype=torch.float32 if output_fp32 else x.dtype)',
            ),
            (
                '    block_size: int,\n'
                '    group_size: int,\n'
                ') -> torch.Tensor:\n'
                '    return torch.empty_like(x)',
                '    block_size: int,\n'
                '    group_size: int,\n'
                '    output_fp32: bool,\n'
                ') -> torch.Tensor:\n'
                '    return torch.empty_like(x, dtype=torch.float32 if output_fp32 else x.dtype)',
            ),
            (
                '    block_size: int,\n'
                '    group_size: int,\n'
                ') -> torch.Tensor:\n'
                '    return torch.ops.vllm.dflash2_grouped_conv(x, delta, base, block_size, group_size)',
                '    block_size: int,\n'
                '    group_size: int,\n'
                '    output_fp32: bool,\n'
                ') -> torch.Tensor:\n'
                '    return torch.ops.vllm.dflash2_grouped_conv(\n'
                '        x, delta, base, block_size, group_size, output_fp32\n'
                '    )',
            ),
            (
                '    group_size: int,\n'
                '    taps: int,\n'
                ') -> torch.Tensor:\n'
                '    if hidden_states.is_cuda:\n'
                '        return dflash2_grouped_conv(hidden_states, delta, base, block_size, group_size)\n\n'
                '    blocks = hidden_states.unflatten(-1, (num_groups, group_size))\n'
                '    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)',
                '    group_size: int,\n'
                '    taps: int,\n'
                '    output_dtype: torch.dtype | None = None,\n'
                ') -> torch.Tensor:\n'
                '    if output_dtype is None:\n'
                '        output_dtype = hidden_states.dtype\n'
                '    if hidden_states.is_cuda:\n'
                '        if output_dtype not in (hidden_states.dtype, torch.float32):\n'
                '            raise ValueError(\n'
                '                "DFlash2 CUDA grouped convolution only supports input or FP32 output."\n'
                '            )\n'
                '        return dflash2_grouped_conv(\n'
                '            hidden_states,\n'
                '            delta,\n'
                '            base,\n'
                '            block_size,\n'
                '            group_size,\n'
                '            output_dtype is torch.float32,\n'
                '        )\n'
                '    compute_dtype = (\n'
                '        torch.float32\n'
                '        if output_dtype is torch.float32 and hidden_states.dtype is torch.float16\n'
                '        else hidden_states.dtype\n'
                '    )\n'
                '    blocks = hidden_states.to(compute_dtype).unflatten(-1, (num_groups, group_size))\n'
                '    coefficients = (\n'
                '        base.to(compute_dtype).view(1, taps, num_groups, group_size)\n'
                '        + delta.to(compute_dtype).unsqueeze(-1)\n'
                '    )',
            ),
            (
                '    return output.flatten(-2)',
                '    return output.flatten(-2).to(output_dtype)',
            ),
            (
                '    def _convolve(\n'
                '        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int\n'
                '    ) -> torch.Tensor:\n'
                '        return _grouped_conv(\n'
                '            hidden_states,\n'
                '            delta,\n'
                '            self.base_kernel[side],\n'
                '            self.block_size,\n'
                '            self.num_groups,\n'
                '            self.group_size,\n'
                '            self.taps,\n'
                '        )',
                '    def _convolve(\n'
                '        self,\n'
                '        hidden_states: torch.Tensor,\n'
                '        delta: torch.Tensor,\n'
                '        side: int,\n'
                '        output_dtype: torch.dtype | None = None,\n'
                '    ) -> torch.Tensor:\n'
                '        return _grouped_conv(\n'
                '            hidden_states,\n'
                '            delta,\n'
                '            self.base_kernel[side],\n'
                '            self.block_size,\n'
                '            self.num_groups,\n'
                '            self.group_size,\n'
                '            self.taps,\n'
                '            output_dtype,\n'
                '        )',
            ),
            (
                '    def finish(\n'
                '        self, hidden_states: torch.Tensor, coefficients: torch.Tensor\n'
                '    ) -> torch.Tensor:\n'
                '        return self._convolve(hidden_states, coefficients, 1)',
                '    def finish(\n'
                '        self,\n'
                '        hidden_states: torch.Tensor,\n'
                '        coefficients: torch.Tensor,\n'
                '        output_dtype: torch.dtype | None = None,\n'
                '    ) -> torch.Tensor:\n'
                '        return self._convolve(hidden_states, coefficients, 1, output_dtype)',
            ),
            (
                '        self.mlp_conv = DFlashGroupedConv(\n'
                '            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")\n'
                '        )\n\n'
                '    def forward(',
                '        self.mlp_conv = DFlashGroupedConv(\n'
                '            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")\n'
                '        )\n'
                '        self.use_sm75_transport = quant_config is None and should_enable_dflash2_sm75(\n'
                '            config, vllm_config.model_config.dtype\n'
                '        )\n'
                '        if self.use_sm75_transport:\n'
                '            runtime_dtype = vllm_config.model_config.dtype\n'
                '            self.self_attn.output_input_scale = dflash2_sm75_residual_gain()\n'
                '            self.input_layernorm = Sm75DFlash2ResidualNorm(\n'
                '                config.hidden_size, config.rms_norm_eps, runtime_dtype\n'
                '            )\n'
                '            self.post_attention_layernorm = Sm75DFlash2ResidualNorm(\n'
                '                config.hidden_size, config.rms_norm_eps, runtime_dtype\n'
                '            )\n'
                '            self.mlp = Sm75DFlash2MLP(self.mlp)\n\n'
                '    def forward(',
            ),
            (
                '        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)\n'
                '        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)\n'
                '        hidden_states = self.attention_conv.finish(hidden_states, coefficients)\n\n'
                '        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)\n'
                '        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)\n'
                '        hidden_states = self.mlp(hidden_states)\n'
                '        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)',
                '        residual_dtype = torch.float32 if self.use_sm75_transport else None\n'
                '        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)\n'
                '        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)\n'
                '        hidden_states = self.attention_conv.finish(\n'
                '            hidden_states, coefficients, residual_dtype\n'
                '        )\n\n'
                '        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)\n'
                '        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)\n'
                '        hidden_states = self.mlp(hidden_states)\n'
                '        hidden_states = self.mlp_conv.finish(\n'
                '            hidden_states, coefficients, residual_dtype\n'
                '        )',
            ),
            (
                '        self.input_embedding_scale = float(\n'
                '            draft_config.get("input_embedding_scale", 1.0)\n'
                '        )',
                '        self.input_embedding_scale = float(\n'
                '            draft_config.get("input_embedding_scale", 1.0)\n'
                '        )\n'
                '        if self.layers and self.layers[0].use_sm75_transport:\n'
                '            runtime_dtype = vllm_config.model_config.dtype\n'
                '            self.hidden_norm = Sm75DFlash2ResidualNorm(\n'
                '                self.config.hidden_size, self.config.rms_norm_eps, runtime_dtype\n'
                '            )\n'
                '            self.norm = Sm75DFlash2ResidualNorm(\n'
                '                self.config.hidden_size, self.config.rms_norm_eps, runtime_dtype\n'
                '            )\n'
                '            logger.info("Enabled native DFlash2 BF16 transport for SM75.")',
            ),
            (
                '    def compute_candidates(\n'
                '        self, hidden_states: torch.Tensor\n'
                '    ) -> tuple[torch.Tensor, torch.Tensor]:\n'
                '        return self.candidate_logits_processor.get_top_k_tokens(\n'
                '            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n'
                '        )',
                '    def compute_candidates(\n'
                '        self, hidden_states: torch.Tensor\n'
                '    ) -> tuple[torch.Tensor, torch.Tensor]:\n'
                '        return self.candidate_logits_processor.get_top_k_tokens(\n'
                '            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n'
                '        )\n\n'
                '    def load_weights(self, weights):\n'
                '        loaded = super().load_weights(weights)\n'
                '        for layer in self.model.layers:\n'
                '            if getattr(layer, "use_sm75_transport", False) and isinstance(\n'
                '                layer.mlp, Sm75DFlash2MLP\n'
                '            ):\n'
                '                layer.mlp.initialize_down_projection_bound()\n'
                '        return loaded',
            ),
        ],
    )

    # 3. config.py: allow SM75 Qwen4MoeForConditionalGeneration + DFlash2 (k<=7)
    patch_file(
        site / "vllm/model_executor/models/config.py",
        [
            (
                '        spec_config = vllm_config.speculative_config\n'
                '        if spec_config is not None and spec_config.method not in {\n'
                '            "mtp",\n'
                '            "ngram",\n'
                '            "ngram_gpu",\n'
                '        }:\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp speculative decoding supports only its native MTP "\n'
                '                "checkpoint and linear n-gram proposers"\n'
                '            )',
                '        spec_config = vllm_config.speculative_config\n'
                '        if spec_config is not None and spec_config.method not in {\n'
                '            "mtp",\n'
                '            "ngram",\n'
                '            "ngram_gpu",\n'
                '        }:\n'
                '            from vllm.platforms import current_platform\n'
                '            draft = getattr(spec_config, "draft_model_config", None)\n'
                '            model_config = vllm_config.model_config\n'
                '            supports_qwen4_dflash2 = (\n'
                '                current_platform.is_cuda()\n'
                '                and current_platform.get_device_capability() == (7, 5)\n'
                '                and model_config.architecture == "Qwen4MoeForConditionalGeneration"\n'
                '                and spec_config.method == "dflash"\n'
                '                and model_config.quantization in {"modelopt_mixed", "fp8"}\n'
                '                and parallel_config.pipeline_parallel_size == 1\n'
                '                and parallel_config.tensor_parallel_size in (2, 4)\n'
                '                and not parallel_config.enable_hc_sp\n'
                '                and not parallel_config.use_sequence_parallel_moe\n'
                '                and draft is not None\n'
                '                and draft.architectures == ["DFlash2DraftModel"]\n'
                '                and spec_config.num_speculative_tokens <= 7\n'
                '            )\n'
                '            if not supports_qwen4_dflash2:\n'
                '                raise NotImplementedError(\n'
                '                    "Qwen4Exp speculative decoding supports only its native MTP, "\n'
                '                    "linear n-gram proposers, or SM75 Qwen4 DFlash2"\n'
                '                )',
            ),
        ],
    )

    # 4. qwen4_exp/nvidia/model.py: SM75 FP16 HC params_dtype + HC 5-layer DFlash2 capture
    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/model.py",
        [
            (
                "        hc_config = HyperConnectionConfig(\n"
                "            hc_count=config.hc_count,\n"
                "            hidden_size=config.hidden_size,\n"
                "            params_dtype=torch.bfloat16,\n"
                "            hc_lowrank=config.hc_lowrank,",
                "        from vllm.platforms import current_platform\n"
                "        hc_config = HyperConnectionConfig(\n"
                "            hc_count=config.hc_count,\n"
                "            hidden_size=config.hidden_size,\n"
                "            params_dtype=(\n"
                "                vllm_config.model_config.dtype\n"
                "                if current_platform.get_device_capability() == (7, 5)\n"
                "                else torch.bfloat16\n"
                "            ),\n"
                "            hc_lowrank=config.hc_lowrank,",
            ),
            (
                "            hc_config = HyperConnectionConfig(\n"
                "                hc_count=config.hc_count,\n"
                "                hidden_size=config.hidden_size,\n"
                "                params_dtype=torch.bfloat16,\n"
                "                hc_lowrank=config.hc_lowrank,",
                "            from vllm.platforms import current_platform\n"
                "            hc_config = HyperConnectionConfig(\n"
                "                hc_count=config.hc_count,\n"
                "                hidden_size=config.hidden_size,\n"
                "                params_dtype=(\n"
                "                    vllm_config.model_config.dtype\n"
                "                    if current_platform.get_device_capability() == (7, 5)\n"
                "                    else torch.bfloat16\n"
                "                ),\n"
                "                hc_lowrank=config.hc_lowrank,",
            ),
            (
                "        input_ids: torch.Tensor | None,\n"
                "        query_start_loc: torch.Tensor | None,\n"
                "        ngram_context: torch.Tensor | None,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:",
                "        input_ids: torch.Tensor | None,\n"
                "        query_start_loc: torch.Tensor | None,\n"
                "        ngram_context: torch.Tensor | None,\n"
                "        dflash_aux_states: list[torch.Tensor] | None = None,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:",
            ),
            (
                "        if self.use_hc_sequence_parallel:\n"
                "            # Positions retain the full token axis for both text and MRoPE inputs.\n"
                "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
                '        if self.layer_type == "linear_attention":',
                "        if self.use_hc_sequence_parallel:\n"
                "            # Positions retain the full token axis for both text and MRoPE inputs.\n"
                "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
                "        if dflash_aux_states is not None:\n"
                "            dflash_aux_states.append(block_input)\n"
                '        if self.layer_type == "linear_attention":',
            ),
            (
                "        full_num_tokens = positions.shape[-1]\n"
                "        block_output = None",
                "        full_num_tokens = positions.shape[-1]\n"
                '        dflash_boundaries = getattr(self, "_dflash_aux_boundaries", ())\n'
                '        dflash_next_mix = getattr(self, "_dflash_next_mix", False)\n'
                "        aux_hidden_states: list[torch.Tensor] = []\n"
                "        block_output = None",
            ),
            (
                "                input_ids=input_ids,\n"
                "                query_start_loc=query_start_loc,\n"
                "                ngram_context=ngram_context,\n"
                "            )",
                "                input_ids=input_ids,\n"
                "                query_start_loc=query_start_loc,\n"
                "                ngram_context=ngram_context,\n"
                "                dflash_aux_states=(\n"
                "                    aux_hidden_states\n"
                "                    if dflash_next_mix and layer_idx in dflash_boundaries\n"
                "                    else None\n"
                "                ),\n"
                "            )",
            ),
            (
                "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
                "        return sample_hidden_states",
                "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
                "        if dflash_boundaries:\n"
                "            return sample_hidden_states, aux_hidden_states\n"
                "        return sample_hidden_states",
            ),
            (
                '    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""\n\n'
                "    requires_raw_input_tokens = True",
                '    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""\n\n'
                "    requires_raw_input_tokens = True\n"
                "    supports_eagle3 = True\n\n"
                "    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:\n"
                "        decoder = self.language_model.model\n"
                "        if decoder.use_hc_sequence_parallel or get_pp_group().world_size != 1:\n"
                '            raise ValueError("DFlash2 capture requires PP1 and replicated HC streams")\n'
                '        next_mix = self.model_config.architecture == "Qwen4MoeForConditionalGeneration"\n'
                "        expected_layers = (20, 24, 28, 32, 36) if next_mix else (6, 16, 26, 36, 46)\n"
                "        if layers != expected_layers:\n"
                '            raise ValueError(f"Unexpected DFlash2 layer boundaries: {layers}")\n'
                "        decoder._dflash_aux_boundaries = layers\n"
                "        decoder._dflash_next_mix = next_mix",
            ),
        ],
    )

    # 5. qwen4_exp/nvidia/qsa.py: SM75 FP16 + zero-sync FlashInfer prefill + DCP=2
    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/qsa.py",
        [
            (
                "from vllm.config import VllmConfig, get_current_vllm_config_or_none",
                "from vllm.config import VllmConfig, get_current_vllm_config, get_current_vllm_config_or_none",
            ),
            (
                "from vllm.v1.attention.backends.utils import split_decodes_and_prefills",
                "from vllm.v1.attention.backends.utils import split_decodes_and_prefills\n"
                "from vllm.v1.attention.ops.dcp import CPTritonContext, cp_lse_ag_out_rs",
            ),
            (
                "    num_decode_tokens: int\n"
                "    flashinfer_prefill: Qwen4ExpQSAFlashInferPrefillMetadata | None",
                "    num_decode_tokens: int\n"
                "    flashinfer_prefill: Qwen4ExpQSAFlashInferPrefillMetadata | None\n"
                "    num_prefills: int = 0\n"
                "    max_seq_len: int = 0",
            ),
            (
                "            num_decodes=num_decodes,\n"
                "            num_decode_tokens=num_decode_tokens,\n"
                "            flashinfer_prefill=None,",
                "            num_decodes=num_decodes,\n"
                "            num_decode_tokens=num_decode_tokens,\n"
                "            flashinfer_prefill=None,\n"
                "            num_prefills=num_prefills,\n"
                "            max_seq_len=cm.max_seq_len,",
            ),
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
                '    ]',
                '    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [\n'
                '        "auto",\n'
                '        "bfloat16",\n'
                '        "float16",\n'
                '        "fp8",\n'
                '        "fp8_e4m3",\n'
                '    ]',
            ),
            (
                '    """Run paged sparse GQA with the QSA Triton kernel, or FlashInfer for\n'
                '    prefill rows on Blackwell."""\n\n'
                '    def __init__(',
                '    """Run paged sparse GQA with the QSA Triton kernel, or FlashInfer for\n'
                '    prefill rows on Blackwell."""\n\n'
                '    can_return_lse_for_decode = True\n'
                '    supports_dcp = True\n'
                '    lse_base_on_e = False\n\n'
                '    def __init__(',
            ),
            (
                '        if self.dcp_world_size != 1:\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA does not support decode context parallelism"\n'
                '            )',
                '        self.cp_kv_cache_interleave_size = 1\n'
                '        self._dcp_combine_ctx = CPTritonContext()\n'
                '        if self.dcp_world_size > 1:\n'
                '            cfg = get_current_vllm_config()\n'
                '            self.cp_kv_cache_interleave_size = (\n'
                '                cfg.parallel_config.cp_kv_cache_interleave_size\n'
                '            )\n'
                '            if cfg.cache_config.block_size % self.cp_kv_cache_interleave_size:\n'
                '                raise NotImplementedError(\n'
                '                    "Qwen4Exp QSA DCP requires block_size divisible by "\n'
                '                    "cp_kv_cache_interleave_size"\n'
                '                )',
            ),
            (
                '        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA requires a BF16 or FP8-e4m3 main KV cache"\n'
                '            )',
                '        if kv_cache_dtype not in ("auto", "bfloat16", "float16", "fp8", "fp8_e4m3"):\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA requires a BF16, FP16 or FP8-e4m3 main KV cache"\n'
                '            )',
            ),
            (
                "            if flashinfer_prefill is None:\n"
                "                self.attend(\n"
                "                    layer,\n"
                "                    query[prefill_rows],\n"
                "                    kv_cache,\n"
                "                    selected[prefill_rows],\n"
                "                    nvidia_metadata.block_table,\n"
                "                    token_to_req[prefill_rows],\n"
                "                    True,\n"
                "                    out[prefill_rows],\n"
                "                    output_gate[prefill_rows],\n"
                "                )",
                "            if flashinfer_prefill is None:\n"
                "                sm75_req = (\n"
                "                    0\n"
                "                    if nvidia_metadata.num_decodes == 0\n"
                "                    and nvidia_metadata.num_prefills == 1\n"
                "                    else -1\n"
                "                )\n"
                "                self.attend(\n"
                "                    layer,\n"
                "                    query[prefill_rows],\n"
                "                    kv_cache,\n"
                "                    selected[prefill_rows],\n"
                "                    nvidia_metadata.block_table,\n"
                "                    token_to_req[prefill_rows],\n"
                "                    True,\n"
                "                    out[prefill_rows],\n"
                "                    output_gate[prefill_rows],\n"
                "                    sm75_prefill_req=sm75_req,\n"
                "                    sm75_prefill_seq=nvidia_metadata.max_seq_len,\n"
                "                )",
            ),
            (
                "        output_gate: torch.Tensor,\n"
                "        valid_counts: torch.Tensor | None = None,\n"
                "    ) -> None:",
                "        output_gate: torch.Tensor,\n"
                "        valid_counts: torch.Tensor | None = None,\n"
                "        sm75_prefill_req: int = -1,\n"
                "        sm75_prefill_seq: int = 0,\n"
                "    ) -> None:",
            ),
            (
                '        if query.dtype != layer.q_dtype or key_cache.dtype not in (\n'
                '            torch.bfloat16,\n'
                '            torch.float8_e4m3fn,\n'
                '            torch.uint8,\n'
                '        ):',
                '        if query.dtype != layer.q_dtype or key_cache.dtype not in (\n'
                '            torch.bfloat16,\n'
                '            torch.float16,\n'
                '            torch.float8_e4m3fn,\n'
                '            torch.uint8,\n'
                '        ):',
            ),
            (
                '        from .ops.qsa import qsa_sparse_paged_attention\n\n'
                '        qsa_sparse_paged_attention(',
                '        if self.dcp_world_size > 1 and valid_counts is None:\n'
                '            self._attend_dcp(\n'
                '                query,\n'
                '                key_cache,\n'
                '                value_cache,\n'
                '                selected_indices,\n'
                '                block_table,\n'
                '                token_to_req,\n'
                '                use_prefill_config,\n'
                '                output,\n'
                '                output_gate,\n'
                '                k_scale=k_scale,\n'
                '                v_scale=v_scale,\n'
                '                sm75_prefill_req=sm75_prefill_req,\n'
                '                sm75_prefill_seq=sm75_prefill_seq,\n'
                '            )\n'
                '            return\n\n'
                '        if (\n'
                '            use_prefill_config\n'
                '            and valid_counts is None\n'
                '            and sm75_prefill_req >= 0\n'
                '            and current_platform.get_device_capability() == (7, 5)\n'
                '        ):\n'
                '            from .ops.qsa_sm75_flashinfer_prefill import (\n'
                '                try_run_sm75_flashinfer_prefill,\n'
                '            )\n'
                '            if try_run_sm75_flashinfer_prefill(\n'
                '                query,\n'
                '                key_cache,\n'
                '                value_cache,\n'
                '                selected_indices,\n'
                '                block_table,\n'
                '                sm75_prefill_req,\n'
                '                sm75_prefill_seq,\n'
                '                output,\n'
                '                output_gate,\n'
                '                self.scale,\n'
                '                k_scale=k_scale,\n'
                '                v_scale=v_scale,\n'
                '            ):\n'
                '                return\n\n'
                '        from .ops.qsa import qsa_sparse_paged_attention\n\n'
                '        qsa_sparse_paged_attention(',
            ),
            (
                'class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):\n'
                '    """Merged Qwen full-attention owner with a QSA indexer branch."""\n\n'
                '    supports_dcp = False',
                '    def _attend_dcp(\n'
                '        self,\n'
                '        query: torch.Tensor,\n'
                '        key_cache: torch.Tensor,\n'
                '        value_cache: torch.Tensor,\n'
                '        selected_indices: torch.Tensor,\n'
                '        block_table: torch.Tensor,\n'
                '        token_to_req: torch.Tensor,\n'
                '        use_prefill_config: bool,\n'
                '        output: torch.Tensor,\n'
                '        output_gate: torch.Tensor,\n'
                '        k_scale: float | None,\n'
                '        v_scale: float | None,\n'
                '        sm75_prefill_req: int = -1,\n'
                '        sm75_prefill_seq: int = 0,\n'
                '    ) -> None:\n'
                '        from vllm.distributed.parallel_state import get_dcp_group\n'
                '        from .ops.qsa import qsa_sparse_paged_attention\n'
                '        from .ops.qsa_dcp import qsa_localize_packed_dcp_indices\n\n'
                '        group = get_dcp_group()\n'
                '        local_indices, local_counts = qsa_localize_packed_dcp_indices(\n'
                '            selected_indices,\n'
                '            self.dcp_world_size,\n'
                '            self.dcp_rank,\n'
                '            self.cp_kv_cache_interleave_size,\n'
                '        )\n'
                '        query_all_heads = group.all_gather(query.contiguous(), dim=1)\n'
                '        fi_res = None\n'
                '        if (\n'
                '            use_prefill_config\n'
                '            and sm75_prefill_req >= 0\n'
                '            and current_platform.get_device_capability() == (7, 5)\n'
                '        ):\n'
                '            from .ops.qsa_sm75_flashinfer_prefill import (\n'
                '                try_run_sm75_flashinfer_prefill_dcp,\n'
                '            )\n'
                '            fi_res = try_run_sm75_flashinfer_prefill_dcp(\n'
                '                query_all_heads,\n'
                '                key_cache,\n'
                '                value_cache,\n'
                '                local_indices,\n'
                '                local_counts,\n'
                '                block_table,\n'
                '                sm75_prefill_req,\n'
                '                sm75_prefill_seq,\n'
                '                self.dcp_world_size,\n'
                '                self.dcp_rank,\n'
                '                self.cp_kv_cache_interleave_size,\n'
                '                self.scale,\n'
                '                k_scale=k_scale,\n'
                '                v_scale=v_scale,\n'
                '            )\n'
                '        if fi_res is not None:\n'
                '            partial_out, partial_lse = fi_res\n'
                '        else:\n'
                '            partial_out, partial_lse = qsa_sparse_paged_attention(\n'
                '                query_all_heads,\n'
                '                key_cache,\n'
                '                value_cache,\n'
                '                local_indices,\n'
                '                block_table,\n'
                '                token_to_req,\n'
                '                use_prefill_config,\n'
                '                k_scale=k_scale,\n'
                '                v_scale=v_scale,\n'
                '                output_gate=None,\n'
                '                valid_counts=local_counts,\n'
                '                local_logical_indices=True,\n'
                '                return_lse=True,\n'
                '            )\n'
                '        merged = cp_lse_ag_out_rs(\n'
                '            partial_out,\n'
                '            partial_lse,\n'
                '            group,\n'
                '            ctx=self._dcp_combine_ctx,\n'
                '            is_lse_base_on_e=self.lse_base_on_e,\n'
                '        )\n'
                '        output.copy_(merged * torch.sigmoid(output_gate.view_as(merged).float()))\n\n\n'
                'class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):\n'
                '    """Merged Qwen full-attention owner with a QSA indexer branch."""\n\n'
                '    supports_dcp = True',
            ),
            (
                '        if model_config.dtype != torch.bfloat16:\n'
                '            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")',
                '        fp16_sm75 = (\n'
                '            model_config.dtype == torch.float16\n'
                '            and current_platform.get_device_capability() == (7, 5)\n'
                '        )\n'
                '        if model_config.dtype != torch.bfloat16 and not fp16_sm75:\n'
                '            raise NotImplementedError("Qwen4Exp QSA currently requires BF16 or SM75 FP16")',
            ),
            (
                '        if cache_config.cache_dtype not in (\n'
                '            "auto",\n'
                '            "bfloat16",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '        ):',
                '        if cache_config.cache_dtype not in (\n'
                '            "auto",\n'
                '            "bfloat16",\n'
                '            "float16",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '        ):',
            ),
            (
                '        if (\n'
                '            parallel_config.prefill_context_parallel_size > 1\n'
                '            or parallel_config.decode_context_parallel_size > 1\n'
                '        ):\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA does not support context parallelism"\n'
                '            )',
                '        if parallel_config.prefill_context_parallel_size > 1:\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA does not support prefill context parallelism"\n'
                '            )',
            ),
            (
                '        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (',
                '        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.float16, torch.uint8) or (',
            ),
            (
                '        self.q_dtype = (\n'
                '            torch.float8_e4m3fn\n'
                '            if self.kv_cache_torch_dtype == torch.uint8\n'
                '            else torch.bfloat16\n'
                '        )',
                '        self.q_dtype = (\n'
                '            torch.float8_e4m3fn\n'
                '            if self.kv_cache_torch_dtype == torch.uint8\n'
                '            else model_config.dtype\n'
                '        )',
            ),
        ],
    )

    # 6. qwen4_exp/nvidia/qsa_indexer.py: allow SM75 FP16 activation & FP16 indexer cache
    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/qsa_indexer.py",
        [
            (
                '        if vllm_config.model_config.dtype != torch.bfloat16:\n'
                '            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")',
                '        from vllm.platforms import current_platform\n'
                '        activation_dtype = vllm_config.model_config.dtype\n'
                '        fp16_sm75 = (\n'
                '            activation_dtype == torch.float16\n'
                '            and current_platform.get_device_capability() == (7, 5)\n'
                '        )\n'
                '        if activation_dtype != torch.bfloat16 and not fp16_sm75:\n'
                '            raise NotImplementedError("Qwen4Exp QSA requires BF16 or SM75 FP16")\n'
                '        self.activation_dtype = activation_dtype\n'
                '        self.tune_sm75 = (\n'
                '            fp16_sm75\n'
                '            and vllm_config.model_config.architecture == "Qwen4MoeForConditionalGeneration"\n'
                '        )',
            ),
            (
                '        self.indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype(\n'
                '            "bf16"\n'
                '        )\n'
                '        if self.indexer_kv_dtype == "fp8":\n'
                '            indexer_dtype = torch.float8_e4m3fn\n'
                '        elif self.indexer_kv_dtype == "bf16":\n'
                '            indexer_dtype = torch.bfloat16',
                '        self.indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype(\n'
                '            "fp16" if fp16_sm75 else "bf16"\n'
                '        )\n'
                '        if fp16_sm75:\n'
                '            if self.indexer_kv_dtype != "fp16":\n'
                '                raise NotImplementedError("SM75 QSA indexer requires FP16 cache")\n'
                '            indexer_dtype = torch.float16\n'
                '        elif self.indexer_kv_dtype == "fp8":\n'
                '            if not current_platform.supports_fp8():\n'
                '                raise ValueError(\n'
                '                    "indexer_kv_dtype=\'fp8\' requires SM89+ for the Qwen4Exp QSA "\n'
                '                    "indexer; use indexer_kv_dtype=\'bf16\' or \'auto\'."\n'
                '                )\n'
                '            indexer_dtype = torch.float8_e4m3fn\n'
                '        elif self.indexer_kv_dtype == "bf16":\n'
                '            indexer_dtype = torch.bfloat16',
            ),
            (
                '        self.raw_key_cache = QSARawKeyCache(\n'
                '            head_size=self.index_head_dim,\n'
                '            dtype=torch.bfloat16,',
                '        self.raw_key_cache = QSARawKeyCache(\n'
                '            head_size=self.index_head_dim,\n'
                '            dtype=activation_dtype,',
            ),
        ],
    )

    # 7. ops/qsa.py + ops/qsa_indexer.py + qwen4_exp_qsa_warmup.py: SM75 FP16 + 64 KiB bounds + DCP RETURN_LSE + TP4 sharded prefill
    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/ops/qsa.py",
        [
            (
                "@lru_cache(maxsize=1)\n"
                "def _is_sm80() -> bool:",
                "@lru_cache(maxsize=1)\n"
                "def _is_sm75() -> bool:\n"
                "    return current_platform.get_device_capability() == (7, 5)\n\n\n"
                "@lru_cache(maxsize=1)\n"
                "def _is_sm80() -> bool:",
            ),
            (
                "    PHYSICAL_BLOCK_STRIDE: tl.constexpr,\n"
                "    launch_pdl: tl.constexpr = False,\n"
                ") -> None:",
                "    PHYSICAL_BLOCK_STRIDE: tl.constexpr,\n"
                "    LOCAL_LOGICAL_INDICES: tl.constexpr = False,\n"
                "    RETURN_LSE: tl.constexpr = False,\n"
                "    launch_pdl: tl.constexpr = False,\n"
                ") -> None:",
            ),
            (
                "    if NUM_SPLITS == 1:\n"
                "        # Preserve the unfused path's BF16 attention-output rounding before\n"
                "        # applying the gate in FP32.\n"
                "        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)\n"
                "        output_gate = tl.load(\n"
                "            output_gate_ptr\n"
                "            + row * stride_output_gate_row\n"
                "            + (first_head + head_offsets[:, None]) * stride_output_gate_head\n"
                "            + dim_offsets[None, :],\n"
                "            mask=output_mask,\n"
                "            other=0.0,\n"
                "        ).to(tl.float32)\n"
                "        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)\n"
                "        tl.store(\n"
                "            output_ptr\n"
                "            + row * stride_output_row\n"
                "            + (first_head + head_offsets[:, None]) * stride_output_head\n"
                "            + dim_offsets[None, :],\n"
                "            normalized_output,\n"
                "            mask=output_mask,\n"
                "        )",
                "    if NUM_SPLITS == 1:\n"
                "        if RETURN_LSE:\n"
                "            lse = tl.where(\n"
                "                has_values,\n"
                "                max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),\n"
                "                -float(\"inf\"),\n"
                "            )\n"
                "            tl.store(\n"
                "                partial_lse_ptr + row * NUM_QUERY_HEADS + first_head + head_offsets,\n"
                "                lse,\n"
                "                mask=head_offsets < GROUP_SIZE,\n"
                "            )\n"
                "            tl.store(\n"
                "                output_ptr\n"
                "                + row * stride_output_row\n"
                "                + (first_head + head_offsets[:, None]) * stride_output_head\n"
                "                + dim_offsets[None, :],\n"
                "                normalized_output,\n"
                "                mask=output_mask,\n"
                "            )\n"
                "        else:\n"
                "            normalized_output = normalized_output.to(output_ptr.dtype.element_ty)\n"
                "            output_gate = tl.load(\n"
                "                output_gate_ptr\n"
                "                + row * stride_output_gate_row\n"
                "                + (first_head + head_offsets[:, None]) * stride_output_gate_head\n"
                "                + dim_offsets[None, :],\n"
                "                mask=output_mask,\n"
                "                other=0.0,\n"
                "            ).to(tl.float32)\n"
                "            normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)\n"
                "            tl.store(\n"
                "                output_ptr\n"
                "                + row * stride_output_row\n"
                "                + (first_head + head_offsets[:, None]) * stride_output_head\n"
                "                + dim_offsets[None, :],\n"
                "                normalized_output,\n"
                "                mask=output_mask,\n"
                "            )",
            ),
            (
                "    partial_lse_ptr,\n"
                "    output_ptr,\n"
                "    output_gate_ptr,\n"
                "    stride_output_row,",
                "    partial_lse_ptr,\n"
                "    output_ptr,\n"
                "    out_lse_ptr,\n"
                "    output_gate_ptr,\n"
                "    stride_output_row,",
            ),
            (
                "    BLOCK_SPLITS: tl.constexpr,\n"
                "    launch_pdl: tl.constexpr = False,\n"
                ") -> None:",
                "    BLOCK_SPLITS: tl.constexpr,\n"
                "    RETURN_LSE: tl.constexpr = False,\n"
                "    launch_pdl: tl.constexpr = False,\n"
                ") -> None:",
            ),
            (
                "    merged = tl.where(denominator > 0, merged / denominator, 0.0)\n"
                "    # Preserve the unfused path's BF16 attention-output rounding before\n"
                "    # applying the gate in FP32.\n"
                "    merged = merged.to(output_ptr.dtype.element_ty)\n"
                "    output_gate = tl.load(\n"
                "        output_gate_ptr\n"
                "        + row * stride_output_gate_row\n"
                "        + head * stride_output_gate_head\n"
                "        + dim_offsets\n"
                "    ).to(tl.float32)\n"
                "    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)\n"
                "    tl.store(\n"
                "        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,\n"
                "        merged,\n"
                "    )",
                "    merged = tl.where(denominator > 0, merged / denominator, 0.0)\n"
                "    if RETURN_LSE:\n"
                "        final_lse = tl.where(\n"
                "            has_values & (denominator > 0),\n"
                "            lse_max + tl.math.log2(tl.maximum(denominator, 1.0e-20)),\n"
                "            -float(\"inf\"),\n"
                "        )\n"
                "        tl.store(out_lse_ptr + row * NUM_QUERY_HEADS + head, final_lse)\n"
                "        tl.store(\n"
                "            output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,\n"
                "            merged,\n"
                "        )\n"
                "    else:\n"
                "        merged = merged.to(output_ptr.dtype.element_ty)\n"
                "        output_gate = tl.load(\n"
                "            output_gate_ptr\n"
                "            + row * stride_output_gate_row\n"
                "            + head * stride_output_gate_head\n"
                "            + dim_offsets\n"
                "        ).to(tl.float32)\n"
                "        merged = merged.to(tl.float32) * tl.sigmoid(output_gate)\n"
                "        tl.store(\n"
                "            output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,\n"
                "            merged,\n"
                "        )",
            ),
            (
                "    if is_fp8 and _is_sm80():\n"
                "        # Wider tiles measured faster for the byte-decode path on A100;\n"
                "        # unmeasured on sm_86, which keeps the table's tiles.\n"
                "        BLOCK_N, num_warps = 128, 4\n"
                "    num_tiles = triton.cdiv(num_columns, BLOCK_N)",
                "    if is_fp8 and _is_sm80():\n"
                "        # Wider tiles measured faster for the byte-decode path on A100;\n"
                "        # unmeasured on sm_86, which keeps the table's tiles.\n"
                "        BLOCK_N, num_warps = 128, 4\n"
                "    if _is_sm75():\n"
                "        # Head dimension 256 with N64 exceeds 64 KiB shared memory per CTA on Turing.\n"
                "        BLOCK_N = 32\n"
                "        if use_prefill_config and base_programs > 2048:\n"
                "            num_warps = 2\n"
                "            if is_fp8:\n"
                "                BLOCK_N = 16\n"
                "    num_tiles = triton.cdiv(num_columns, BLOCK_N)",
            ),
            (
                "    output_gate: torch.Tensor,\n"
                "    valid_counts: torch.Tensor | None = None,\n"
                ") -> torch.Tensor:",
                "    output_gate: torch.Tensor | None = None,\n"
                "    valid_counts: torch.Tensor | None = None,\n"
                "    local_logical_indices: bool = False,\n"
                "    return_lse: bool = False,\n"
                ") -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:",
            ),
            (
                "    is_fp8 = k_cache.dtype != torch.bfloat16\n"
                "    if is_fp8:",
                "    is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)\n"
                "    if is_fp8:",
            ),
            (
                "    else:\n"
                "        assert q.dtype == torch.bfloat16\n"
                "        softmax_scale = head_dim**-0.5",
                "    else:\n"
                "        assert q.dtype == k_cache.dtype\n"
                "        softmax_scale = head_dim**-0.5",
            ),
            (
                "    if out is None:\n"
                "        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)\n"
                "    if out.shape != q.shape:\n"
                '        raise ValueError("QSA sparse output must match its query")\n'
                "    assert out.dtype == torch.bfloat16 and out.device == q.device\n"
                "    assert out.stride(2) == 1\n"
                "    assert output_gate.is_contiguous()\n"
                "    output_gate_view = output_gate.view_as(q)\n"
                "    if not q.shape[0]:\n"
                "        return out",
                "    if out is None:\n"
                "        out_dtype = torch.float32 if return_lse else (output_gate.dtype if output_gate is not None else torch.float16)\n"
                "        out = torch.empty(q.shape, dtype=out_dtype, device=q.device)\n"
                "    if out.shape != q.shape:\n"
                '        raise ValueError("QSA sparse output must match its query")\n'
                "    if return_lse:\n"
                "        assert out.dtype == torch.float32 and out.device == q.device\n"
                "    else:\n"
                "        assert out.dtype in (torch.bfloat16, torch.float16) and out.device == q.device\n"
                "    assert out.stride(2) == 1\n"
                "    if return_lse:\n"
                "        output_gate_view = out\n"
                "    else:\n"
                "        assert output_gate is not None and output_gate.is_contiguous()\n"
                "        output_gate_view = output_gate.view_as(q)\n"
                "    if not q.shape[0]:\n"
                "        if return_lse:\n"
                "            return out, torch.empty((0, q.shape[1]), dtype=torch.float32, device=q.device)\n"
                "        return out",
            ),
            (
                "    if valid_counts is None and qsa_fp8.use_fp8_decode_kernel(",
                "    if not return_lse and not local_logical_indices and valid_counts is None and qsa_fp8.use_fp8_decode_kernel(",
            ),
            (
                "        output_scale,\n"
                "        valid_counts=valid_counts,\n"
                "    )",
                "        output_scale,\n"
                "        valid_counts=valid_counts,\n"
                "        local_logical_indices=local_logical_indices,\n"
                "        return_lse=return_lse,\n"
                "    )",
            ),
            (
                "    valid_counts: torch.Tensor | None,\n"
                ") -> torch.Tensor:\n"
                '    """The split-K kernel (and merge) at _select_config\'s config."""\n'
                "    is_fp8 = k_cache.dtype != torch.bfloat16\n"
                "    group_size = q.shape[1] // k_cache.shape[2]\n"
                "    block_m = triton.next_power_of_2(group_size)\n"
                "    physical_indices = valid_counts is not None",
                "    valid_counts: torch.Tensor | None,\n"
                "    local_logical_indices: bool = False,\n"
                "    return_lse: bool = False,\n"
                ") -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:\n"
                '    """The split-K kernel (and merge) at _select_config\'s config."""\n'
                "    is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)\n"
                "    group_size = q.shape[1] // k_cache.shape[2]\n"
                "    block_m = triton.next_power_of_2(group_size)\n"
                "    physical_indices = valid_counts is not None and not local_logical_indices",
            ),
            (
                "    # Split=1 writes output directly and compiles out all workspace accesses.\n"
                "    if num_splits == 1:\n"
                "        partial_output = out\n"
                "        partial_lse = out",
                "    out_lse = (\n"
                "        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)\n"
                "        if return_lse\n"
                "        else out\n"
                "    )\n"
                "    # Split=1 writes output directly and compiles out all workspace accesses.\n"
                "    if num_splits == 1:\n"
                "        partial_output = out\n"
                "        partial_lse = out_lse",
            ),
            (
                "        PHYSICAL_BLOCK_STRIDE=k_cache.stride(0) // k_cache.stride(1)\n"
                "        if physical_indices\n"
                "        else 0,\n"
                "        num_warps=partial_warps,\n"
                "        num_stages=2,\n"
                "        launch_pdl=use_pdl,\n"
                "    )\n"
                "    if num_splits == 1:\n"
                "        return out\n\n"
                "    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](\n"
                "        partial_output,\n"
                "        partial_lse,\n"
                "        out,\n"
                "        output_gate_view,\n"
                "        out.stride(0),\n"
                "        out.stride(1),\n"
                "        output_gate_view.stride(0),\n"
                "        output_gate_view.stride(1),\n"
                "        q.shape[0],\n"
                "        HEAD_DIM=q.shape[2],\n"
                "        NUM_QUERY_HEADS=q.shape[1],\n"
                "        NUM_SPLITS=num_splits,\n"
                "        BLOCK_SPLITS=triton.next_power_of_2(num_splits),\n"
                "        num_warps=2,\n"
                "        num_stages=1,\n"
                "        launch_pdl=use_pdl,\n"
                "    )\n"
                "    return out",
                "        PHYSICAL_BLOCK_STRIDE=k_cache.stride(0) // k_cache.stride(1)\n"
                "        if physical_indices\n"
                "        else 0,\n"
                "        LOCAL_LOGICAL_INDICES=local_logical_indices,\n"
                "        RETURN_LSE=return_lse,\n"
                "        num_warps=partial_warps,\n"
                "        num_stages=2,\n"
                "        launch_pdl=use_pdl,\n"
                "    )\n"
                "    if num_splits == 1:\n"
                "        return (out, out_lse) if return_lse else out\n\n"
                "    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](\n"
                "        partial_output,\n"
                "        partial_lse,\n"
                "        out,\n"
                "        out_lse,\n"
                "        output_gate_view,\n"
                "        out.stride(0),\n"
                "        out.stride(1),\n"
                "        output_gate_view.stride(0),\n"
                "        output_gate_view.stride(1),\n"
                "        q.shape[0],\n"
                "        HEAD_DIM=q.shape[2],\n"
                "        NUM_QUERY_HEADS=q.shape[1],\n"
                "        NUM_SPLITS=num_splits,\n"
                "        BLOCK_SPLITS=triton.next_power_of_2(num_splits),\n"
                "        RETURN_LSE=return_lse,\n"
                "        num_warps=2,\n"
                "        num_stages=1,\n"
                "        launch_pdl=use_pdl,\n"
                "    )\n"
                "    return (out, out_lse) if return_lse else out",
            ),
            (
                "    selection_width: int,\n"
                "    physical_indices: bool = False,\n"
                ") -> tuple[tuple[int | str, ...], ...]:",
                "    selection_width: int,\n"
                "    physical_indices: bool = False,\n"
                "    query_dtype: torch.dtype = torch.bfloat16,\n"
                "    dcp_world_size: int = 1,\n"
                ") -> tuple[tuple[int | str, ...], ...]:",
            ),
            (
                "    num_kv_heads = key_cache.shape[2]\n"
                "    group_size = num_query_heads // num_kv_heads",
                "    num_kv_heads = key_cache.shape[2]\n"
                "    local_logical = (not physical_indices) and (dcp_world_size > 1)\n"
                "    return_lse = local_logical\n"
                "    num_query_heads = num_query_heads * (dcp_world_size if local_logical else 1)\n"
                "    group_size = num_query_heads // num_kv_heads",
            ),
            (
                "    q_ptr = TritonWarmupTensor(\n"
                "        cache_dtype if is_fp8 else torch.bfloat16,\n"
                "        shape=(num_rows, num_query_heads, head_dim),\n"
                "    )",
                "    q_ptr = TritonWarmupTensor(\n"
                "        cache_dtype if is_fp8 else query_dtype,\n"
                "        shape=(num_rows, num_query_heads, head_dim),\n"
                "    )",
            ),
            (
                "    indices_width = selection_width if physical_indices else packed_width",
                "    indices_width = selection_width if (physical_indices or local_logical) else packed_width",
            ),
            (
                "    output_ptr = TritonWarmupTensor(\n"
                "        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )\n"
                "    # The output gate is mandatory at runtime; warm the gated specialization.\n"
                "    output_gate_ptr = TritonWarmupTensor(\n"
                "        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )",
                "    output_ptr = TritonWarmupTensor(\n"
                "        torch.float32 if return_lse else query_dtype,\n"
                "        shape=(num_rows, num_query_heads, head_dim),\n"
                "    )\n"
                "    out_lse_ptr = (\n"
                "        TritonWarmupTensor(torch.float32, shape=(num_rows, num_query_heads))\n"
                "        if return_lse\n"
                "        else output_ptr\n"
                "    )\n"
                "    output_gate_ptr = TritonWarmupTensor(\n"
                "        query_dtype, shape=(num_rows, num_query_heads, head_dim)\n"
                "    )",
            ),
            (
                "        if num_splits == 1:\n"
                "            partial_output_ptr = output_ptr\n"
                "            partial_lse_ptr = output_ptr",
                "        if num_splits == 1:\n"
                "            partial_output_ptr = output_ptr\n"
                "            partial_lse_ptr = out_lse_ptr",
            ),
            (
                "            PHYSICAL_BLOCK_STRIDE=key_cache.stride(0) // key_cache.stride(1)\n"
                "            if physical_indices\n"
                "            else 0,\n"
                "            num_warps=warps,\n"
                "            num_stages=2,\n"
                "            launch_pdl=use_pdl,\n"
                "            grid=(num_rows, num_kv_heads, num_splits),\n"
                "        )\n"
                "        if num_splits > 1:\n"
                "            _qsa_merge_splitk_kernel.warmup(\n"
                "                partial_output_ptr,\n"
                "                partial_lse_ptr,\n"
                "                output_ptr,\n"
                "                output_gate_ptr,\n"
                "                row_stride,\n"
                "                head_stride,\n"
                "                row_stride,\n"
                "                head_stride,\n"
                "                num_rows,\n"
                "                HEAD_DIM=head_dim,\n"
                "                NUM_QUERY_HEADS=num_query_heads,\n"
                "                NUM_SPLITS=num_splits,\n"
                "                BLOCK_SPLITS=triton.next_power_of_2(num_splits),\n"
                "                num_warps=2,\n"
                "                num_stages=1,\n"
                "                launch_pdl=use_pdl,\n"
                "                grid=(num_rows, num_query_heads),\n"
                "            )",
                "            PHYSICAL_BLOCK_STRIDE=key_cache.stride(0) // key_cache.stride(1)\n"
                "            if physical_indices\n"
                "            else 0,\n"
                "            LOCAL_LOGICAL_INDICES=local_logical,\n"
                "            RETURN_LSE=return_lse,\n"
                "            num_warps=warps,\n"
                "            num_stages=2,\n"
                "            launch_pdl=use_pdl,\n"
                "            grid=(num_rows, num_kv_heads, num_splits),\n"
                "        )\n"
                "        if num_splits > 1:\n"
                "            _qsa_merge_splitk_kernel.warmup(\n"
                "                partial_output_ptr,\n"
                "                partial_lse_ptr,\n"
                "                output_ptr,\n"
                "                out_lse_ptr,\n"
                "                output_gate_ptr,\n"
                "                row_stride,\n"
                "                head_stride,\n"
                "                row_stride,\n"
                "                head_stride,\n"
                "                num_rows,\n"
                "                HEAD_DIM=head_dim,\n"
                "                NUM_QUERY_HEADS=num_query_heads,\n"
                "                NUM_SPLITS=num_splits,\n"
                "                BLOCK_SPLITS=triton.next_power_of_2(num_splits),\n"
                "                RETURN_LSE=return_lse,\n"
                "                num_warps=2,\n"
                "                num_stages=1,\n"
                "                launch_pdl=use_pdl,\n"
                "                grid=(num_rows, num_query_heads),\n"
                "            )",
            ),
        ],
    )

    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py",
        [
            (
                "def warmup_qsa_mqa_paged_decode(",
                "def _decode_kernel_launch(\n"
                "    dtype: torch.dtype, num_heads: int, head_dim: int, query_len: int\n"
                ") -> tuple[int, int]:\n"
                "    if (\n"
                "        dtype == torch.float16\n"
                "        and (num_heads, head_dim) == (4, 128)\n"
                "        and query_len in (4, 8)\n"
                "        and current_platform.get_device_capability() == (7, 5)\n"
                "    ):\n"
                "        return 32, 4\n"
                "    return _DECODE_BLOCK_N, 1 if dtype == torch.float8_e4m3fn else 2\n\n\n"
                "def warmup_qsa_mqa_paged_decode(",
            ),
            (
                "        tiles_per_program = _decode_tiles_per_program(num_requests, columns)\n"
                "        _qsa_mqa_paged_uniform_kernel.warmup(\n"
                "            q_ptr,\n"
                "            k_cache_ptr,\n"
                "            page_table_ptr,\n"
                "            visible_blocks_ptr,\n"
                "            logits_ptr,\n"
                "            num_heads * head_dim,\n"
                "            head_dim,\n"
                "            k_cache.stride(0),\n"
                "            k_cache.stride(1),\n"
                "            page_table.stride(0),\n"
                "            columns,\n"
                "            PAGE_SIZE=page_size,\n"
                "            PAGE_TABLE_WIDTH=page_table_width,\n"
                "            NUM_HEADS=num_heads,\n"
                "            HEAD_DIM=head_dim,\n"
                "            DECODE_QUERY_LEN=decode_query_len,\n"
                "            BLOCK_N=_DECODE_BLOCK_N,\n"
                "            TILES_PER_PROG=tiles_per_program,\n"
                "            STAGES=2,\n"
                "            # tuned on GB300\n"
                "            num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,\n"
                "            grid=(\n"
                "                num_requests,\n"
                "                triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),\n"
                "            ),\n"
                "        )",
                "        tiles_per_program = _decode_tiles_per_program(num_requests, columns)\n"
                "        block_n, num_warps = _decode_kernel_launch(\n"
                "            k_cache.dtype, num_heads, head_dim, decode_query_len\n"
                "        )\n"
                "        _qsa_mqa_paged_uniform_kernel.warmup(\n"
                "            q_ptr,\n"
                "            k_cache_ptr,\n"
                "            page_table_ptr,\n"
                "            visible_blocks_ptr,\n"
                "            logits_ptr,\n"
                "            num_heads * head_dim,\n"
                "            head_dim,\n"
                "            k_cache.stride(0),\n"
                "            k_cache.stride(1),\n"
                "            page_table.stride(0),\n"
                "            columns,\n"
                "            PAGE_SIZE=page_size,\n"
                "            PAGE_TABLE_WIDTH=page_table_width,\n"
                "            NUM_HEADS=num_heads,\n"
                "            HEAD_DIM=head_dim,\n"
                "            DECODE_QUERY_LEN=decode_query_len,\n"
                "            BLOCK_N=block_n,\n"
                "            TILES_PER_PROG=tiles_per_program,\n"
                "            STAGES=2,\n"
                "            num_warps=num_warps,\n"
                "            grid=(\n"
                "                num_requests,\n"
                "                triton.cdiv(columns, block_n * tiles_per_program),\n"
                "            ),\n"
                "        )",
            ),
            (
                "    # tuned on GB300\n"
                "    if k_cache.dtype == torch.float8_e4m3fn:\n"
                "        TILE_R, STAGES, num_warps = 32, 2, 8\n"
                "    else:\n"
                "        TILE_R, STAGES, num_warps = 64, 2, 4\n"
                "    BLOCK_N = 64\n"
                "    K_TILES = 16",
                "    BLOCK_N = 64\n"
                "    K_TILES = 16\n"
                "    if current_platform.get_device_capability() == (7, 5):\n"
                "        # Bound shared memory <= 64 KiB for FP16 indexer Q/K on Turing.\n"
                "        TILE_R, STAGES, num_warps = 16, 1, 4\n"
                "        BLOCK_N = 32\n"
                "        K_TILES = 8\n"
                "        if q.dtype == torch.float16 and q.shape[1:] == (4, 128):\n"
                "            TILE_R = 8\n"
                "    elif k_cache.dtype == torch.float8_e4m3fn:\n"
                "        TILE_R, STAGES, num_warps = 32, 2, 8\n"
                "    else:\n"
                "        TILE_R, STAGES, num_warps = 64, 2, 4",
            ),
            (
                "    tiles_per_program = _decode_tiles_per_program(num_requests, columns)\n"
                "    grid = (\n"
                "        num_requests,\n"
                "        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),\n"
                "    )\n"
                "    _qsa_mqa_paged_uniform_kernel[grid](\n"
                "        q,\n"
                "        k_cache,\n"
                "        page_table,\n"
                "        visible_blocks,\n"
                "        logits,\n"
                "        *q.stride()[:-1],\n"
                "        *k_cache.stride()[:2],\n"
                "        *page_table.stride()[:-1],\n"
                "        *logits.stride()[:-1],\n"
                "        PAGE_SIZE=k_cache.shape[1],\n"
                "        PAGE_TABLE_WIDTH=page_table.shape[1],\n"
                "        NUM_HEADS=q.shape[1],\n"
                "        HEAD_DIM=q.shape[2],\n"
                "        DECODE_QUERY_LEN=decode_query_len,\n"
                "        BLOCK_N=_DECODE_BLOCK_N,\n"
                "        TILES_PER_PROG=tiles_per_program,\n"
                "        STAGES=2,\n"
                "        # tuned on GB300\n"
                "        num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,\n"
                "    )",
                "    tiles_per_program = _decode_tiles_per_program(num_requests, columns)\n"
                "    block_n, num_warps = _decode_kernel_launch(\n"
                "        k_cache.dtype, q.shape[1], q.shape[2], decode_query_len\n"
                "    )\n"
                "    grid = (\n"
                "        num_requests,\n"
                "        triton.cdiv(columns, block_n * tiles_per_program),\n"
                "    )\n"
                "    _qsa_mqa_paged_uniform_kernel[grid](\n"
                "        q,\n"
                "        k_cache,\n"
                "        page_table,\n"
                "        visible_blocks,\n"
                "        logits,\n"
                "        *q.stride()[:-1],\n"
                "        *k_cache.stride()[:2],\n"
                "        *page_table.stride()[:-1],\n"
                "        *logits.stride()[:-1],\n"
                "        PAGE_SIZE=k_cache.shape[1],\n"
                "        PAGE_TABLE_WIDTH=page_table.shape[1],\n"
                "        NUM_HEADS=q.shape[1],\n"
                "        HEAD_DIM=q.shape[2],\n"
                "        DECODE_QUERY_LEN=decode_query_len,\n"
                "        BLOCK_N=block_n,\n"
                "        TILES_PER_PROG=tiles_per_program,\n"
                "        STAGES=2,\n"
                "        num_warps=num_warps,\n"
                "    )",
            ),
            (
                "    for query_start in range(0, rows, rows_per_chunk):\n"
                "        query_end = min(query_start + rows_per_chunk, rows)\n"
                "        query_slice = slice(query_start, query_end)\n"
                "        logits = _prefill_logits(\n"
                "            q,\n"
                "            k_cache,\n"
                "            page_table,\n"
                "            query_start_loc,\n"
                "            visible_blocks,\n"
                "            logits_workspace,\n"
                "            max_query_len,\n"
                "            logits_width,\n"
                "            query_offset=query_start,\n"
                "            num_queries=query_end - query_start,\n"
                "        )\n"
                "        _topk(\n"
                "            logits,\n"
                "            visible_blocks[query_slice],\n"
                "            token_topk,\n"
                "            compress_ratio,\n"
                "            block_indices[query_slice],\n"
                "            topk_workspace,\n"
                "            topk_backend,\n"
                "            prefill=True,\n"
                "        )",
                "    shard_start = 0\n"
                "    shard_end = rows\n"
                "    group = None\n"
                "    if (\n"
                "        q.dtype == torch.float16\n"
                "        and q.shape[1:] == (4, 128)\n"
                "        and rows >= 1024\n"
                "        and rows % 64 == 0\n"
                "        and max_seq_len >= 16384\n"
                "        and current_platform.get_device_capability() == (7, 5)\n"
                "    ):\n"
                "        from vllm.distributed.parallel_state import get_tp_group\n\n"
                "        tp_group = get_tp_group()\n"
                "        if tp_group.world_size in (2, 4):\n"
                "            group = tp_group\n"
                "            shard_rows = rows // group.world_size\n"
                "            shard_start = group.rank_in_group * shard_rows\n"
                "            shard_end = shard_start + shard_rows\n\n"
                "    for query_start in range(shard_start, shard_end, rows_per_chunk):\n"
                "        query_end = min(query_start + rows_per_chunk, shard_end)\n"
                "        query_slice = slice(query_start, query_end)\n"
                "        logits = _prefill_logits(\n"
                "            q,\n"
                "            k_cache,\n"
                "            page_table,\n"
                "            query_start_loc,\n"
                "            visible_blocks,\n"
                "            logits_workspace,\n"
                "            max_query_len,\n"
                "            logits_width,\n"
                "            query_offset=query_start,\n"
                "            num_queries=query_end - query_start,\n"
                "        )\n"
                "        _topk(\n"
                "            logits,\n"
                "            visible_blocks[query_slice],\n"
                "            token_topk,\n"
                "            compress_ratio,\n"
                "            block_indices[query_slice],\n"
                "            topk_workspace,\n"
                "            topk_backend,\n"
                "            prefill=True,\n"
                "        )\n"
                "    if group is not None:\n"
                "        gathered = group.all_gather(block_indices[shard_start:shard_end].contiguous(), dim=0)\n"
                "        block_indices.copy_(gathered)",
            ),
        ],
    )

    patch_file(
        site / "vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py",
        [
            (
                "    attention_profiles = warmup_qsa_sparse_paged_attention(\n"
                "        kv_cache,\n"
                "        block_table_for(owner.layer_name),\n"
                "        num_query_heads=owner.num_heads,\n"
                "        selection_width=indexer.output_width,\n"
                "    )",
                "    attention_profiles = warmup_qsa_sparse_paged_attention(\n"
                "        kv_cache,\n"
                "        block_table_for(owner.layer_name),\n"
                "        num_query_heads=owner.num_heads,\n"
                "        selection_width=indexer.output_width,\n"
                "        query_dtype=indexer.activation_dtype,\n"
                "        dcp_world_size=owner.impl.dcp_world_size,\n"
                "    )\n"
                "    if owner.impl.dcp_world_size > 1:\n"
                "        from vllm.models.qwen4_exp.nvidia.ops.qsa_dcp import (\n"
                "            warmup_qsa_localize_packed_dcp_indices,\n"
                "        )\n"
                "        warmup_qsa_localize_packed_dcp_indices(\n"
                "            selection_width=indexer.output_width,\n"
                "            dcp_world_size=owner.impl.dcp_world_size,\n"
                "            dcp_rank=owner.impl.dcp_rank,\n"
                "            cp_kv_cache_interleave_size=owner.impl.cp_kv_cache_interleave_size,\n"
                "        )",
            ),
        ],
    )

    # 8. worker/utils.py + extensible_kv_cache.py: packed page rebind guard
    patch_file(
        site / "vllm/v1/worker/utils.py",
        [
            (
                "        views = create_kv_cache_views(\n"
                "            buf,\n"
                "            spec,\n"
                "            kv_cache_config.num_blocks_of(tensor),\n"
                "            layout,\n"
                "            tensor,\n"
                "            kernel_block_size=layer_kernel_block_size(group_id, kernel_block_sizes),\n"
                "        )",
                "        views = create_kv_cache_views(\n"
                "            buf,\n"
                "            spec,\n"
                "            kv_cache_config.num_blocks_of(tensor),\n"
                "            layout,\n"
                "            tensor,\n"
                "            kernel_block_size=kv_cache_view_block_size(\n"
                "                spec, tensor, layer_kernel_block_size(group_id, kernel_block_sizes)\n"
                "            ),\n"
                "        )",
            ),
            (
                "def layer_kernel_block_size(\n"
                "    group_id: int, kernel_block_sizes: list[int] | None\n"
                ") -> int | None:\n"
                '    """Kernel block size to view the group\'s pages with, if it differs."""\n'
                "    kernel_block_size = None\n"
                "    if kernel_block_sizes is not None and group_id < len(kernel_block_sizes):\n"
                "        kernel_block_size = kernel_block_sizes[group_id]\n"
                "    return kernel_block_size",
                "def layer_kernel_block_size(\n"
                "    group_id: int, kernel_block_sizes: list[int] | None\n"
                ") -> int | None:\n"
                '    """Kernel block size to view the group\'s pages with, if it differs."""\n'
                "    kernel_block_size = None\n"
                "    if kernel_block_sizes is not None and group_id < len(kernel_block_sizes):\n"
                "        kernel_block_size = kernel_block_sizes[group_id]\n"
                "    return kernel_block_size\n\n\n"
                "def kv_cache_view_block_size(\n"
                "    spec: KVCacheSpec, tensor: KVCacheTensor, kernel_block_size: int | None\n"
                ") -> int | None:\n"
                '    """Keep packed manager pages whole until the attention layer maps them."""\n'
                "    if (\n"
                "        kernel_block_size is not None\n"
                "        and isinstance(spec, AttentionSpec)\n"
                "        and spec.page_size_padded is None\n"
                "        and spec.block_size > kernel_block_size\n"
                "        and spec.block_size % kernel_block_size == 0\n"
                "        and tensor.block_stride > spec.unpadded_page_size_bytes\n"
                "        and packed_kernel_blocks_are_mappable(\n"
                "            spec, kernel_block_size, tensor.block_stride\n"
                "        )\n"
                "    ):\n"
                "        return None\n"
                "    return kernel_block_size",
            ),
        ],
    )

    patch_file(
        site / "vllm/v1/worker/extensible_kv_cache.py",
        [
            (
                "from vllm.v1.worker.utils import layer_kernel_block_size, layer_spec_for_tensor",
                "from vllm.v1.worker.utils import (\n"
                "    kv_cache_view_block_size,\n"
                "    layer_kernel_block_size,\n"
                "    layer_spec_for_tensor,\n"
                ")",
            ),
            (
                "            kernel_block_size = layer_kernel_block_size(group_id, kernel_block_sizes)",
                "            kernel_block_size = kv_cache_view_block_size(\n"
                "                spec, tensor, layer_kernel_block_size(group_id, kernel_block_sizes)\n"
                "            )",
            ),
        ],
    )

    # 9. common/qsa_indexer.py: allow float16 kv cache dtype + DCP=2 support + cudagraph guard
    common_idx = site / "vllm/models/qwen4_exp/common/qsa_indexer.py"
    c_edits = [
        (
            '    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [\n'
            '        "auto",\n'
            '        "bfloat16",\n'
            '        "fp8",\n'
            '        "fp8_e4m3",\n'
            '    ]',
            '    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [\n'
            '        "auto",\n'
            '        "bfloat16",\n'
            '        "float16",\n'
            '        "fp8",\n'
            '        "fp8_e4m3",\n'
            '    ]',
        ),
        (
            "class _QSAIndexerCache(nn.Module, AttentionLayerBase):\n"
            "    supports_dcp = False",
            "class _QSAIndexerCache(nn.Module, AttentionLayerBase):\n"
            "    supports_dcp = True",
        ),
        (
            "        spec = AttentionSpec(\n"
            "            block_size=capacity,\n"
            "            num_kv_heads=1,\n"
            "            head_size=self.head_size,\n"
            "            head_size_v=0,\n"
            "            dtype=self.dtype,\n"
            "        )",
            "        spec = AttentionSpec(\n"
            "            block_size=capacity,\n"
            "            dcp_sharded=False,\n"
            "            num_kv_heads=1,\n"
            "            head_size=self.head_size,\n"
            "            head_size_v=0,\n"
            "            dtype=self.dtype,\n"
            "        )",
        ),
        (
            "    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:\n"
            "        del vllm_config\n"
            "        spec = MLAAttentionSpec(\n"
            "            block_size=self.cache_config.block_size,\n"
            "            num_kv_heads=1,\n"
            "            head_size=self.head_size,\n"
            "            dtype=self.dtype,\n"
            "            tokens_per_state=self.compress_ratio,\n"
            "            cache_role=SparseCacheRole.INDEXER,\n"
            "        )",
            "    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:\n"
            "        dcp_size = vllm_config.parallel_config.decode_context_parallel_size\n"
            "        spec = MLAAttentionSpec(\n"
            "            block_size=self.cache_config.block_size * dcp_size,\n"
            "            dcp_sharded=dcp_size == 1,\n"
            "            num_kv_heads=1,\n"
            "            head_size=self.head_size,\n"
            "            dtype=self.dtype,\n"
            "            tokens_per_state=self.compress_ratio,\n"
            "            cache_role=SparseCacheRole.INDEXER,\n"
            "        )",
        ),
    ]
    c_text = common_idx.read_text(encoding="utf-8")
    # Qwen4 v0.35.0 can round a 4+7 span to 12, incompatible with
    # 640-token hybrid pages. Keep whole groups and enough rejected rows.
    c_edits.append((
        "        capacity = round_up(span, self.compress_ratio)",
        "        capacity = round_up(span, self.compress_ratio)\n"
        "        if self.cache_config.block_size % capacity and self.compress_ratio == 4:\n"
        "            capacity = 1 << (span - 1).bit_length()",
    ))
    if "def build_for_cudagraph_capture" not in c_text:
        c_edits.append(
            (
                "class QSAIndexerBackend(AttentionBackend):",
                "    def build_for_cudagraph_capture(\n"
                "        self, common_attn_metadata: CommonAttentionMetadata\n"
                "    ) -> QSAIndexerMetadata:\n"
                "        metadata = super().build_for_cudagraph_capture(common_attn_metadata)\n"
                "        if self.compress_ratio != 1:\n"
                "            metadata.k_work_metadata.fill_(-1)\n"
                "        return metadata\n\n\n"
                "class QSAIndexerBackend(AttentionBackend):",
            )
        )
    else:
        print(f"[SKIP OK] {common_idx} already defines build_for_cudagraph_capture")
    patch_file(common_idx, c_edits)

    # 13. Qwen4ExpMTP: avoid hardcoded torch.bfloat16 on SM75 (--dtype half)
    mtp_py = site / "vllm/models/qwen4_exp/nvidia/mtp.py"
    if mtp_py.is_file():
        mtp_text = mtp_py.read_text(encoding="utf-8")
        if "# sm75-mtp-hc-dtype" not in mtp_text:
            patch_file(
                mtp_py,
                [
                    (
                        "        hc_config = HyperConnectionConfig(\n"
                        "            hc_count=config.hc_count,\n"
                        "            hidden_size=config.hidden_size,\n"
                        "            params_dtype=torch.bfloat16,",
                        "        hc_config = HyperConnectionConfig(\n"
                        "            hc_count=config.hc_count,\n"
                        "            hidden_size=config.hidden_size,\n"
                        "            params_dtype=vllm_config.model_config.dtype,  # sm75-mtp-hc-dtype",
                    )
                ],
            )
        else:
            print(f"[SKIP OK] {mtp_py} already patched for SM75 FP16 MTP")

    # 14. Qwen GDN: wire SM75 flashqla_legacy into v0.35 native MambaPrefillCheckpoint
    #     export pipeline + pre-warm store_cache_checkpoints_kernel (ported from PR #16).
    gdn_py = site / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    if gdn_py.is_file():
        gdn_text = gdn_py.read_text(encoding="utf-8")
        if "# sm75-flashqla-checkpoint-export" not in gdn_text:
            patch_file(
                gdn_py,
                [
                    (
                        "def flashqla_legacy_varlen_chunk_gated_delta_rule(\n"
                        "    q: torch.Tensor,\n"
                        "    k: torch.Tensor,\n"
                        "    v: torch.Tensor,\n"
                        "    g: torch.Tensor,\n"
                        "    beta: torch.Tensor,\n"
                        "    initial_state: torch.Tensor,\n"
                        "    output_final_state: bool,\n"
                        "    cu_seqlens: torch.Tensor,\n"
                        "    use_qk_l2norm_in_kernel: bool = True,\n"
                        "):\n"
                        '    """Run a packed varlen prefill as one FlashQLA CUDA batch."""\n'
                        "    from vllm_sm75_flashqla import chunk_gated_delta_rule_fwd_legacy_varlen\n"
                        "    if use_qk_l2norm_in_kernel:\n"
                        "        q = l2norm_fwd(q)\n"
                        "        k = l2norm_fwd(k)\n\n"
                        "    output_dtype = v.dtype\n"
                        "    state_dtype = initial_state.dtype\n"
                        "    qkv_dtype = torch.float16\n"
                        "    scale = q.shape[-1] ** -0.5\n"
                        "    output, final_state = chunk_gated_delta_rule_fwd_legacy_varlen(\n"
                        "        q.to(qkv_dtype).contiguous(),\n"
                        "        k.to(qkv_dtype).contiguous(),\n"
                        "        v.to(qkv_dtype).contiguous(),\n"
                        "        g.to(torch.float32).contiguous(),\n"
                        "        beta.to(torch.float32).contiguous(),\n"
                        "        cu_seqlens.contiguous(),\n"
                        "        scale,\n"
                        "        initial_state.to(torch.float32).contiguous(),\n"
                        "    )\n"
                        "    output = output.to(output_dtype)\n"
                        "    if output_final_state:\n"
                        "        final_state = final_state.to(state_dtype)\n"
                        "    else:\n"
                        "        final_state = None\n"
                        "    return output, final_state",
                        "def flashqla_legacy_varlen_chunk_gated_delta_rule(\n"
                        "    q: torch.Tensor,\n"
                        "    k: torch.Tensor,\n"
                        "    v: torch.Tensor,\n"
                        "    g: torch.Tensor,\n"
                        "    beta: torch.Tensor,\n"
                        "    initial_state: torch.Tensor,\n"
                        "    output_final_state: bool,\n"
                        "    cu_seqlens: torch.Tensor,\n"
                        "    use_qk_l2norm_in_kernel: bool = True,\n"
                        "    checkpoint_offsets: torch.Tensor | None = None,\n"
                        "    checkpoint_rows: torch.Tensor | None = None,\n"
                        "    checkpoint_state: torch.Tensor | None = None,\n"
                        "):\n"
                        '    """Run a packed varlen prefill as one FlashQLA CUDA batch."""\n'
                        "    # sm75-flashqla-checkpoint-export\n"
                        "    from vllm_sm75_flashqla import chunk_gated_delta_rule_fwd_legacy_varlen\n"
                        "    if use_qk_l2norm_in_kernel:\n"
                        "        q = l2norm_fwd(q)\n"
                        "        k = l2norm_fwd(k)\n\n"
                        "    output_dtype = v.dtype\n"
                        "    state_dtype = initial_state.dtype\n"
                        "    qkv_dtype = torch.float16\n"
                        "    scale = q.shape[-1] ** -0.5\n"
                        "    ckpt_buf = None\n"
                        "    if checkpoint_state is not None:\n"
                        "        if checkpoint_state.dtype == torch.float32:\n"
                        "            ckpt_buf = checkpoint_state\n"
                        "        else:\n"
                        "            ckpt_buf = torch.empty(\n"
                        "                checkpoint_state.shape,\n"
                        "                dtype=torch.float32,\n"
                        "                device=checkpoint_state.device,\n"
                        "            )\n"
                        "    output, final_state = chunk_gated_delta_rule_fwd_legacy_varlen(\n"
                        "        q.to(qkv_dtype).contiguous(),\n"
                        "        k.to(qkv_dtype).contiguous(),\n"
                        "        v.to(qkv_dtype).contiguous(),\n"
                        "        g.to(torch.float32).contiguous(),\n"
                        "        beta.to(torch.float32).contiguous(),\n"
                        "        cu_seqlens.contiguous(),\n"
                        "        scale,\n"
                        "        initial_state.to(torch.float32).contiguous(),\n"
                        "        checkpoint_offsets=checkpoint_offsets,\n"
                        "        checkpoint_rows=checkpoint_rows,\n"
                        "        checkpoint_state=ckpt_buf,\n"
                        "    )\n"
                        "    if checkpoint_state is not None and ckpt_buf is not checkpoint_state:\n"
                        "        checkpoint_state.copy_(ckpt_buf.to(checkpoint_state.dtype))\n"
                        "    output = output.to(output_dtype)\n"
                        "    if output_final_state:\n"
                        "        final_state = final_state.to(state_dtype)\n"
                        "    else:\n"
                        "        final_state = None\n"
                        "    return output, final_state",
                    ),
                    (
                        '            elif (\n'
                        '                self.gdn_prefill_backend in ("triton", "aiter_flydsl")\n'
                        '                and current_platform.is_cuda_alike()\n'
                        '            ):\n'
                        '                self._checkpoint_alignment = FLA_CHUNK_SIZE',
                        '            elif (\n'
                        '                self.gdn_prefill_backend in ("triton", "aiter_flydsl")\n'
                        '                and current_platform.is_cuda_alike()\n'
                        '            ):\n'
                        '                self._checkpoint_alignment = FLA_CHUNK_SIZE\n'
                        '            elif (\n'
                        '                self.gdn_prefill_backend == "flashqla_legacy"\n'
                        '                and current_platform.is_cuda_alike()\n'
                        '            ):\n'
                        '                # SM75 FlashQLA exports at any token offset inside one scan.\n'
                        '                self._checkpoint_alignment = 1',
                    ),
                    (
                        "            elif self._exports_checkpoints:\n"
                        "                # Storing checkpoints is a kernel variant of its own.\n"
                        "                (checkpoint_state,) = current_workspace_manager().get_simultaneous(\n"
                        "                    self._checkpoint_buffer_spec\n"
                        "                )\n"
                        "                fla_chunk_gated_delta_rule(\n"
                        "                    q=q,\n"
                        "                    k=k,\n"
                        "                    v=v,\n"
                        "                    g=g,\n"
                        "                    beta=beta,\n"
                        "                    initial_state=state,\n"
                        "                    output_final_state=True,\n"
                        "                    cu_seqlens=cu_seqlens,\n"
                        "                    use_qk_l2norm_in_kernel=False,\n"
                        "                    checkpoint_state=checkpoint_state[:1],\n"
                        "                    checkpoint_offsets=torch.zeros(1, device=device, dtype=torch.int32),\n"
                        "                )",
                        "            elif self._exports_checkpoints and self.gdn_prefill_backend == \"flashqla_legacy\":\n"
                        "                (checkpoint_state,) = current_workspace_manager().get_simultaneous(\n"
                        "                    self._checkpoint_buffer_spec\n"
                        "                )\n"
                        "                ckpt_offs = torch.tensor([T], device=device, dtype=torch.int32)\n"
                        "                flashqla_legacy_varlen_chunk_gated_delta_rule(\n"
                        "                    q=q,\n"
                        "                    k=k,\n"
                        "                    v=v,\n"
                        "                    g=g,\n"
                        "                    beta=beta,\n"
                        "                    initial_state=state,\n"
                        "                    output_final_state=True,\n"
                        "                    cu_seqlens=cu_seqlens,\n"
                        "                    use_qk_l2norm_in_kernel=False,\n"
                        "                    checkpoint_offsets=ckpt_offs,\n"
                        "                    checkpoint_state=checkpoint_state[:1],\n"
                        "                )\n"
                        "                # Pre-warm Triton store_cache_checkpoints_kernel to eliminate first-request JIT spike.\n"
                        "                from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata\n"
                        "                from vllm.v1.attention.backends.utils import NULL_BLOCK_ID\n"
                        "                dummy_conv_state = torch.zeros(\n"
                        "                    (1, dummy_mixed_qkv.shape[-1], self.conv_kernel_size - 1),\n"
                        "                    dtype=dummy_mixed_qkv.dtype,\n"
                        "                    device=device,\n"
                        "                )\n"
                        "                dummy_ssm_state = torch.zeros_like(checkpoint_state[:1])\n"
                        "                dummy_ckpt = MambaPrefillCheckpointMetadata(\n"
                        "                    checkpoint_offsets=ckpt_offs,\n"
                        "                    state_indices=torch.tensor([NULL_BLOCK_ID], device=device, dtype=torch.int32),\n"
                        "                    offsets=[T],\n"
                        "                    query_lens=[T],\n"
                        "                )\n"
                        "                self._checkpoint_exporter.export(\n"
                        "                    dummy_ckpt,\n"
                        "                    raw_qkv=dummy_mixed_qkv,\n"
                        "                    conv_state=dummy_conv_state,\n"
                        "                    recurrent_checkpoint=checkpoint_state[:1],\n"
                        "                    recurrent_state=dummy_ssm_state,\n"
                        "                    cu_seqlens=cu_seqlens,\n"
                        "                )\n"
                        "            elif self._exports_checkpoints:\n"
                        "                # Storing checkpoints is a kernel variant of its own.\n"
                        "                (checkpoint_state,) = current_workspace_manager().get_simultaneous(\n"
                        "                    self._checkpoint_buffer_spec\n"
                        "                )\n"
                        "                fla_chunk_gated_delta_rule(\n"
                        "                    q=q,\n"
                        "                    k=k,\n"
                        "                    v=v,\n"
                        "                    g=g,\n"
                        "                    beta=beta,\n"
                        "                    initial_state=state,\n"
                        "                    output_final_state=True,\n"
                        "                    cu_seqlens=cu_seqlens,\n"
                        "                    use_qk_l2norm_in_kernel=False,\n"
                        "                    checkpoint_state=checkpoint_state[:1],\n"
                        "                    checkpoint_offsets=torch.zeros(1, device=device, dtype=torch.int32),\n"
                        "                )",
                    ),
                    (
                        "            elif attn_metadata.checkpoint is not None:\n"
                        "                core_attn_out_non_spec, last_recurrent_state = (\n"
                        "                    self._forward_triton_prefill_with_checkpoints(\n"
                        "                        query_non_spec,\n"
                        "                        key_non_spec,\n"
                        "                        value_non_spec,\n"
                        "                        g_non_spec,\n"
                        "                        beta_non_spec,\n"
                        "                        attn_metadata,\n"
                        "                        ssm_state=ssm_state,\n"
                        "                        conv_state=conv_state,\n"
                        "                        conv_input=conv_input_non_spec,\n"
                        "                    )\n"
                        "                )",
                        "            elif (\n"
                        "                attn_metadata.checkpoint is not None\n"
                        "                and self.gdn_prefill_backend == \"flashqla_legacy\"\n"
                        "            ):\n"
                        "                core_attn_out_non_spec, last_recurrent_state = (\n"
                        "                    self._forward_flashqla_legacy_prefill_with_checkpoints(\n"
                        "                        query_non_spec,\n"
                        "                        key_non_spec,\n"
                        "                        value_non_spec,\n"
                        "                        g_non_spec,\n"
                        "                        beta_non_spec,\n"
                        "                        attn_metadata,\n"
                        "                        ssm_state=ssm_state,\n"
                        "                        conv_state=conv_state,\n"
                        "                        conv_input=conv_input_non_spec,\n"
                        "                    )\n"
                        "                )\n"
                        "            elif attn_metadata.checkpoint is not None:\n"
                        "                core_attn_out_non_spec, last_recurrent_state = (\n"
                        "                    self._forward_triton_prefill_with_checkpoints(\n"
                        "                        query_non_spec,\n"
                        "                        key_non_spec,\n"
                        "                        value_non_spec,\n"
                        "                        g_non_spec,\n"
                        "                        beta_non_spec,\n"
                        "                        attn_metadata,\n"
                        "                        ssm_state=ssm_state,\n"
                        "                        conv_state=conv_state,\n"
                        "                        conv_input=conv_input_non_spec,\n"
                        "                    )\n"
                        "                )",
                    ),
                    (
                        "    def _forward_triton_prefill_with_checkpoints(\n",
                        "    def _forward_flashqla_legacy_prefill_with_checkpoints(\n"
                        "        self,\n"
                        "        q: torch.Tensor,\n"
                        "        k: torch.Tensor,\n"
                        "        v: torch.Tensor,\n"
                        "        g: torch.Tensor,\n"
                        "        beta: torch.Tensor,\n"
                        "        attn_metadata: GDNAttentionMetadata,\n"
                        "        *,\n"
                        "        ssm_state: torch.Tensor,\n"
                        "        conv_state: torch.Tensor,\n"
                        "        conv_input: torch.Tensor | None,\n"
                        "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                        '        """SM75 FlashQLA packed-varlen prefill with native mid-prefill checkpoint export."""\n'
                        "        checkpoint = attn_metadata.checkpoint\n"
                        "        assert checkpoint is not None\n"
                        "        assert attn_metadata.prefill_state_indices is not None\n"
                        "        assert attn_metadata.prefill_has_initial_state is not None\n"
                        "        assert attn_metadata.prefill_query_start_loc is not None\n"
                        "        assert attn_metadata.non_spec_query_start_loc is not None\n"
                        "        assert conv_input is not None\n"
                        "        initial_state = gather_initial_states(\n"
                        "            ssm_state,\n"
                        "            attn_metadata.prefill_state_indices,\n"
                        "            attn_metadata.prefill_has_initial_state,\n"
                        "        )\n"
                        "        num_rows = checkpoint.checkpoint_offsets.shape[0]\n"
                        "        (checkpoint_state,) = current_workspace_manager().get_simultaneous(\n"
                        "            self._checkpoint_buffer_spec\n"
                        "        )\n"
                        "        checkpoint_state = checkpoint_state[:num_rows]\n"
                        "        first = num_rows - initial_state.shape[0]\n"
                        "        core_out, final_state = flashqla_legacy_varlen_chunk_gated_delta_rule(\n"
                        "            q=q,\n"
                        "            k=k,\n"
                        "            v=v,\n"
                        "            g=g,\n"
                        "            beta=beta,\n"
                        "            initial_state=initial_state,\n"
                        "            output_final_state=True,\n"
                        "            cu_seqlens=attn_metadata.prefill_query_start_loc,\n"
                        "            use_qk_l2norm_in_kernel=False,\n"
                        "            checkpoint_offsets=checkpoint.checkpoint_offsets[first:],\n"
                        "            checkpoint_state=checkpoint_state[first:],\n"
                        "        )\n"
                        "        self._checkpoint_exporter.export(\n"
                        "            checkpoint,\n"
                        "            raw_qkv=conv_input,\n"
                        "            conv_state=conv_state,\n"
                        "            recurrent_checkpoint=checkpoint_state,\n"
                        "            recurrent_state=ssm_state,\n"
                        "            cu_seqlens=attn_metadata.non_spec_query_start_loc,\n"
                        "        )\n"
                        "        return core_out, final_state\n\n"
                        "    def _forward_triton_prefill_with_checkpoints(\n",
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {gdn_py} already patched for SM75 FlashQLA checkpoint export")

    # 15. Opt-in GDS cost-aware prefix-cache eviction + Leaf-Last protection (ported from PR #16).
    cache_cfg_py = site / "vllm/config/cache.py"
    if cache_cfg_py.is_file():
        cc_text = cache_cfg_py.read_text(encoding="utf-8")
        if "PrefixCacheEviction" not in cc_text:
            patch_file(
                cache_cfg_py,
                [
                    (
                        'MambaDType = Literal["auto", "float32", "float16", "bfloat16"]\n'
                        'PrefixCachingHashAlgo = Literal["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"]\n'
                        'KVOffloadingBackend = Literal["native", "lmcache"]',
                        'MambaDType = Literal["auto", "float32", "float16", "bfloat16"]\n'
                        'PrefixCachingHashAlgo = Literal["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"]\n'
                        'PrefixCacheEviction = Literal["lru", "gds"]\n'
                        'KVOffloadingBackend = Literal["native", "lmcache"]',
                    ),
                    (
                        "    enable_mamba_shared_prefix_checkpoint: bool = False\n"
                        '    """Also register a Mamba checkpoint at the shared-prefix junction --\n'
                        "    where a sibling request was observed to resume -- instead of only at the\n"
                        "    prompt tail. Off by default; only takes effect with prefix caching enabled\n"
                        '    and a prefix match unit smaller than the Mamba block size."""',
                        "    enable_mamba_shared_prefix_checkpoint: bool = False\n"
                        '    """Also register a Mamba checkpoint at the shared-prefix junction --\n'
                        "    where a sibling request was observed to resume -- instead of only at the\n"
                        "    prompt tail. Off by default; only takes effect with prefix caching enabled\n"
                        '    and a prefix match unit smaller than the Mamba block size."""\n'
                        '    prefix_cache_eviction: PrefixCacheEviction = "lru"\n'
                        '    """Eviction policy for cached blocks in BlockPool: `lru` (default) or `gds`\n'
                        '    (cost-aware GreedyDual-Size, ported from FlashStates PR #16)."""\n'
                        "    prefill_cost_coefficients: tuple[float, float] = (2.230e-5, 4.34e-6)\n"
                        '    """Prefill cost coefficients (per_token, per_token_per_100k) used by `gds` eviction."""\n'
                        "    prefix_cache_leaf_last: bool = False\n"
                        '    """When `prefix_cache_eviction=gds`, evict interior blocks before active leaf blocks."""\n'
                        "    prefix_cache_leaf_idle_seconds: float | None = Field(default=None, gt=0)\n"
                        '    """With `prefix_cache_leaf_last`, demote idle leaves after this many seconds."""',
                    ),
                    (
                        '            "enable_mamba_shared_prefix_checkpoint",\n',
                        '            "enable_mamba_shared_prefix_checkpoint",\n'
                        '            "prefix_cache_eviction",\n'
                        '            "prefill_cost_coefficients",\n'
                        '            "prefix_cache_leaf_last",\n'
                        '            "prefix_cache_leaf_idle_seconds",\n',
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {cache_cfg_py} already patched for GDS eviction")

    arg_utils_py = site / "vllm/engine/arg_utils.py"
    if arg_utils_py.is_file():
        au_text = arg_utils_py.read_text(encoding="utf-8")
        if "prefix_cache_eviction" not in au_text:
            patch_file(
                arg_utils_py,
                [
                    (
                        "from vllm.config.cache import (\n"
                        "    CacheDType,\n"
                        "    KVOffloadingBackend,\n"
                        "    MambaDType,\n"
                        "    PrefixCachingHashAlgo,\n"
                        ")",
                        "from vllm.config.cache import (\n"
                        "    CacheDType,\n"
                        "    KVOffloadingBackend,\n"
                        "    MambaDType,\n"
                        "    PrefixCacheEviction,\n"
                        "    PrefixCachingHashAlgo,\n"
                        ")",
                    ),
                    (
                        "    enable_mamba_shared_prefix_checkpoint: bool = (\n"
                        "        CacheConfig.enable_mamba_shared_prefix_checkpoint\n"
                        "    )",
                        "    enable_mamba_shared_prefix_checkpoint: bool = (\n"
                        "        CacheConfig.enable_mamba_shared_prefix_checkpoint\n"
                        "    )\n"
                        "    prefix_cache_eviction: PrefixCacheEviction = (\n"
                        "        CacheConfig.prefix_cache_eviction\n"
                        "    )\n"
                        "    prefill_cost_coefficients: tuple[float, float] = (\n"
                        "        CacheConfig.prefill_cost_coefficients\n"
                        "    )\n"
                        "    prefix_cache_leaf_last: bool = CacheConfig.prefix_cache_leaf_last\n"
                        "    prefix_cache_leaf_idle_seconds: float | None = get_field(\n"
                        '        CacheConfig, "prefix_cache_leaf_idle_seconds"\n'
                        "    )",
                    ),
                    (
                        '        cache_group.add_argument(\n'
                        '            "--enable-mamba-shared-prefix-checkpoint",\n'
                        '            **cache_kwargs["enable_mamba_shared_prefix_checkpoint"],\n'
                        '        )',
                        '        cache_group.add_argument(\n'
                        '            "--enable-mamba-shared-prefix-checkpoint",\n'
                        '            **cache_kwargs["enable_mamba_shared_prefix_checkpoint"],\n'
                        '        )\n'
                        '        cache_group.add_argument(\n'
                        '            "--prefix-cache-eviction",\n'
                        '            **cache_kwargs["prefix_cache_eviction"],\n'
                        '        )\n'
                        '        cache_group.add_argument(\n'
                        '            "--prefill-cost-coefficients",\n'
                        '            nargs=2,\n'
                        '            type=float,\n'
                        '            default=CacheConfig.prefill_cost_coefficients,\n'
                        '            help="Prefill cost coefficients (per_token per_token_per_100k) for GDS eviction.",\n'
                        '        )\n'
                        '        cache_group.add_argument(\n'
                        '            "--prefix-cache-leaf-last",\n'
                        '            **cache_kwargs["prefix_cache_leaf_last"],\n'
                        '        )\n'
                        '        cache_group.add_argument(\n'
                        '            "--prefix-cache-leaf-idle-seconds",\n'
                        '            **cache_kwargs["prefix_cache_leaf_idle_seconds"],\n'
                        '        )',
                    ),
                    (
                        "            enable_mamba_shared_prefix_checkpoint=(\n"
                        "                self.enable_mamba_shared_prefix_checkpoint\n"
                        "            ),",
                        "            enable_mamba_shared_prefix_checkpoint=(\n"
                        "                self.enable_mamba_shared_prefix_checkpoint\n"
                        "            ),\n"
                        "            prefix_cache_eviction=self.prefix_cache_eviction,\n"
                        "            prefill_cost_coefficients=tuple(self.prefill_cost_coefficients),\n"
                        "            prefix_cache_leaf_last=self.prefix_cache_leaf_last,\n"
                        "            prefix_cache_leaf_idle_seconds=self.prefix_cache_leaf_idle_seconds,",
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {arg_utils_py} already patched for GDS eviction")

    block_pool_py = site / "vllm/v1/core/block_pool.py"
    if block_pool_py.is_file():
        bp_text = block_pool_py.read_text(encoding="utf-8")
        if "self.eviction_policy" not in bp_text:
            patch_file(
                block_pool_py,
                [
                    (
                        "        metrics_collector: KVCacheMetricsCollector | None = None,\n"
                        "        num_hash_lookahead_tokens: int = 0,\n"
                        "        medium: str = MEDIUM_GPU,\n"
                        "    ):",
                        "        metrics_collector: KVCacheMetricsCollector | None = None,\n"
                        "        num_hash_lookahead_tokens: int = 0,\n"
                        "        medium: str = MEDIUM_GPU,\n"
                        "        eviction_policy: Any = None,\n"
                        "    ):",
                    ),
                    (
                        "        self.metrics_collector = metrics_collector\n"
                        "        # Callbacks for blocks released with ``unpin_blocks`` whose contents\n"
                        "        # are still being read until the pool reuses them.\n"
                        "        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}",
                        "        self.metrics_collector = metrics_collector\n"
                        "        self.eviction_policy = eviction_policy\n"
                        "        # Callbacks for blocks released with ``unpin_blocks`` whose contents\n"
                        "        # are still being read until the pool reuses them.\n"
                        "        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}",
                    ),
                    (
                        "            self._insert_block_hash(\n"
                        "                block_hash_with_group_id,\n"
                        "                blk,\n"
                        "                num_tokens=num_hash_tokens,\n"
                        "            )\n"
                        "            if new_hashes is not None:\n"
                        "                new_hashes.append(maybe_convert_block_hash(block_hash))",
                        "            self._insert_block_hash(\n"
                        "                block_hash_with_group_id,\n"
                        "                blk,\n"
                        "                num_tokens=num_hash_tokens,\n"
                        "            )\n"
                        "            if self.eviction_policy is not None:\n"
                        "                blk_idx = num_cached_blocks + i\n"
                        "                parent_hash_key = (\n"
                        "                    BlockHashWithGroupId(block_hashes[blk_idx - 1] + group_suffix)\n"
                        "                    if blk_idx > 0\n"
                        "                    else None\n"
                        "                )\n"
                        "                self.eviction_policy.on_block_cached(\n"
                        "                    self,\n"
                        "                    blk,\n"
                        "                    block_hash_with_group_id,\n"
                        "                    parent_hash_key,\n"
                        "                    blk_idx * block_size,\n"
                        "                    num_hash_tokens,\n"
                        "                )\n"
                        "            if new_hashes is not None:\n"
                        "                new_hashes.append(maybe_convert_block_hash(block_hash))",
                    ),
                    (
                        "        self._insert_block_hash(\n"
                        "            block_hash_with_group_id,\n"
                        "            block,\n"
                        "            num_tokens=num_hash_blocks * self.hash_block_size,\n"
                        "        )\n"
                        "        if self.enable_kv_cache_events and not already_cached:",
                        "        self._insert_block_hash(\n"
                        "            block_hash_with_group_id,\n"
                        "            block,\n"
                        "            num_tokens=num_hash_blocks * self.hash_block_size,\n"
                        "        )\n"
                        "        if self.eviction_policy is not None:\n"
                        "            p_hash, p_start = self._get_partial_block_parent_hash_and_start(\n"
                        "                request, num_tokens\n"
                        "            )\n"
                        "            p_key = (\n"
                        "                make_block_hash_with_group_id(p_hash, kv_cache_group_id)\n"
                        "                if p_hash is not None\n"
                        "                else None\n"
                        "            )\n"
                        "            self.eviction_policy.on_block_cached(\n"
                        "                self,\n"
                        "                block,\n"
                        "                block_hash_with_group_id,\n"
                        "                p_key,\n"
                        "                p_start,\n"
                        "                num_hash_blocks * self.hash_block_size,\n"
                        "            )\n"
                        "        if self.enable_kv_cache_events and not already_cached:",
                    ),
                    (
                        "        if num_blocks > self.get_num_free_blocks():\n"
                        '            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")\n\n'
                        "        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)",
                        "        if num_blocks > self.get_num_free_blocks():\n"
                        '            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")\n\n'
                        "        if self.enable_caching and self.eviction_policy is not None:\n"
                        "            self.eviction_policy.prepare_eviction(self, num_blocks)\n\n"
                        "        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)",
                    ),
                    (
                        "        if self.metrics_collector:\n"
                        "            self.metrics_collector.on_block_evicted(block)\n\n"
                        "        evicted_hashes = self._remove_cached_block_hashes(block)",
                        "        if self.metrics_collector:\n"
                        "            self.metrics_collector.on_block_evicted(block)\n"
                        "        if self.eviction_policy is not None:\n"
                        "            self.eviction_policy.on_block_evicted(self, block)\n\n"
                        "        evicted_hashes = self._remove_cached_block_hashes(block)",
                    ),
                    (
                        "            if self.metrics_collector:\n"
                        "                self.metrics_collector.on_block_accessed(block)",
                        "            if self.metrics_collector:\n"
                        "                self.metrics_collector.on_block_accessed(block)\n"
                        "        if self.eviction_policy is not None and blocks:\n"
                        "            self.eviction_policy.on_blocks_touched(list(blocks))",
                    ),
                    (
                        "        # Blocks to reuse last are appended to the end of the free queue.\n"
                        "        self.free_block_queue.append_n(blocks_to_evict_last)",
                        "        # Blocks to reuse last are appended to the end of the free queue.\n"
                        "        self.free_block_queue.append_n(blocks_to_evict_last)\n"
                        "        if self.eviction_policy is not None and blocks_to_evict_last:\n"
                        "            self.eviction_policy.on_blocks_freed(self, blocks_to_evict_last)",
                    ),
                    (
                        "        if self.metrics_collector:\n"
                        "            self.metrics_collector.reset()",
                        "        if self.eviction_policy is not None:\n"
                        "            self.eviction_policy.reset()\n"
                        "        if self.metrics_collector:\n"
                        "            self.metrics_collector.reset()",
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {block_pool_py} already patched for GDS eviction")

    coord_py = site / "vllm/v1/core/kv_cache_coordinator.py"
    if coord_py.is_file():
        co_text = coord_py.read_text(encoding="utf-8")
        if "eviction_policy" not in co_text:
            patch_file(
                coord_py,
                [
                    (
                        "        metrics_collector: KVCacheMetricsCollector | None = None,\n"
                        "        num_hash_lookahead_tokens: int = 0,\n"
                        "    ):\n"
                        "        self.kv_cache_config = kv_cache_config",
                        "        metrics_collector: KVCacheMetricsCollector | None = None,\n"
                        "        num_hash_lookahead_tokens: int = 0,\n"
                        "        eviction_policy=None,\n"
                        "    ):\n"
                        "        self.kv_cache_config = kv_cache_config",
                    ),
                    (
                        "        self.block_pool = BlockPool(\n"
                        "            num_gpu_blocks=kv_cache_config.num_blocks,\n"
                        "            enable_caching=enable_caching,\n"
                        "            hash_block_size=hash_block_size,\n"
                        "            enable_kv_cache_events=enable_kv_cache_events,\n"
                        "            metrics_collector=metrics_collector,\n"
                        "            num_hash_lookahead_tokens=num_hash_lookahead_tokens,\n"
                        "        )",
                        "        self.block_pool = BlockPool(\n"
                        "            num_gpu_blocks=kv_cache_config.num_blocks,\n"
                        "            enable_caching=enable_caching,\n"
                        "            hash_block_size=hash_block_size,\n"
                        "            enable_kv_cache_events=enable_kv_cache_events,\n"
                        "            metrics_collector=metrics_collector,\n"
                        "            num_hash_lookahead_tokens=num_hash_lookahead_tokens,\n"
                        "            eviction_policy=eviction_policy,\n"
                        "        )",
                    ),
                    (
                        "def get_kv_cache_coordinator(\n"
                        "    kv_cache_config: KVCacheConfig,\n"
                        "    max_model_len: int,\n"
                        "    max_in_flight_tokens: int,\n"
                        "    enable_caching: bool,\n"
                        "    enable_kv_cache_events: bool,\n"
                        "    dcp_world_size: int,\n"
                        "    scheduler_block_size: int,\n"
                        "    hash_block_size: int,\n"
                        "    metrics_collector: KVCacheMetricsCollector | None = None,\n"
                        "    num_hash_lookahead_tokens: int = 0,\n"
                        "    allow_partial_hash_hits: bool = True,\n"
                        ") -> KVCacheCoordinator:",
                        "def get_kv_cache_coordinator(\n"
                        "    kv_cache_config: KVCacheConfig,\n"
                        "    max_model_len: int,\n"
                        "    max_in_flight_tokens: int,\n"
                        "    enable_caching: bool,\n"
                        "    enable_kv_cache_events: bool,\n"
                        "    dcp_world_size: int,\n"
                        "    scheduler_block_size: int,\n"
                        "    hash_block_size: int,\n"
                        "    metrics_collector: KVCacheMetricsCollector | None = None,\n"
                        "    num_hash_lookahead_tokens: int = 0,\n"
                        "    allow_partial_hash_hits: bool = True,\n"
                        "    eviction_policy=None,\n"
                        ") -> KVCacheCoordinator:",
                    ),
                    (
                        "    if len(kv_cache_config.kv_cache_groups) == 1:\n"
                        "        return UnitaryKVCacheCoordinator(\n"
                        "            kv_cache_config,\n"
                        "            max_model_len,\n"
                        "            max_in_flight_tokens,\n"
                        "            enable_caching,\n"
                        "            enable_kv_cache_events,\n"
                        "            dcp_world_size=dcp_world_size,\n"
                        "            scheduler_block_size=scheduler_block_size,\n"
                        "            hash_block_size=hash_block_size,\n"
                        "            metrics_collector=metrics_collector,\n"
                        "            num_hash_lookahead_tokens=num_hash_lookahead_tokens,\n"
                        "        )\n"
                        "    return HybridKVCacheCoordinator(\n"
                        "        kv_cache_config,\n"
                        "        max_model_len,\n"
                        "        max_in_flight_tokens,\n"
                        "        enable_caching,\n"
                        "        enable_kv_cache_events,\n"
                        "        dcp_world_size=dcp_world_size,\n"
                        "        scheduler_block_size=scheduler_block_size,\n"
                        "        hash_block_size=hash_block_size,\n"
                        "        metrics_collector=metrics_collector,\n"
                        "        num_hash_lookahead_tokens=num_hash_lookahead_tokens,\n"
                        "        allow_partial_hash_hits=allow_partial_hash_hits,\n"
                        "    )",
                        "    if len(kv_cache_config.kv_cache_groups) == 1:\n"
                        "        coord = UnitaryKVCacheCoordinator(\n"
                        "            kv_cache_config,\n"
                        "            max_model_len,\n"
                        "            max_in_flight_tokens,\n"
                        "            enable_caching,\n"
                        "            enable_kv_cache_events,\n"
                        "            dcp_world_size=dcp_world_size,\n"
                        "            scheduler_block_size=scheduler_block_size,\n"
                        "            hash_block_size=hash_block_size,\n"
                        "            metrics_collector=metrics_collector,\n"
                        "            num_hash_lookahead_tokens=num_hash_lookahead_tokens,\n"
                        "        )\n"
                        "        coord.block_pool.eviction_policy = eviction_policy\n"
                        "        return coord\n"
                        "    coord = HybridKVCacheCoordinator(\n"
                        "        kv_cache_config,\n"
                        "        max_model_len,\n"
                        "        max_in_flight_tokens,\n"
                        "        enable_caching,\n"
                        "        enable_kv_cache_events,\n"
                        "        dcp_world_size=dcp_world_size,\n"
                        "        scheduler_block_size=scheduler_block_size,\n"
                        "        hash_block_size=hash_block_size,\n"
                        "        metrics_collector=metrics_collector,\n"
                        "        num_hash_lookahead_tokens=num_hash_lookahead_tokens,\n"
                        "        allow_partial_hash_hits=allow_partial_hash_hits,\n"
                        "    )\n"
                        "    coord.block_pool.eviction_policy = eviction_policy\n"
                        "    return coord",
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {coord_py} already patched for GDS eviction")

    kvm_py = site / "vllm/v1/core/kv_cache_manager.py"
    if kvm_py.is_file():
        km_text = kvm_py.read_text(encoding="utf-8")
        if "eviction_policy" not in km_text:
            patch_file(
                kvm_py,
                [
                    (
                        "        watermark: float = 0.0,\n"
                        "        enable_mamba_shared_prefix_checkpoint: bool = False,\n"
                        "    ) -> None:",
                        "        watermark: float = 0.0,\n"
                        "        enable_mamba_shared_prefix_checkpoint: bool = False,\n"
                        "        eviction_policy=None,\n"
                        "    ) -> None:",
                    ),
                    (
                        "            hash_block_size=hash_block_size,\n"
                        "            metrics_collector=self.metrics_collector,\n"
                        "        )",
                        "            hash_block_size=hash_block_size,\n"
                        "            metrics_collector=self.metrics_collector,\n"
                        "            eviction_policy=eviction_policy,\n"
                        "        )",
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {kvm_py} already patched for GDS eviction")

    sched_py = site / "vllm/v1/core/sched/scheduler.py"
    if sched_py.is_file():
        sc_text = sched_py.read_text(encoding="utf-8")
        if "BlockPoolGDSEvictionPolicy" not in sc_text:
            patch_file(
                sched_py,
                [
                    (
                        "        self.kv_cache_manager = KVCacheManager(\n"
                        "            kv_cache_config=kv_cache_config,\n"
                        "            max_model_len=self.max_model_len,\n"
                        "            max_in_flight_tokens=vllm_config.max_in_flight_tokens,\n"
                        "            enable_caching=self.cache_config.enable_prefix_caching,\n"
                        "            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,\n"
                        "            collect_stats=self.collect_stats,\n"
                        "            enable_kv_cache_events=self.enable_kv_cache_events,\n"
                        "            dcp_world_size=self.dcp_world_size,\n"
                        "            scheduler_block_size=self.block_size,\n"
                        "            hash_block_size=hash_block_size,\n"
                        "            metrics_collector=self.kv_metrics_collector,\n"
                        "            watermark=self.scheduler_config.watermark,\n"
                        "            enable_mamba_shared_prefix_checkpoint=(\n"
                        "                self.cache_config.enable_mamba_shared_prefix_checkpoint\n"
                        "            ),\n"
                        "        )",
                        "        eviction_policy = None\n"
                        "        if (\n"
                        "            self.cache_config.enable_prefix_caching\n"
                        '            and getattr(self.cache_config, "prefix_cache_eviction", "lru") == "gds"\n'
                        "        ):\n"
                        "            from vllm.v1.core.gds_eviction import (\n"
                        "                BlockPoolGDSEvictionPolicy,\n"
                        "                PrefillCostModel,\n"
                        "            )\n"
                        "            cost_coeffs = getattr(\n"
                        '                self.cache_config, "prefill_cost_coefficients", (2.230e-5, 4.34e-6)\n'
                        "            )\n"
                        "            eviction_policy = BlockPoolGDSEvictionPolicy(\n"
                        "                cost=PrefillCostModel(float(cost_coeffs[0]), float(cost_coeffs[1])),\n"
                        "                leaf_last=bool(\n"
                        '                    getattr(self.cache_config, "prefix_cache_leaf_last", False)\n'
                        "                ),\n"
                        "                leaf_idle_seconds=getattr(\n"
                        '                    self.cache_config, "prefix_cache_leaf_idle_seconds", None\n'
                        "                ),\n"
                        "            )\n"
                        "            logger.info(\n"
                        '                "Enabled GDS prefix-cache eviction (coeffs=%s, leaf_last=%s, leaf_idle_s=%s)",\n'
                        "                cost_coeffs,\n"
                        "                eviction_policy.leaf_last,\n"
                        "                eviction_policy.leaf_idle_seconds,\n"
                        "            )\n"
                        "        self.kv_cache_manager = KVCacheManager(\n"
                        "            kv_cache_config=kv_cache_config,\n"
                        "            max_model_len=self.max_model_len,\n"
                        "            max_in_flight_tokens=vllm_config.max_in_flight_tokens,\n"
                        "            enable_caching=self.cache_config.enable_prefix_caching,\n"
                        "            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,\n"
                        "            collect_stats=self.collect_stats,\n"
                        "            enable_kv_cache_events=self.enable_kv_cache_events,\n"
                        "            dcp_world_size=self.dcp_world_size,\n"
                        "            scheduler_block_size=self.block_size,\n"
                        "            hash_block_size=hash_block_size,\n"
                        "            metrics_collector=self.kv_metrics_collector,\n"
                        "            watermark=self.scheduler_config.watermark,\n"
                        "            enable_mamba_shared_prefix_checkpoint=(\n"
                        "                self.cache_config.enable_mamba_shared_prefix_checkpoint\n"
                        "            ),\n"
                        "            eviction_policy=eviction_policy,\n"
                        "        )",
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {sched_py} already patched for GDS eviction")

    # 13. Route standalone Qwen3 DSpark checkpoints (architectures=["DSparkDraftModel"], model_type="qwen3")
    #     to Qwen3DSparkModel instead of DeepSeek-V4 DSparkDraftModel.
    dspark_cfg_py = site / "vllm/v1/worker/gpu/spec_decode/dspark/config.py"
    if dspark_cfg_py.is_file():
        dc_text = dspark_cfg_py.read_text(encoding="utf-8")
        if "sm75-qwen3-dspark-arch-route" not in dc_text:
            patch_file(
                dspark_cfg_py,
                [
                    (
                        '    @classmethod\n'
                        '    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:\n'
                        '        draft = spec.draft_model_config\n'
                        '        target = spec.target_model_config\n'
                        '        if draft.speculator_config_class is None:',
                        '    @classmethod\n'
                        '    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:\n'
                        '        draft = spec.draft_model_config\n'
                        '        target = spec.target_model_config\n'
                        '        # sm75-qwen3-dspark-arch-route: standalone Qwen3 DSpark checkpoints\n'
                        '        # (e.g. RadixArk/Qwen3.8-27B-DSpark) declare architectures=["DSparkDraftModel"]\n'
                        '        # with model_type="qwen3"; route them to Qwen3DSparkModel without\n'
                        '        # overwriting model_type or forcing target quantization.\n'
                        '        if (\n'
                        '            getattr(draft.hf_config, "model_type", None) == "qwen3"\n'
                        '            and "DSparkDraftModel" in (getattr(draft.hf_config, "architectures", None) or [])\n'
                        '        ):\n'
                        '            draft.hf_config.architectures = ["Qwen3DSparkModel"]\n'
                        '            spec.update_arch_()\n'
                        '            return\n'
                        '        if draft.speculator_config_class is None:',
                    ),
                ],
            )
        else:
            print(f"[SKIP OK] {dspark_cfg_py} already patched for Qwen3 DSpark routing")

    # 14. Ensure Qwen4ExpMTP uses model_config.dtype on SM75 (--dtype half) in Standard image too.
    q4_mtp_py = site / "vllm/models/qwen4_exp/nvidia/mtp.py"
    if q4_mtp_py.is_file():
        m_text = q4_mtp_py.read_text(encoding="utf-8")
        if "sm75-mtp-hc-dtype" not in m_text and "params_dtype=torch.bfloat16," in m_text:
            patch_file(
                q4_mtp_py,
                [
                    (
                        "        hc_config = HyperConnectionConfig(\n"
                        "            hc_count=config.hc_count,\n"
                        "            hidden_size=config.hidden_size,\n"
                        "            params_dtype=torch.bfloat16,",
                        "        hc_config = HyperConnectionConfig(\n"
                        "            hc_count=config.hc_count,\n"
                        "            hidden_size=config.hidden_size,\n"
                        "            params_dtype=vllm_config.model_config.dtype,  # sm75-mtp-hc-dtype",
                    ),
                ],
            )

    # 15. Backport qwen4 tool & reasoning parser registration from vLLM main to v0.35.0 release.
    q4_parser_py = site / "vllm/parser/qwen4.py"
    if not q4_parser_py.is_file():
        q4_parser_py.write_text(
            "# SPDX-License-Identifier: Apache-2.0\n"
            "import dataclasses\n"
            "import functools\n"
            "from typing import TYPE_CHECKING\n\n"
            "from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState\n"
            "from vllm.parser.qwen3 import Qwen3Parser, qwen3_config\n\n"
            "if TYPE_CHECKING:\n"
            "    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest\n"
            "    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest\n"
            "    from vllm.tokenizers import TokenizerLike\n"
            "    from vllm.tool_parsers.abstract_tool_parser import Tool\n\n\n"
            "@functools.cache\n"
            "def qwen4_config(thinking: bool) -> ParserEngineConfig:\n"
            "    config = qwen3_config(\n"
            "        thinking,\n"
            "        name=Qwen4Parser.CONFIG_NAME,\n"
            "        turn_boundary_tokens=Qwen4Parser.TURN_BOUNDARIES,\n"
            "    )\n"
            "    transitions = dict(config.transitions)\n"
            "    transitions.pop((ParserState.CONTENT, \"FUNC_PREFIX\"), None)\n"
            "    return dataclasses.replace(config, transitions=transitions)\n\n\n"
            "class Qwen4Parser(Qwen3Parser):\n"
            "    CONFIG_NAME = \"qwen4\"\n\n"
            "    def __init__(self, tokenizer: \"TokenizerLike\", tools: \"list[Tool] | None\" = None, **kwargs) -> None:\n"
            "        chat_kwargs = dict(kwargs.get(\"chat_template_kwargs\") or {})\n"
            "        toggle = chat_kwargs.get(\"thinking\", chat_kwargs.get(\"enable_thinking\"))\n"
            "        effort = chat_kwargs.get(\"reasoning_effort\")\n"
            "        thinking = toggle is not False and effort not in (\"off\", \"none\")\n"
            "        chat_kwargs[\"enable_thinking\"] = thinking\n"
            "        kwargs[\"chat_template_kwargs\"] = chat_kwargs\n"
            "        kwargs.setdefault(\"parser_engine_config\", qwen4_config(thinking))\n"
            "        super().__init__(tokenizer, tools, **kwargs)\n\n"
            "    def adjust_request(self, request: \"ChatCompletionRequest | ResponsesRequest\") -> \"ChatCompletionRequest | ResponsesRequest\":\n"
            "        request = super().adjust_request(request)\n"
            "        if \"spaces_between_special_tokens\" not in request.model_fields_set:\n"
            "            request.spaces_between_special_tokens = False\n"
            "        return request\n",
            encoding="utf-8",
        )
        py_compile.compile(str(q4_parser_py), doraise=True)
        print(f"[PATCH OK] created {q4_parser_py}")

    q4_rp = site / "vllm/reasoning/qwen4_engine_reasoning_parser.py"
    if not q4_rp.is_file():
        q4_rp.write_text(
            "from vllm.parser.engine.registered_adapters import Qwen4ParserReasoningAdapter\n"
            "__all__ = [\"Qwen4ParserReasoningAdapter\"]\n",
            encoding="utf-8",
        )
        py_compile.compile(str(q4_rp), doraise=True)

    q4_tp = site / "vllm/tool_parsers/qwen4_engine_tool_parser.py"
    if not q4_tp.is_file():
        q4_tp.write_text(
            "from vllm.parser.engine.registered_adapters import Qwen4ParserToolAdapter\n\n"
            "class Qwen4EngineToolParser(Qwen4ParserToolAdapter):  # type: ignore[valid-type, misc]\n"
            "    structural_tag_model = \"qwen_3_coder\"\n",
            encoding="utf-8",
        )
        py_compile.compile(str(q4_tp), doraise=True)

    reg_adapters = site / "vllm/parser/engine/registered_adapters.py"
    if reg_adapters.is_file() and "Qwen4Parser" not in reg_adapters.read_text(encoding="utf-8"):
        patch_file(
            reg_adapters,
            [
                (
                    "from vllm.parser.qwen3 import Qwen3Parser",
                    "from vllm.parser.qwen3 import Qwen3Parser\nfrom vllm.parser.qwen4 import Qwen4Parser",
                ),
                (
                    "(\n"
                    "    Qwen3ParserReasoningAdapter,\n"
                    "    Qwen3ParserToolAdapter,\n"
                    ") = make_adapters(Qwen3Parser)",
                    "(\n"
                    "    Qwen3ParserReasoningAdapter,\n"
                    "    Qwen3ParserToolAdapter,\n"
                    ") = make_adapters(Qwen3Parser)\n\n"
                    "(\n"
                    "    Qwen4ParserReasoningAdapter,\n"
                    "    Qwen4ParserToolAdapter,\n"
                    ") = make_adapters(Qwen4Parser)",
                ),
            ],
        )

    rp_init = site / "vllm/reasoning/__init__.py"
    if rp_init.is_file() and "\"qwen4\":" not in rp_init.read_text(encoding="utf-8"):
        patch_file(
            rp_init,
            [
                (
                    "    \"qwen3\": (\n"
                    "        \"qwen3_engine_reasoning_parser\",\n"
                    "        \"Qwen3ParserReasoningAdapter\",\n"
                    "    ),",
                    "    \"qwen3\": (\n"
                    "        \"qwen3_engine_reasoning_parser\",\n"
                    "        \"Qwen3ParserReasoningAdapter\",\n"
                    "    ),\n"
                    "    \"qwen4\": (\n"
                    "        \"qwen4_engine_reasoning_parser\",\n"
                    "        \"Qwen4ParserReasoningAdapter\",\n"
                    "    ),",
                ),
            ],
        )

    tp_init = site / "vllm/tool_parsers/__init__.py"
    if tp_init.is_file() and "\"qwen4\":" not in tp_init.read_text(encoding="utf-8"):
        patch_file(
            tp_init,
            [
                (
                    "    \"qwen3_xml\": (\n"
                    "        \"qwen3_engine_tool_parser\",\n"
                    "        \"Qwen3EngineToolParser\",\n"
                    "    ),",
                    "    \"qwen3_xml\": (\n"
                    "        \"qwen3_engine_tool_parser\",\n"
                    "        \"Qwen3EngineToolParser\",\n"
                    "    ),\n"
                    "    \"qwen4\": (\n"
                    "        \"qwen4_engine_tool_parser\",\n"
                    "        \"Qwen4EngineToolParser\",\n"
                    "    ),",
                ),
            ],
        )

    # 16. Backport Qwen4MoeForConditionalGeneration & Qwen4Renderer registration to vLLM v0.35.0 release.
    tf_cfg = site / "vllm/transformers_utils/config.py"
    if tf_cfg.is_file() and "\"qwen4_moe\"" not in tf_cfg.read_text(encoding="utf-8"):
        patch_file(
            tf_cfg,
            [
                (
                    "        elif model_type in _THINKER_MODEL_TYPES and \"thinker_config\" in config_dict:",
                    "        elif model_type == \"qwen4_moe\":\n"
                    "            from transformers import Qwen4ExpConfig\n"
                    "            for section in (\"text\", \"vision\"):\n"
                    "                if f\"{section}_config\" in config_dict:\n"
                    "                    config_dict[f\"{section}_config\"][\"model_type\"] = f\"qwen4_exp_{section}\"\n"
                    "            config_dict[\"model_type\"] = \"qwen4_exp\"\n"
                    "            kwargs.setdefault(\"name_or_path\", str(model))\n"
                    "            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)\n"
                    "        elif model_type in _THINKER_MODEL_TYPES and \"thinker_config\" in config_dict:",
                ),
            ],
        )

    reg_py = site / "vllm/model_executor/models/registry.py"
    if reg_py.is_file() and "\"Qwen4MoeForConditionalGeneration\"" not in reg_py.read_text(encoding="utf-8"):
        patch_file(
            reg_py,
            [
                (
                    "    \"Qwen4ExpForConditionalGeneration\": (\n"
                    "        \"vllm.models.qwen4_exp\",\n"
                    "        \"Qwen4ExpForConditionalGeneration\",\n"
                    "    ),",
                    "    \"Qwen4ExpForConditionalGeneration\": (\n"
                    "        \"vllm.models.qwen4_exp\",\n"
                    "        \"Qwen4ExpForConditionalGeneration\",\n"
                    "    ),\n"
                    "    \"Qwen4MoeForConditionalGeneration\": (\n"
                    "        \"vllm.models.qwen4_exp\",\n"
                    "        \"Qwen4ExpForConditionalGeneration\",\n"
                    "    ),",
                ),
            ],
        )

    engram_py = site / "vllm/config/engram.py"
    if engram_py.is_file() and "\"Qwen4MoeForConditionalGeneration\"" not in engram_py.read_text(encoding="utf-8"):
        patch_file(
            engram_py,
            [
                (
                    "    \"Qwen4ExpForConditionalGeneration\": \"ple_layer_ids\",",
                    "    \"Qwen4ExpForConditionalGeneration\": \"ple_layer_ids\",\n"
                    "    \"Qwen4MoeForConditionalGeneration\": \"ple_layer_ids\",",
                ),
            ],
        )

    cfg_model_py = site / "vllm/config/model.py"
    if cfg_model_py.is_file() and "\"Qwen4MoeForConditionalGeneration\"" not in cfg_model_py.read_text(encoding="utf-8"):
        patch_file(
            cfg_model_py,
            [
                (
                    "    \"kimi_k3\",\n"
                    "    \"cohere\",",
                    "    \"kimi_k3\",\n"
                    "    \"cohere\",\n"
                    "    \"qwen4\",",
                ),
                (
                    "            elif arch == \"DeepseekV41ForCausalLM\":\n"
                    "                self.tokenizer_mode = \"deepseek_v41\"",
                    "            elif arch == \"DeepseekV41ForCausalLM\":\n"
                    "                self.tokenizer_mode = \"deepseek_v41\"\n"
                    "            elif arch == \"Qwen4MoeForConditionalGeneration\":\n"
                    "                self.tokenizer_mode = \"qwen4\"",
                ),
            ],
        )

    cfg_vllm_py = site / "vllm/config/vllm.py"
    if cfg_vllm_py.is_file() and "\"Qwen4MoeForConditionalGeneration\"" not in cfg_vllm_py.read_text(encoding="utf-8"):
        patch_file(
            cfg_vllm_py,
            [
                (
                    "        \"Qwen4ExpForConditionalGeneration\",\n"
                    "        \"Qwen4ExpMTP\",",
                    "        \"Qwen4ExpForConditionalGeneration\",\n"
                    "        \"Qwen4MoeForConditionalGeneration\",\n"
                    "        \"Qwen4ExpMTP\",",
                ),
                (
                    "                \"Qwen4ExpForCausalLM\",\n"
                    "                \"Qwen4ExpForConditionalGeneration\",\n"
                    "            )",
                    "                \"Qwen4ExpForCausalLM\",\n"
                    "                \"Qwen4ExpForConditionalGeneration\",\n"
                    "                \"Qwen4MoeForConditionalGeneration\",\n"
                    "            )",
                ),
            ],
        )

    ps_py = site / "vllm/distributed/parallel_state.py"
    if ps_py.is_file() and "\"Qwen4MoeForConditionalGeneration\"" not in ps_py.read_text(encoding="utf-8"):
        patch_file(
            ps_py,
            [
                (
                    "in (\"Qwen4ExpForCausalLM\", \"Qwen4ExpForConditionalGeneration\")",
                    "in (\"Qwen4ExpForCausalLM\", \"Qwen4ExpForConditionalGeneration\", \"Qwen4MoeForConditionalGeneration\")",
                ),
            ],
        )

    rend_reg_py = site / "vllm/renderers/registry.py"
    if rend_reg_py.is_file() and "\"qwen4\":" not in rend_reg_py.read_text(encoding="utf-8"):
        patch_file(
            rend_reg_py,
            [
                (
                    "    \"mistral\": (\"mistral\", \"MistralRenderer\"),",
                    "    \"mistral\": (\"mistral\", \"MistralRenderer\"),\n"
                    "    \"qwen4\": (\"qwen4\", \"Qwen4Renderer\"),",
                ),
            ],
        )

    tok_reg_py = site / "vllm/tokenizers/registry.py"
    if '"qwen4":' not in tok_reg_py.read_text(encoding="utf-8"):
        patch_file(
            tok_reg_py,
            [
                (
                    '    "mistral": ("mistral", "MistralTokenizer"),',
                    '    "mistral": ("mistral", "MistralTokenizer"),\n'
                    '    "qwen4": ("hf", "CachedHfTokenizer"),',
                ),
            ],
        )

    print("ALL SM75 MAIN PATCHES APPLIED AND BYTE-COMPILED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
