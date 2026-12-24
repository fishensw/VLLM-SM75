#!/usr/bin/env python3
"""Apply vLLM-SM75 v0.1.8 unified SM75 optimizations cleanly onto vLLM v0.35.0 + v0.1.7 base.

Supports --site-dir <path> for dry-run verification against an extracted tree.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


def patch_file(path: Path, edits: list[tuple[str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(edits, 1):
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"{path.name}: edit #{idx} expected 1 match, found {count}.\n"
                f"Target preview: {old[:180]!r}"
            )
        text = text.replace(old, new, 1)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    print(f"[OK] Patched {path} ({len(edits)} edits)")


def apply_all(site: Path) -> None:
    # ------------------------------------------------------------------
    # P0.1: SWA 3D Split-KV active window for multi-token decode (DFlash2)
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/v1/attention/ops/triton_attention_helpers.py",
        [
            (
                "    seq_idx=0,\n    segm_base_tile_or_0=0,\n):",
                "    seq_idx=0,\n    segm_base_tile_or_0=0,\n    NUM_SEGMENTS_PER_SEQ: tl.constexpr = 0,\n):",
            ),
            (
                "    if IS_3D:\n"
                "        segm_lo = segm_base_tile_or_0 + segm_idx_or_0 * tiles_per_segment_or_0\n"
                "        loop_lo = max(segm_lo, tile_start)\n"
                "        loop_hi = min(segm_lo + tiles_per_segment_or_0, tile_end)",
                "    if IS_3D:\n"
                "        if (\n"
                "            NUM_SEGMENTS_PER_SEQ > 0\n"
                "            and SLIDING_WINDOW > 0\n"
                "            and can_prune_sliding\n"
                "            and seq_len > SLIDING_WINDOW\n"
                "        ):\n"
                "            active_tiles = tl.maximum(0, tile_end - tile_start)\n"
                "            loop_lo = tile_start + segm_idx_or_0 * active_tiles // NUM_SEGMENTS_PER_SEQ\n"
                "            loop_hi = tile_start + (segm_idx_or_0 + 1) * active_tiles // NUM_SEGMENTS_PER_SEQ\n"
                "        else:\n"
                "            segm_lo = segm_base_tile_or_0 + segm_idx_or_0 * tiles_per_segment_or_0\n"
                "            loop_lo = max(segm_lo, tile_start)\n"
                "            loop_hi = min(segm_lo + tiles_per_segment_or_0, tile_end)",
            ),
        ],
    )

    patch_file(
        site / "vllm/v1/attention/ops/triton_unified_attention.py",
        [
            (
                "    USE_FP8_Q_DESCALE: tl.constexpr = KV_QUANT_MODE == 1 and Q_IS_FP8\n",
                "    USE_FP8_Q_DESCALE: tl.constexpr = KV_QUANT_MODE == 1 and Q_IS_FP8\n"
                "    SPLIT_ACTIVE_WINDOW: tl.constexpr = (\n"
                "        IS_3D\n"
                "        and (not WINDOW_SEGMENTS)\n"
                "        and (SLIDING_WINDOW > 0)\n"
                "        and (not USE_R_SWA)\n"
                "        and ((not USE_MM_PREFIX) or MM_PREFIX_CLAMP_SW)\n"
                "    )\n",
            ),
            (
                "    if IS_3D:\n"
                "        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(\n"
                "            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS\n"
                "        )\n"
                "        if segm_idx >= num_active_segments:\n"
                "            return\n",
                "    if IS_3D:\n"
                "        if SPLIT_ACTIVE_WINDOW and seq_len > SLIDING_WINDOW:\n"
                "            if seq_len <= 0:\n"
                "                return\n"
                "            tiles_per_segment = 0\n"
                "            segm_base_tile = 0\n"
                "        else:\n"
                "            segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(\n"
                "                seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS\n"
                "            )\n"
                "            if segm_idx >= num_active_segments:\n"
                "                return\n",
            ),
            (
                "        seq_idx,\n        segm_base_tile_or_0=segm_base_tile,\n    )",
                "        seq_idx,\n"
                "        segm_base_tile_or_0=segm_base_tile,\n"
                "        NUM_SEGMENTS_PER_SEQ=NUM_SEGMENTS_PER_SEQ if SPLIT_ACTIVE_WINDOW else 0,\n"
                "    )",
            ),
            (
                "    WINDOW_SEGMENTS: tl.constexpr = False,\n    SLIDING_WINDOW: tl.constexpr = 0,\n):",
                "    WINDOW_SEGMENTS: tl.constexpr = False,\n"
                "    SLIDING_WINDOW: tl.constexpr = 0,\n"
                "    ACTIVE_WINDOW_SIZE: tl.constexpr = 0,\n):",
            ),
            (
                "    # number of segments for this particular sequence\n"
                "    _, _, act_num_segments = split_k_segment_layout(\n"
                "        seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS\n"
                "    )\n\n"
                "    # create masks for subsequent loads\n"
                "    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(\n"
                "        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32\n"
                "    )",
                "    if ACTIVE_WINDOW_SIZE > 0 and (not WINDOW_SEGMENTS) and seq_len > ACTIVE_WINDOW_SIZE:\n"
                "        segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < NUM_SEGMENTS_PER_SEQ\n"
                "    else:\n"
                "        _, _, act_num_segments = split_k_segment_layout(\n"
                "            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS\n"
                "        )\n"
                "        segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(\n"
                "            [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32\n"
                "        )",
            ),
            (
                "    segm_output = tl.load(\n"
                "        segm_output_ptr + segm_output_offset,\n"
                "        mask=segm_mask[:, None] & dim_mask[None, :],\n"
                "        other=0.0,\n"
                "    )",
                "    segm_output = tl.load(\n"
                "        segm_output_ptr + segm_output_offset,\n"
                "        mask=valid_segment[:, None] & dim_mask[None, :],\n"
                "        other=0.0,\n"
                "    )",
            ),
            (
                "            WINDOW_SEGMENTS=window_segments,\n"
                "            SLIDING_WINDOW=sliding_window_val if window_segments else 0,\n"
                "            USE_FP8=output_scale is not None,\n"
                "        )",
                "            WINDOW_SEGMENTS=window_segments,\n"
                "            SLIDING_WINDOW=sliding_window_val if window_segments else 0,\n"
                "            USE_FP8=output_scale is not None,\n"
                "            ACTIVE_WINDOW_SIZE=(\n"
                "                sliding_window_val\n"
                "                if (not window_segments and sliding_window_val > 0 and not use_rswa and ((not use_mm_prefix) or mm_prefix_clamp_sliding_window))\n"
                "                else 0\n"
                "            ),\n"
                "        )",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # P0.2: Humming SM75 Priority (VLLM_SM75_PREFER_HUMMING)
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/envs.py",
        [
            (
                "    VLLM_HUMMING_INPUT_QUANT_CONFIG: dict[str, Any] | None = None\n"
                "    VLLM_HUMMING_USE_F16_ACCUM: bool = False",
                "    VLLM_HUMMING_INPUT_QUANT_CONFIG: dict[str, Any] | None = None\n"
                '    VLLM_SM75_PROFILE: str = "auto"\n'
                "    VLLM_SM75_OVERRIDES: dict[str, Any] | None = None\n"
                "    VLLM_SM75_PREFER_HUMMING: bool = True\n"
                "    VLLM_SM75_HUMMING_FP8_DENSE: bool = True\n"
                "    VLLM_SM75_QSA_FLASHINFER_PREFILL: bool = True\n"
                "    VLLM_QWEN4_SM75_TUNING: bool = True\n"
                "    VLLM_SM75_QSA_INDEXER_CUBLAS: bool = True\n"
                "    VLLM_SM75_QSA_INDEXER_FP16_SCORES: bool = True\n"
                "    VLLM_SM75_QSA_ATTN_CUDA: bool = True\n"
                "    VLLM_QWEN4_SM75_FUSED_FRAGMENTS: bool = True\n"
                "    VLLM_QWEN4_SM75_GDN_WARPS: int = 2\n"
                "    VLLM_SM75_DIRECT_DCP: bool = True\n"
                "    VLLM_SM75_SYMM_HC: bool = False\n"
                "    VLLM_SM75_DRAFT_LOCAL_ARGMAX: bool = True\n"
                "    VLLM_SM75_BATCH_SHARDED_SAMPLING: bool = True\n"
                "    VLLM_SM75_GDN_TC: bool = True\n"
                "    VLLM_SM75_GDN_TC_WU: bool = True\n"
                '    VLLM_MOE_TOPK_NORM_CALIBRATION: str = "none"\n'
                "    VLLM_MOE_K_TRAIN: int = 0\n"
                "    VLLM_MOE_ALPHA_MAX: float = 0.0\n"
                "    VLLM_HUMMING_USE_F16_ACCUM: bool = False",
            ),
            (
                '    "VLLM_HUMMING_INPUT_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(\n'
                '        os.environ.get("VLLM_HUMMING_INPUT_QUANT_CONFIG", None)\n'
                "    ),\n",
                '    "VLLM_HUMMING_INPUT_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(\n'
                '        os.environ.get("VLLM_HUMMING_INPUT_QUANT_CONFIG", None)\n'
                "    ),\n"
                '    "VLLM_SM75_PROFILE": lambda: os.environ.get("VLLM_SM75_PROFILE", "auto"),\n'
                '    "VLLM_SM75_OVERRIDES": lambda: maybe_convert_json_str_or_file(\n'
                '        os.environ.get("VLLM_SM75_OVERRIDES", None)\n'
                "    ),\n"
                '    "VLLM_SM75_PREFER_HUMMING": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().prefer_humming,\n'
                '    "VLLM_SM75_HUMMING_FP8_DENSE": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().humming_fp8_dense,\n'
                '    "VLLM_SM75_QSA_FLASHINFER_PREFILL": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().qsa_flashinfer_prefill,\n'
                '    "VLLM_QWEN4_SM75_TUNING": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().qwen4_tuning,\n'
                '    "VLLM_SM75_QSA_INDEXER_CUBLAS": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().qsa_indexer_cublas,\n'
                '    "VLLM_SM75_QSA_INDEXER_FP16_SCORES": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().qsa_indexer_fp16_scores,\n'
                '    "VLLM_SM75_QSA_ATTN_CUDA": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().qsa_attn_cuda,\n'
                '    "VLLM_QWEN4_SM75_FUSED_FRAGMENTS": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().fused_fragments,\n'
                '    "VLLM_QWEN4_SM75_GDN_WARPS": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().gdn_warps,\n'
                '    "VLLM_SM75_DIRECT_DCP": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().direct_dcp,\n'
                '    "VLLM_SM75_SYMM_HC": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().symm_hc,\n'
                '    "VLLM_SM75_DRAFT_LOCAL_ARGMAX": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().draft_local_argmax,\n'
                '    "VLLM_SM75_BATCH_SHARDED_SAMPLING": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().batch_sharded_sampling,\n'
                '    "VLLM_SM75_GDN_TC": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().gdn_tc,\n'
                '    "VLLM_SM75_GDN_TC_WU": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().gdn_tc_wu,\n'
                '    "VLLM_MOE_TOPK_NORM_CALIBRATION": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().moe_topk_calibration,\n'
                '    "VLLM_MOE_K_TRAIN": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().moe_k_train,\n'
                '    "VLLM_MOE_ALPHA_MAX": lambda: __import__("vllm.sm75_config", fromlist=["get_sm75_config"]).get_sm75_config().moe_alpha_max,\n',
            ),
        ],
    )

    patch_file(
        site / "vllm/model_executor/layers/quantization/utils/humming/priority.py",
        [
            (
                "            compute_capability = cc.to_int() if cc is not None else None\n"
                "    return compute_capability in _HUMMING_PREFERRED_CAPABILITIES",
                "            compute_capability = cc.to_int() if cc is not None else None\n"
                "    if compute_capability == 75:\n"
                "        from vllm.sm75_config import log_sm75_config_once\n"
                "        from vllm.utils.import_utils import has_humming\n\n"
                "        return log_sm75_config_once().prefer_humming and has_humming()\n\n"
                "    return compute_capability in _HUMMING_PREFERRED_CAPABILITIES",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # P0.3: Humming SM75 NVFP4 GEMM2 FP32 routed output scale (anti-overflow)
    # ------------------------------------------------------------------
    patch_file(
        site / "humming/config/config.py",
        [
            (
                "    input_quant_mode: InputQuantizationMode | str | None = None\n",
                "    input_quant_mode: InputQuantizationMode | str | None = None\n"
                "    # SM75 indexed NVFP4 GEMM2 can reuse AS2 for one FP32 scale per route.\n"
                "    use_routed_output_scale: bool = False\n",
            ),
            (
                "        if self.has_input_scale_2:\n",
                "        if self.use_routed_output_scale:\n"
                "            assert self.sm_version == 75 and self.a_dtype == self.c_dtype == dtypes.float16\n"
                "            assert self.b_dtype == dtypes.float4e2m1 and self.weight_scale_group_size == 16\n"
                "            assert self.has_tensor_weight_scale and not self.has_bias and not self.has_input_scale\n"
                "            self.has_input_scale_2 = True\n"
                "            self.is_token_input_scale_2 = True\n"
                "        elif self.has_input_scale_2:\n",
            ),
        ],
    )

    patch_file(
        site / "humming/kernel/humming.py",
        [
            (
                '            assert self.warp_shape[2] == self.block_shape[2], (\n'
                '                "batch-invariant kernels require warp_shape_k == block_shape_k"\n'
                "            )\n",
                '            assert self.warp_shape[2] == self.block_shape[2], (\n'
                '                "batch-invariant kernels require warp_shape_k == block_shape_k"\n'
                "            )\n"
                "        if self.use_routed_output_scale:\n"
                "            assert self.is_indexed_gemm and not self.use_f16_accum\n"
                '            assert not self.use_stream_k, "routed output scaling requires a complete FP32 tile"\n',
            ),
        ],
    )

    patch_file(
        site / "vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py",
        [
            (
                "    has_num_valid: tl.constexpr,\n    top_k: tl.constexpr,",
                "    has_num_valid: tl.constexpr,\n    already_weighted: tl.constexpr,\n    top_k: tl.constexpr,",
            ),
            (
                "            takes += (take,)  # type: ignore[assignment]\n"
                "            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]",
                "            takes += (take,)  # type: ignore[assignment]\n"
                "            if not already_weighted:\n"
                "                weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]",
            ),
            (
                "            takes += (True,)  # type: ignore[assignment]\n"
                "            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]",
                "            takes += (True,)  # type: ignore[assignment]\n"
                "            if not already_weighted:\n"
                "                weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]",
            ),
            (
                "                acc += a.to(tl.float32) * weights[n]",
                "                if already_weighted:\n"
                "                    acc += a.to(tl.float32)\n"
                "                else:\n"
                "                    acc += a.to(tl.float32) * weights[n]",
            ),
            (
                "    num_valid_tokens: torch.Tensor | None = None,\n) -> torch.Tensor:",
                "    num_valid_tokens: torch.Tensor | None = None,\n    *,\n    already_weighted: bool = False,\n) -> torch.Tensor:",
            ),
            (
                "            num_valid_tokens is not None,\n            top_k,",
                "            num_valid_tokens is not None,\n            already_weighted,\n            top_k,",
            ),
        ],
    )

    patch_file(
        site / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py",
        [
            (
                "    elif moe_config is not None and moe_config.moe_parallel_config.use_ep:\n"
                '        gemm_type = "grouped_contiguous"',
                "    elif (\n"
                "        moe_config is not None\n"
                "        and moe_config.moe_parallel_config.use_ep\n"
                "        and not current_platform.is_device_capability(75)\n"
                "    ):\n"
                '        gemm_type = "grouped_contiguous"',
            ),
            (
                "        self.compute_config_str = json.dumps(self.compute_config)\n"
                "        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)\n"
                "        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)\n",
                "        self.compute_config_str = json.dumps(self.compute_config)\n"
                "        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)\n"
                "        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)\n"
                "        self.w2_compute_config_str = self.compute_config_str\n"
                '        self.w2_applies_router_weights = getattr(self.humming_configs["w2"], "use_routed_output_scale", False)\n'
                "        if self.w2_applies_router_weights:\n"
                "            self.w2_tuning_config = [\n"
                '                (lo, hi, {**config, "use_stream_k": False})\n'
                "                for lo, hi, config in self.w2_tuning_config\n"
                "            ]\n"
                "            self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)\n"
                '            self.w2_compute_config_str = json.dumps({**self.compute_config, "use_f16_accum": False})\n',
            ),
            (
                '        moe_kwargs1.update(moe_common_kwargs)\n'
                '        moe_kwargs2.update(moe_common_kwargs)\n',
                '        moe_kwargs1.update(moe_common_kwargs)\n'
                '        moe_kwargs2.update(moe_common_kwargs)\n'
                '        moe_kwargs2["compute_config"] = self.w2_compute_config_str\n',
            ),
            (
                '            scatter_idx=scatter_idx,\n'
                '        )\n\n'
                '        self.humming_forward(\n'
                '            "w2",\n'
                '            inputs=inputs,\n',
                '            scatter_idx=scatter_idx,\n'
                '        )\n\n'
                '        if self.w2_applies_router_weights:\n'
                '            input_scale_2 = topk_weights.float().reshape(-1, 1).contiguous()\n'
                '        self.humming_forward(\n'
                '            "w2",\n'
                '            inputs=inputs,\n',
            ),
            (
                "            outputs=output,\n"
                "            num_valid_tokens=valid_tokens,\n"
                "        )",
                "            outputs=output,\n"
                "            num_valid_tokens=valid_tokens,\n"
                "            already_weighted=self.w2_applies_router_weights,\n"
                "        )",
            ),
        ],
    )

    patch_file(
        site / "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py",
        [
            (
                "from enum import Enum\n",
                "from dataclasses import replace\nfrom enum import Enum\n",
            ),
            (
                "from vllm.model_executor.utils import move_parameter, refill_derived\n",
                "from vllm.model_executor.utils import move_parameter, refill_derived\nfrom vllm.platforms import current_platform\n",
            ),
            (
                "        NvFp4MoeBackend.HUMMING,\n"
                "        NvFp4MoeBackend.EMULATION,\n"
                "    ]\n"
                "    AVAILABLE_BACKENDS = prioritize_humming(AVAILABLE_BACKENDS)",
                "        NvFp4MoeBackend.HUMMING,\n"
                "        NvFp4MoeBackend.EMULATION,\n"
                "    ]\n"
                "    if current_platform.is_device_capability(75):\n"
                "        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (\n"
                "            get_humming_moe_gemm_type,\n"
                "        )\n"
                "        if (\n"
                "            config.in_dtype != torch.float16\n"
                "            or config.has_bias\n"
                "            or config.activation_format.is_batched\n"
                '            or get_humming_moe_gemm_type(config) != "indexed"\n'
                "            or envs.VLLM_HUMMING_INPUT_QUANT_CONFIG\n"
                "        ):\n"
                "            AVAILABLE_BACKENDS.remove(NvFp4MoeBackend.HUMMING)\n"
                "    AVAILABLE_BACKENDS = prioritize_humming(AVAILABLE_BACKENDS)",
            ),
            (
                "        assert isinstance(layer, RoutedExperts)\n"
                "        return get_humming_moe_quant_config(\n"
                "            layer,\n",
                "        assert isinstance(layer, RoutedExperts)\n"
                "        humming_configs = layer.humming_configs\n"
                "        if current_platform.is_device_capability(75):\n"
                "            humming_configs = {\n"
                "                **humming_configs,\n"
                '                "w2": replace(humming_configs["w2"], use_routed_output_scale=True),\n'
                "            }\n"
                "        return get_humming_moe_quant_config(\n"
                "            layer,\n"
                "            humming_configs=humming_configs,\n",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # P0.4: QSA Indexer cuBLAS Prefill + Decode DCP=2 4+4 Sharding
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py",
        [
            (
                "import torch\n",
                "import torch\nfrom vllm.sm75_config import get_sm75_config\n",
            ),
            (
                "    return logits\n\n\ndef expand_qsa_block_indices(",
                "    return logits\n\n\n"
                "def _prefill_logits_cublas(\n"
                "    q: torch.Tensor,\n"
                "    k_cache: torch.Tensor,\n"
                "    page_table: torch.Tensor,\n"
                "    request_offsets: list[int],\n"
                "    visible: list[int],\n"
                "    logits: torch.Tensor,\n"
                "    query_start: int,\n"
                "    query_end: int,\n"
                ") -> torch.Tensor:\n"
                "    row_tile, column_tile = 256, 4096\n"
                "    num_heads, head_dim = q.shape[1:]\n"
                "    page_size = k_cache.shape[1]\n"
                "    query_base = request_offsets[0]\n"
                "    for request, (start, end) in enumerate(\n"
                "        zip(request_offsets[:-1], request_offsets[1:])\n"
                "    ):\n"
                "        start = max(start - query_base, query_start)\n"
                "        end = min(end - query_base, query_end)\n"
                "        if start >= end:\n"
                "            continue\n"
                "        tiles = [\n"
                "            (row, min(row + row_tile, end))\n"
                "            for row in range(start, end, row_tile)\n"
                "        ]\n"
                "        tiles = [(first, last, max(visible[first:last])) for first, last in tiles]\n"
                "        max_columns = min(logits.shape[1], max(limit for _, _, limit in tiles))\n"
                "        use_fp16_scores = (\n"
                "            get_sm75_config().qsa_indexer_fp16_scores\n"
                "            and num_heads == 4\n"
                "            and q.dtype == torch.float16\n"
                "        )\n"
                "        if use_fp16_scores:\n"
                "            from vllm.model_executor.layers.sm75_fused_fragments import (\n"
                "                sm75_qsa_relu_sum_4heads,\n"
                "            )\n"
                "        for first_col in range(0, max_columns, column_tile):\n"
                "            last_col = min(first_col + column_tile, max_columns)\n"
                "            columns = torch.arange(first_col, last_col, device=q.device)\n"
                "            pages = page_table[request, columns // page_size]\n"
                "            keys = k_cache[pages, columns % page_size, 0].t()\n"
                "            for first, last, limit in tiles:\n"
                "                if limit <= first_col:\n"
                "                    continue\n"
                "                queries = q[first:last].reshape(-1, head_dim)\n"
                "                dst = logits[first - query_start:last - query_start, first_col:last_col]\n"
                "                if use_fp16_scores:\n"
                "                    scores = torch.mm(queries, keys)\n"
                "                    sm75_qsa_relu_sum_4heads(\n"
                "                        scores.view(last - first, num_heads, -1), dst\n"
                "                    )\n"
                "                else:\n"
                "                    scores = torch.mm(queries, keys, out_dtype=torch.float32)\n"
                "                    scores.clamp_min_(0)\n"
                "                    reduced = scores.view(last - first, num_heads, -1).sum(dim=1)\n"
                "                    dst.copy_(reduced)\n"
                "    return logits\n\n\n"
                "def expand_qsa_block_indices(",
            ),
            (
                "    assert visible_blocks.shape == (q.shape[0],)\n\n"
                "    columns = page_table.shape[1] * k_cache.shape[1]",
                "    assert visible_blocks.shape == (q.shape[0],)\n\n"
                "    dcp = None\n"
                "    if (\n"
                "        get_sm75_config().qwen4_tuning\n"
                "        and num_requests == 1\n"
                "        and q.dtype == torch.float16\n"
                "        and q.shape[1:] == (4, 128)\n"
                "        and decode_query_len == 8\n"
                "        and current_platform.get_device_capability() == (7, 5)\n"
                "    ):\n"
                "        from vllm.distributed.parallel_state import get_dcp_group\n\n"
                "        group = get_dcp_group()\n"
                "        if group.world_size in (2, 4) and decode_query_len % group.world_size == 0:\n"
                "            dcp = group\n"
                "            decode_query_len //= group.world_size\n"
                "            begin = decode_query_len * dcp.rank_in_group\n"
                "            end = begin + decode_query_len\n"
                "            q = q[begin:end]\n"
                "            visible_blocks = visible_blocks[begin:end]\n"
                "            all_indices = block_indices\n"
                "            block_indices = block_indices[begin:end]\n\n"
                "    columns = page_table.shape[1] * k_cache.shape[1]",
            ),
            (
                "        topk_backend,\n"
                "        prefill=False,\n"
                "    )\n\n\ndef qsa_select_paged_prefill(",
                "        topk_backend,\n"
                "        prefill=False,\n"
                "    )\n"
                "    if dcp is not None:\n"
                "        all_indices.copy_(dcp.all_gather(block_indices, dim=0))\n\n\n"
                "def qsa_select_paged_prefill(",
            ),
            (
                "        if tp_group.world_size in (2, 4):\n"
                "            group = tp_group\n"
                "            shard_rows = rows // group.world_size",
                "        if tp_group.world_size in (2, 4, 8) and rows % tp_group.world_size == 0:\n"
                "            group = tp_group\n"
                "            shard_rows = rows // group.world_size",
            ),
            (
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
                "        )",
                "    use_cublas = (\n"
                "        get_sm75_config().qsa_indexer_cublas\n"
                "        and q.dtype == torch.float16\n"
                "        and q.shape[1:] == (4, 128)\n"
                "        and max_seq_len >= 16384\n"
                "        and current_platform.get_device_capability() == (7, 5)\n"
                "        and not torch.cuda.is_current_stream_capturing()\n"
                "    )\n"
                "    if use_cublas:\n"
                "        from vllm.utils.gpu_sync_debug import gpu_sync_allowed\n\n"
                "        with gpu_sync_allowed():\n"
                "            request_offsets = query_start_loc.tolist()\n"
                "            visible = visible_blocks.tolist()\n"
                "    for query_start in range(shard_start, shard_end, rows_per_chunk):\n"
                "        query_end = min(query_start + rows_per_chunk, shard_end)\n"
                "        query_slice = slice(query_start, query_end)\n"
                "        if use_cublas:\n"
                "            num_queries = query_end - query_start\n"
                "            logits = logits_workspace[: num_queries * logits_width].view(\n"
                "                num_queries, logits_width\n"
                "            )\n"
                "            _prefill_logits_cublas(\n"
                "                q, k_cache, page_table, request_offsets, visible,\n"
                "                logits, query_start, query_end,\n"
                "            )\n"
                "        else:\n"
                "            logits = _prefill_logits(\n"
                "                q,\n"
                "                k_cache,\n"
                "                page_table,\n"
                "                query_start_loc,\n"
                "                visible_blocks,\n"
                "                logits_workspace,\n"
                "                max_query_len,\n"
                "                logits_width,\n"
                "                query_offset=query_start,\n"
                "                num_queries=query_end - query_start,\n"
                "            )",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # P0.5: GDN Decode SM75 tuning + fused fragments + input_projections hook
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py",
        [
            (
                "import torch\n\nfrom vllm.triton_utils import tl, triton",
                "import torch\n\nfrom vllm.logger import init_logger\n"
                "from vllm.platforms import current_platform\n"
                "from vllm.sm75_config import get_sm75_config\n"
                "from vllm.triton_utils import tl, triton\n\n"
                "logger = init_logger(__name__)",
            ),
            (
                "    num_stages = 3\n    num_warps = 4\n",
                "    num_stages = 3\n"
                "    num_warps = 4\n"
                "    if (\n"
                "        get_sm75_config().qwen4_tuning\n"
                "        and current_platform.get_device_capability() == (7, 5)\n"
                "        and (B, T, N, H, HV, K, V) == (1, 8, 1, 4, 8, 128, 128)\n"
                "        and initial_state is not None\n"
                "        and initial_state.dtype == torch.float32\n"
                "        and q.dtype == torch.float16\n"
                "        and cu_seqlens is not None\n"
                "        and ssm_state_indices is not None\n"
                "        and num_accepted_tokens is not None\n"
                "        and use_qk_l2norm_in_kernel\n"
                "        and inplace_final_state\n"
                "        and not is_kda\n"
                "    ):\n"
                "        BV, NV = 16, 8\n"
                "        num_stages = 1\n"
                '        logger.info_once("SM75 GDN decode uses 16 state columns for 8 tokens.")\n',
            ),
        ],
    )

    patch_file(
        site / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        [
            (
                "from vllm.model_executor.layers.quantization.inc import INCConfig\n",
                "from vllm.model_executor.layers.quantization.inc import INCConfig\n"
                "from vllm.sm75_config import get_sm75_config\n"
                "from vllm.model_executor.layers.sm75_fused_fragments import (\n"
                "    sm75_fused_fragments_enabled,\n"
                "    sm75_pack_ba,\n"
                "    sm75_packed_qkv_split,\n"
                ")\n",
            ),
            (
                '        elif active_backend == "hip":\n'
                "            self._forward_method = self.forward_hip\n"
                "        else:\n"
                "            self._forward_method = self.forward_native\n",
                '        elif active_backend == "hip":\n'
                "            self._forward_method = self.forward_hip\n"
                "        else:\n"
                "            if (\n"
                '                active_backend == "triton"\n'
                "                and current_platform.is_cuda()\n"
                "                and current_platform.is_device_capability(75)\n"
                "                and get_sm75_config().gdn_tc\n"
                "            ):\n"
                "                from vllm.third_party.flash_linear_attention.ops import sm75_gdn_tc\n\n"
                "                sm75_gdn_tc.install()\n"
                "            self._forward_method = self.forward_native\n",
            ),
            (
                "        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)\n\n"
                "        fused = torch.cat(\n"
                "            [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0\n"
                "        )",
                "        if (\n"
                "            sm75_fused_fragments_enabled()\n"
                "            and seq_len > 0\n"
                "            and mixed_qkv.is_cuda\n"
                "            and mixed_qkv.dim() == 2\n"
                "            and mixed_qkv.stride(1) == 1\n"
                "        ):\n"
                "            fused = sm75_packed_qkv_split(mixed_qkv, q_dim, k_dim, v_dim)\n"
                "        else:\n"
                "            query, key, value = torch.split(\n"
                "                mixed_qkv, [q_dim, k_dim, v_dim], dim=-1\n"
                "            )\n"
                "            fused = torch.cat(\n"
                "                [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0\n"
                "            )",
            ),
            (
                "    def forward_cuda(\n"
                "        self,\n"
                "        hidden_states: torch.Tensor,\n"
                "        qkvz_input: QuantizedActivation | None = None,\n"
                "    ) -> torch.Tensor:",
                "    def forward_cuda(\n"
                "        self,\n"
                "        hidden_states: torch.Tensor,\n"
                "        qkvz_input: QuantizedActivation | None = None,\n"
                "        input_projections: tuple[torch.Tensor, torch.Tensor] | None = None,\n"
                "    ) -> torch.Tensor:",
            ),
            (
                "        qkvz_in = hidden_states if qkvz_input is None else qkvz_input\n"
                "        if self._ba_stream is None:\n",
                "        qkvz_in = hidden_states if qkvz_input is None else qkvz_input\n"
                "        if input_projections is not None:\n"
                "            mixed_qkvz, ba = input_projections\n"
                "        elif self._ba_stream is None:\n",
            ),
            (
                "        if spec_sequence_masks is not None:\n"
                "            core_attn_out_spec, last_recurrent_state = (\n"
                "                fused_sigmoid_gating_delta_rule_update(",
                "        if spec_sequence_masks is not None:\n"
                "            if (\n"
                "                sm75_fused_fragments_enabled()\n"
                "                and not (a_spec.is_contiguous() and b_spec.is_contiguous())\n"
                "                and a_spec.dim() == 2\n"
                "                and a_spec.stride(1) == 1\n"
                "                and b_spec.stride(1) == 1\n"
                "                and a_spec.shape == b_spec.shape\n"
                "                and a_spec.shape[0] > 0\n"
                "            ):\n"
                "                b_spec, a_spec = sm75_pack_ba(b_spec, a_spec)\n"
                "            core_attn_out_spec, last_recurrent_state = (\n"
                "                fused_sigmoid_gating_delta_rule_update(",
            ),
            (
                "        elif attn_metadata.num_decodes > 0:\n"
                "            core_attn_out_non_spec, last_recurrent_state = (\n"
                "                fused_sigmoid_gating_delta_rule_update(",
                "        elif attn_metadata.num_decodes > 0:\n"
                "            if (\n"
                "                sm75_fused_fragments_enabled()\n"
                "                and not (a.is_contiguous() and b.is_contiguous())\n"
                "                and a.dim() == 2\n"
                "                and a.stride(1) == 1\n"
                "                and b.stride(1) == 1\n"
                "                and a.shape == b.shape\n"
                "                and a.shape[0] > 0\n"
                "            ):\n"
                "                b, a = sm75_pack_ba(b, a)\n"
                "            core_attn_out_non_spec, last_recurrent_state = (\n"
                "                fused_sigmoid_gating_delta_rule_update(",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # P1.1: ops/qsa.py -> dispatch FP8 & NVFP4 prefill + decode (CUDA Graph safe)
    #       to qsa_sm75_paged.cu WMMA with optimal num_splits, and allow DCP2/4
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/ops/qsa.py",
        [
            (
                "from functools import lru_cache\n",
                "from functools import lru_cache\nfrom vllm.sm75_config import get_sm75_config\n",
            ),
            (
                "    block_n, partial_warps, num_tiles, num_splits = _select_config(\n"
                "        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8, nvfp4\n"
                "    )\n\n"
                "    out_lse = (\n"
                "        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)\n"
                "        if return_lse\n"
                "        else out\n"
                "    )\n"
                "    # Split=1 writes output directly and compiles out all workspace accesses.\n"
                "    if num_splits == 1:\n"
                "        partial_output = out\n"
                "        partial_lse = out_lse\n"
                "    else:\n"
                "        # FP32 partials preserve accuracy when merging independently normalized\n"
                "        # splits.\n"
                "        partial_output = torch.empty(\n"
                "            (num_splits, *q.shape), dtype=torch.float32, device=q.device\n"
                "        )\n"
                "        partial_lse = torch.empty(\n"
                "            (num_splits, q.shape[0], q.shape[1]),\n"
                "            dtype=torch.float32,\n"
                "            device=q.device,\n"
                "        )\n\n"
                "    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.\n"
                "    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()\n"
                "    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)\n"
                "    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](",
                "    block_n, partial_warps, num_tiles, num_splits = _select_config(\n"
                "        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8, nvfp4\n"
                "    )\n\n"
                "    want_wmma = (\n"
                "        get_sm75_config().qsa_attn_cuda\n"
                "        and _is_sm75()\n"
                "        and not physical_indices\n"
                "        and q.shape[2] == 256\n"
                "        and group_size <= 8\n"
                "        and k_cache.dtype in (torch.uint8, torch.float16)\n"
                "        and (is_fp8 or q.dtype == torch.float16)\n"
                "        and (not is_fp8 or k_cache.dtype == torch.uint8)\n"
                "        and k_cache.data_ptr() % 16 == 0\n"
                "        and v_cache.data_ptr() % 16 == 0\n"
                "        and all(st * k_cache.element_size() % 16 == 0 for st in k_cache.stride()[:3])\n"
                "        and all(st * v_cache.element_size() % 16 == 0 for st in v_cache.stride()[:3])\n"
                "    )\n"
                "    if want_wmma:\n"
                "        wmma_tiles = (selection_width + 31) // 32\n"
                "        if q.shape[0] <= 64:\n"
                "            if q.shape[0] <= 1:\n"
                "                wmma_target = 32 if nvfp4 else 16\n"
                "            elif q.shape[0] <= 4:\n"
                "                wmma_target = 16\n"
                "            else:\n"
                "                wmma_target = 8\n"
                "            num_splits = max(1, min(wmma_target, wmma_tiles))\n"
                "        else:\n"
                "            num_splits = max(1, min(num_splits, wmma_tiles))\n\n"
                "    out_lse = (\n"
                "        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)\n"
                "        if return_lse\n"
                "        else out\n"
                "    )\n"
                "    # Split=1 writes output directly and compiles out all workspace accesses.\n"
                "    if num_splits == 1:\n"
                "        partial_output = out\n"
                "        partial_lse = out_lse\n"
                "    else:\n"
                "        # FP32 partials preserve accuracy when merging independently normalized\n"
                "        # splits.\n"
                "        partial_output = torch.empty(\n"
                "            (num_splits, *q.shape), dtype=torch.float32, device=q.device\n"
                "        )\n"
                "        partial_lse = torch.empty(\n"
                "            (num_splits, q.shape[0], q.shape[1]),\n"
                "            dtype=torch.float32,\n"
                "            device=q.device,\n"
                "        )\n\n"
                "    use_wmma = False\n"
                "    if want_wmma:\n"
                "        from .qsa_sm75_paged import launch_paged_wmma\n\n"
                "        q_wmma = q\n"
                "        s_scale_wmma = softmax_scale\n"
                "        if is_fp8 and k_cache.dtype == torch.uint8:\n"
                "            # q was viewed as uint8 (fp8e4m3fn) with 256*256 scale folded;\n"
                "            # cast Q to fp16 and divide out one factor of 256.\n"
                "            q_wmma = q.view(torch.float8_e4m3fn).to(torch.float16).contiguous()\n"
                "            s_scale_wmma = softmax_scale / 256.0\n"
                "        if q_wmma.dtype == torch.float16:\n"
                "            idx_wmma = (\n"
                "                indices\n"
                "                if indices.shape[1] == selection_width + 1\n"
                "                else torch.cat([indices, valid_counts.unsqueeze(1)], dim=1)\n"
                "            )\n"
                "            use_wmma = launch_paged_wmma(\n"
                "                q_wmma, k_cache, v_cache, idx_wmma, block_table, token_to_req,\n"
                "                partial_output, partial_lse, out, output_gate_view,\n"
                "                s_scale_wmma, output_scale, num_splits, return_lse,\n"
                "            )\n"
                "    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.\n"
                "    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()\n"
                "    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)\n"
                "    if not use_wmma:\n"
                "        _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](",
            ),
            (
                "        num_warps=partial_warps,\n"
                "        num_stages=2,\n"
                "        launch_pdl=use_pdl,\n"
                "    )\n"
                "    if num_splits == 1:",
                "        num_warps=partial_warps,\n"
                "        num_stages=2,\n"
                "        launch_pdl=use_pdl,\n"
                "    )\n"
                "    if num_splits == 1:",
            ),
            (
                "assert head_dim == 144 and query_dtype == torch.float16 and dcp_world_size == 2",
                "assert head_dim == 144 and query_dtype == torch.float16 and dcp_world_size in (2, 4)",
            ),
        ],
    )
    # Fix indentation of the wrapped _qsa_sparse_paged_gqa_splitk_kernel call cleanly:
    qsa_ops_path = site / "vllm/models/qwen4_exp/nvidia/ops/qsa.py"
    qsa_ops_txt = qsa_ops_path.read_text(encoding="utf-8")
    start_marker = "    if not use_wmma:\n        _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](\n"
    end_marker = "\n    if num_splits == 1:"
    s_idx = qsa_ops_txt.index(start_marker) + len(start_marker)
    e_idx = qsa_ops_txt.index(end_marker, s_idx)
    body_lines = qsa_ops_txt[s_idx:e_idx].splitlines()
    indented = "\n".join(("    " + l if l.strip() else l) for l in body_lines)
    qsa_ops_txt = qsa_ops_txt[:s_idx] + indented + qsa_ops_txt[e_idx:]
    qsa_ops_path.write_bytes(qsa_ops_txt.encode("utf-8"))
    print(f"[OK] Adjusted kernel call indent in {qsa_ops_path}")

    # ------------------------------------------------------------------
    # P1.2 + P2.2: qsa.py -> cuBLAS short prefill, WMMA long prefill,
    #              QSA CUDA paged bypass, and Direct DCP2 FP32 All-to-All
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/qsa.py",
        [
            (
                "from vllm import _custom_ops as ops\n",
                "from vllm import _custom_ops as ops\nfrom vllm.logger import init_logger\nfrom vllm.sm75_config import get_sm75_config\n",
            ),
            (
                "def _request_spans(cm, num_decodes, num_decode_tokens):",
                "logger = init_logger(__name__)\n"
                "_SM75_P2P_OK: bool | None = None\n\n\n"
                "def _sm75_full_p2p_ok() -> bool:\n"
                "    global _SM75_P2P_OK\n"
                "    if _SM75_P2P_OK is None:\n"
                '        if os.environ.get("NCCL_P2P_DISABLE") == "1":\n'
                "            _SM75_P2P_OK = False\n"
                "        else:\n"
                "            n = torch.cuda.device_count()\n"
                "            _SM75_P2P_OK = n >= 2 and all(\n"
                "                torch.cuda.can_device_access_peer(i, j)\n"
                "                for i in range(n)\n"
                "                for j in range(n)\n"
                "                if i != j\n"
                "            )\n"
                "    return _SM75_P2P_OK\n\n\n"
                "def _request_spans(cm, num_decodes, num_decode_tokens):",
            ),
            (
                "            and vllm_config.parallel_config.decode_context_parallel_size == 2\n"
                '            and os.getenv("SM75_PREFILL_ROUTE", "auto") != "legacy"',
                "            and vllm_config.parallel_config.decode_context_parallel_size in (2, 4)\n"
                '            and os.getenv("SM75_PREFILL_ROUTE", "auto") != "legacy"',
            ),
            (
                '            os.getenv("SM75_FP8_WINDOWS") == "1" and kv_cache_dtype in ("fp8", "fp8_e4m3")\n'
                "            and self.dcp_world_size == 2 and index_group is None and head_size == 256",
                '            os.getenv("SM75_FP8_WINDOWS") == "1" and kv_cache_dtype in ("fp8", "fp8_e4m3")\n'
                "            and self.dcp_world_size in (2, 4) and index_group is None and head_size == 256",
            ),
            (
                "            sc = cfg.speculative_config\n"
                "            if (current_platform.get_device_capability() != (7, 5)\n"
                "                    or (pc.tensor_parallel_size, pc.prefill_context_parallel_size,\n"
                "                        pc.decode_context_parallel_size, pc.pipeline_parallel_size) != (4, 1, 2, 1)\n"
                "                    or self.dcp_world_size != 2 or index_group is not None\n"
                "                    or cfg.model_config.dtype != torch.float16\n"
                "                    or (num_heads, num_kv_heads, head_size) != (4, 1, 256)\n"
                '                    or sc is None or sc.method != "dflash" or sc.num_speculative_tokens != 7):\n'
                '                raise ValueError("SM75 NVFP4 QSA requires TP4/PCP1/DCP2, FP16 and DFlash2-7")',
                "            if (current_platform.get_device_capability() != (7, 5)\n"
                "                    or pc.tensor_parallel_size not in (4, 8)\n"
                "                    or pc.prefill_context_parallel_size != 1\n"
                "                    or pc.pipeline_parallel_size != 1\n"
                "                    or pc.decode_context_parallel_size not in (2, 4)\n"
                "                    or self.dcp_world_size not in (2, 4)\n"
                "                    or self.dcp_world_size != pc.decode_context_parallel_size\n"
                "                    or index_group is not None\n"
                "                    or cfg.model_config.dtype != torch.float16\n"
                "                    or num_kv_heads != 1 or head_size != 256\n"
                "                    or num_heads * self.dcp_world_size not in (4, 8)):\n"
                '                raise ValueError("SM75 NVFP4 QSA requires TP4/8, PCP1, DCP2/4, PP1 and FP16")',
            ),
            (
                "        if self.nvfp4 and (self.dcp_world_size != 2 or valid_counts is not None):",
                "        if self.nvfp4 and (self.dcp_world_size not in (2, 4) or valid_counts is not None):",
            ),
            (
                "            if (self.nvfp4 or self.fp8_windows) and use_prefill_config and nvidia_metadata.prefill_spans:",
                "            use_cuda_paged = get_sm75_config().qsa_attn_cuda\n"
                "            if not use_cuda_paged and (self.nvfp4 or self.fp8_windows) and use_prefill_config and nvidia_metadata.prefill_spans:",
            ),
            (
                "        group = get_dcp_group()\n"
                "        local_indices, local_counts = qsa_localize_packed_dcp_indices(",
                "        group = get_dcp_group()\n"
                "        if (\n"
                "            use_prefill_config\n"
                "            and get_sm75_config().qwen4_tuning\n"
                "            and not self.nvfp4\n"
                "            and 0 < sm75_prefill_seq <= 4096\n"
                "            and sm75_prefill_req == 0\n"
                "            and query.shape[0] > 32\n"
                "            and block_table.shape[0] == 1\n"
                "            and query.shape[2] == 256\n"
                "            and query.shape[1] * self.dcp_world_size == 8\n"
                "            and key_cache.shape[2] == 1\n"
                "            and key_cache.dtype == torch.uint8\n"
                "            and self.dcp_world_size in (2, 4)\n"
                "            and self.cp_kv_cache_interleave_size == 1\n"
                "            and k_scale is not None\n"
                "            and v_scale is not None\n"
                "            and current_platform.get_device_capability() == (7, 5)\n"
                "        ):\n"
                "            from .qsa_sm75_prefill import qsa_short_prefill_rows\n\n"
                "            q_fp16 = query.to(torch.float16) if query.dtype != torch.float16 else query\n"
                "            context = sm75_prefill_seq\n"
                "            dcp_ws = self.dcp_world_size\n"
                "            padded_local_rows = (context + dcp_ws - 1) // dcp_ws\n"
                "            page_size = key_cache.shape[1]\n"
                "            slots = torch.arange(padded_local_rows, device=query.device)\n"
                "            pages = block_table[0, slots // page_size].long()\n"
                "            valid = (pages >= 0) & (pages < key_cache.shape[0])\n"
                "            pages = pages.clamp(0, key_cache.shape[0] - 1)\n"
                "            packed = torch.empty(\n"
                "                (padded_local_rows, 2 * query.shape[-1] + 1),\n"
                "                dtype=torch.uint8, device=query.device,\n"
                "            )\n"
                "            packed[:, :256] = key_cache[pages, slots % page_size, 0]\n"
                "            packed[:, 256:512] = value_cache[pages, slots % page_size, 0]\n"
                "            packed[:, 512] = valid\n"
                "            reached = group.all_gather(packed, dim=0)\n"
                "            ordered = reached.reshape(dcp_ws, padded_local_rows, 513).transpose(0, 1)\n"
                "            ordered = ordered.reshape(-1, 513)[:context]\n"
                "            local_out, _ = qsa_short_prefill_rows(\n"
                "                q_fp16, ordered[:, :256].contiguous(), ordered[:, 256:512].contiguous(),\n"
                "                ordered[:, 512].bool(), selected_indices, k_scale, v_scale,\n"
                "                causal_suffix=True,\n"
                "            )\n"
                "            output.copy_(local_out * torch.sigmoid(output_gate.view_as(local_out).float()))\n"
                "            return\n\n"
                "        local_indices, local_counts = qsa_localize_packed_dcp_indices(",
            ),
            (
                "        query_all_heads = group.all_gather(query.contiguous(), dim=1)\n"
                "        fi_res = None\n"
                "        if (self.nvfp4 or self.fp8_windows) and use_prefill_config and sm75_live_seq is not None:",
                "        query_all_heads = group.all_gather(query.contiguous(), dim=1)\n"
                "        use_cuda_paged = get_sm75_config().qsa_attn_cuda\n"
                "        fi_res = None\n"
                "        if (\n"
                "            use_prefill_config\n"
                "            and get_sm75_config().qwen4_tuning\n"
                "            and not self.nvfp4\n"
                "            and sm75_prefill_seq > 4096\n"
                "            and sm75_prefill_req == 0\n"
                "            and (not use_cuda_paged or 32 <= query.shape[0] <= 96)\n"
                "            and block_table.shape[0] == 1\n"
                "            and query_all_heads.shape[1:] == (8, 256)\n"
                "            and key_cache.shape[2] == 1\n"
                "            and key_cache.dtype == torch.uint8\n"
                "            and self.dcp_world_size in (2, 4)\n"
                "            and self.cp_kv_cache_interleave_size == 1\n"
                "            and k_scale is not None\n"
                "            and v_scale is not None\n"
                "            and current_platform.get_device_capability() == (7, 5)\n"
                "        ):\n"
                "            from .qsa_sm75_wmma import grouped_qsa_prefill\n\n"
                "            q_all_fp16 = query_all_heads.to(torch.float16) if query_all_heads.dtype != torch.float16 else query_all_heads\n"
                "            packed_local = torch.cat([local_indices, local_counts.unsqueeze(1)], dim=1)\n"
                "            grouped_res = grouped_qsa_prefill(\n"
                "                q_all_fp16, key_cache, value_cache, packed_local,\n"
                "                block_table, (sm75_prefill_seq + self.dcp_world_size - 1 - self.dcp_rank) // self.dcp_world_size,\n"
                "                k_scale, v_scale,\n"
                "            )\n"
                "            if grouped_res is not None:\n"
                "                fi_res = (grouped_res[0], grouped_res[1])\n"
                '                logger.info_once("SM75 grouped QSA WMMA prefill seq=%d rows=%d", sm75_prefill_seq, query.shape[0])\n'
                "        elif not use_cuda_paged and (self.nvfp4 or self.fp8_windows) and use_prefill_config and sm75_live_seq is not None:",
            ),
            (
                "        elif (\n"
                "            use_prefill_config\n"
                "            and sm75_prefill_req >= 0\n"
                "            and current_platform.get_device_capability() == (7, 5)\n"
                "        ):",
                "        elif (\n"
                "            not use_cuda_paged\n"
                "            and use_prefill_config\n"
                "            and sm75_prefill_req >= 0\n"
                "            and current_platform.get_device_capability() == (7, 5)\n"
                "        ):",
            ),
            (
                "        merged = cp_lse_ag_out_rs(\n"
                "            partial_out,\n"
                "            partial_lse,\n"
                "            group,\n"
                "            ctx=self._dcp_combine_ctx,\n"
                "            is_lse_base_on_e=self.lse_base_on_e,\n"
                "        )\n"
                "        output.copy_(merged * torch.sigmoid(output_gate.view_as(merged).float()))",
                "        workspace = getattr(self, 'direct_sm75_dcp_workspace', None)\n"
                "        if (\n"
                "            workspace is not None\n"
                "            and query.shape[0] <= workspace.max_tokens\n"
                "            and partial_out.dtype == torch.float32\n"
                "        ):\n"
                '            logger.info_once("SM75 QSA direct DCP%d merge, %d rows (max=%d).", self.dcp_world_size, query.shape[0], workspace.max_tokens)\n'
                "            merged = workspace.lse_reduce(partial_out, partial_lse, self.lse_base_on_e)\n"
                "            output.copy_(merged * torch.sigmoid(output_gate.view_as(merged).float()))\n"
                "            return\n"
                "        merged = cp_lse_ag_out_rs(\n"
                "            partial_out,\n"
                "            partial_lse,\n"
                "            group,\n"
                "            ctx=self._dcp_combine_ctx,\n"
                "            is_lse_base_on_e=self.lse_base_on_e,\n"
                "        )\n"
                "        output.copy_(merged * torch.sigmoid(output_gate.view_as(merged).float()))",
            ),
            (
                "        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]\n"
                "            self.num_heads,\n"
                "            self.head_dim,\n"
                "            self.scaling,\n"
                "            self.num_kv_heads,\n"
                "            self.kv_cache_dtype,\n"
                "            index_group=index_group,\n"
                "        )\n",
                "        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]\n"
                "            self.num_heads,\n"
                "            self.head_dim,\n"
                "            self.scaling,\n"
                "            self.num_kv_heads,\n"
                "            self.kv_cache_dtype,\n"
                "            index_group=index_group,\n"
                "        )\n"
                "        if fp16_sm75 and get_sm75_config().qsa_attn_cuda:\n"
                "            from .ops.qsa_sm75_paged import _fp8_lut\n"
                '            _fp8_lut(torch.device("cuda", torch.cuda.current_device()), self.impl.nvfp4)\n'
                "        self.impl.direct_sm75_dcp_workspace = None\n"
                "        _dcp_sz = parallel_config.decode_context_parallel_size\n"
                "        if (\n"
                "            fp16_sm75\n"
                "            and get_sm75_config().qwen4_tuning\n"
                "            and get_sm75_config().direct_dcp\n"
                "            and tp_size in (4, 8)\n"
                "            and _dcp_sz in (2, 4)\n"
                "            and vllm_config.scheduler_config.max_num_seqs <= 16\n"
                "            and 1 <= self._max_decode_query_len <= 16\n"
                "            and self.head_dim == 256\n"
                "            and self.num_heads * _dcp_sz in (4, 8)\n"
                "            and not parallel_config.use_ubatching\n"
                "        ):\n"
                "            from vllm.distributed.parallel_state import get_dcp_group\n"
                "            from vllm.sm75_config import sm75_p2p_ok\n"
                "            from .qsa_direct_dcp_fp32 import get_fp32_workspace\n\n"
                "            _dcp_grp = get_dcp_group()\n"
                "            if sm75_p2p_ok(_dcp_grp.ranks):\n"
                "                max_direct_tokens = max(8, vllm_config.scheduler_config.max_num_seqs * self._max_decode_query_len)\n"
                "                self.impl.direct_sm75_dcp_workspace = get_fp32_workspace(\n"
                "                    _dcp_grp.device_group,\n"
                '                    torch.device("cuda", torch.cuda.current_device()),\n'
                "                    max_direct_tokens, self.num_heads, self.head_dim,\n"
                "                )\n",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # P2.1: config.py + model.py -> Prefill-Only HC-SP + SymmMem fusion
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/model_executor/models/config.py",
        [
            (
                "                and parallel_config.tensor_parallel_size in (2, 4)\n"
                "                and not parallel_config.enable_hc_sp\n"
                "                and not parallel_config.use_sequence_parallel_moe",
                "                and parallel_config.tensor_parallel_size in (2, 4, 8)\n"
                "                and not parallel_config.use_sequence_parallel_moe",
            ),
        ],
    )

    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/model.py",
        [
            (
                "from collections.abc import Iterable\n",
                "import os\nfrom collections.abc import Iterable\n",
            ),
            (
                "from vllm.distributed import get_pp_group\n",
                "from vllm.logger import init_logger\n"
                "from vllm.sm75_config import get_sm75_config, log_sm75_config_once\n"
                "from vllm.distributed import get_pp_group, get_tp_group, tensor_model_parallel_all_reduce\n"
                "from vllm.model_executor.layers.linear import UnquantizedLinearMethod\n",
            ),
            (
                "def get_qsa_topk_buffer_width(config: Qwen4ExpTextConfig) -> int:\n"
                '    """Selected indices, including the open group\'s tail, plus a valid count."""\n'
                "    return config.indexer_budget + config.indexer_compress_ratio\n",
                "logger = init_logger(__name__)\n"
                "_SM75_SYMM_MEM_OK: bool | None = None\n\n\n"
                "def _sm75_symm_mem_ok() -> bool:\n"
                "    global _SM75_SYMM_MEM_OK\n"
                "    if _SM75_SYMM_MEM_OK is None:\n"
                "        if (\n"
                "            not get_sm75_config().qwen4_tuning\n"
                "            or not get_sm75_config().symm_hc\n"
                '            or os.environ.get("NCCL_P2P_DISABLE") == "1"\n'
                "        ):\n"
                "            _SM75_SYMM_MEM_OK = False\n"
                "        else:\n"
                "            try:\n"
                "                from torch.distributed import _symmetric_memory  # noqa: F401\n"
                "                n = torch.cuda.device_count()\n"
                "                _SM75_SYMM_MEM_OK = n >= 2 and all(\n"
                "                    torch.cuda.can_device_access_peer(i, j)\n"
                "                    for i in range(n)\n"
                "                    for j in range(n)\n"
                "                    if i != j\n"
                "                )\n"
                "            except Exception:\n"
                "                _SM75_SYMM_MEM_OK = False\n"
                "    return _SM75_SYMM_MEM_OK\n\n\n"
                "def _prefill_hc_gather(x: torch.Tensor) -> torch.Tensor:\n"
                "    if (\n"
                "        not _sm75_symm_mem_ok()\n"
                "        or x.shape[0] < 160\n"
                "        or x.dtype != torch.float16\n"
                "        or not x.is_contiguous()\n"
                "        or torch.cuda.is_current_stream_capturing()\n"
                "    ):\n"
                "        return sp_all_gather(x)\n"
                "    from torch.distributed import _symmetric_memory as symm\n\n"
                "    group = get_tp_group().device_group\n"
                "    x_shape = x.shape\n"
                "    shard_elements = x.numel()\n"
                "    output = x.new_empty((x_shape[0] * group.size(), *x_shape[1:]))\n"
                "    workspace = symm.get_symm_mem_workspace(\n"
                "        group.group_name, output.numel() * output.element_size()\n"
                "    )\n"
                "    rank, world_size = workspace.rank, workspace.world_size\n"
                "    main = torch.cuda.current_stream()\n"
                "    backend = symm._get_backend_stream()\n"
                "    backend.wait_stream(main)\n"
                "    with torch.cuda.stream(backend):\n"
                "        workspace.barrier()\n"
                "        for step in range(world_size):\n"
                "            dst = (rank + step) % world_size\n"
                "            dst_shard = workspace.get_buffer(dst, x_shape, x.dtype, shard_elements * rank)\n"
                "            dst_shard.copy_(x)\n"
                "        workspace.barrier()\n"
                "        output.copy_(workspace.get_buffer(rank, output.shape, x.dtype))\n"
                "    main.wait_stream(backend)\n"
                '    logger.info_once("SM75 prefill uses HC push all-gather, %d rows.", output.shape[0])\n'
                "    return output\n\n\n"
                "def _prefill_hc_reduce_scatter(x: torch.Tensor) -> torch.Tensor:\n"
                "    if (\n"
                "        not _sm75_symm_mem_ok()\n"
                "        or x.shape[0] < 3072\n"
                "        or x.shape[0] % 4\n"
                "        or torch.cuda.is_current_stream_capturing()\n"
                "        or x.dtype != torch.float16\n"
                "        or not x.is_contiguous()\n"
                "    ):\n"
                "        return sp_reduce_scatter(x)\n"
                "    from torch.distributed import _symmetric_memory as symm\n"
                "    from torch.distributed._functional_collectives import wait_tensor\n\n"
                "    workspace = symm.get_symm_mem_workspace(\n"
                "        get_tp_group().device_group.group_name, x.numel() * x.element_size()\n"
                "    )\n"
                "    return wait_tensor(\n"
                '        symm._low_contention_reduce_scatter_with_workspace(x, "sum", workspace)\n'
                "    )\n\n\n"
                "def get_qsa_topk_buffer_width(config: Qwen4ExpTextConfig) -> int:\n"
                '    """Selected indices, including the open group\'s tail, plus a valid count."""\n'
                "    return config.indexer_budget + config.indexer_compress_ratio\n",
            ),
            (
                "        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)\n"
                "        self.layer_idx = extract_layer_index(prefix)",
                "        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)\n"
                "        self.use_hc_prefill_only = log_sm75_config_once().qwen4_tuning\n"
                "        self.layer_idx = extract_layer_index(prefix)",
            ),
            (
                "                prefix=f\"{prefix}.ple\",\n"
                "                use_sequence_parallel=self.use_hc_sequence_parallel,\n"
                "            )",
                "                prefix=f\"{prefix}.ple\",\n"
                "                use_sequence_parallel=self.use_hc_sequence_parallel and not self.use_hc_prefill_only,\n"
                "            )",
            ),
            (
                "        dflash_aux_states: list[torch.Tensor] | None = None,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:",
                "        dflash_aux_states: list[torch.Tensor] | None = None,\n"
                "        hc_sequence_parallel: bool = False,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:",
            ),
            (
                "            if input_ids is None or query_start_loc is None or ngram_context is None:\n"
                '                raise RuntimeError("PLE inputs were not prepared")\n'
                "            hidden_states = self.ple(\n"
                "                hidden_states,\n"
                "                input_ids,\n"
                "                query_start_loc,\n"
                "                ngram_context,\n"
                "            )",
                "            if input_ids is None or query_start_loc is None or ngram_context is None:\n"
                '                raise RuntimeError("PLE inputs were not prepared")\n'
                "            if hc_sequence_parallel and self.use_hc_prefill_only:\n"
                "                hidden_states = sp_all_gather(hidden_states)[: input_ids.numel()]\n"
                "            hidden_states = self.ple(\n"
                "                hidden_states,\n"
                "                input_ids,\n"
                "                query_start_loc,\n"
                "                ngram_context,\n"
                "            )\n"
                "            if hc_sequence_parallel and self.use_hc_prefill_only:\n"
                "                hidden_states = sp_shard(hidden_states)",
            ),
            (
                "        if self.use_hc_sequence_parallel:\n"
                "            # Positions retain the full token axis for both text and MRoPE inputs.\n"
                "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
                "        if dflash_aux_states is not None:\n"
                "            dflash_aux_states.append(block_input)\n"
                '        if self.layer_type == "linear_attention":\n'
                "            attn_out = self.linear_attn(hidden_states=block_input)",
                "        projection = None\n"
                "        num_tokens = positions.shape[-1]\n"
                "        if hc_sequence_parallel:\n"
                "            from vllm.platforms import current_platform\n\n"
                "            if (\n"
                "                self.use_hc_prefill_only\n"
                "                and _sm75_symm_mem_ok()\n"
                "                and block_input.shape[0] >= 768\n"
                "                and block_input.dtype == torch.float16\n"
                '                and self.layer_type == "linear_attention"\n'
                "                and current_platform.get_device_capability() == (7, 5)\n"
                "                and not torch.cuda.is_current_stream_capturing()\n"
                "                and all(\n"
                "                    isinstance(layer.quant_method, UnquantizedLinearMethod)\n"
                "                    and layer.bias is None\n"
                "                    for layer in (self.linear_attn.in_proj_qkvz, self.linear_attn.in_proj_ba)\n"
                "                )\n"
                "            ):\n"
                "                from torch.distributed import _symmetric_memory  # noqa: F401\n"
                '                logger.info_once("SM75 fused GDN input collective with %d rows.", num_tokens)\n'
                "                qkvz = self.linear_attn.in_proj_qkvz\n"
                "                ba = self.linear_attn.in_proj_ba\n"
                "                block_input, (projected_qkvz,) = torch.ops.symm_mem.fused_all_gather_matmul(\n"
                "                    block_input.contiguous(),\n"
                "                    [qkvz.weight.T],\n"
                "                    0,\n"
                "                    get_tp_group().device_group.group_name,\n"
                "                )\n"
                "                block_input = block_input[:num_tokens]\n"
                "                projection = (projected_qkvz[:num_tokens], ba(block_input)[0])\n"
                "            else:\n"
                "                gather = _prefill_hc_gather if self.use_hc_prefill_only else sp_all_gather\n"
                "                block_input = gather(block_input)[:num_tokens]\n"
                "        if dflash_aux_states is not None:\n"
                "            dflash_aux_states.append(block_input)\n"
                "        if projection is not None:\n"
                "            attn_out = self.linear_attn.forward_cuda(block_input, input_projections=projection)\n"
                '        elif self.layer_type == "linear_attention":\n'
                "            attn_out = self.linear_attn(hidden_states=block_input)",
            ),
            (
                "        mlp_hc = self.mlp_hyper_connection\n"
                "        if self.use_hc_sequence_parallel:\n"
                "            attn_out = sp_reduce_scatter(attn_out)",
                "        mlp_hc = self.mlp_hyper_connection\n"
                "        if hc_sequence_parallel:\n"
                "            scatter = _prefill_hc_reduce_scatter if self.use_hc_prefill_only else sp_reduce_scatter\n"
                "            attn_out = scatter(attn_out)\n"
                "        elif self.use_hc_sequence_parallel:\n"
                "            attn_out = tensor_model_parallel_all_reduce(attn_out)",
            ),
            (
                "        else:\n"
                "            if self.use_hc_sequence_parallel:\n"
                "                block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
                "            mlp_out = self.mlp(block_input)\n"
                "            if self.use_hc_sequence_parallel:\n"
                "                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)\n"
                "                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce\n"
                "                # Only sum partial outputs. Reduced outputs already include all ranks.\n"
                "                mlp_out = (\n"
                "                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)\n"
                "                )",
                "        else:\n"
                "            if hc_sequence_parallel:\n"
                "                gather = _prefill_hc_gather if self.use_hc_prefill_only else sp_all_gather\n"
                "                block_input = gather(block_input)[: positions.shape[-1]]\n"
                "            mlp_out = self.mlp(block_input)\n"
                "            if hc_sequence_parallel:\n"
                "                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)\n"
                "                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce\n"
                "                scatter = _prefill_hc_reduce_scatter if self.use_hc_prefill_only else sp_reduce_scatter\n"
                "                mlp_out = (\n"
                "                    scatter(mlp_out) if reduce_output else sp_shard(mlp_out)\n"
                "                )\n"
                "            elif (\n"
                "                self.use_hc_sequence_parallel\n"
                "                and self.mlp.experts.moe_config.skip_final_all_reduce\n"
                "            ):\n"
                "                mlp_out = tensor_model_parallel_all_reduce(mlp_out)",
            ),
            (
                "        if get_pp_group().is_first_rank:\n"
                "            if inputs_embeds is not None:\n"
                "                hidden_states = inputs_embeds\n"
                "            else:\n"
                "                if input_ids is None:\n"
                '                    raise ValueError("input_ids or inputs_embeds is required")\n'
                "                hidden_states = self.embed_input_ids(input_ids)\n"
                "            if self.use_hc_sequence_parallel:",
                "        hc_sequence_parallel = self.use_hc_sequence_parallel and (\n"
                "            not get_sm75_config().qwen4_tuning\n"
                "            or positions.shape[-1] > 128\n"
                "        )\n"
                "        if get_pp_group().is_first_rank:\n"
                "            if inputs_embeds is not None:\n"
                "                hidden_states = inputs_embeds\n"
                "            else:\n"
                "                if input_ids is None:\n"
                '                    raise ValueError("input_ids or inputs_embeds is required")\n'
                "                hidden_states = self.embed_input_ids(input_ids)\n"
                "            if hc_sequence_parallel:",
            ),
            (
                "                ngram_context=ngram_context,\n"
                "                dflash_aux_states=(",
                "                ngram_context=ngram_context,\n"
                "                hc_sequence_parallel=hc_sequence_parallel,\n"
                "                dflash_aux_states=(",
            ),
            (
                "                if self.use_hc_sequence_parallel:\n"
                "                    deepstack_embed = sp_shard(deepstack_embed)",
                "                if hc_sequence_parallel:\n"
                "                    deepstack_embed = sp_shard(deepstack_embed)",
            ),
            (
                "        if self.use_hc_sequence_parallel:\n"
                "            if self._mtp_hidden_buffer is not None:",
                "        if hc_sequence_parallel:\n"
                "            if self._mtp_hidden_buffer is not None:",
            ),
            (
                "    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:\n"
                "        decoder = self.language_model.model\n"
                "        if decoder.use_hc_sequence_parallel or get_pp_group().world_size != 1:\n"
                '            raise ValueError("DFlash2 capture requires PP1 and replicated HC streams")\n'
                '        next_mix = self.model_config.architecture == "Qwen4MoeForConditionalGeneration"',
                "    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:\n"
                "        decoder = self.language_model.model\n"
                '        next_mix = self.model_config.architecture == "Qwen4MoeForConditionalGeneration"\n'
                "        if get_pp_group().world_size != 1 or (\n"
                "            decoder.use_hc_sequence_parallel and not next_mix\n"
                "        ):\n"
                '            raise ValueError("DFlash2 capture requires PP1 and full-token auxiliary states")',
            ),
            (
                "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
                "        return self.logits_processor(self.lm_head, hidden_states)",
                "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
                "        return self.logits_processor(self.lm_head, hidden_states)\n\n"
                "    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
                "        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)",
            ),
            (
                "    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:\n"
                "        return self.language_model.get_mtp_target_hidden_states()",
                "    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
                "        return self.language_model.compute_logits_local(hidden_states)\n\n"
                "    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:\n"
                "        return self.language_model.get_mtp_target_hidden_states()",
            ),
        ],
    )


    # ------------------------------------------------------------------
    # Runtime Reliability: Allow FlashInfer PCIe-IPC first-shape autotune
    # under VLLM_GPU_SYNC_CHECK=error (zero overhead once cached / compiling).
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py",
        [
            (
                "    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:\n"
                "        assert self.workspace is not None\n"
                "        return self.workspace.all_reduce(inp)\n",
                "    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:\n"
                "        assert self.workspace is not None\n"
                "        from vllm.utils.gpu_sync_debug import gpu_sync_allowed\n\n"
                "        with gpu_sync_allowed():\n"
                "            return self.workspace.all_reduce(inp)\n",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # CPU KV Offload Fix: DFlash/DSpark sliding-window prefix lookup & load
    # allocation parity with DFlashSlidingWindowManager.find_longest_cache_hit.
    # Upstream OffloadingConnector demanded a full sliding window ending at h,
    # including leading blocks that DFlashSlidingWindowManager never allocates
    # or stores (blocks < (L - sliding_window_reach) // block_size), causing
    # CPU -> GPU reload to always miss on DFlash2/DSpark models.
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/v1/core/kv_cache_manager.py",
        [
            (
                "            self.coordinator.allocate_new_computed_blocks(\n"
                "                request_id=request.request_id,\n"
                "                new_computed_blocks=new_computed_block_list,\n"
                "                num_local_computed_tokens=num_local_computed_tokens,\n"
                "                num_external_computed_tokens=num_external_computed_tokens,\n"
                "                num_tokens_main_model=num_tokens_main_model,\n"
                "                skip_zeroing_group_ids=skip_zeroing_group_ids,\n"
                "            )",
                "            self.coordinator.allocate_new_computed_blocks(\n"
                "                request_id=request.request_id,\n"
                "                new_computed_blocks=new_computed_block_list,\n"
                "                num_local_computed_tokens=num_local_computed_tokens,\n"
                "                num_external_computed_tokens=num_external_computed_tokens,\n"
                "                num_tokens_main_model=num_tokens_main_model,\n"
                "                skip_zeroing_group_ids=skip_zeroing_group_ids,\n"
                "                prefill_end=prefill_end,\n"
                "            )",
            ),
        ],
    )

    patch_file(
        site / "vllm/v1/core/kv_cache_coordinator.py",
        [
            (
                "from vllm.v1.core.single_type_kv_cache_manager import (\n"
                "    CrossAttentionManager,\n"
                "    FullAttentionManager,\n"
                "    MambaManager,\n"
                "    SlidingWindowManager,\n"
                "    create_single_type_manager,\n"
                ")",
                "from vllm.v1.core.single_type_kv_cache_manager import (\n"
                "    CrossAttentionManager,\n"
                "    DFlashSlidingWindowManager,\n"
                "    FullAttentionManager,\n"
                "    MambaManager,\n"
                "    SlidingWindowManager,\n"
                "    create_single_type_manager,\n"
                ")",
            ),
            (
                "    def allocate_new_computed_blocks(\n"
                "        self,\n"
                "        request_id: str,\n"
                "        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],\n"
                "        num_local_computed_tokens: int,\n"
                "        num_external_computed_tokens: int,\n"
                "        num_tokens_main_model: int,\n"
                "        skip_zeroing_group_ids: tuple[int, ...] = (),\n"
                "    ) -> None:",
                "    def allocate_new_computed_blocks(\n"
                "        self,\n"
                "        request_id: str,\n"
                "        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],\n"
                "        num_local_computed_tokens: int,\n"
                "        num_external_computed_tokens: int,\n"
                "        num_tokens_main_model: int,\n"
                "        skip_zeroing_group_ids: tuple[int, ...] = (),\n"
                "        prefill_end: int = 0,\n"
                "    ) -> None:",
            ),
            (
                "        if num_external_computed_tokens > 0:\n"
                "            for i, manager in enumerate(self.single_type_managers):\n"
                "                manager.allocate_external_computed_blocks(\n"
                "                    request_id,\n"
                "                    num_local_computed_tokens,\n"
                "                    num_external_computed_tokens,\n"
                "                    record_for_zeroing=i not in skip_zeroing_group_ids,\n"
                "                    num_tokens_main_model=num_tokens_main_model,\n"
                "                )",
                "        if num_external_computed_tokens > 0:\n"
                "            for i, manager in enumerate(self.single_type_managers):\n"
                "                ext_target = (\n"
                "                    max(num_tokens_main_model, prefill_end)\n"
                "                    if isinstance(manager, DFlashSlidingWindowManager)\n"
                "                    else num_tokens_main_model\n"
                "                )\n"
                "                manager.allocate_external_computed_blocks(\n"
                "                    request_id,\n"
                "                    num_local_computed_tokens,\n"
                "                    num_external_computed_tokens,\n"
                "                    record_for_zeroing=i not in skip_zeroing_group_ids,\n"
                "                    num_tokens_main_model=ext_target,\n"
                "                )",
            ),
        ],
    )

    patch_file(
        site / "vllm/v1/core/single_type_kv_cache_manager.py",
        [
            (
                "    def _num_unbacked_leading_blocks(self, num_tokens_main_model: int) -> int:\n"
                "        # Draft steps read only from the tail below the target tokens.\n"
                "        return max(num_tokens_main_model - self.tail_tokens, 0) // self.block_size\n",
                "    def _num_unbacked_leading_blocks(self, num_tokens_main_model: int) -> int:\n"
                "        # Draft steps read only from the tail below the target tokens.\n"
                "        return max(num_tokens_main_model - self.tail_tokens, 0) // self.block_size\n\n"
                "    def allocate_external_computed_blocks(\n"
                "        self,\n"
                "        request_id: str,\n"
                "        num_local_computed_tokens: int,\n"
                "        num_external_computed_tokens: int,\n"
                "        record_for_zeroing: bool = True,\n"
                "        num_tokens_main_model: int = 0,\n"
                "    ) -> None:\n"
                "        # External prefix hits see no drafts in flight: match find_longest_cache_hit\n"
                "        # and reachable_block_mask by backing only [L - num_retained_tokens, h).\n"
                "        saved_tail = self.tail_tokens\n"
                "        self.tail_tokens = self.num_retained_tokens\n"
                "        try:\n"
                "            super().allocate_external_computed_blocks(\n"
                "                request_id,\n"
                "                num_local_computed_tokens,\n"
                "                num_external_computed_tokens,\n"
                "                record_for_zeroing=record_for_zeroing,\n"
                "                num_tokens_main_model=num_tokens_main_model,\n"
                "            )\n"
                "        finally:\n"
                "            self.tail_tokens = saved_tail\n",
            ),
        ],
    )

    patch_file(
        site / "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py",
        [
            (
                "from vllm.v1.core.single_type_kv_cache_manager import MambaManager\n",
                "from vllm.v1.core.single_type_kv_cache_manager import (\n"
                "    DFlashSlidingWindowManager,\n"
                "    MambaManager,\n"
                ")\n",
            ),
            (
                "    def _sliding_window_lookup(\n",
                "    def _dflash_window_lookup(\n"
                "        self,\n"
                "        keys: Sequence[OffloadKey],\n"
                "        start_chunk_idx: int,\n"
                "        first_required_chunk: int,\n"
                "        req_context: ReqContext,\n"
                "    ) -> int | None:\n"
                '        """Match DFlashSlidingWindowManager.find_longest_cache_hit:\n'
                "        chunks before `first_required_chunk` are unbacked nulls and need not\n"
                "        be cached; scan forward from `first_required_chunk` to first MISS.\"\"\"\n"
                "        rel_start = max(0, first_required_chunk - start_chunk_idx)\n"
                "        if rel_start >= len(keys):\n"
                "            return len(keys)\n"
                "        hit_end = rel_start\n"
                "        defer_lookup = False\n"
                "        for idx in range(rel_start, len(keys)):\n"
                "            match self.manager.lookup(keys[idx], req_context):\n"
                "                case LookupResult.HIT:\n"
                "                    if not defer_lookup:\n"
                "                        hit_end = idx + 1\n"
                "                case LookupResult.HIT_PENDING | LookupResult.RETRY:\n"
                "                    defer_lookup = True\n"
                "                case LookupResult.MISS:\n"
                "                    break\n"
                "        return None if defer_lookup else hit_end\n\n"
                "    def _sliding_window_lookup(\n",
            ),
            (
                "                else:\n"
                "                    required_window = sliding_window_size_in_chunks\n"
                "                    candidate_end = min(\n"
                "                        max_hit_size_tokens,\n"
                "                        num_chunks * tokens_per_chunk,\n"
                "                    )\n"
                "                    initial_window = group_config.load_window_size_in_chunks(\n"
                "                        candidate_end\n"
                "                    )\n"
                "                    assert initial_window is not None\n"
                "                    num_hit_chunks = self._sliding_window_lookup(\n"
                "                        offload_keys,\n"
                "                        required_window,\n"
                "                        req_status.req_context,\n"
                "                        initial_window,\n"
                "                    )",
                "                elif issubclass(group_config.manager_cls, DFlashSlidingWindowManager):\n"
                "                    reach = DFlashSlidingWindowManager.sliding_window_reach(\n"
                "                        group_config.manager_config\n"
                "                    )\n"
                "                    first_req = (\n"
                "                        max(req_status.req.num_tokens - reach, 0) // tokens_per_chunk\n"
                "                    )\n"
                "                    num_hit_chunks = self._dflash_window_lookup(\n"
                "                        offload_keys,\n"
                "                        start_chunk_idx,\n"
                "                        first_req,\n"
                "                        req_status.req_context,\n"
                "                    )\n"
                "                else:\n"
                "                    required_window = sliding_window_size_in_chunks\n"
                "                    candidate_end = min(\n"
                "                        max_hit_size_tokens,\n"
                "                        num_chunks * tokens_per_chunk,\n"
                "                    )\n"
                "                    initial_window = group_config.load_window_size_in_chunks(\n"
                "                        candidate_end\n"
                "                    )\n"
                "                    assert initial_window is not None\n"
                "                    num_hit_chunks = self._sliding_window_lookup(\n"
                "                        offload_keys,\n"
                "                        required_window,\n"
                "                        req_status.req_context,\n"
                "                        initial_window,\n"
                "                    )",
            ),
            (
                "                if sliding_window_size_in_chunks is not None:\n"
                "                    offload_keys = offload_keys[-sliding_window_size_in_chunks:]",
                "                if issubclass(group_config.manager_cls, DFlashSlidingWindowManager):\n"
                "                    reach = DFlashSlidingWindowManager.sliding_window_reach(\n"
                "                        group_config.manager_config\n"
                "                    )\n"
                "                    first_req = (\n"
                "                        max(req_status.req.num_tokens - reach, 0) // tokens_per_chunk\n"
                "                    )\n"
                "                    offload_keys = offload_keys[max(0, first_req - start_chunk_idx):]\n"
                "                elif sliding_window_size_in_chunks is not None:\n"
                "                    offload_keys = offload_keys[-sliding_window_size_in_chunks:]",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Scheduler SM75 four-way prefill supports DCP2/4 & TP8 batch budgets;
    # QSA prefill DCP2/4 relaxation (ops/qsa.py already updated in P1.1 above)
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/v1/core/sched/scheduler.py",
        [
            (
                "            and self.parallel_config.decode_context_parallel_size == 2\n",
                "            and self.parallel_config.decode_context_parallel_size in (2, 4)\n",
            ),
            (
                "            and self.scheduler_config.max_num_batched_tokens == 4096\n",
                "            and self.scheduler_config.max_num_batched_tokens in (4096, 5120, 8192, 9216, 10240)\n",
            ),
        ],
    )

    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/ops/qsa_prefill_sm75.py",
        [
            (
                "or req_idx < 0 or global_seq <= 0 or dcp_world_size != 2",
                "or req_idx < 0 or global_seq <= 0 or dcp_world_size not in (2, 4)",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Opt 5: SM75 lm_head PCIe communication reduction
    # 5a) Local argmax reduction for DFlash2 & Qwen4 MTP drafters (auto on SM75)
    # 5b) Batch-sharded target sampling auto-enable on SM75 PCIe (incl. seq=1)
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/model_executor/models/qwen3_dflash.py",
        [
            (
                "    def compute_logits(\n"
                "        self,\n"
                "        hidden_states: torch.Tensor,\n"
                "    ) -> torch.Tensor | None:",
                "    def get_top_tokens(\n"
                "        self,\n"
                "        hidden_states: torch.Tensor,\n"
                "    ) -> torch.Tensor:\n"
                "        top = self.logits_processor.get_top_tokens(self.lm_head, hidden_states)\n"
                "        if self.draft_id_to_target_id is not None:\n"
                "            return top + self.draft_id_to_target_id[top].to(top.dtype)\n"
                "        return top\n\n"
                "    def compute_logits(\n"
                "        self,\n"
                "        hidden_states: torch.Tensor,\n"
                "    ) -> torch.Tensor | None:",
            ),
        ],
    )

    patch_file(
        site / "vllm/models/qwen4_exp/nvidia/mtp.py",
        [
            (
                "        current_step_idx = spec_step_idx % self.num_mtp_layers\n"
                "        full_num_tokens = positions.shape[-1]\n"
                "        if self.use_hc_sequence_parallel:\n",
                "        from vllm.sm75_config import get_sm75_config\n\n"
                "        current_step_idx = spec_step_idx % self.num_mtp_layers\n"
                "        full_num_tokens = positions.shape[-1]\n"
                "        hc_sequence_parallel = self.use_hc_sequence_parallel and (\n"
                "            not get_sm75_config().qwen4_tuning or full_num_tokens > 128\n"
                "        )\n"
                "        if hc_sequence_parallel:\n",
            ),
            (
                "        layer = self.layers[current_step_idx]\n"
                "        hidden_states, block_output, injection = layer(\n"
                "            hidden_states=hidden_states,\n"
                "            prev_block_output=prev_block_output,\n"
                "            prev_injection=None,\n"
                "            positions=positions,\n"
                "            input_ids=None,\n"
                "            query_start_loc=None,\n"
                "            ngram_context=None,\n"
                "        )",
                "        layer = self.layers[current_step_idx]\n"
                "        hidden_states, block_output, injection = layer(\n"
                "            hidden_states=hidden_states,\n"
                "            prev_block_output=prev_block_output,\n"
                "            prev_injection=None,\n"
                "            positions=positions,\n"
                "            input_ids=None,\n"
                "            query_start_loc=None,\n"
                "            ngram_context=None,\n"
                "            hc_sequence_parallel=hc_sequence_parallel,\n"
                "        )",
            ),
            (
                "        if self.use_hc_sequence_parallel:\n"
                "            # Gather both outputs together, then restore their contiguous layouts.",
                "        if hc_sequence_parallel:\n"
                "            # Gather both outputs together, then restore their contiguous layouts.",
            ),
            (
                "    def compute_logits(\n"
                "        self, hidden_states: torch.Tensor, spec_step_idx: int = 0\n"
                "    ) -> torch.Tensor | None:\n"
                "        return self.logits_processor(self.lm_head, hidden_states)",
                "    def get_top_tokens(\n"
                "        self, hidden_states: torch.Tensor, spec_step_idx: int = 0\n"
                "    ) -> torch.Tensor:\n"
                "        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)\n\n"
                "    def compute_logits(\n"
                "        self, hidden_states: torch.Tensor, spec_step_idx: int = 0\n"
                "    ) -> torch.Tensor | None:\n"
                "        return self.logits_processor(self.lm_head, hidden_states)",
            ),
        ],
    )

    patch_file(
        site / "vllm/v1/worker/gpu/spec_decode/speculator.py",
        [
            (
                "    def _validate_local_argmax_reduction(self) -> None:\n"
                "        if not self.use_local_argmax_reduction:\n"
                "            return",
                "    def _validate_local_argmax_reduction(self) -> None:\n"
                "        if not self.use_local_argmax_reduction:\n"
                "            from vllm.platforms import current_platform\n"
                "            from vllm.sm75_config import get_sm75_config\n\n"
                "            if (\n"
                "                current_platform.is_device_capability(75)\n"
                "                and get_sm75_config().draft_local_argmax\n"
                "                and self.vllm_config.parallel_config.tensor_parallel_size > 1\n"
                "                and not self.use_draft_logits\n"
                "                and not self.use_acceptance_estimator\n"
                "                and self.draft_watermarker is None\n"
                '                and self.speculative_config.draft_sample_method != "probabilistic"\n'
                '                and hasattr(self.model, "get_top_tokens")\n'
                "            ):\n"
                "                self.use_local_argmax_reduction = True\n"
                "            else:\n"
                "                return",
            ),
        ],
    )

    patch_file(
        site / "vllm/config/vllm.py",
        [
            (
                "    def _validate_batch_sharded_sampling(self) -> None:\n"
                '        """Validate `enable_batch_sharded_sampling` against the rest of the config."""\n'
                "        if not self.parallel_config.enable_batch_sharded_sampling:\n"
                "            # Default to False if not set.\n"
                "            self.parallel_config.enable_batch_sharded_sampling = False\n"
                "            return\n\n"
                "        blockers: list[str] = []\n"
                "        tp_size = self.parallel_config.tensor_parallel_size\n\n"
                "        if tp_size <= 1:\n"
                '            blockers.append("tensor_parallel_size is 1, so there is nothing to shard")\n'
                "        elif self.scheduler_config.max_num_seqs < tp_size:\n"
                "            # Requests are assigned to ranks whole, so fewer slots than ranks\n"
                "            # leaves some ranks without work in every step.\n"
                "            blockers.append(\n"
                '                f"max_num_seqs ({self.scheduler_config.max_num_seqs}) is below "\n'
                '                f"tensor_parallel_size ({tp_size})"\n'
                "            )",
                "    def _validate_batch_sharded_sampling(self) -> None:\n"
                '        """Validate `enable_batch_sharded_sampling` against the rest of the config."""\n'
                "        is_sm75 = current_platform.is_device_capability(75)\n"
                "        auto_requested = False\n"
                "        if self.parallel_config.enable_batch_sharded_sampling is None:\n"
                "            if is_sm75:\n"
                "                from vllm.sm75_config import get_sm75_config\n\n"
                "                if (\n"
                "                    get_sm75_config().batch_sharded_sampling\n"
                "                    and self.parallel_config.tensor_parallel_size > 1\n"
                "                    and not self.cache_config.enable_extensible_kv_cache\n"
                "                ):\n"
                "                    auto_requested = True\n"
                "                    self.parallel_config.enable_batch_sharded_sampling = True\n"
                "            if not auto_requested:\n"
                "                self.parallel_config.enable_batch_sharded_sampling = False\n"
                "                return\n"
                "        elif not self.parallel_config.enable_batch_sharded_sampling:\n"
                "            self.parallel_config.enable_batch_sharded_sampling = False\n"
                "            return\n\n"
                "        blockers: list[str] = []\n"
                "        tp_size = self.parallel_config.tensor_parallel_size\n\n"
                "        if tp_size <= 1:\n"
                '            blockers.append("tensor_parallel_size is 1, so there is nothing to shard")\n'
                "        elif not is_sm75 and self.scheduler_config.max_num_seqs < tp_size:\n"
                "            # On PCIe SM75 even max_num_seqs=1 cuts lm_head traffic by 75%.\n"
                "            blockers.append(\n"
                '                f"max_num_seqs ({self.scheduler_config.max_num_seqs}) is below "\n'
                '                f"tensor_parallel_size ({tp_size})"\n'
                "            )",
            ),
            (
                "        if blockers:\n"
                "            raise ValueError(\n"
                '                "Batch-sharded sampling was explicitly enabled via "\n'
                '                "the --enable-batch-sharded-sampling flag, but is not supported "\n'
                '                "in this configuration for the following reason(s): "\n'
                '                f"{\'; \'.join(blockers)}."\n'
                "            )",
                "        if blockers:\n"
                "            if auto_requested:\n"
                "                self.parallel_config.enable_batch_sharded_sampling = False\n"
                "                return\n"
                "            raise ValueError(\n"
                '                "Batch-sharded sampling was explicitly enabled via "\n'
                '                "the --enable-batch-sharded-sampling flag, but is not supported "\n'
                '                "in this configuration for the following reason(s): "\n'
                '                f"{\'; \'.join(blockers)}."\n'
                "            )",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Beta6 Module 3: Unified Humming FP8 W8A16 Dense GEMM on SM75
    # Controlled by VLLM_SM75_PROFILE / VLLM_SM75_HUMMING_FP8_DENSE.
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/model_executor/kernels/linear/scaled_mm/humming.py",
        [
            (
                "        # Use Marlin for FP8 weight-only layers on Turing (SM75).\n"
                "        if not current_platform.has_device_capability(80):\n"
                '            return False, "Humming FP8 W8A16 requires SM80+"',
                "        cc = compute_capability\n"
                "        if cc is None:\n"
                "            dc = current_platform.get_device_capability()\n"
                "            cc = dc.to_int() if dc is not None else 0\n"
                "        if cc < 75:\n"
                '            return False, "Humming FP8 W8A16 requires SM75+"\n'
                "        if cc < 80:\n"
                "            from vllm.sm75_config import get_sm75_config\n\n"
                "            if not get_sm75_config().humming_fp8_dense:\n"
                '                return False, "Humming FP8 W8A16 disabled on SM75 by SM75Config"',
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Beta6 Module 4: MoE Top-K Norm Calibration (Watch Your Norms Eq. 4)
    # 1) Preserve original k_train before/independent of hf_overrides (supports text_config).
    # 2) Zero-sync, CUDA-graph-safe single-TopK token_alpha scaling in fused_topk_router.py.
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/transformers_utils/config.py",
        [
            (
                "    # Architecture mapping for models without explicit architectures field\n"
                "    if not config.architectures:",
                "    # Preserve pre-override num_experts_per_tok (including VLM text_config)\n"
                "    # for zero-training MoE top-k norm calibration (token_alpha).\n"
                "    _orig_k_train = None\n"
                "    if isinstance(config_dict, dict):\n"
                '        _tc_dict = config_dict.get("text_config")\n'
                "        for _src in (_tc_dict, config_dict):\n"
                "            if isinstance(_src, dict):\n"
                '                for _field in ("num_experts_per_tok", "num_experts_per_token"):\n'
                "                    if _src.get(_field) is not None:\n"
                "                        _orig_k_train = int(_src[_field])\n"
                "                        break\n"
                "            if _orig_k_train is not None:\n"
                "                break\n"
                "    if _orig_k_train is not None:\n"
                '        setattr(config, "_vllm_orig_num_experts_per_tok", _orig_k_train)\n'
                '        _tc_obj = getattr(config, "text_config", None)\n'
                "        if _tc_obj is not None:\n"
                '            setattr(_tc_obj, "_vllm_orig_num_experts_per_tok", _orig_k_train)\n\n'
                "    # Architecture mapping for models without explicit architectures field\n"
                "    if not config.architectures:",
            ),
        ],
    )

    patch_file(
        site / "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py",
        [
            (
                "def fused_topk(\n"
                "    hidden_states: torch.Tensor,\n"
                "    gating_output: torch.Tensor,\n"
                "    topk: int,\n"
                "    renormalize: bool,\n"
                "    indices_type: torch.dtype | None = None,\n"
                '    scoring_func: str = "softmax",\n'
                ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:",
                "def apply_topk_norm_calibration_(\n"
                "    topk_weights: torch.Tensor,\n"
                "    router_logits: torch.Tensor,\n"
                "    top_k: int,\n"
                "    k_train: int,\n"
                "    renormalize: bool,\n"
                '    scoring_func: str = "softmax",\n'
                "    alpha_max: float = 0.0,\n"
                ") -> torch.Tensor:\n"
                '    """Watch Your Norms Eq. 4 (token_alpha): single-TopK, zero CPU sync, CUDA-graph safe."""\n'
                "    if k_train <= 0 or top_k == k_train:\n"
                "        return topk_weights\n"
                '    if not renormalize or scoring_func != "softmax":\n'
                "        return topk_weights\n"
                "    k_max = max(top_k, k_train)\n"
                "    if k_max > router_logits.shape[-1]:\n"
                "        return topk_weights\n"
                "    top_vals = router_logits.float().topk(k_max, dim=-1, sorted=True).values\n"
                "    exp_vals = (top_vals - top_vals[:, :1]).exp()\n"
                "    mass_r = exp_vals[:, :top_k].sum(dim=-1, keepdim=True)\n"
                "    mass_train = exp_vals[:, :k_train].sum(dim=-1, keepdim=True)\n"
                "    alpha = mass_r / mass_train.clamp_min(1e-8)\n"
                "    if alpha_max > 0.0:\n"
                "        alpha = alpha.clamp_max(alpha_max)\n"
                "    topk_weights[:, :top_k].mul_(alpha.to(topk_weights.dtype))\n"
                "    return topk_weights\n\n\n"
                "def _resolve_moe_topk_calibration(top_k: int) -> tuple[str, int, float]:\n"
                "    from vllm.sm75_config import get_sm75_config\n\n"
                "    cfg = get_sm75_config()\n"
                '    if cfg.moe_topk_calibration != "token_alpha":\n'
                '        return "none", 0, 0.0\n'
                "    k_train = cfg.moe_k_train\n"
                "    if k_train <= 0:\n"
                "        from vllm.config import get_current_vllm_config_or_none\n\n"
                "        vcfg = get_current_vllm_config_or_none()\n"
                "        if vcfg is not None:\n"
                "            for _obj in (vcfg.model_config.hf_text_config, vcfg.model_config.hf_config):\n"
                "                _v = getattr(_obj, \"_vllm_orig_num_experts_per_tok\", None)\n"
                "                if _v is not None:\n"
                "                    k_train = int(_v)\n"
                "                    break\n"
                "    if k_train <= 0 or k_train == top_k:\n"
                '        return "none", k_train, 0.0\n'
                '    return "token_alpha", k_train, cfg.moe_alpha_max\n\n\n'
                "def fused_topk(\n"
                "    hidden_states: torch.Tensor,\n"
                "    gating_output: torch.Tensor,\n"
                "    topk: int,\n"
                "    renormalize: bool,\n"
                "    indices_type: torch.dtype | None = None,\n"
                '    scoring_func: str = "softmax",\n'
                "    *, \n"
                '    topk_calib_mode: str | None = None,\n'
                "    topk_calib_k_train: int = 0,\n"
                "    topk_calib_alpha_max: float = 0.0,\n"
                ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:",
            ),
            (
                "    if M > 0:\n"
                "        topk_weights, topk_ids = topk_func(\n"
                "            topk_weights, topk_ids, token_expert_indices, gating_output, renormalize\n"
                "        )\n"
                "    return topk_weights, topk_ids, token_expert_indices",
                "    if M > 0:\n"
                "        if topk_calib_mode is None:\n"
                "            topk_calib_mode, topk_calib_k_train, topk_calib_alpha_max = (\n"
                "                _resolve_moe_topk_calibration(topk)\n"
                "            )\n"
                "        _used_sm75_fused = False\n"
                "        if (\n"
                '            topk_calib_mode == "token_alpha"\n'
                "            and renormalize\n"
                '            and scoring_func == "softmax"\n'
                "            and gating_output.is_cuda\n"
                "            and gating_output.shape[1] <= 512\n"
                "            and topk <= 32\n"
                "            and 0 < topk_calib_k_train <= 32\n"
                "            and topk_calib_k_train <= gating_output.shape[1]\n"
                "            and topk_weights.dtype == torch.float32\n"
                "            and topk_ids.dtype in (torch.int32, torch.int64)\n"
                "        ):\n"
                "            try:\n"
                "                from . import sm75_topk_softmax as _sm75_ts\n\n"
                "                _sm75_ts.fused_topk_softmax_token_alpha(\n"
                "                    topk_weights,\n"
                "                    topk_ids,\n"
                "                    gating_output.contiguous(),\n"
                "                    topk_calib_k_train,\n"
                "                    topk_calib_alpha_max,\n"
                "                )\n"
                "                _used_sm75_fused = True\n"
                "            except ImportError:\n"
                "                _used_sm75_fused = False\n"
                "        if not _used_sm75_fused:\n"
                "            topk_weights, topk_ids = topk_func(\n"
                "                topk_weights, topk_ids, token_expert_indices, gating_output, renormalize\n"
                "            )\n"
                '            if topk_calib_mode == "token_alpha":\n'
                "                apply_topk_norm_calibration_(\n"
                "                    topk_weights,\n"
                "                    gating_output,\n"
                "                    topk,\n"
                "                    topk_calib_k_train,\n"
                "                    renormalize=renormalize,\n"
                "                    scoring_func=scoring_func,\n"
                "                    alpha_max=topk_calib_alpha_max,\n"
                "                )\n"
                "    return topk_weights, topk_ids, token_expert_indices",
            ),
            (
                "        self.renormalize = renormalize\n"
                "        self.scoring_func = scoring_func",
                "        self.renormalize = renormalize\n"
                "        self.scoring_func = scoring_func\n"
                "        (\n"
                "            self._sm75_calib_mode,\n"
                "            self._sm75_calib_k_train,\n"
                "            self._sm75_calib_alpha_max,\n"
                "        ) = _resolve_moe_topk_calibration(top_k)",
            ),
            (
                "        topk_weights, topk_ids, token_expert_indices = fused_topk(\n"
                "            hidden_states=hidden_states,\n"
                "            gating_output=router_logits,\n"
                "            topk=self.top_k,\n"
                "            renormalize=self.renormalize,\n"
                "            indices_type=indices_type,\n"
                "            scoring_func=self.scoring_func,\n"
                "        )",
                "        topk_weights, topk_ids, token_expert_indices = fused_topk(\n"
                "            hidden_states=hidden_states,\n"
                "            gating_output=router_logits,\n"
                "            topk=self.top_k,\n"
                "            renormalize=self.renormalize,\n"
                "            indices_type=indices_type,\n"
                "            scoring_func=self.scoring_func,\n"
                "            topk_calib_mode=self._sm75_calib_mode,\n"
                "            topk_calib_k_train=self._sm75_calib_k_train,\n"
                "            topk_calib_alpha_max=self._sm75_calib_alpha_max,\n"
                "        )",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Beta7: Relax sm75_kv_report.check_views for DCP2/4 & none/MTP/DFlash2
    # ------------------------------------------------------------------
    patch_file(
        site / "vllm/v1/sm75_kv_report.py",
        [
            (
                "    if sorted(peers) != [rank // 2 * 2, rank // 2 * 2 + 1]:\n"
                '        raise RuntimeError(f"Invalid DCP KV head group {peers}")',
                "    dcp = cfg.parallel_config.decode_context_parallel_size\n"
                "    expected_peers = list(range(rank // dcp * dcp, rank // dcp * dcp + dcp))\n"
                "    if sorted(peers) != expected_peers:\n"
                '        raise RuntimeError(f"Invalid DCP KV head group {peers}, expected {expected_peers}")',
            ),
            (
                '    if sum(x["kind"] == "main" for x in rows.values()) != 10:\n'
                '        raise RuntimeError("Expected all ten compressed QSA owners")\n'
                '    index = [x for x in rows.values() if x["kind"] == "indexer"]\n'
                '    draft = [x for x in rows.values() if x["kind"] == "draft"]\n'
                '    if len(index) != 20 or len(draft) != 5 or any(x["dtype"] != "torch.float16" for x in draft):\n'
                '        raise RuntimeError("Unexpected indexer or DFlash2 KV group")',
                '    main_count = sum(x["kind"] == "main" for x in rows.values())\n'
                "    if main_count < 10:\n"
                '        raise RuntimeError(f"Expected at least ten compressed QSA owners, got {main_count}")\n'
                '    index = [x for x in rows.values() if x["kind"] == "indexer"]\n'
                '    draft = [x for x in rows.values() if x["kind"] == "draft"]\n'
                '    spec_method = getattr(cfg.speculative_config, "method", None)\n'
                "    bad_draft = (\n"
                '        (spec_method == "dflash" and (len(draft) != 5 or any(x["dtype"] != "torch.float16" for x in draft)))\n'
                "        or (spec_method is None and len(draft) != 0)\n"
                "    )\n"
                "    if len(index) < 20 or bad_draft:\n"
                "        raise RuntimeError(\n"
                '            f"Unexpected indexer ({len(index)}) or draft ({len(draft)}, method={spec_method}) KV group"\n'
                "        )",
            ),
        ],
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site-dir", type=Path, default=None)
    args = p.parse_args()
    if args.site_dir is not None:
        site = args.site_dir
    else:
        import importlib.metadata as md
        site = Path(md.distribution("vllm").locate_file(""))
    apply_all(site)
    print("[OK] All v0.1.8 P0+P1+P2 patches applied successfully.")


if __name__ == "__main__":
    main()
