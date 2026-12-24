#!/usr/bin/env python3
"""v0.3.0 Wave W2 Live Tesla T10 GPU Numerical Parity & Microbenchmark Suite
for all 11 SM75 C-ABI §11r kernels in `libvllm_sm75_aot.so`.

Covers all 11 §11r C-ABI symbols (Contract C-V030-W2):
  1. sm75_fused_qknorm_rope_kv_store         (#2019 fused QK-Norm + NeoX RoPE + KV quant store)
  2. sm75_gdn_wy_prep_ap_fp16                (GDN m16n8k8 GQA-shared WY prep A_bar & P)
  3. sm75_gdn_wy_recurrent_o_fp16            (GDN m16n8k8 single-pass fused WY recurrence + O)
  4. sm75_fa2_d256_paged_prefill_fp16        (FA2 D=256 BM32/BN32 paged prefill + LPT + gate)
  5. sm75_nvfp4_repack_vec4                  (NVFP4 row-major -> VEC4 0%-overhead repack)
  6. sm75_skinny_moe_nvfp4_w13_swiglu        (Skinny NVFP4 MoE M<=8 W13 + fused SwiGLU)
  7. sm75_skinny_moe_nvfp4_w2_shared_reduce  (Skinny NVFP4 MoE M<=8 W2 + shared expert reduce)
  8. sm75_transposed_tc_gemm_fp16_m2_8       (#2012 zero-SMEM transposed FP16 m16n8k8 M=1..8)
  9. sm75_transposed_tc_gemm_int8_g128_m2_8  (#2012 zero-SMEM transposed INT8 m8n8k16 M=1..8)
 10. sm75_qsa_union_page_verify_m2_8         (#2040 QSA SMEM bitmap union-page verify M=1..8)
 11. sm75_qsa_scorer_hmma_m16n8k8            (#2040 QSA HMMA m16n8k8 compressed-4 scorer)

Usage (on SM75 Tesla T10 host):
  python3 -B rt/tests/test_v030_kernels_parity.py [/work] [--so PATH] [--skip-bench] [--json-out PATH]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

SM75_OK = 0
SM75_ERR_INVALID_ARG = -1
SM75_ERR_UNSUPPORTED = -2
SM75_QSA_KV_FP16 = 0
SM75_QSA_KV_FP8 = 1
SM75_QSA_KV_NVFP4 = 2
GROUP_SIZE_INT8 = 128
PACK_K_INT8 = 16


class Sm75QsaPagedArgs(ctypes.Structure):
    """Exact mirror of `Sm75QsaPagedArgs` from `rt/csrc/include/sm75_aot.h` §3."""

    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k_cache", ctypes.c_void_p),
        ("v_cache", ctypes.c_void_p),
        ("indices", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("token_to_req", ctypes.c_void_p),
        ("partial_output", ctypes.c_void_p),
        ("partial_lse", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("output_gate", ctypes.c_void_p),
        ("lut", ctypes.c_void_p),
        ("softmax_scale", ctypes.c_float),
        ("output_scale", ctypes.c_float),
        ("stride_q_row", ctypes.c_int64),
        ("stride_q_head", ctypes.c_int64),
        ("stride_k_block", ctypes.c_int64),
        ("stride_k_page", ctypes.c_int64),
        ("stride_k_head", ctypes.c_int64),
        ("stride_v_block", ctypes.c_int64),
        ("stride_v_page", ctypes.c_int64),
        ("stride_v_head", ctypes.c_int64),
        ("stride_indices_row", ctypes.c_int64),
        ("stride_table_req", ctypes.c_int64),
        ("stride_out_row", ctypes.c_int64),
        ("stride_out_head", ctypes.c_int64),
        ("stride_gate_row", ctypes.c_int64),
        ("stride_gate_head", ctypes.c_int64),
        ("rows", ctypes.c_int32),
        ("num_blocks", ctypes.c_int32),
        ("num_requests", ctypes.c_int32),
        ("sel_width", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("table_width", ctypes.c_int32),
        ("kv_heads", ctypes.c_int32),
        ("heads", ctypes.c_int32),
        ("num_splits", ctypes.c_int32),
        ("kv_format", ctypes.c_int32),
        ("return_lse", ctypes.c_int32),
    ]


class Sm75QsaMergeSplitkArgs(ctypes.Structure):
    """Exact mirror of `Sm75QsaMergeSplitkArgs` from `rt/csrc/include/sm75_aot.h` §3."""

    _fields_ = [
        ("partial_output", ctypes.c_void_p),
        ("partial_lse", ctypes.c_void_p),
        ("output_gate", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("out_lse", ctypes.c_void_p),
        ("stride_out_row", ctypes.c_int64),
        ("stride_out_head", ctypes.c_int64),
        ("stride_gate_row", ctypes.c_int64),
        ("stride_gate_head", ctypes.c_int64),
        ("rows", ctypes.c_int32),
        ("heads", ctypes.c_int32),
        ("num_splits", ctypes.c_int32),
        ("return_lse", ctypes.c_int32),
    ]


class Sm75FlashAttnArgs(ctypes.Structure):
    """Exact mirror of `Sm75FlashAttnArgs` from `rt/csrc/include/sm75_aot.h` §7."""

    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("cu_seqlens_q", ctypes.c_void_p),
        ("cu_seqlens_kv", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("seq_lens_kv", ctypes.c_void_p),
        ("kv_lut", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p),
        ("workspace_bytes", ctypes.c_size_t),
        ("batch_size", ctypes.c_int32),
        ("num_qo_tokens", ctypes.c_int32),
        ("num_kv_tokens", ctypes.c_int32),
        ("num_qo_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("max_blocks_per_seq", ctypes.c_int32),
        ("window_left", ctypes.c_int32),
        ("kv_dtype", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("softmax_scale", ctypes.c_float),
    ]


def bind_signatures(lib: ctypes.CDLL) -> None:
    """Bind all 11 §11r symbols plus legacy baseline symbols 1:1 with `sm75_aot.h`."""
    # §0 ABI handshake
    lib.sm75_aot_abi_version.argtypes = []
    lib.sm75_aot_abi_version.restype = ctypes.c_int32

    # --- §11r: 11 new v0.3.0 Wave W2 symbols ---

    # 1. sm75_fused_qknorm_rope_kv_store (22 args)
    lib.sm75_fused_qknorm_rope_kv_store.argtypes = [
        ctypes.c_void_p,  # q_inout
        ctypes.c_void_p,  # k_in
        ctypes.c_void_p,  # v_in
        ctypes.c_void_p,  # q_norm_weight
        ctypes.c_void_p,  # k_norm_weight
        ctypes.c_void_p,  # positions (const int32_t*)
        ctypes.c_void_p,  # slot_mapping (const int64_t*)
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_int32,   # num_tokens
        ctypes.c_int32,   # num_q_heads
        ctypes.c_int32,   # num_kv_heads
        ctypes.c_int32,   # head_dim
        ctypes.c_int32,   # rotary_dim
        ctypes.c_int32,   # page_size
        ctypes.c_int32,   # kv_format
        ctypes.c_int32,   # add_unit_offset
        ctypes.c_float,   # rms_eps
        ctypes.c_float,   # rope_theta
        ctypes.c_float,   # k_scale
        ctypes.c_float,   # v_scale
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_fused_qknorm_rope_kv_store.restype = ctypes.c_int32

    # 2. sm75_gdn_wy_prep_ap_fp16 (15 args)
    lib.sm75_gdn_wy_prep_ap_fp16.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k
        ctypes.c_void_p,  # beta
        ctypes.c_void_p,  # g_in
        ctypes.c_void_p,  # g_cumsum_out
        ctypes.c_void_p,  # a_bar_out
        ctypes.c_void_p,  # p_out
        ctypes.c_void_p,  # cu_seqlens
        ctypes.c_void_p,  # chunk_indices
        ctypes.c_int32,   # total_tokens
        ctypes.c_int32,   # num_seqs
        ctypes.c_int32,   # nt_total
        ctypes.c_int32,   # H
        ctypes.c_int32,   # Hg
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_gdn_wy_prep_ap_fp16.restype = ctypes.c_int32

    # 3. sm75_gdn_wy_recurrent_o_fp16 (22 args)
    lib.sm75_gdn_wy_recurrent_o_fp16.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k
        ctypes.c_void_p,  # v
        ctypes.c_void_p,  # a_bar
        ctypes.c_void_p,  # p_mat
        ctypes.c_void_p,  # g_cumsum
        ctypes.c_void_p,  # h_state_in
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # h_state_out
        ctypes.c_void_p,  # cu_seqlens
        ctypes.c_void_p,  # state_indices
        ctypes.c_void_p,  # ckpt_state
        ctypes.c_void_p,  # ckpt_offsets
        ctypes.c_int64,   # state_stride_seq
        ctypes.c_float,   # scale
        ctypes.c_int32,   # total_tokens
        ctypes.c_int32,   # num_seqs
        ctypes.c_int32,   # H
        ctypes.c_int32,   # Hg
        ctypes.c_int32,   # V
        ctypes.c_int32,   # bv_hint
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_gdn_wy_recurrent_o_fp16.restype = ctypes.c_int32

    # 4. sm75_fa2_d256_paged_prefill_fp16 (26 args)
    lib.sm75_fa2_d256_paged_prefill_fp16.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # cu_seqlens_q
        ctypes.c_void_p,  # block_table
        ctypes.c_void_p,  # seq_lens_kv
        ctypes.c_void_p,  # kv_lut
        ctypes.c_void_p,  # gate_opt
        ctypes.c_void_p,  # output
        ctypes.c_void_p,  # lse_opt
        ctypes.c_void_p,  # workspace
        ctypes.c_size_t,  # workspace_bytes
        ctypes.c_int32,   # batch_size
        ctypes.c_int32,   # num_qo_tokens
        ctypes.c_int32,   # num_qo_heads
        ctypes.c_int32,   # num_kv_heads
        ctypes.c_int32,   # page_size
        ctypes.c_int32,   # max_blocks_per_seq
        ctypes.c_int32,   # window_left
        ctypes.c_int32,   # kv_dtype
        ctypes.c_int32,   # causal
        ctypes.c_int32,   # lse_is_base_e
        ctypes.c_int32,   # output_is_fp32
        ctypes.c_float,   # softmax_scale
        ctypes.c_float,   # output_scale
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_fa2_d256_paged_prefill_fp16.restype = ctypes.c_int32

    # 5. sm75_nvfp4_repack_vec4 (9 args)
    lib.sm75_nvfp4_repack_vec4.argtypes = [
        ctypes.c_void_p,  # src_qweight
        ctypes.c_void_p,  # src_scale
        ctypes.c_void_p,  # dst_qweight_vec4
        ctypes.c_void_p,  # dst_scale_vec4
        ctypes.c_int32,   # num_experts
        ctypes.c_int32,   # N
        ctypes.c_int32,   # K
        ctypes.c_int32,   # interleave_gate_up
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_nvfp4_repack_vec4.restype = ctypes.c_int32

    # 6. sm75_skinny_moe_nvfp4_w13_swiglu (16 args)
    lib.sm75_skinny_moe_nvfp4_w13_swiglu.argtypes = [
        ctypes.c_void_p,  # a_fp16
        ctypes.c_void_p,  # w13_vec4
        ctypes.c_void_p,  # w13_scale_vec4
        ctypes.c_void_p,  # w13_scale2
        ctypes.c_void_p,  # sorted_ids
        ctypes.c_void_p,  # expert_ids
        ctypes.c_void_p,  # num_tokens_padded
        ctypes.c_void_p,  # compact_src_tokens
        ctypes.c_void_p,  # out_act_fp16
        ctypes.c_int32,   # max_blocks
        ctypes.c_int32,   # block_size
        ctypes.c_int32,   # compact_cap
        ctypes.c_int32,   # num_local_experts
        ctypes.c_int32,   # inter_size
        ctypes.c_int32,   # hidden_size
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_skinny_moe_nvfp4_w13_swiglu.restype = ctypes.c_int32

    # 7. sm75_skinny_moe_nvfp4_w2_shared_reduce (21 args)
    lib.sm75_skinny_moe_nvfp4_w2_shared_reduce.argtypes = [
        ctypes.c_void_p,  # act_fp16
        ctypes.c_void_p,  # w2_vec4
        ctypes.c_void_p,  # w2_scale_vec4
        ctypes.c_void_p,  # w2_scale2
        ctypes.c_void_p,  # sorted_ids
        ctypes.c_void_p,  # expert_ids
        ctypes.c_void_p,  # num_tokens_padded
        ctypes.c_void_p,  # compact_src_tokens
        ctypes.c_void_p,  # compact_weights
        ctypes.c_void_p,  # shared_out_fp16
        ctypes.c_void_p,  # shared_gate_logit
        ctypes.c_void_p,  # out_hidden_fp16
        ctypes.c_int32,   # num_tokens
        ctypes.c_int32,   # top_k
        ctypes.c_int32,   # max_blocks
        ctypes.c_int32,   # block_size
        ctypes.c_int32,   # compact_cap
        ctypes.c_int32,   # num_local_experts
        ctypes.c_int32,   # hidden_size
        ctypes.c_int32,   # inter_size
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_skinny_moe_nvfp4_w2_shared_reduce.restype = ctypes.c_int32

    # 8. sm75_transposed_tc_gemm_fp16_m2_8 (7 args)
    lib.sm75_transposed_tc_gemm_fp16_m2_8.argtypes = [
        ctypes.c_void_p,  # a_fp16
        ctypes.c_void_p,  # b_fp16_rowmajor
        ctypes.c_void_p,  # c_fp16
        ctypes.c_int32,   # M
        ctypes.c_int32,   # N
        ctypes.c_int32,   # K
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_transposed_tc_gemm_fp16_m2_8.restype = ctypes.c_int32

    # 9. sm75_transposed_tc_gemm_int8_g128_m2_8 (10 args)
    lib.sm75_transposed_tc_gemm_int8_g128_m2_8.argtypes = [
        ctypes.c_void_p,  # a_int8
        ctypes.c_void_p,  # a_scale
        ctypes.c_void_p,  # b_flat
        ctypes.c_void_p,  # b_scale
        ctypes.c_void_p,  # c_fp16
        ctypes.c_int32,   # M
        ctypes.c_int32,   # N
        ctypes.c_int32,   # K
        ctypes.c_int32,   # bs_is_humming_layout
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_transposed_tc_gemm_int8_g128_m2_8.restype = ctypes.c_int32

    # 10. sm75_qsa_union_page_verify_m2_8 (3 args)
    lib.sm75_qsa_union_page_verify_m2_8.argtypes = [
        ctypes.POINTER(Sm75QsaPagedArgs),
        ctypes.c_int32,   # group_query_len
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_qsa_union_page_verify_m2_8.restype = ctypes.c_int32

    # 11. sm75_qsa_scorer_hmma_m16n8k8 (17 args)
    lib.sm75_qsa_scorer_hmma_m16n8k8.argtypes = [
        ctypes.c_void_p,  # q_idx
        ctypes.c_void_p,  # compressed_k_cache
        ctypes.c_void_p,  # comp_block_table
        ctypes.c_void_p,  # token_to_req
        ctypes.c_void_p,  # visible_blocks
        ctypes.c_void_p,  # index_weights
        ctypes.c_void_p,  # scores_out
        ctypes.c_int32,   # num_tokens
        ctypes.c_int32,   # num_reqs
        ctypes.c_int32,   # decode_query_len
        ctypes.c_int32,   # idx_heads
        ctypes.c_int32,   # idx_dim
        ctypes.c_int32,   # page_size
        ctypes.c_int32,   # comp_table_width
        ctypes.c_int32,   # max_comp_blocks
        ctypes.c_float,   # scale
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_qsa_scorer_hmma_m16n8k8.restype = ctypes.c_int32

    # --- Legacy baseline / helper symbols for cross-checks & speedup benchmarks ---
    lib.sm75_qk_rmsnorm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_qk_rmsnorm_fp16.restype = ctypes.c_int32

    lib.sm75_qsa_neox_partial_rope_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_qsa_neox_partial_rope_fp16.restype = ctypes.c_int32

    lib.sm75_qsa_kv_quant_store.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_qsa_kv_quant_store.restype = ctypes.c_int32

    lib.sm75_gdn_chunk_local_cumsum_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_gdn_chunk_local_cumsum_fp32.restype = ctypes.c_int32

    lib.gdn_wu_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.gdn_wu_fp16.restype = ctypes.c_int

    lib.gdn_h_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.gdn_h_fp16.restype = ctypes.c_int

    lib.gdn_o_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.gdn_o_fp16.restype = ctypes.c_int

    lib.sm75_flash_attn_forward.argtypes = [ctypes.POINTER(Sm75FlashAttnArgs), ctypes.c_void_p]
    lib.sm75_flash_attn_forward.restype = ctypes.c_int32

    lib.sm75_moe_align_ep_compact.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_moe_align_ep_compact.restype = ctypes.c_int32

    lib.sm75_fp16_gemv_nt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_fp16_gemv_nt.restype = ctypes.c_int32

    lib.sm75_int8_repack_flat_weight.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_int8_repack_flat_weight.restype = ctypes.c_int32

    lib.sm75_int8_gemv_w8a8_group128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_int8_gemv_w8a8_group128.restype = ctypes.c_int32

    lib.sm75_qsa_paged_wmma.argtypes = [ctypes.POINTER(Sm75QsaPagedArgs), ctypes.c_void_p]
    lib.sm75_qsa_paged_wmma.restype = ctypes.c_int32

    lib.sm75_qsa_merge_splitk.argtypes = [ctypes.POINTER(Sm75QsaMergeSplitkArgs), ctypes.c_void_p]
    lib.sm75_qsa_merge_splitk.restype = ctypes.c_int32

    lib.sm75_qsa_mqa_paged_decode_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_qsa_mqa_paged_decode_fp16.restype = ctypes.c_int32


def compute_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    g = got.detach().double().reshape(-1)
    r = ref.detach().double().reshape(-1)
    assert torch.isfinite(g).all(), "non-finite values in kernel output"
    assert torch.isfinite(r).all(), "non-finite values in reference output"
    err = g - r
    sig_pow = float(torch.sum(r * r).item())
    noise_pow = float(torch.sum(err * err).item())
    sqnr = float("inf") if (sig_pow == 0.0 or noise_pow == 0.0) else (10.0 * math.log10(sig_pow / noise_pow))
    denom = float(torch.norm(g).item() * torch.norm(r).item())
    if denom == 0.0:
        cos = 1.0 if torch.equal(g, r) else 0.0
    else:
        cos = float(torch.dot(g, r).item() / denom)
    max_abs = float(err.abs().max().item()) if err.numel() > 0 else 0.0
    return {"cos": cos, "sqnr_db": sqnr, "max_abs_err": max_abs}


def assert_parity(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    min_cos: float = 0.9999,
    min_sqnr: float | None = None,
) -> dict[str, float]:
    m = compute_metrics(got, ref)
    assert m["cos"] >= min_cos, f"{name}: cosine {m['cos']:.6f} < {min_cos} ({m})"
    if min_sqnr is not None:
        assert m["sqnr_db"] >= min_sqnr, f"{name}: SQNR {m['sqnr_db']:.2f} dB < {min_sqnr} dB ({m})"
    return m


def bench_event_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / float(iters)


def build_fp8_e4m3fn_lut_f64(device: torch.device) -> torch.Tensor:
    """Exact OCP FP8 E4M3fn byte -> FP64 table (NaN 0x7F/0xFF -> 0.0)."""
    vals = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            v = sign * (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            v = 0.0
        else:
            v = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return torch.tensor(vals, device=device, dtype=torch.float64)


def build_fp8_e4m3fn_lut_f16(device: torch.device) -> torch.Tensor:
    return build_fp8_e4m3fn_lut_f64(device).to(torch.float16).contiguous()


def build_e2m1_lut_f64(device: torch.device) -> torch.Tensor:
    vals = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    return torch.tensor(vals, device=device, dtype=torch.float64)


def decode_nvfp4_kv_rows_f64(
    cache_u8: torch.Tensor, head_dim: int, fp8_lut_f64: torch.Tensor, e2m1_lut_f64: torch.Tensor
) -> torch.Tensor:
    """Decode `[..., head_dim/2 + head_dim/16]` uint8 NVFP4 KV cache into FP64 `[..., head_dim]`."""
    prefix = cache_u8.shape[:-1]
    nib_bytes = head_dim // 2
    nibs = cache_u8[..., :nib_bytes]
    scales_u8 = cache_u8[..., nib_bytes:]
    lo = (nibs & 0x0F).long()
    hi = ((nibs >> 4) & 0x0F).long()
    stacked = torch.stack([e2m1_lut_f64[lo], e2m1_lut_f64[hi]], dim=-1).reshape(*prefix, head_dim // 16, 16)
    scales = fp8_lut_f64[scales_u8.long()].unsqueeze(-1)
    return (stacked * scales).reshape(*prefix, head_dim)


def quantize_g128_ref(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x_f32.shape
    k = orig_shape[-1]
    assert k % GROUP_SIZE_INT8 == 0
    xg = x_f32.reshape(*orig_shape[:-1], k // GROUP_SIZE_INT8, GROUP_SIZE_INT8)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
    q = torch.where(
        amax > 0.0,
        torch.round(xg / scale).clamp(-127.0, 127.0),
        torch.zeros_like(xg),
    ).to(torch.int8)
    return q.reshape(orig_shape).contiguous(), scale.squeeze(-1).to(torch.float32).contiguous()


def dequant_g128_f64(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    shape = q.shape
    k = shape[-1]
    qg = q.double().reshape(*shape[:-1], k // GROUP_SIZE_INT8, GROUP_SIZE_INT8)
    return (qg * s.double().unsqueeze(-1)).reshape(shape)


def permute_bs_humming(bs_kn: torch.Tensor) -> torch.Tensor:
    _, n = bs_kn.shape
    assert n % 64 == 0
    idx = torch.arange(n, device=bs_kn.device, dtype=torch.long)
    perm = (idx & ~63) | ((idx & 7) << 3) | ((idx >> 3) & 7)
    out = torch.empty_like(bs_kn)
    out[:, perm] = bs_kn
    return out.contiguous()


# =========================================================================
# Suite 1: sm75_fused_qknorm_rope_kv_store
# =========================================================================
def _ref_rmsnorm_neox_rope_f64(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    positions: torch.Tensor,
    rotary_dim: int,
    rope_theta: float,
    rms_eps: float,
    add_unit_offset: int,
) -> torch.Tensor:
    y = x.double()
    if norm_w is not None:
        rrms = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + float(rms_eps))
        off = 1.0 if add_unit_offset != 0 else 0.0
        y = y * rrms * (off + norm_w.double())
    if rotary_dim > 0:
        half_r = rotary_dim // 2
        idx = torch.arange(half_r, device=x.device, dtype=torch.float64)
        inv_freq = float(rope_theta) ** (-2.0 * idx / float(rotary_dim))
        ang = positions.double().unsqueeze(-1) * inv_freq.unsqueeze(0)
        cos = torch.cos(ang).unsqueeze(1)
        sin = torch.sin(ang).unsqueeze(1)
        x0 = y[..., :half_r]
        x1 = y[..., half_r:rotary_dim]
        y = torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin, y[..., rotary_dim:]], dim=-1)
    return y


def test_fused_qknorm_rope_kv_store(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict[str, Any]:
    dev = torch.device("cuda")
    fp8_lut_f64 = build_fp8_e4m3fn_lut_f64(dev)
    e2m1_lut_f64 = build_e2m1_lut_f64(dev)
    results: dict[str, Any] = {}

    # Cover D=256 (fast uint4) across FP16/FP8/NVFP4, D=128 (fast uint2), and D=192 (general).
    cases = [
        ("d256_fp16_gemma", 256, 64, SM75_QSA_KV_FP16, 1, 1.0, 1.0),
        ("d256_fp8_scaled", 256, 64, SM75_QSA_KV_FP8, 1, 0.5, 0.25),
        ("d256_nvfp4_plain", 256, 64, SM75_QSA_KV_NVFP4, 0, 1.0, 1.0),
        ("d128_nvfp4_fast", 128, 64, SM75_QSA_KV_NVFP4, 1, 1.0, 1.0),
        ("d192_fp16_general", 192, 64, SM75_QSA_KV_FP16, 1, 1.0, 1.0),
    ]
    for idx_c, (cname, D, rot_dim, kv_fmt, add_unit, k_sc, v_sc) in enumerate(cases):
        torch.manual_seed(100 + idx_c)
        T, Hq, Hkv, page_size, num_blocks = 12, 16, 2, 16, 4
        rms_eps, rope_theta = 1e-6, 10_000_000.0
        q_orig = (torch.randn(T, Hq, D, device=dev, dtype=torch.float16) * 0.4).contiguous()
        k_orig = (torch.randn(T, Hkv, D, device=dev, dtype=torch.float16) * 0.4).contiguous()
        v_orig = (torch.randn(T, Hkv, D, device=dev, dtype=torch.float16) * 0.4).contiguous()
        qw = (torch.randn(D, device=dev, dtype=torch.float16) * 0.2).contiguous()
        kw = (torch.randn(D, device=dev, dtype=torch.float16) * 0.2).contiguous()
        positions = torch.tensor([0, 7, 63, 512, 4096, 131071, 262144, 1, 2, 3, 4, 5], device=dev, dtype=torch.int32)
        slots = torch.tensor([0, 17, 35, 62, 5, 19, -1, 44, 12, 28, 51, 3], device=dev, dtype=torch.int64)

        def alloc_kv_cache() -> tuple[torch.Tensor, torch.Tensor]:
            if kv_fmt == SM75_QSA_KV_FP16:
                return (
                    torch.full((num_blocks, page_size, Hkv, D), -9.0, device=dev, dtype=torch.float16),
                    torch.full((num_blocks, page_size, Hkv, D), -9.0, device=dev, dtype=torch.float16),
                )
            row_b = D if kv_fmt == SM75_QSA_KV_FP8 else (D // 2 + D // 16)
            return (
                torch.full((num_blocks, page_size, Hkv, row_b), 0xAA, device=dev, dtype=torch.uint8),
                torch.full((num_blocks, page_size, Hkv, row_b), 0xAA, device=dev, dtype=torch.uint8),
            )

        q_fused = q_orig.clone()
        kc_fused, vc_fused = alloc_kv_cache()
        rc = lib.sm75_fused_qknorm_rope_kv_store(
            q_fused.data_ptr(), k_orig.data_ptr(), v_orig.data_ptr(),
            qw.data_ptr(), kw.data_ptr(), positions.data_ptr(), slots.data_ptr(),
            kc_fused.data_ptr(), vc_fused.data_ptr(),
            T, Hq, Hkv, D, rot_dim, page_size, kv_fmt, add_unit,
            rms_eps, rope_theta, k_sc, v_sc, ctypes.c_void_p(stream),
        )
        assert rc == SM75_OK, f"{cname}: rc={rc}"

        # Legacy 4-kernel baseline: q_norm + k_norm + neox_rope + kv_quant_store
        q_leg = q_orig.clone()
        k_leg = k_orig.clone()
        kc_leg, vc_leg = alloc_kv_cache()
        assert lib.sm75_qk_rmsnorm_fp16(q_leg.data_ptr(), qw.data_ptr(), T, Hq, D, rms_eps, add_unit, ctypes.c_void_p(stream)) == SM75_OK
        assert lib.sm75_qk_rmsnorm_fp16(k_leg.data_ptr(), kw.data_ptr(), T, Hkv, D, rms_eps, add_unit, ctypes.c_void_p(stream)) == SM75_OK
        assert lib.sm75_qsa_neox_partial_rope_fp16(
            q_leg.data_ptr(), k_leg.data_ptr(), positions.data_ptr(),
            T, Hq, Hkv, D, rot_dim, rope_theta, ctypes.c_void_p(stream),
        ) == SM75_OK
        assert lib.sm75_qsa_kv_quant_store(
            k_leg.data_ptr(), v_orig.data_ptr(), slots.data_ptr(),
            kc_leg.data_ptr(), vc_leg.data_ptr(),
            T, Hkv, D, page_size, kv_fmt, k_sc, v_sc, ctypes.c_void_p(stream),
        ) == SM75_OK
        torch.cuda.synchronize()

        q_ref = _ref_rmsnorm_neox_rope_f64(q_orig, qw, positions, rot_dim, rope_theta, rms_eps, add_unit)
        k_ref = _ref_rmsnorm_neox_rope_f64(k_orig, kw, positions, rot_dim, rope_theta, rms_eps, add_unit)
        mq = assert_parity(f"fused_qknorm.{cname}.q", q_fused, q_ref, min_cos=0.9999)

        valid_idx = [i for i, s in enumerate(slots.tolist()) if s >= 0]
        valid_slots = [int(slots[i].item()) for i in valid_idx]
        if kv_fmt == SM75_QSA_KV_FP16:
            k_got = torch.stack([kc_fused[s // page_size, s % page_size] for s in valid_slots], dim=0)
            v_got = torch.stack([vc_fused[s // page_size, s % page_size] for s in valid_slots], dim=0)
            mk = assert_parity(f"fused_qknorm.{cname}.k_fp16", k_got, k_ref[valid_idx], min_cos=0.9999)
            mv = assert_parity(f"fused_qknorm.{cname}.v_fp16", v_got, v_orig[valid_idx], min_cos=0.9999)
        elif kv_fmt == SM75_QSA_KV_FP8:
            k_got_f64 = torch.stack([fp8_lut_f64[kc_fused[s // page_size, s % page_size].long()] * k_sc for s in valid_slots], dim=0)
            v_got_f64 = torch.stack([fp8_lut_f64[vc_fused[s // page_size, s % page_size].long()] * v_sc for s in valid_slots], dim=0)
            k_leg_f64 = torch.stack([fp8_lut_f64[kc_leg[s // page_size, s % page_size].long()] * k_sc for s in valid_slots], dim=0)
            v_leg_f64 = torch.stack([fp8_lut_f64[vc_leg[s // page_size, s % page_size].long()] * v_sc for s in valid_slots], dim=0)
            mk = assert_parity(f"fused_qknorm.{cname}.k_vs_legacy", k_got_f64, k_leg_f64, min_cos=0.9999)
            mv = assert_parity(f"fused_qknorm.{cname}.v_vs_legacy", v_got_f64, v_leg_f64, min_cos=0.9999)
            assert compute_metrics(k_got_f64, k_ref[valid_idx])["cos"] >= 0.998
        else:
            k_got_f64 = decode_nvfp4_kv_rows_f64(
                torch.stack([kc_fused[s // page_size, s % page_size] for s in valid_slots], dim=0),
                D, fp8_lut_f64, e2m1_lut_f64,
            ) * k_sc
            v_got_f64 = decode_nvfp4_kv_rows_f64(
                torch.stack([vc_fused[s // page_size, s % page_size] for s in valid_slots], dim=0),
                D, fp8_lut_f64, e2m1_lut_f64,
            ) * v_sc
            k_leg_f64 = decode_nvfp4_kv_rows_f64(
                torch.stack([kc_leg[s // page_size, s % page_size] for s in valid_slots], dim=0),
                D, fp8_lut_f64, e2m1_lut_f64,
            ) * k_sc
            v_leg_f64 = decode_nvfp4_kv_rows_f64(
                torch.stack([vc_leg[s // page_size, s % page_size] for s in valid_slots], dim=0),
                D, fp8_lut_f64, e2m1_lut_f64,
            ) * v_sc
            mk = assert_parity(f"fused_qknorm.{cname}.k_vs_legacy", k_got_f64, k_leg_f64, min_cos=0.9999)
            mv = assert_parity(f"fused_qknorm.{cname}.v_vs_legacy", v_got_f64, v_leg_f64, min_cos=0.9999)
            assert compute_metrics(k_got_f64, k_ref[valid_idx])["cos"] >= 0.99

        # Untouched slot check (slot 1 not in valid_slots -> must preserve sentinel)
        expected_sentinel = -9.0 if kv_fmt == SM75_QSA_KV_FP16 else 0xAA
        assert torch.equal(kc_fused[0, 1], kc_leg[0, 1]), f"{cname}: untouched slot mismatch"
        assert bool((kc_fused[0, 1] == expected_sentinel).all().item()), f"{cname}: sentinel overwritten"
        results[cname] = {"q_cos": mq["cos"], "k_cos": mk["cos"], "v_cos": mv["cos"]}

    if not skip_bench:
        T, Hq, Hkv, D, rot_dim, page_size = 8, 16, 2, 256, 64, 16
        q_b = torch.randn(T, Hq, D, device=dev, dtype=torch.float16).contiguous()
        k_b = torch.randn(T, Hkv, D, device=dev, dtype=torch.float16).contiguous()
        v_b = torch.randn(T, Hkv, D, device=dev, dtype=torch.float16).contiguous()
        qw = torch.randn(D, device=dev, dtype=torch.float16).contiguous()
        kw = torch.randn(D, device=dev, dtype=torch.float16).contiguous()
        pos = torch.arange(T, device=dev, dtype=torch.int32)
        slots = torch.arange(T, device=dev, dtype=torch.int64)
        kc = torch.empty(4, page_size, Hkv, 144, device=dev, dtype=torch.uint8)
        vc = torch.empty(4, page_size, Hkv, 144, device=dev, dtype=torch.uint8)

        def run_fused() -> None:
            lib.sm75_fused_qknorm_rope_kv_store(
                q_b.data_ptr(), k_b.data_ptr(), v_b.data_ptr(), qw.data_ptr(), kw.data_ptr(),
                pos.data_ptr(), slots.data_ptr(), kc.data_ptr(), vc.data_ptr(),
                T, Hq, Hkv, D, rot_dim, page_size, SM75_QSA_KV_NVFP4, 1,
                1e-6, 10_000_000.0, 1.0, 1.0, ctypes.c_void_p(stream),
            )

        def run_legacy() -> None:
            lib.sm75_qk_rmsnorm_fp16(q_b.data_ptr(), qw.data_ptr(), T, Hq, D, 1e-6, 1, ctypes.c_void_p(stream))
            lib.sm75_qk_rmsnorm_fp16(k_b.data_ptr(), kw.data_ptr(), T, Hkv, D, 1e-6, 1, ctypes.c_void_p(stream))
            lib.sm75_qsa_neox_partial_rope_fp16(q_b.data_ptr(), k_b.data_ptr(), pos.data_ptr(), T, Hq, Hkv, D, rot_dim, 10_000_000.0, ctypes.c_void_p(stream))
            lib.sm75_qsa_kv_quant_store(k_b.data_ptr(), v_b.data_ptr(), slots.data_ptr(), kc.data_ptr(), vc.data_ptr(), T, Hkv, D, page_size, SM75_QSA_KV_NVFP4, 1.0, 1.0, ctypes.c_void_p(stream))

        t_fused = bench_event_us(run_fused)
        t_legacy = bench_event_us(run_legacy)
        results["bench_m8_d256_nvfp4"] = {
            "fused_us": round(t_fused, 2),
            "legacy_4kernel_us": round(t_legacy, 2),
            "speedup": round(t_legacy / max(t_fused, 1e-6), 2),
        }
    return results


# =========================================================================
# Suite 2: sm75_gdn_wy_prep_ap_fp16 + sm75_gdn_wy_recurrent_o_fp16
# =========================================================================
def _ref_gdn_recurrent_f64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_raw: torch.Tensor,
    h_in: torch.Tensor,
    cu_seqlens: list[int],
    state_indices: list[int],
    ckpt_offsets: list[int] | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    T, H, V = v.shape
    Hg = q.shape[1]
    group = H // Hg
    ref_out = torch.zeros(T, H, V, device=v.device, dtype=torch.float64)
    ref_ht = h_in.double().clone()
    num_seqs = len(cu_seqlens) - 1
    ref_ckpt = torch.zeros(num_seqs, H, V, 128, device=v.device, dtype=torch.float64) if ckpt_offsets is not None else None
    for n in range(num_seqs):
        slot = state_indices[n]
        if slot < 0:
            continue
        bos, eos = cu_seqlens[n], cu_seqlens[n + 1]
        S = ref_ht[slot].clone()  # [H, V, 128]
        ckpt_off = ckpt_offsets[n] if ckpt_offsets is not None else -1
        for local_t in range(eos - bos):
            if ref_ckpt is not None and ckpt_off > 0 and local_t == ckpt_off:
                ref_ckpt[n] = S
            ti = bos + local_t
            qt = q[ti].double().repeat_interleave(group, dim=0)
            kt = k[ti].double().repeat_interleave(group, dim=0)
            vt = v[ti].double()
            gt = torch.exp(g_raw[ti].double())
            bt = beta[ti].double()
            kv = torch.einsum("hvk,hk->hv", S, kt)
            delta = (vt - gt.unsqueeze(-1) * kv) * bt.unsqueeze(-1)
            S = gt.unsqueeze(-1).unsqueeze(-1) * S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            ref_out[ti] = torch.einsum("hvk,hk->hv", S, qt) * float(scale)
        ref_ht[slot] = S
    return ref_out, ref_ht, ref_ckpt


def test_gdn_wy_prefill(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(202)
    results: dict[str, Any] = {}

    # 1. Varlen multi-seq parity across all BV hints (0=auto, 16, 24, 32) + state_indices + ckpt
    cu_list = [0, 192, 300]
    T, num_seqs, H, Hg, V = cu_list[-1], 2, 12, 4, 128
    max_slots = 4
    scale = 1.0 / math.sqrt(128.0)

    q = F.normalize(torch.randn(T, Hg, 128, device=dev, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()
    k = F.normalize(torch.randn(T, Hg, 128, device=dev, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()
    v = (torch.randn(T, H, V, device=dev, dtype=torch.float16) * 0.4).contiguous()
    beta = (torch.rand(T, H, device=dev, dtype=torch.float32) * 0.45 + 0.05).contiguous()
    g_raw = (-torch.rand(T, H, device=dev, dtype=torch.float32) * 0.08 - 0.01).contiguous()
    h_in = (torch.randn(max_slots, H, V, 128, device=dev, dtype=torch.float32) * 0.05).contiguous()
    cu_seqlens = torch.tensor(cu_list, device=dev, dtype=torch.int32)
    state_idx_list = [2, 0]
    state_indices = torch.tensor(state_idx_list, device=dev, dtype=torch.int32)
    ckpt_off_list = [64, 64]
    ckpt_offsets = torch.tensor(ckpt_off_list, device=dev, dtype=torch.int32)

    g_cumsum = torch.empty_like(g_raw)
    a_bar = torch.zeros(H, T, 64, device=dev, dtype=torch.float16)
    p_mat = torch.zeros(H, T, 64, device=dev, dtype=torch.float16)

    rc = lib.sm75_gdn_wy_prep_ap_fp16(
        q.data_ptr(), k.data_ptr(), beta.data_ptr(), g_raw.data_ptr(),
        g_cumsum.data_ptr(), a_bar.data_ptr(), p_mat.data_ptr(),
        cu_seqlens.data_ptr(), 0,
        T, num_seqs, 0, H, Hg, ctypes.c_void_p(stream),
    )
    assert rc == SM75_OK, f"sm75_gdn_wy_prep_ap_fp16 rc={rc}"
    torch.cuda.synchronize()

    # Verify chunk-local cumsum, P, and A_bar on chunk 0 of seq 0 (tokens 0..64)
    g_ref_c0 = g_raw[:64, 0].double().cumsum(dim=0)
    assert_parity("gdn_wy.g_cumsum_c0", g_cumsum[:64, 0], g_ref_c0, min_cos=0.999999)
    q_c0 = q[:64, 0].double()
    k_c0 = k[:64, 0].double()
    b_c0 = beta[:64, 0].double()
    exp_diff = torch.exp(torch.tril(g_ref_c0[:, None] - g_ref_c0[None, :]))
    p_ref_c0 = torch.tril((q_c0 @ k_c0.T) * exp_diff)
    a_strict = torch.tril((k_c0 @ k_c0.T) * b_c0[:, None] * exp_diff, diagonal=-1)
    t_inv = torch.linalg.solve_triangular(
        torch.eye(64, device=dev, dtype=torch.float64) + a_strict,
        torch.eye(64, device=dev, dtype=torch.float64),
        upper=False,
        unitriangular=True,
    )
    a_bar_ref_c0 = torch.tril(t_inv * b_c0[None, :])
    mp = assert_parity("gdn_wy.p_mat_c0", p_mat[0, :64], p_ref_c0, min_cos=0.9999)
    ma = assert_parity("gdn_wy.a_bar_c0", a_bar[0, :64], a_bar_ref_c0, min_cos=0.9999)
    results["prep_ap_c0"] = {"p_cos": mp["cos"], "a_bar_cos": ma["cos"]}

    ref_out, ref_ht, ref_ckpt = _ref_gdn_recurrent_f64(
        q, k, v, beta, g_raw, h_in, cu_list, state_idx_list, ckpt_off_list, scale
    )
    assert ref_ckpt is not None

    for bv_hint in (0, 16, 24, 32):
        out = torch.empty(T, H, V, device=dev, dtype=torch.float16)
        h_out = h_in.clone()
        ckpt = torch.zeros(num_seqs, H, V, 128, device=dev, dtype=torch.float32)
        rc2 = lib.sm75_gdn_wy_recurrent_o_fp16(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), a_bar.data_ptr(), p_mat.data_ptr(),
            g_cumsum.data_ptr(), h_in.data_ptr(), out.data_ptr(), h_out.data_ptr(),
            cu_seqlens.data_ptr(), state_indices.data_ptr(),
            ckpt.data_ptr(), ckpt_offsets.data_ptr(),
            0, scale, T, num_seqs, H, Hg, V, bv_hint, ctypes.c_void_p(stream),
        )
        assert rc2 == SM75_OK, f"gdn_wy_recurrent_o bv={bv_hint} rc={rc2}"
        torch.cuda.synchronize()
        mo = assert_parity(f"gdn_wy.bv{bv_hint}.out", out, ref_out, min_cos=0.9999)
        mh = assert_parity(f"gdn_wy.bv{bv_hint}.ht", h_out, ref_ht, min_cos=0.9999)
        mc = assert_parity(f"gdn_wy.bv{bv_hint}.ckpt", ckpt, ref_ckpt, min_cos=0.9999)
        results[f"varlen_bv{bv_hint}"] = {"out_cos": mo["cos"], "ht_cos": mh["cos"], "ckpt_cos": mc["cos"]}

    # 2. Fixed-length (cu_seqlens=NULL) test
    T_fix, B_fix = 256, 2
    q_f = F.normalize(torch.randn(T_fix, Hg, 128, device=dev, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()
    k_f = F.normalize(torch.randn(T_fix, Hg, 128, device=dev, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()
    v_f = (torch.randn(T_fix, H, V, device=dev, dtype=torch.float16) * 0.4).contiguous()
    b_f = (torch.rand(T_fix, H, device=dev, dtype=torch.float32) * 0.4 + 0.1).contiguous()
    g_f = (-torch.rand(T_fix, H, device=dev, dtype=torch.float32) * 0.05 - 0.01).contiguous()
    gc_f = torch.empty_like(g_f)
    ab_f = torch.empty(H, T_fix, 64, device=dev, dtype=torch.float16)
    pm_f = torch.empty(H, T_fix, 64, device=dev, dtype=torch.float16)
    o_f = torch.empty(T_fix, H, V, device=dev, dtype=torch.float16)
    ht_f = torch.empty(B_fix, H, V, 128, device=dev, dtype=torch.float32)
    assert lib.sm75_gdn_wy_prep_ap_fp16(
        q_f.data_ptr(), k_f.data_ptr(), b_f.data_ptr(), g_f.data_ptr(),
        gc_f.data_ptr(), ab_f.data_ptr(), pm_f.data_ptr(),
        0, 0, T_fix, B_fix, 0, H, Hg, ctypes.c_void_p(stream),
    ) == SM75_OK
    assert lib.sm75_gdn_wy_recurrent_o_fp16(
        q_f.data_ptr(), k_f.data_ptr(), v_f.data_ptr(), ab_f.data_ptr(), pm_f.data_ptr(),
        gc_f.data_ptr(), 0, o_f.data_ptr(), ht_f.data_ptr(),
        0, 0, 0, 0, 0, scale, T_fix, B_fix, H, Hg, V, 0, ctypes.c_void_p(stream),
    ) == SM75_OK
    torch.cuda.synchronize()
    ref_of, ref_htf, _ = _ref_gdn_recurrent_f64(
        q_f, k_f, v_f, b_f, g_f, torch.zeros_like(ht_f), [0, 128, 256], [0, 1], None, scale
    )
    mof = assert_parity("gdn_wy.fixed.out", o_f, ref_of, min_cos=0.9999)
    mhf = assert_parity("gdn_wy.fixed.ht", ht_f, ref_htf, min_cos=0.9999)
    results["fixed_len"] = {"out_cos": mof["cos"], "ht_cos": mhf["cos"]}

    if not skip_bench:
        # Qwen3.8-27B TP4 prefill benchmark: T=4096, H=12, Hg=4, V=128 (64 chunks)
        Tb, Hb, Hgb, Vb = 4096, 12, 4, 128
        nt_b = Tb // 64
        qb = F.normalize(torch.randn(Tb, Hgb, 128, device=dev, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()
        kb = F.normalize(torch.randn(Tb, Hgb, 128, device=dev, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()
        vb = (torch.randn(Tb, Hb, Vb, device=dev, dtype=torch.float16) * 0.3).contiguous()
        bb = (torch.rand(Tb, Hb, device=dev, dtype=torch.float32) * 0.4 + 0.1).contiguous()
        gb = (-torch.rand(Tb, Hb, device=dev, dtype=torch.float32) * 0.05 - 0.01).contiguous()
        gcb = torch.empty_like(gb)
        ab_b = torch.empty(Hb, Tb, 64, device=dev, dtype=torch.float16)
        pm_b = torch.empty(Hb, Tb, 64, device=dev, dtype=torch.float16)
        ob_wy = torch.empty(Tb, Hb, Vb, device=dev, dtype=torch.float16)
        htb = torch.empty(1, Hb, Vb, 128, device=dev, dtype=torch.float32)

        cu_b = torch.tensor([0, Tb], device=dev, dtype=torch.int32)
        ci_b = torch.empty(nt_b * 2, device=dev, dtype=torch.int32)
        co_b = torch.empty(2, device=dev, dtype=torch.int32)
        w_old = torch.empty(Tb, Hb, 128, device=dev, dtype=torch.float16)
        u_old = torch.empty(Tb, Hb, 128, device=dev, dtype=torch.float16)
        h_old = torch.empty(nt_b, Hb, 128, 128, device=dev, dtype=torch.float16)
        vn_old = torch.empty(Tb, Hb, 128, device=dev, dtype=torch.float16)
        ob_old = torch.empty(Tb, Hb, Vb, device=dev, dtype=torch.float16)

        def run_wy() -> None:
            lib.sm75_gdn_wy_prep_ap_fp16(
                qb.data_ptr(), kb.data_ptr(), bb.data_ptr(), gb.data_ptr(),
                gcb.data_ptr(), ab_b.data_ptr(), pm_b.data_ptr(),
                cu_b.data_ptr(), 0, Tb, 1, nt_b, Hb, Hgb, ctypes.c_void_p(stream),
            )
            lib.sm75_gdn_wy_recurrent_o_fp16(
                qb.data_ptr(), kb.data_ptr(), vb.data_ptr(), ab_b.data_ptr(), pm_b.data_ptr(),
                gcb.data_ptr(), 0, ob_wy.data_ptr(), htb.data_ptr(),
                cu_b.data_ptr(), 0, 0, 0, 0, scale, Tb, 1, Hb, Hgb, Vb, 0, ctypes.c_void_p(stream),
            )

        def run_old() -> None:
            lib.sm75_gdn_chunk_local_cumsum_fp32(
                gb.data_ptr(), gcb.data_ptr(), cu_b.data_ptr(), ci_b.data_ptr(), co_b.data_ptr(),
                Tb, 1, Hb, nt_b, ctypes.c_void_p(stream),
            )
            lib.gdn_wu_fp16(
                kb.data_ptr(), vb.data_ptr(), bb.data_ptr(), gcb.data_ptr(),
                w_old.data_ptr(), u_old.data_ptr(), cu_b.data_ptr(), ci_b.data_ptr(),
                nt_b, Tb, Hb, Hgb, ctypes.c_void_p(stream),
            )
            lib.gdn_h_fp16(
                kb.data_ptr(), w_old.data_ptr(), u_old.data_ptr(), gcb.data_ptr(),
                0, h_old.data_ptr(), vn_old.data_ptr(), htb.data_ptr(),
                cu_b.data_ptr(), co_b.data_ptr(), 0, 0, 0, 1, Tb, Hb, Hgb, Vb, ctypes.c_void_p(stream),
            )
            lib.gdn_o_fp16(
                qb.data_ptr(), kb.data_ptr(), vn_old.data_ptr(), h_old.data_ptr(), gcb.data_ptr(),
                ob_old.data_ptr(), cu_b.data_ptr(), ci_b.data_ptr(), scale, nt_b, Tb, Hb, Hgb, Vb,
                ctypes.c_void_p(stream),
            )

        t_wy = bench_event_us(run_wy, warmup=5, iters=20)
        t_old = bench_event_us(run_old, warmup=5, iters=20)
        m_cross = assert_parity("gdn_wy.t4096_vs_old_gdn_chunk", ob_wy, ob_old, min_cos=0.9999)
        results["bench_t4096_h12_hg4"] = {
            "wy_2kernel_us": round(t_wy, 2),
            "old_gdn_chunk_us": round(t_old, 2),
            "speedup": round(t_old / max(t_wy, 1e-6), 2),
            "wy_vs_old_cos": m_cross["cos"],
        }
    return results


# =========================================================================
# Suite 3: sm75_fa2_d256_paged_prefill_fp16
# =========================================================================
def _ref_paged_attn_d256_f64(
    q: torch.Tensor,
    k_cache_f64: torch.Tensor,
    v_cache_f64: torch.Tensor,
    cu_q: list[int],
    block_table: torch.Tensor,
    seq_lens_kv: list[int],
    gate_opt: torch.Tensor | None,
    page_size: int,
    window_left: int,
    causal: bool,
    lse_is_base_e: bool,
    softmax_scale: float,
    output_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, Hq, D = q.shape
    Hkv = k_cache_f64.shape[2]
    group = Hq // Hkv
    ref_out = torch.zeros(T, Hq, D, device=q.device, dtype=torch.float64)
    ref_lse = torch.full((T, Hq), -float("inf"), device=q.device, dtype=torch.float64)

    for s in range(len(cu_q) - 1):
        qs, qe = cu_q[s], cu_q[s + 1]
        ql = qe - qs
        skv = seq_lens_kv[s]
        nblk = (skv + page_size - 1) // page_size
        phys = block_table[s, :nblk].long()
        kf = k_cache_f64[phys].reshape(nblk * page_size, Hkv, D)[:skv]
        vf = v_cache_f64[phys].reshape(nblk * page_size, Hkv, D)[:skv]
        kf = kf.repeat_interleave(group, dim=1)  # [skv, Hq, D]
        vf = vf.repeat_interleave(group, dim=1)
        qq = q[qs:qe].double().transpose(0, 1)  # [Hq, ql, D]
        scores = torch.matmul(qq, kf.transpose(0, 1).transpose(-1, -2)) * float(softmax_scale)
        q_pos = torch.arange(skv - ql, skv, device=q.device).unsqueeze(-1)
        k_pos = torch.arange(skv, device=q.device).unsqueeze(0)
        mask = torch.ones((ql, skv), device=q.device, dtype=torch.bool)
        if causal:
            mask &= k_pos <= q_pos
        if window_left > 0:
            mask &= k_pos >= (q_pos - window_left)
        scores = scores.masked_fill(~mask.unsqueeze(0), -float("inf"))
        lse_e = torch.logsumexp(scores, dim=-1)  # [Hq, ql]
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, vf.transpose(0, 1)).transpose(0, 1) * float(output_scale)  # [ql, Hq, D]
        if gate_opt is not None:
            o = o * torch.sigmoid(gate_opt[qs:qe].double())
        ref_out[qs:qe] = o
        ref_lse[qs:qe] = (lse_e if lse_is_base_e else (lse_e / math.log(2.0))).transpose(0, 1)
    return ref_out, ref_lse


def test_fa2_d256_paged_prefill(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(303)
    fp8_lut_f64 = build_fp8_e4m3fn_lut_f64(dev)
    fp8_lut_f16 = build_fp8_e4m3fn_lut_f16(dev)
    results: dict[str, Any] = {}

    # 1. Multi-seq ragged varlen paged FP16 causal + fused FP32 sigmoid gate + LPT workspace
    cu_list = [0, 96, 261, 310]
    seq_kv_list = [160, 261, 140]  # includes prefix-cache offset (seq_kv > q_len)
    B, T, Hq, Hkv, D, page_size = 3, cu_list[-1], 6, 1, 256, 16
    max_blk = 20
    num_blocks = B * max_blk
    scale = 1.0 / math.sqrt(float(D))

    q = (torch.randn(T, Hq, D, device=dev, dtype=torch.float16) * 0.25).contiguous()
    gate = (torch.randn(T, Hq, D, device=dev, dtype=torch.float16) * 0.7).contiguous()
    k_pg = (torch.randn(num_blocks, page_size, Hkv, D, device=dev, dtype=torch.float16) * 0.25).contiguous()
    v_pg = (torch.randn(num_blocks, page_size, Hkv, D, device=dev, dtype=torch.float16) * 0.25).contiguous()
    perm_blks = torch.randperm(num_blocks, device=dev, dtype=torch.int32).reshape(B, max_blk).contiguous()
    cu_q = torch.tensor(cu_list, device=dev, dtype=torch.int32)
    sl_kv = torch.tensor(seq_kv_list, device=dev, dtype=torch.int32)
    ws_bytes = 16 + ((T + 31) // 32 + B) * 16
    ws = torch.empty(ws_bytes, device=dev, dtype=torch.uint8)

    out_gated = torch.empty(T, Hq, D, device=dev, dtype=torch.float16)
    lse_e = torch.empty(T, Hq, device=dev, dtype=torch.float32)
    rc = lib.sm75_fa2_d256_paged_prefill_fp16(
        q.data_ptr(), k_pg.data_ptr(), v_pg.data_ptr(),
        cu_q.data_ptr(), perm_blks.data_ptr(), sl_kv.data_ptr(),
        0, gate.data_ptr(), out_gated.data_ptr(), lse_e.data_ptr(),
        ws.data_ptr(), ws_bytes,
        B, T, Hq, Hkv, page_size, max_blk, 0, SM75_QSA_KV_FP16, 1, 1, 0,
        scale, 1.0, ctypes.c_void_p(stream),
    )
    assert rc == SM75_OK, f"fa2_d256 gated rc={rc}"
    torch.cuda.synchronize()
    ref_o, ref_lse = _ref_paged_attn_d256_f64(
        q, k_pg.double(), v_pg.double(), cu_list, perm_blks, seq_kv_list,
        gate, page_size, 0, True, True, scale, 1.0,
    )
    mo = assert_parity("fa2_d256.varlen_fp16_gated", out_gated, ref_o, min_cos=0.9999)
    ml = assert_parity("fa2_d256.varlen_lse_e", lse_e, ref_lse, min_cos=0.9999)
    results["varlen_fp16_gated_lpt"] = {"out_cos": mo["cos"], "lse_max_err": ml["max_abs_err"]}

    # 2. Paged FP8 (software decode kv_lut=NULL + SWA window_left=64) & FP32+log2-LSE DCP output
    k_fp8 = torch.randint(0, 120, k_pg.shape, device=dev, dtype=torch.uint8)
    v_fp8 = torch.randint(0, 120, v_pg.shape, device=dev, dtype=torch.uint8)
    # Randomize signs cleanly while avoiding 0x7F/0xFF NaN
    k_fp8 = (k_fp8 | (torch.randint(0, 2, k_pg.shape, device=dev, dtype=torch.uint8) << 7)).contiguous()
    v_fp8 = (v_fp8 | (torch.randint(0, 2, v_pg.shape, device=dev, dtype=torch.uint8) << 7)).contiguous()
    k_fp8_f64 = fp8_lut_f64[k_fp8.long()]
    v_fp8_f64 = fp8_lut_f64[v_fp8.long()]

    out_fp8_f32 = torch.empty(T, Hq, D, device=dev, dtype=torch.float32)
    lse_2 = torch.empty(T, Hq, device=dev, dtype=torch.float32)
    rc2 = lib.sm75_fa2_d256_paged_prefill_fp16(
        q.data_ptr(), k_fp8.data_ptr(), v_fp8.data_ptr(),
        cu_q.data_ptr(), perm_blks.data_ptr(), sl_kv.data_ptr(),
        0, 0, out_fp8_f32.data_ptr(), lse_2.data_ptr(),
        ws.data_ptr(), ws_bytes,
        B, T, Hq, Hkv, page_size, max_blk, 64, SM75_QSA_KV_FP8, 1, 0, 1,
        scale, 0.5, ctypes.c_void_p(stream),
    )
    assert rc2 == SM75_OK, f"fa2_d256 fp8 swa fp32 rc={rc2}"
    out_fp8_lut = torch.empty(T, Hq, D, device=dev, dtype=torch.float16)
    rc3 = lib.sm75_fa2_d256_paged_prefill_fp16(
        q.data_ptr(), k_fp8.data_ptr(), v_fp8.data_ptr(),
        cu_q.data_ptr(), perm_blks.data_ptr(), sl_kv.data_ptr(),
        fp8_lut_f16.data_ptr(), 0, out_fp8_lut.data_ptr(), 0,
        ws.data_ptr(), ws_bytes,
        B, T, Hq, Hkv, page_size, max_blk, 64, SM75_QSA_KV_FP8, 1, 0, 0,
        scale, 0.5, ctypes.c_void_p(stream),
    )
    assert rc3 == SM75_OK, f"fa2_d256 fp8 lut rc={rc3}"
    torch.cuda.synchronize()

    ref_o2, ref_lse2 = _ref_paged_attn_d256_f64(
        q, k_fp8_f64, v_fp8_f64, cu_list, perm_blks, seq_kv_list,
        None, page_size, 64, True, False, scale, 0.5,
    )
    mo2 = assert_parity("fa2_d256.fp8_swa_fp32", out_fp8_f32, ref_o2, min_cos=0.9999)
    ml2 = assert_parity("fa2_d256.fp8_swa_lse2", lse_2, ref_lse2, min_cos=0.9999)
    mo3 = assert_parity("fa2_d256.fp8_lut_fp16", out_fp8_lut, ref_o2, min_cos=0.9999)
    results["fp8_swa_fp32_dcp"] = {"fp32_cos": mo2["cos"], "lut_fp16_cos": mo3["cos"], "lse2_max_err": ml2["max_abs_err"]}

    if not skip_bench:
        # Apples-to-apples causal prefill benchmark vs SIMT flash_attn_gqa4_sm75_kernel<256, 0>
        # Setting batch_size=Tb, num_qo_tokens=Tb, seq_lens_kv=[1..Tb] bypasses flashinfer->fa2 forward
        # (num_qo_tokens < batch_size * 8) and executes exact causal SIMT baseline over identical KV!
        Tb = 2048
        nb = Tb // page_size
        qb = (torch.randn(Tb, Hq, D, device=dev, dtype=torch.float16) * 0.2).contiguous()
        kb = (torch.randn(nb, page_size, Hkv, D, device=dev, dtype=torch.float16) * 0.2).contiguous()
        vb = (torch.randn(nb, page_size, Hkv, D, device=dev, dtype=torch.float16) * 0.2).contiguous()
        ob_fa2 = torch.empty_like(qb)
        ob_simt = torch.empty_like(qb)
        bt_1 = torch.arange(nb, device=dev, dtype=torch.int32).unsqueeze(0).contiguous()
        sl_1 = torch.tensor([Tb], device=dev, dtype=torch.int32)
        cu_1 = torch.tensor([0, Tb], device=dev, dtype=torch.int32)
        bt_simt = bt_1.expand(Tb, nb).contiguous()
        sl_simt = torch.arange(1, Tb + 1, device=dev, dtype=torch.int32)
        cu_simt = torch.arange(0, Tb + 1, device=dev, dtype=torch.int32)
        simt_args = Sm75FlashAttnArgs(
            q=qb.data_ptr(), k=kb.data_ptr(), v=vb.data_ptr(),
            cu_seqlens_q=cu_simt.data_ptr(), cu_seqlens_kv=0,
            block_table=bt_simt.data_ptr(), seq_lens_kv=sl_simt.data_ptr(), kv_lut=0,
            output=ob_simt.data_ptr(), lse=0, workspace=0, workspace_bytes=0,
            batch_size=Tb, num_qo_tokens=Tb, num_kv_tokens=0,
            num_qo_heads=Hq, num_kv_heads=Hkv, head_dim=D,
            page_size=page_size, max_blocks_per_seq=nb, window_left=0,
            kv_dtype=SM75_QSA_KV_FP16, mode=0, softmax_scale=scale,
        )

        def run_fa2() -> None:
            lib.sm75_fa2_d256_paged_prefill_fp16(
                qb.data_ptr(), kb.data_ptr(), vb.data_ptr(),
                cu_1.data_ptr(), bt_1.data_ptr(), sl_1.data_ptr(),
                0, 0, ob_fa2.data_ptr(), 0, 0, 0,
                1, Tb, Hq, Hkv, page_size, nb, 0, SM75_QSA_KV_FP16, 1, 1, 0,
                scale, 1.0, ctypes.c_void_p(stream),
            )

        def run_simt() -> None:
            lib.sm75_flash_attn_forward(ctypes.byref(simt_args), ctypes.c_void_p(stream))

        t_fa2 = bench_event_us(run_fa2, warmup=5, iters=20)
        t_simt = bench_event_us(run_simt, warmup=2, iters=10)
        mc = assert_parity("fa2_d256.t2048_vs_simt", ob_fa2, ob_simt, min_cos=0.9999)
        results["bench_t2048_hq6_d256"] = {
            "fa2_m16n8k8_us": round(t_fa2, 2),
            "simt_flash_attn_us": round(t_simt, 2),
            "speedup": round(t_simt / max(t_fa2, 1e-6), 2),
            "fa2_vs_simt_cos": mc["cos"],
        }
    return results


# =========================================================================
# Suite 4: sm75_nvfp4_repack_vec4 + w13_swiglu + w2_shared_reduce
# =========================================================================
def _ref_nvfp4_repack_vec4(
    src_qweight: torch.Tensor, src_scale: torch.Tensor, interleave_gate_up: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-for-bit Python reference for `sm75_nvfp4_repack_vec4`."""
    E, N, k_bytes = src_qweight.shape
    K = k_bytes * 2
    num_n_tiles = N // 32
    k_tiles = K // 32
    half_n = N // 2
    dev = src_qweight.device

    lane = torch.arange(32, device=dev, dtype=torch.long)
    g = lane >> 2
    t = lane & 3
    tn = torch.arange(num_n_tiles, device=dev, dtype=torch.long)[:, None]
    if interleave_gate_up:
        ra0 = tn * 16 + g[None, :]
        ra1 = ra0 + 8
        rb0 = half_n + tn * 16 + g[None, :]
        rb1 = rb0 + 8
    else:
        ra0 = tn * 32 + g[None, :]
        ra1 = ra0 + 8
        rb0 = tn * 32 + 16 + g[None, :]
        rb1 = rb0 + 8

    src_u32 = src_qweight.contiguous().view(torch.int32).reshape(E, N, k_tiles, 4)
    dst_w = torch.empty((E, num_n_tiles, k_tiles, 32, 4), device=dev, dtype=torch.int32)
    for idx_r, rows in enumerate((ra0, ra1, rb0, rb1)):
        # Permute before advanced indexing so (lane, t) are adjacent trailing dims.
        gathered = src_u32[:, rows, :, :].permute(0, 1, 3, 2, 4)  # [E, num_n_tiles, k_tiles, 32, 4]
        dst_w[..., idx_r] = gathered[:, :, :, lane, t]

    s_lane = torch.arange(16, device=dev, dtype=torch.long)
    kg_sub = s_lane >> 3
    gs = s_lane & 7
    if interleave_gate_up:
        sra0 = tn * 16 + gs[None, :]
        sra1 = sra0 + 8
        srb0 = half_n + tn * 16 + gs[None, :]
        srb1 = srb0 + 8
    else:
        sra0 = tn * 32 + gs[None, :]
        sra1 = sra0 + 8
        srb0 = tn * 32 + 16 + gs[None, :]
        srb1 = srb0 + 8

    src_sc = src_scale.reshape(E, N, k_tiles, 2)
    dst_s = torch.empty((E, num_n_tiles, k_tiles, 16, 4), device=dev, dtype=torch.uint8)
    for idx_r, rows in enumerate((sra0, sra1, srb0, srb1)):
        gathered = src_sc[:, rows, :, :].permute(0, 1, 3, 2, 4)  # [E, num_n_tiles, k_tiles, 16, 2]
        dst_s[..., idx_r] = gathered[:, :, :, s_lane, kg_sub]

    return dst_w.contiguous().view(torch.uint8), dst_s.contiguous().view(torch.uint8)


def _dequant_nvfp4_mat_f64(
    qweight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    scale2: torch.Tensor,
    fp8_lut_f64: torch.Tensor,
    e2m1_lut_f64: torch.Tensor,
) -> torch.Tensor:
    E, N, k_half = qweight_u8.shape
    K = k_half * 2
    lo = (qweight_u8 & 0x0F).long()
    hi = ((qweight_u8 >> 4) & 0x0F).long()
    w = torch.stack([e2m1_lut_f64[lo], e2m1_lut_f64[hi]], dim=-1).reshape(E, N, K // 16, 16)
    sc = fp8_lut_f64[scale_u8.long()].unsqueeze(-1)
    return (w * sc).reshape(E, N, K) * scale2.double().view(E, 1, 1)


def test_skinny_moe_nvfp4(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(404)
    fp8_lut_f64 = build_fp8_e4m3fn_lut_f64(dev)
    e2m1_lut_f64 = build_e2m1_lut_f64(dev)
    results: dict[str, Any] = {}

    E_local, hidden, inter, top_k, block_size = 16, 2048, 128, 8, 16
    # Mix normal + subnormal FP8 scales (0x01..0x40) to verify IEEE re-bias precision!
    w13_raw = torch.randint(0, 256, (E_local, 2 * inter, hidden // 2), device=dev, dtype=torch.uint8)
    w13_sc_raw = torch.randint(1, 56, (E_local, 2 * inter, hidden // 16), device=dev, dtype=torch.uint8)
    w13_s2 = (torch.rand(E_local, device=dev, dtype=torch.float32) * 0.15 + 0.05).contiguous()

    w2_raw = torch.randint(0, 256, (E_local, hidden, inter // 2), device=dev, dtype=torch.uint8)
    w2_sc_raw = torch.randint(1, 56, (E_local, hidden, inter // 16), device=dev, dtype=torch.uint8)
    w2_s2 = (torch.rand(E_local, device=dev, dtype=torch.float32) * 0.15 + 0.05).contiguous()

    # 1. Verify sm75_nvfp4_repack_vec4 bit-exactness (both interleave_gate_up=1 and 0)
    w13_vec4 = torch.empty(w13_raw.numel(), device=dev, dtype=torch.uint8)
    w13_sc_vec4 = torch.empty(w13_sc_raw.numel(), device=dev, dtype=torch.uint8)
    w2_vec4 = torch.empty(w2_raw.numel(), device=dev, dtype=torch.uint8)
    w2_sc_vec4 = torch.empty(w2_sc_raw.numel(), device=dev, dtype=torch.uint8)

    assert lib.sm75_nvfp4_repack_vec4(
        w13_raw.data_ptr(), w13_sc_raw.data_ptr(), w13_vec4.data_ptr(), w13_sc_vec4.data_ptr(),
        E_local, 2 * inter, hidden, 1, ctypes.c_void_p(stream),
    ) == SM75_OK
    assert lib.sm75_nvfp4_repack_vec4(
        w2_raw.data_ptr(), w2_sc_raw.data_ptr(), w2_vec4.data_ptr(), w2_sc_vec4.data_ptr(),
        E_local, hidden, inter, 0, ctypes.c_void_p(stream),
    ) == SM75_OK
    torch.cuda.synchronize()

    ref_w13_v, ref_w13_s = _ref_nvfp4_repack_vec4(w13_raw, w13_sc_raw, True)
    ref_w2_v, ref_w2_s = _ref_nvfp4_repack_vec4(w2_raw, w2_sc_raw, False)
    assert torch.equal(w13_vec4, ref_w13_v.reshape(-1)), "w13 repack vec4 mismatch"
    assert torch.equal(w13_sc_vec4, ref_w13_s.reshape(-1)), "w13 scale repack vec4 mismatch"
    assert torch.equal(w2_vec4, ref_w2_v.reshape(-1)), "w2 repack vec4 mismatch"
    assert torch.equal(w2_sc_vec4, ref_w2_s.reshape(-1)), "w2 scale repack vec4 mismatch"
    results["repack_vec4_bit_exact"] = True

    w13_deq = _dequant_nvfp4_mat_f64(w13_raw, w13_sc_raw, w13_s2, fp8_lut_f64, e2m1_lut_f64)
    w2_deq = _dequant_nvfp4_mat_f64(w2_raw, w2_sc_raw, w2_s2, fp8_lut_f64, e2m1_lut_f64)

    # 2. Verify W13+SwiGLU & W2+SharedReduce across M in (1, 4, 8)
    for M in (1, 4, 8):
        a = (torch.randn(M, hidden, device=dev, dtype=torch.float16) * 0.25).contiguous()
        # Unique top-k experts per token (mix local [0..E_local) and non-local [E_local..2*E_local))
        topk_ids_rows = []
        for _ in range(M):
            topk_ids_rows.append(torch.randperm(E_local + 4, device=dev, dtype=torch.int32)[:top_k])
        topk_ids = torch.stack(topk_ids_rows, dim=0).contiguous()
        topk_weights = torch.softmax(torch.randn(M, top_k, device=dev, dtype=torch.float32), dim=-1).contiguous()
        shared_out = (torch.randn(M, hidden, device=dev, dtype=torch.float16) * 0.3).contiguous()
        shared_gate = (torch.randn(M, device=dev, dtype=torch.float16) * 0.5).contiguous()

        compact_cap = M * top_k
        max_blocks = compact_cap + E_local
        max_padded = max_blocks * block_size
        sorted_ids = torch.empty(max_padded, device=dev, dtype=torch.int32)
        expert_ids = torch.empty(max_blocks, device=dev, dtype=torch.int32)
        num_padded = torch.empty(1, device=dev, dtype=torch.int32)
        num_local = torch.empty(1, device=dev, dtype=torch.int32)
        tok_slots = torch.empty(M * top_k, device=dev, dtype=torch.int32)
        c_src = torch.empty(compact_cap, device=dev, dtype=torch.int32)
        c_wt = torch.empty(compact_cap, device=dev, dtype=torch.float32)

        assert lib.sm75_moe_align_ep_compact(
            topk_ids.data_ptr(), topk_weights.data_ptr(),
            sorted_ids.data_ptr(), expert_ids.data_ptr(),
            num_padded.data_ptr(), num_local.data_ptr(),
            tok_slots.data_ptr(), c_src.data_ptr(), c_wt.data_ptr(), 0,
            M, top_k, 0, E_local, block_size, compact_cap, ctypes.c_void_p(stream),
        ) == SM75_OK

        out_act = torch.zeros(compact_cap, inter, device=dev, dtype=torch.float16)
        assert lib.sm75_skinny_moe_nvfp4_w13_swiglu(
            a.data_ptr(), w13_vec4.data_ptr(), w13_sc_vec4.data_ptr(), w13_s2.data_ptr(),
            sorted_ids.data_ptr(), expert_ids.data_ptr(), num_padded.data_ptr(), c_src.data_ptr(),
            out_act.data_ptr(), max_blocks, block_size, compact_cap, E_local, inter, hidden,
            ctypes.c_void_p(stream),
        ) == SM75_OK

        out_hidden = torch.empty(M, hidden, device=dev, dtype=torch.float16)
        assert lib.sm75_skinny_moe_nvfp4_w2_shared_reduce(
            out_act.data_ptr(), w2_vec4.data_ptr(), w2_sc_vec4.data_ptr(), w2_s2.data_ptr(),
            sorted_ids.data_ptr(), expert_ids.data_ptr(), num_padded.data_ptr(),
            c_src.data_ptr(), c_wt.data_ptr(), shared_out.data_ptr(), shared_gate.data_ptr(),
            out_hidden.data_ptr(), M, top_k, max_blocks, block_size, compact_cap,
            E_local, hidden, inter, ctypes.c_void_p(stream),
        ) == SM75_OK
        torch.cuda.synchronize()

        n_loc = int(num_local.item())
        ref_act = torch.zeros(n_loc, inter, device=dev, dtype=torch.float64)
        ref_hidden = torch.zeros(M, hidden, device=dev, dtype=torch.float64)
        slots_cpu = tok_slots.view(M, top_k).tolist()
        ids_cpu = topk_ids.tolist()
        wts_cpu = topk_weights.tolist()
        a_f64 = a.double()
        for m_i in range(M):
            for k_i in range(top_k):
                cid = slots_cpu[m_i][k_i]
                if cid < 0:
                    continue
                le = ids_cpu[m_i][k_i]
                g_val = a_f64[m_i] @ w13_deq[le, :inter].T
                u_val = a_f64[m_i] @ w13_deq[le, inter:].T
                act_v = F.silu(g_val) * u_val
                ref_act[cid] = act_v
                ref_hidden[m_i] += float(wts_cpu[m_i][k_i]) * (act_v @ w2_deq[le].T)
            sg = float(torch.sigmoid(shared_gate[m_i].double()).item())
            ref_hidden[m_i] += sg * shared_out[m_i].double()

        m_w13 = assert_parity(f"skinny_moe.m{M}.w13_swiglu", out_act[:n_loc], ref_act, min_cos=0.9999)
        m_w2 = assert_parity(f"skinny_moe.m{M}.w2_shared_reduce", out_hidden, ref_hidden, min_cos=0.9999)
        results[f"m{M}"] = {"w13_cos": m_w13["cos"], "w2_cos": m_w2["cos"], "local_routes": n_loc}

    # Verify M=9 returns SM75_ERR_UNSUPPORTED
    rc_m9 = lib.sm75_skinny_moe_nvfp4_w2_shared_reduce(
        out_act.data_ptr(), w2_vec4.data_ptr(), w2_sc_vec4.data_ptr(), w2_s2.data_ptr(),
        sorted_ids.data_ptr(), expert_ids.data_ptr(), num_padded.data_ptr(),
        c_src.data_ptr(), c_wt.data_ptr(), 0, 0, out_hidden.data_ptr(),
        9, top_k, max_blocks, block_size, compact_cap, E_local, hidden, inter, ctypes.c_void_p(stream),
    )
    assert rc_m9 == SM75_ERR_UNSUPPORTED, f"expected SM75_ERR_UNSUPPORTED for M=9, got {rc_m9}"

    if not skip_bench:
        # Microbenchmark Qwen4-35B-A3B EP4 decode M=1 and verify M=8 (64 local experts)
        Eb = 64
        w13_v = torch.randint(0, 256, (Eb * 2 * inter * (hidden // 2),), device=dev, dtype=torch.uint8)
        w13_s = torch.randint(16, 48, (Eb * 2 * inter * (hidden // 16),), device=dev, dtype=torch.uint8)
        w13_s2b = torch.ones(Eb, device=dev, dtype=torch.float32)
        w2_v = torch.randint(0, 256, (Eb * hidden * (inter // 2),), device=dev, dtype=torch.uint8)
        w2_s = torch.randint(16, 48, (Eb * hidden * (inter // 16),), device=dev, dtype=torch.uint8)
        w2_s2b = torch.ones(Eb, device=dev, dtype=torch.float32)
        for Mb in (1, 8):
            ab = torch.randn(Mb, hidden, device=dev, dtype=torch.float16).contiguous()
            tk_b = torch.stack([torch.randperm(Eb, device=dev, dtype=torch.int32)[:2] for _ in range(Mb)], dim=0).contiguous()
            tw_b = torch.full((Mb, 2), 0.5, device=dev, dtype=torch.float32)
            cc = Mb * 2
            mb = cc + Eb
            si = torch.empty(mb * block_size, device=dev, dtype=torch.int32)
            ei = torch.empty(mb, device=dev, dtype=torch.int32)
            np_b = torch.empty(1, device=dev, dtype=torch.int32)
            nl_b = torch.empty(1, device=dev, dtype=torch.int32)
            ts_b = torch.empty(cc, device=dev, dtype=torch.int32)
            cs_b = torch.empty(cc, device=dev, dtype=torch.int32)
            cw_b = torch.empty(cc, device=dev, dtype=torch.float32)
            act_b = torch.empty(cc, inter, device=dev, dtype=torch.float16)
            out_b = torch.empty(Mb, hidden, device=dev, dtype=torch.float16)
            lib.sm75_moe_align_ep_compact(
                tk_b.data_ptr(), tw_b.data_ptr(), si.data_ptr(), ei.data_ptr(),
                np_b.data_ptr(), nl_b.data_ptr(), ts_b.data_ptr(), cs_b.data_ptr(), cw_b.data_ptr(), 0,
                Mb, 2, 0, Eb, block_size, cc, ctypes.c_void_p(stream),
            )
            torch.cuda.synchronize()

            def run_moe() -> None:
                lib.sm75_skinny_moe_nvfp4_w13_swiglu(
                    ab.data_ptr(), w13_v.data_ptr(), w13_s.data_ptr(), w13_s2b.data_ptr(),
                    si.data_ptr(), ei.data_ptr(), np_b.data_ptr(), cs_b.data_ptr(),
                    act_b.data_ptr(), mb, block_size, cc, Eb, inter, hidden, ctypes.c_void_p(stream),
                )
                lib.sm75_skinny_moe_nvfp4_w2_shared_reduce(
                    act_b.data_ptr(), w2_v.data_ptr(), w2_s.data_ptr(), w2_s2b.data_ptr(),
                    si.data_ptr(), ei.data_ptr(), np_b.data_ptr(), cs_b.data_ptr(), cw_b.data_ptr(),
                    0, 0, out_b.data_ptr(), Mb, 2, mb, block_size, cc, Eb, hidden, inter,
                    ctypes.c_void_p(stream),
                )

            results[f"bench_m{Mb}_ep4_us"] = round(bench_event_us(run_moe), 2)
    return results


# =========================================================================
# Suite 5: sm75_transposed_tc_gemm_fp16_m2_8 & int8_g128_m2_8
# =========================================================================
def test_transposed_tc_gemm(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(505)
    results: dict[str, Any] = {}

    # 1. FP16 transposed TC GEMM (Tier A: N>1024, Tier B: N<=1024 & K>=512, Tier C: K%32!=0)
    fp16_shapes = [
        ("tierA_n2048_k2048", 2048, 2048),
        ("tierB_n512_k2048", 512, 2048),
        ("tierC_n256_k144", 256, 144),
    ]
    for sname, N, K in fp16_shapes:
        b = (torch.randn(N, K, device=dev, dtype=torch.float16) * 0.2).contiguous()
        min_cos = 1.0
        for M in (1, 2, 4, 7, 8):
            a = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.2).contiguous()
            c = torch.empty(M, N, device=dev, dtype=torch.float16)
            rc = lib.sm75_transposed_tc_gemm_fp16_m2_8(
                a.data_ptr(), b.data_ptr(), c.data_ptr(), M, N, K, ctypes.c_void_p(stream)
            )
            assert rc == SM75_OK, f"fp16 {sname} M={M} rc={rc}"
            torch.cuda.synchronize()
            ref = a.double() @ b.double().T
            m = assert_parity(f"tc_fp16.{sname}.m{M}", c, ref, min_cos=0.9999)
            min_cos = min(min_cos, m["cos"])
        results[f"fp16_{sname}_min_cos"] = min_cos

    # Verify M=9 returns SM75_ERR_UNSUPPORTED
    a9 = torch.zeros(9, 128, device=dev, dtype=torch.float16)
    b9 = torch.zeros(128, 128, device=dev, dtype=torch.float16)
    c9 = torch.zeros(9, 128, device=dev, dtype=torch.float16)
    assert lib.sm75_transposed_tc_gemm_fp16_m2_8(a9.data_ptr(), b9.data_ptr(), c9.data_ptr(), 9, 128, 128, ctypes.c_void_p(stream)) == SM75_ERR_UNSUPPORTED

    # 2. INT8 Group128 transposed TC GEMM (4W & 8W, raw & Humming 8x8 permuted b_scale)
    int8_shapes = [
        ("4w_n4096_k2048_raw", 4096, 2048, 0),
        ("4w_n4096_k2048_humming", 4096, 2048, 1),
        ("8w_n512_k2048_raw", 512, 2048, 0),
        ("8w_n512_k2048_humming", 512, 2048, 1),
        ("tail_n300_k512_raw", 300, 512, 0),
    ]
    for sname, N, K, bs_hum in int8_shapes:
        w_f32 = (torch.randn(N, K, device=dev, dtype=torch.float32) * 0.2).contiguous()
        w_q, w_s_nk = quantize_g128_ref(w_f32)
        b_flat = torch.empty((K // PACK_K_INT8, N, PACK_K_INT8), device=dev, dtype=torch.int8)
        assert lib.sm75_int8_repack_flat_weight(
            w_q.data_ptr(), b_flat.data_ptr(), 1, N, K, ctypes.c_void_p(stream)
        ) == SM75_OK
        bs_kn = w_s_nk.T.contiguous()
        bs_use = permute_bs_humming(bs_kn) if bs_hum else bs_kn
        w_deq_f64 = dequant_g128_f64(w_q, w_s_nk)

        min_cos = 1.0
        for M in (1, 2, 4, 7, 8):
            a_f32 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.25).contiguous()
            a_q, a_s = quantize_g128_ref(a_f32)
            a_deq_f64 = dequant_g128_f64(a_q, a_s)
            c_tc = torch.empty(M, N, device=dev, dtype=torch.float16)
            rc = lib.sm75_transposed_tc_gemm_int8_g128_m2_8(
                a_q.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_use.data_ptr(),
                c_tc.data_ptr(), M, N, K, bs_hum, ctypes.c_void_p(stream),
            )
            assert rc == SM75_OK, f"int8 {sname} M={M} rc={rc}"
            torch.cuda.synchronize()
            ref = a_deq_f64 @ w_deq_f64.T
            m = assert_parity(f"tc_int8.{sname}.m{M}", c_tc, ref, min_cos=0.9999)
            min_cos = min(min_cos, m["cos"])
        results[f"int8_{sname}_min_cos"] = min_cos

    if not skip_bench:
        # Benchmark FP16 TC vs sm75_fp16_gemv_nt, and INT8 m8n8k16 TC vs SIMT sm75_int8_gemv_w8a8_group128
        N_b, K_b = 6144, 2048
        a_fp16 = torch.randn(8, K_b, device=dev, dtype=torch.float16).contiguous()
        b_fp16 = torch.randn(N_b, K_b, device=dev, dtype=torch.float16).contiguous()
        c_out = torch.empty(8, N_b, device=dev, dtype=torch.float16)

        a_q, a_s = quantize_g128_ref(a_fp16.float())
        w_q, w_s = quantize_g128_ref(b_fp16.float())
        b_flat = torch.empty((K_b // PACK_K_INT8, N_b, PACK_K_INT8), device=dev, dtype=torch.int8)
        lib.sm75_int8_repack_flat_weight(w_q.data_ptr(), b_flat.data_ptr(), 1, N_b, K_b, ctypes.c_void_p(stream))
        bs_hum = permute_bs_humming(w_s.T.contiguous())
        torch.cuda.synchronize()

        for Mb in (4, 8):
            t_fp16_tc = bench_event_us(lambda: lib.sm75_transposed_tc_gemm_fp16_m2_8(
                a_fp16.data_ptr(), b_fp16.data_ptr(), c_out.data_ptr(), Mb, N_b, K_b, ctypes.c_void_p(stream)
            ))
            t_fp16_gemv = bench_event_us(lambda: lib.sm75_fp16_gemv_nt(
                a_fp16.data_ptr(), b_fp16.data_ptr(), c_out.data_ptr(), Mb, N_b, K_b, ctypes.c_void_p(stream)
            ))
            t_i8_tc = bench_event_us(lambda: lib.sm75_transposed_tc_gemm_int8_g128_m2_8(
                a_q.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
                c_out.data_ptr(), Mb, N_b, K_b, 1, ctypes.c_void_p(stream)
            ))
            t_i8_simt = bench_event_us(lambda: lib.sm75_int8_gemv_w8a8_group128(
                a_q.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
                c_out.data_ptr(), Mb, N_b, K_b, 1, ctypes.c_void_p(stream)
            ))
            results[f"bench_m{Mb}_n6144_k2048"] = {
                "fp16_tc_us": round(t_fp16_tc, 2),
                "fp16_gemv_us": round(t_fp16_gemv, 2),
                "fp16_speedup": round(t_fp16_gemv / max(t_fp16_tc, 1e-6), 2),
                "int8_tc_us": round(t_i8_tc, 2),
                "int8_simt_gemv_us": round(t_i8_simt, 2),
                "int8_speedup": round(t_i8_simt / max(t_i8_tc, 1e-6), 2),
            }
    return results


# =========================================================================
# Suite 6: sm75_qsa_union_page_verify_m2_8 & sm75_qsa_scorer_hmma_m16n8k8
# =========================================================================
def _ref_qsa_sparse_f64(
    q: torch.Tensor,
    k_cache_f64: torch.Tensor,
    v_cache_f64: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    output_gate: torch.Tensor | None,
    sel_width: int,
    page_size: int,
    softmax_scale: float,
    output_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, heads, D = q.shape
    kv_heads = k_cache_f64.shape[2]
    group = heads // kv_heads
    ref_out = torch.zeros(rows, heads, D, device=q.device, dtype=torch.float64)
    ref_lse2 = torch.full((rows, heads), -float("inf"), device=q.device, dtype=torch.float64)

    for r in range(rows):
        req = int(token_to_req[r].item())
        vc = min(int(indices[r, sel_width].item()), sel_width)
        if vc <= 0:
            continue
        toks = indices[r, :vc]
        toks = toks[toks >= 0]
        if toks.numel() == 0:
            continue
        lp = (toks // page_size).long()
        po = (toks % page_size).long()
        pp = block_table[req, lp].long()
        k_sel = k_cache_f64[pp, po]  # [vc, kv_heads, D]
        v_sel = v_cache_f64[pp, po]
        for h in range(heads):
            kvh = h // group
            scores = (q[r, h].double() @ k_sel[:, kvh].T) * float(softmax_scale)
            lse_e = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
            o = (probs @ v_sel[:, kvh]) * float(output_scale)
            if output_gate is not None:
                o = o * torch.sigmoid(output_gate[r, h].double())
            ref_out[r, h] = o
            ref_lse2[r, h] = lse_e / math.log(2.0)
    return ref_out, ref_lse2


def test_qsa_union_and_scorer(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(606)
    fp8_lut_f64 = build_fp8_e4m3fn_lut_f64(dev)
    fp8_lut_f16 = build_fp8_e4m3fn_lut_f16(dev)
    e2m1_lut_f64 = build_e2m1_lut_f64(dev)
    results: dict[str, Any] = {}

    # --- Part A: sm75_qsa_union_page_verify_m2_8 (FP16, FP8, NVFP4; Split-K=1 & 4; gate & LSE) ---
    num_reqs, group_q = 2, 8
    rows = num_reqs * group_q
    heads, kv_heads, D = 16, 2, 256
    page_size, table_width = 16, 64
    num_blocks = num_reqs * table_width
    sel_width = 256
    softmax_scale = 1.0 / math.sqrt(float(D))

    q = (torch.randn(rows, heads, D, device=dev, dtype=torch.float16) * 0.25).contiguous()
    gate = (torch.randn(rows, heads, D, device=dev, dtype=torch.float16) * 0.6).contiguous()
    block_table = torch.randperm(num_blocks, device=dev, dtype=torch.int32).reshape(num_reqs, table_width).contiguous()
    token_to_req = torch.arange(num_reqs, device=dev, dtype=torch.int32).repeat_interleave(group_q).contiguous()

    # Construct realistic ~85% overlapping sparse unique token indices across the 8 draft tokens
    indices = torch.full((rows, sel_width + 1), -1, device=dev, dtype=torch.int32)
    for req in range(num_reqs):
        shared_pool = torch.randperm(table_width * page_size - 64, device=dev, dtype=torch.int32)[:200]
        for m in range(group_q):
            r = req * group_q + m
            tail_cnt = 16 + m * 5
            tail = torch.arange(table_width * page_size - 64, table_width * page_size - 64 + tail_cnt, device=dev, dtype=torch.int32)
            row_toks = torch.cat([shared_pool, tail], dim=0)[:sel_width]
            vc = int(row_toks.numel())
            indices[r, :vc] = row_toks
            indices[r, sel_width] = vc

    # Raw FP16 KV source stored into FP16, FP8, and NVFP4 caches via sm75_qsa_kv_quant_store
    total_slots = num_blocks * page_size
    k_raw = (torch.randn(total_slots, kv_heads, D, device=dev, dtype=torch.float16) * 0.3).contiguous()
    v_raw = (torch.randn(total_slots, kv_heads, D, device=dev, dtype=torch.float16) * 0.3).contiguous()
    all_slots = torch.arange(total_slots, device=dev, dtype=torch.int64)

    for fmt_name, kv_fmt in (("fp16", SM75_QSA_KV_FP16), ("fp8", SM75_QSA_KV_FP8), ("nvfp4", SM75_QSA_KV_NVFP4)):
        if kv_fmt == SM75_QSA_KV_FP16:
            kc = torch.empty(num_blocks, page_size, kv_heads, D, device=dev, dtype=torch.float16)
            vc = torch.empty(num_blocks, page_size, kv_heads, D, device=dev, dtype=torch.float16)
        elif kv_fmt == SM75_QSA_KV_FP8:
            kc = torch.empty(num_blocks, page_size, kv_heads, D, device=dev, dtype=torch.uint8)
            vc = torch.empty(num_blocks, page_size, kv_heads, D, device=dev, dtype=torch.uint8)
        else:
            kc = torch.empty(num_blocks, page_size, kv_heads, 144, device=dev, dtype=torch.uint8)
            vc = torch.empty(num_blocks, page_size, kv_heads, 144, device=dev, dtype=torch.uint8)

        assert lib.sm75_qsa_kv_quant_store(
            k_raw.data_ptr(), v_raw.data_ptr(), all_slots.data_ptr(),
            kc.data_ptr(), vc.data_ptr(),
            total_slots, kv_heads, D, page_size, kv_fmt, 1.0, 1.0, ctypes.c_void_p(stream),
        ) == SM75_OK

        if kv_fmt == SM75_QSA_KV_FP16:
            k_ref_f64, v_ref_f64 = kc.double(), vc.double()
        elif kv_fmt == SM75_QSA_KV_FP8:
            k_ref_f64 = fp8_lut_f64[kc.long()]
            v_ref_f64 = fp8_lut_f64[vc.long()]
        else:
            k_ref_f64 = decode_nvfp4_kv_rows_f64(kc, D, fp8_lut_f64, e2m1_lut_f64)
            v_ref_f64 = decode_nvfp4_kv_rows_f64(vc, D, fp8_lut_f64, e2m1_lut_f64)

        out_s1 = torch.empty(rows, heads, D, device=dev, dtype=torch.float16)
        args1 = Sm75QsaPagedArgs(
            q=q.data_ptr(), k_cache=kc.data_ptr(), v_cache=vc.data_ptr(),
            indices=indices.data_ptr(), block_table=block_table.data_ptr(),
            token_to_req=token_to_req.data_ptr(),
            partial_output=0, partial_lse=0, output=out_s1.data_ptr(),
            output_gate=gate.data_ptr(),
            lut=fp8_lut_f16.data_ptr() if kv_fmt != SM75_QSA_KV_FP16 else 0,
            softmax_scale=softmax_scale, output_scale=1.0,
            stride_q_row=q.stride(0), stride_q_head=q.stride(1),
            stride_k_block=kc.stride(0), stride_k_page=kc.stride(1), stride_k_head=kc.stride(2),
            stride_v_block=vc.stride(0), stride_v_page=vc.stride(1), stride_v_head=vc.stride(2),
            stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
            stride_out_row=out_s1.stride(0), stride_out_head=out_s1.stride(1),
            stride_gate_row=gate.stride(0), stride_gate_head=gate.stride(1),
            rows=rows, num_blocks=num_blocks, num_requests=num_reqs, sel_width=sel_width,
            page_size=page_size, table_width=table_width, kv_heads=kv_heads, heads=heads,
            num_splits=1, kv_format=kv_fmt, return_lse=0,
        )
        assert lib.sm75_qsa_union_page_verify_m2_8(ctypes.byref(args1), group_q, ctypes.c_void_p(stream)) == SM75_OK

        # Cross-check against legacy sm75_qsa_paged_wmma & test return_lse=1 FP32 DCP export
        out_leg = torch.empty(rows, heads, D, device=dev, dtype=torch.float16)
        args_leg = Sm75QsaPagedArgs(
            q=q.data_ptr(), k_cache=kc.data_ptr(), v_cache=vc.data_ptr(),
            indices=indices.data_ptr(), block_table=block_table.data_ptr(),
            token_to_req=token_to_req.data_ptr(),
            partial_output=0, partial_lse=0, output=out_leg.data_ptr(),
            output_gate=gate.data_ptr(),
            lut=fp8_lut_f16.data_ptr() if kv_fmt != SM75_QSA_KV_FP16 else 0,
            softmax_scale=softmax_scale, output_scale=1.0,
            stride_q_row=q.stride(0), stride_q_head=q.stride(1),
            stride_k_block=kc.stride(0), stride_k_page=kc.stride(1), stride_k_head=kc.stride(2),
            stride_v_block=vc.stride(0), stride_v_page=vc.stride(1), stride_v_head=vc.stride(2),
            stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
            stride_out_row=out_leg.stride(0), stride_out_head=out_leg.stride(1),
            stride_gate_row=gate.stride(0), stride_gate_head=gate.stride(1),
            rows=rows, num_blocks=num_blocks, num_requests=num_reqs, sel_width=sel_width,
            page_size=page_size, table_width=table_width, kv_heads=kv_heads, heads=heads,
            num_splits=1, kv_format=kv_fmt, return_lse=0,
        )
        assert lib.sm75_qsa_paged_wmma(ctypes.byref(args_leg), ctypes.c_void_p(stream)) == SM75_OK

        out_lse_f32 = torch.empty(rows, heads, D, device=dev, dtype=torch.float32)
        lse_out = torch.empty(rows, heads, device=dev, dtype=torch.float32)
        args_lse = Sm75QsaPagedArgs(
            q=q.data_ptr(), k_cache=kc.data_ptr(), v_cache=vc.data_ptr(),
            indices=indices.data_ptr(), block_table=block_table.data_ptr(),
            token_to_req=token_to_req.data_ptr(),
            partial_output=0, partial_lse=lse_out.data_ptr(), output=out_lse_f32.data_ptr(),
            output_gate=0,
            lut=fp8_lut_f16.data_ptr() if kv_fmt != SM75_QSA_KV_FP16 else 0,
            softmax_scale=softmax_scale, output_scale=1.0,
            stride_q_row=q.stride(0), stride_q_head=q.stride(1),
            stride_k_block=kc.stride(0), stride_k_page=kc.stride(1), stride_k_head=kc.stride(2),
            stride_v_block=vc.stride(0), stride_v_page=vc.stride(1), stride_v_head=vc.stride(2),
            stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
            stride_out_row=out_lse_f32.stride(0), stride_out_head=out_lse_f32.stride(1),
            stride_gate_row=0, stride_gate_head=0,
            rows=rows, num_blocks=num_blocks, num_requests=num_reqs, sel_width=sel_width,
            page_size=page_size, table_width=table_width, kv_heads=kv_heads, heads=heads,
            num_splits=1, kv_format=kv_fmt, return_lse=1,
        )
        assert lib.sm75_qsa_union_page_verify_m2_8(ctypes.byref(args_lse), group_q, ctypes.c_void_p(stream)) == SM75_OK

        # Split-K = 4 + sm75_qsa_merge_splitk
        n_splits = 4
        p_out = torch.empty(n_splits, rows, heads, D, device=dev, dtype=torch.float32)
        p_lse = torch.empty(n_splits, rows, heads, device=dev, dtype=torch.float32)
        out_sk = torch.empty(rows, heads, D, device=dev, dtype=torch.float16)
        args_sk = Sm75QsaPagedArgs(
            q=q.data_ptr(), k_cache=kc.data_ptr(), v_cache=vc.data_ptr(),
            indices=indices.data_ptr(), block_table=block_table.data_ptr(),
            token_to_req=token_to_req.data_ptr(),
            partial_output=p_out.data_ptr(), partial_lse=p_lse.data_ptr(),
            output=0, output_gate=0,
            lut=fp8_lut_f16.data_ptr() if kv_fmt != SM75_QSA_KV_FP16 else 0,
            softmax_scale=softmax_scale, output_scale=1.0,
            stride_q_row=q.stride(0), stride_q_head=q.stride(1),
            stride_k_block=kc.stride(0), stride_k_page=kc.stride(1), stride_k_head=kc.stride(2),
            stride_v_block=vc.stride(0), stride_v_page=vc.stride(1), stride_v_head=vc.stride(2),
            stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
            stride_out_row=out_sk.stride(0), stride_out_head=out_sk.stride(1),
            stride_gate_row=gate.stride(0), stride_gate_head=gate.stride(1),
            rows=rows, num_blocks=num_blocks, num_requests=num_reqs, sel_width=sel_width,
            page_size=page_size, table_width=table_width, kv_heads=kv_heads, heads=heads,
            num_splits=n_splits, kv_format=kv_fmt, return_lse=0,
        )
        m_args = Sm75QsaMergeSplitkArgs(
            partial_output=p_out.data_ptr(), partial_lse=p_lse.data_ptr(),
            output_gate=gate.data_ptr(), output=out_sk.data_ptr(), out_lse=0,
            stride_out_row=out_sk.stride(0), stride_out_head=out_sk.stride(1),
            stride_gate_row=gate.stride(0), stride_gate_head=gate.stride(1),
            rows=rows, heads=heads, num_splits=n_splits, return_lse=0,
        )
        assert lib.sm75_qsa_union_page_verify_m2_8(ctypes.byref(args_sk), group_q, ctypes.c_void_p(stream)) == SM75_OK
        assert lib.sm75_qsa_merge_splitk(ctypes.byref(m_args), ctypes.c_void_p(stream)) == SM75_OK
        torch.cuda.synchronize()

        ref_o, _ = _ref_qsa_sparse_f64(
            q, k_ref_f64, v_ref_f64, indices, block_table, token_to_req,
            gate, sel_width, page_size, softmax_scale, 1.0,
        )
        ref_o_ungated, ref_lse2 = _ref_qsa_sparse_f64(
            q, k_ref_f64, v_ref_f64, indices, block_table, token_to_req,
            None, sel_width, page_size, softmax_scale, 1.0,
        )
        m1 = assert_parity(f"qsa_union.{fmt_name}.split1", out_s1, ref_o, min_cos=0.9999)
        ml = assert_parity(f"qsa_union.{fmt_name}.vs_legacy_wmma", out_s1, out_leg, min_cos=0.9999)
        mf = assert_parity(f"qsa_union.{fmt_name}.return_lse_fp32", out_lse_f32, ref_o_ungated, min_cos=0.9999)
        mlse = assert_parity(f"qsa_union.{fmt_name}.lse2", lse_out, ref_lse2, min_cos=0.9999)
        m4 = assert_parity(f"qsa_union.{fmt_name}.split4", out_sk, ref_o, min_cos=0.9999)
        results[f"union_{fmt_name}"] = {
            "split1_cos": m1["cos"],
            "vs_legacy_cos": ml["cos"],
            "fp32_cos": mf["cos"],
            "lse2_max_err": mlse["max_abs_err"],
            "split4_cos": m4["cos"],
        }

    # --- Part B: sm75_qsa_scorer_hmma_m16n8k8 (fast HMMA H=4 D=128/64 + general fallback) ---
    scorer_cases = [
        ("hmma_m1_d128_nowt", 2, 1, 4, 128, False),
        ("hmma_m4_d128_wt", 2, 4, 4, 128, True),
        ("hmma_m8_d128_wt", 2, 8, 4, 128, True),
        ("hmma_m8_d64_nowt", 1, 8, 4, 64, False),
        ("general_m3_h2_d96_wt", 1, 3, 2, 96, True),
    ]
    for cname, n_reqs, dq_len, idx_h, idx_d, use_wt in scorer_cases:
        n_toks = n_reqs * dq_len
        p_sz, tw = 16, 32
        max_cb = p_sz * tw
        n_blks = n_reqs * tw
        sc = 1.0 / math.sqrt(float(idx_d))

        q_idx = (torch.randn(n_toks, idx_h, idx_d, device=dev, dtype=torch.float16) * 0.35).contiguous()
        comp_k = (torch.randn(n_blks, p_sz, idx_d, device=dev, dtype=torch.float16) * 0.35).contiguous()
        c_bt = torch.randperm(n_blks, device=dev, dtype=torch.int32).reshape(n_reqs, tw).contiguous()
        t2r = torch.arange(n_reqs, device=dev, dtype=torch.int32).repeat_interleave(dq_len).contiguous()
        vis = torch.randint(p_sz * 4, max_cb + 1, (n_toks,), device=dev, dtype=torch.int32)
        wt = (torch.rand(n_toks, idx_h, device=dev, dtype=torch.float32) * 0.8 + 0.2).contiguous() if use_wt else None
        scores_got = torch.full((n_toks, max_cb), -999.0, device=dev, dtype=torch.float32)

        rc = lib.sm75_qsa_scorer_hmma_m16n8k8(
            q_idx.data_ptr(), comp_k.data_ptr(), c_bt.data_ptr(),
            t2r.data_ptr(), vis.data_ptr(), wt.data_ptr() if wt is not None else 0,
            scores_got.data_ptr(), n_toks, n_reqs, dq_len, idx_h, idx_d,
            p_sz, tw, max_cb, sc, ctypes.c_void_p(stream),
        )
        assert rc == SM75_OK, f"qsa_scorer {cname} rc={rc}"
        torch.cuda.synchronize()

        min_cos = 1.0
        for t in range(n_toks):
            rq = int(t2r[t].item())
            vb = int(vis[t].item())
            nb_req = (vb + p_sz - 1) // p_sz
            kf = comp_k[c_bt[rq, :nb_req].long()].reshape(nb_req * p_sz, idx_d)[:vb].double()
            dots = torch.matmul(q_idx[t].double(), kf.T)  # [idx_h, vb]
            relued = torch.clamp_min(dots, 0.0)
            if wt is not None:
                relued = relued * wt[t].double().unsqueeze(-1)
            ref_s = relued.sum(dim=0) * sc
            m = assert_parity(f"qsa_scorer.{cname}.t{t}", scores_got[t, :vb], ref_s, min_cos=0.9999)
            min_cos = min(min_cos, m["cos"])
        results[f"scorer_{cname}_min_cos"] = min_cos

    if not skip_bench:
        # Bench 1: QSA Union-Page Verify (M=8, sel_width=2048, NVFP4) vs legacy sm75_qsa_paged_wmma
        Mb, sw_b, tw_b = 8, 2048, 256
        nb_b = tw_b
        qb = (torch.randn(Mb, heads, D, device=dev, dtype=torch.float16) * 0.2).contiguous()
        gb = (torch.randn(Mb, heads, D, device=dev, dtype=torch.float16) * 0.5).contiguous()
        kc_b = torch.randint(0, 256, (nb_b, page_size, kv_heads, 144), device=dev, dtype=torch.uint8)
        vc_b = torch.randint(0, 256, (nb_b, page_size, kv_heads, 144), device=dev, dtype=torch.uint8)
        bt_b = torch.arange(nb_b, device=dev, dtype=torch.int32).unsqueeze(0).contiguous()
        t2r_b = torch.zeros(Mb, device=dev, dtype=torch.int32)
        idx_b = torch.full((Mb, sw_b + 1), -1, device=dev, dtype=torch.int32)
        shared_b = torch.arange(0, 1920, device=dev, dtype=torch.int32)
        for m in range(Mb):
            uniq = torch.arange(1920 + m * 128, 1920 + (m + 1) * 128, device=dev, dtype=torch.int32)
            idx_b[m, :sw_b] = torch.cat([shared_b, uniq], dim=0)
            idx_b[m, sw_b] = sw_b
        out_b = torch.empty(Mb, heads, D, device=dev, dtype=torch.float16)
        qargs_b = Sm75QsaPagedArgs(
            q=qb.data_ptr(), k_cache=kc_b.data_ptr(), v_cache=vc_b.data_ptr(),
            indices=idx_b.data_ptr(), block_table=bt_b.data_ptr(), token_to_req=t2r_b.data_ptr(),
            partial_output=0, partial_lse=0, output=out_b.data_ptr(), output_gate=gb.data_ptr(),
            lut=fp8_lut_f16.data_ptr(), softmax_scale=softmax_scale, output_scale=1.0,
            stride_q_row=qb.stride(0), stride_q_head=qb.stride(1),
            stride_k_block=kc_b.stride(0), stride_k_page=kc_b.stride(1), stride_k_head=kc_b.stride(2),
            stride_v_block=vc_b.stride(0), stride_v_page=vc_b.stride(1), stride_v_head=vc_b.stride(2),
            stride_indices_row=idx_b.stride(0), stride_table_req=bt_b.stride(0),
            stride_out_row=out_b.stride(0), stride_out_head=out_b.stride(1),
            stride_gate_row=gb.stride(0), stride_gate_head=gb.stride(1),
            rows=Mb, num_blocks=nb_b, num_requests=1, sel_width=sw_b,
            page_size=page_size, table_width=tw_b, kv_heads=kv_heads, heads=heads,
            num_splits=1, kv_format=SM75_QSA_KV_NVFP4, return_lse=0,
        )
        t_union = bench_event_us(lambda: lib.sm75_qsa_union_page_verify_m2_8(ctypes.byref(qargs_b), Mb, ctypes.c_void_p(stream)))
        t_wmma = bench_event_us(lambda: lib.sm75_qsa_paged_wmma(ctypes.byref(qargs_b), ctypes.c_void_p(stream)))
        results["bench_qsa_union_m8_sel2048_nvfp4"] = {
            "union_page_us": round(t_union, 2),
            "legacy_qsa_wmma_us": round(t_wmma, 2),
            "speedup": round(t_wmma / max(t_union, 1e-6), 2),
        }

        # Bench 2: QSA HMMA Scorer (M=8, 32768 comp blocks = 131K ctx) vs legacy SIMT decode scorer
        tw_s = 2048
        max_cb_s = tw_s * page_size  # 32,768 compressed blocks
        qs = torch.randn(Mb, 4, 128, device=dev, dtype=torch.float16).contiguous()
        cks = torch.randn(tw_s, page_size, 128, device=dev, dtype=torch.float16).contiguous()
        bts = torch.arange(tw_s, device=dev, dtype=torch.int32).unsqueeze(0).contiguous()
        t2rs = torch.zeros(Mb, device=dev, dtype=torch.int32)
        viss = torch.full((Mb,), max_cb_s, device=dev, dtype=torch.int32)
        scs = torch.empty(Mb, max_cb_s, device=dev, dtype=torch.float32)
        sc_s = 1.0 / math.sqrt(128.0)

        t_hmma = bench_event_us(lambda: lib.sm75_qsa_scorer_hmma_m16n8k8(
            qs.data_ptr(), cks.data_ptr(), bts.data_ptr(), t2rs.data_ptr(), viss.data_ptr(), 0,
            scs.data_ptr(), Mb, 1, Mb, 4, 128, page_size, tw_s, max_cb_s, sc_s, ctypes.c_void_p(stream),
        ))
        t_old_sc = bench_event_us(lambda: lib.sm75_qsa_mqa_paged_decode_fp16(
            qs.data_ptr(), cks.data_ptr(), bts.data_ptr(), t2rs.data_ptr(), viss.data_ptr(),
            scs.data_ptr(), Mb, 1, Mb, 4, 128, page_size, tw_s, max_cb_s, sc_s, ctypes.c_void_p(stream),
        ))
        results["bench_qsa_scorer_m8_131k"] = {
            "hmma_m16n8k8_us": round(t_hmma, 2),
            "legacy_simt_scorer_us": round(t_old_sc, 2),
            "speedup": round(t_old_sc / max(t_hmma, 1e-6), 2),
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="v0.3.0 Wave W2 SM75 11-Kernel Parity & Microbenchmark Suite")
    parser.add_argument("work_dir", nargs="?", type=Path, default=Path("/work"))
    parser.add_argument("--so", type=Path, default=None, help="Explicit path to libvllm_sm75_aot.so")
    parser.add_argument("--skip-bench", action="store_true", help="Skip microbenchmarks (parity only)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    so_path = args.so if args.so is not None else (args.work_dir / "libvllm_sm75_aot.so")
    lib = ctypes.CDLL(str(so_path))
    bind_signatures(lib)

    abi_ver = int(lib.sm75_aot_abi_version())
    assert abi_ver == 1, f"Expected backward-compatible SM75_AOT_ABI_VERSION == 1, got {abi_ver}"

    stream = int(torch.cuda.current_stream().cuda_stream)
    report = {
        "so": str(so_path),
        "abi_version": abi_ver,
        "device": torch.cuda.get_device_name(0),
        "cc": list(torch.cuda.get_device_capability(0)),
        "1_fused_qknorm_rope_kv_store": test_fused_qknorm_rope_kv_store(lib, stream, args.skip_bench),
        "2_gdn_wy_prefill": test_gdn_wy_prefill(lib, stream, args.skip_bench),
        "3_fa2_d256_paged_prefill": test_fa2_d256_paged_prefill(lib, stream, args.skip_bench),
        "4_skinny_moe_nvfp4": test_skinny_moe_nvfp4(lib, stream, args.skip_bench),
        "5_transposed_tc_gemm": test_transposed_tc_gemm(lib, stream, args.skip_bench),
        "6_qsa_union_and_scorer": test_qsa_union_and_scorer(lib, stream, args.skip_bench),
    }
    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
