/* SPDX-License-Identifier: Apache-2.0 */
/* Frozen C-ABI v1 contract for libvllm_sm75_aot.so (ZERO PyTorch / Python deps). */
#ifndef SM75_AOT_H
#define SM75_AOT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM75_AOT_ABI_VERSION 1

typedef int32_t Sm75Status;
typedef void*   Sm75Stream; /* cudaStream_t */

typedef enum {
    SM75_OK                = 0,
    SM75_ERR_INVALID_ARG   = -1,
    SM75_ERR_UNSUPPORTED   = -2,
    SM75_ERR_CUDA          = -3,
    SM75_ERR_DEVICE_ARCH   = -4
} Sm75StatusCode;

typedef enum {
    SM75_DTYPE_F16  = 0,
    SM75_DTYPE_F32  = 1,
    SM75_DTYPE_BF16 = 2,
    SM75_DTYPE_I32  = 3,
    SM75_DTYPE_I64  = 4,
    SM75_DTYPE_U8   = 5
} Sm75DType;

typedef enum {
    SM75_QSA_KV_FP16  = 0,
    SM75_QSA_KV_FP8   = 1,
    SM75_QSA_KV_NVFP4 = 2
} Sm75QsaKvFormat;

/* ========================================================================= */
/* 0. ABI Handshake & Device Verification                                    */
/* ========================================================================= */
int32_t    sm75_aot_abi_version(void);
Sm75Status sm75_aot_verify_device(int32_t device_id);

/* ========================================================================= */
/* 1. Fused SM75 Warp-Level MoE Top-K Softmax + token_alpha (0 B LMEM)       */
/* ========================================================================= */
typedef struct {
    const void* gating_output; /* [num_tokens, num_experts] contiguous F16/F32/BF16 */
    float*      topk_weights;  /* [num_tokens, top_k] contiguous FP32 */
    void*       topk_ids;      /* [num_tokens, top_k] contiguous I32/I64 */
    int64_t     num_tokens;
    int32_t     num_experts;   /* (0, 512] */
    int32_t     top_k;         /* (0, 32] */
    int32_t     k_train;       /* (0, 32] */
    int32_t     gate_dtype;    /* Sm75DType: F16/F32/BF16 */
    int32_t     id_dtype;      /* Sm75DType: I32/I64 */
    float       alpha_max;     /* <= 0 disables cap */
} Sm75TopkSoftmaxArgs;

Sm75Status sm75_topk_softmax_token_alpha(const Sm75TopkSoftmaxArgs* args, Sm75Stream stream);

/* ========================================================================= */
/* 2. Direct UVA/IPC Symmetric-Memory DCP2/4 FP32 LSE All-to-All Reduce      */
/* ========================================================================= */
typedef struct {
    const float*   partial_output;      /* [T, H_total, D] FP32 */
    const void*    partial_lse;         /* [T, H_total] F32/F16/BF16 */
    const int32_t* seq_lens;            /* optional [num_seqs] I32 */
    const int32_t* query_start_loc;     /* optional [num_seqs + 1] I32 */
    const int64_t* peer_output_ptrs;    /* device [world_size] raw ptrs */
    const int64_t* peer_lse_ptrs;       /* device [world_size] raw ptrs */
    const int64_t* peer_signal_ptrs;    /* device [world_size] raw ptrs */
    const float*   received_output;     /* local staging [2, world, max_T, H_rank, D] */
    const float*   received_lse;        /* local staging [2, world, max_T, H_rank] */
    const uint32_t* received_signal;    /* local staging [2, world] */
    int64_t*       epoch;               /* device [1] monotonic counter */
    float*         combined_output;     /* [T, H_rank, D] FP32 contiguous */
    int64_t        num_tokens;
    int64_t        max_num_tokens;
    int64_t        num_seqs;
    int64_t        total_heads;
    int64_t        head_dim;
    int64_t        output_token_stride;
    int64_t        lse_token_stride;
    int32_t        world_size;
    int32_t        rank;
    int32_t        lse_dtype;           /* Sm75DType: F32/F16/BF16 */
    int32_t        is_lse_base_on_e;    /* 1 if natural log, 0 if log2 */
} Sm75DirectDcpArgs;

Sm75Status sm75_dcp_direct_a2a_lse_reduce(const Sm75DirectDcpArgs* args, Sm75Stream stream);

/* ========================================================================= */
/* 3. SM75 WMMA QSA Sparse Paged Attention (FP16 / FP8 / NVFP4) + Split-K    */
/* ========================================================================= */
typedef struct {
    const void* q;                 /* FP16 [rows, heads, 256] */
    const void* k_cache;           /* [num_blocks, page_size, kv_heads, 256|144] */
    const void* v_cache;
    const int32_t* indices;        /* [rows, sel_width + 1] I32 */
    const int32_t* block_table;    /* [num_reqs, table_width] I32 */
    const int32_t* token_to_req;   /* [rows] I32 */
    void*       partial_output;    /* FP32 [num_splits, rows, heads, 256] (if num_splits > 1) */
    void*       partial_lse;       /* FP32 [num_splits, rows, heads] (or [rows, heads] if num_splits==1 && return_lse) */
    void*       output;            /* FP32 if return_lse else FP16 [rows, heads, 256] */
    const void* output_gate;       /* FP16 [rows, heads, 256] (used when num_splits==1 && !return_lse) */
    const void* lut;               /* FP16 [256] required for FP8/NVFP4 */
    float       softmax_scale;
    float       output_scale;      /* applied during stage 1 (both num_splits==1 and num_splits>1) */
    int64_t     stride_q_row;
    int64_t     stride_q_head;
    int64_t     stride_k_block;
    int64_t     stride_k_page;
    int64_t     stride_k_head;
    int64_t     stride_v_block;
    int64_t     stride_v_page;
    int64_t     stride_v_head;
    int64_t     stride_indices_row;
    int64_t     stride_table_req;
    int64_t     stride_out_row;
    int64_t     stride_out_head;
    int64_t     stride_gate_row;
    int64_t     stride_gate_head;
    int32_t     rows;
    int32_t     num_blocks;
    int32_t     num_requests;
    int32_t     sel_width;
    int32_t     page_size;
    int32_t     table_width;
    int32_t     kv_heads;
    int32_t     heads;
    int32_t     num_splits;
    int32_t     kv_format;         /* Sm75QsaKvFormat */
    int32_t     return_lse;        /* 0 or 1 */
} Sm75QsaPagedArgs;

typedef struct {
    const float* partial_output;   /* [num_splits, rows, heads, 256] FP32 (output_scale already applied) */
    const float* partial_lse;      /* [num_splits, rows, heads] FP32 (log2 base) */
    const void*  output_gate;      /* optional FP16 [rows, heads, 256] (used when return_lse == 0) */
    void*        output;           /* FP32 if return_lse else FP16 [rows, heads, 256] */
    float*       out_lse;          /* optional FP32 [rows, heads] (used when return_lse == 1) */
    int64_t      stride_out_row;
    int64_t      stride_out_head;
    int64_t      stride_gate_row;
    int64_t      stride_gate_head;
    int32_t      rows;
    int32_t      heads;
    int32_t      num_splits;
    int32_t      return_lse;       /* 0: write gated FP16; 1: write FP32 + out_lse */
} Sm75QsaMergeSplitkArgs;

Sm75Status sm75_qsa_paged_wmma(const Sm75QsaPagedArgs* args, Sm75Stream stream);
Sm75Status sm75_qsa_merge_splitk(const Sm75QsaMergeSplitkArgs* args, Sm75Stream stream);

/* ========================================================================= */
/* 4. GDN Legacy Recurrent Forward + Lane-Pack (FP16 D=128 + PR#16 Ckpt)     */
/* ========================================================================= */
typedef struct {
    const void* q_in;              /* FP16 [rows, q_heads, 128] contiguous */
    const void* k_in;              /* FP16 [rows, q_heads, 128] contiguous */
    void*       q_packed;          /* FP16 [rows, q_heads, 128] lane-packed [8,16]^T */
    void*       k_packed;          /* FP16 [rows, q_heads, 128] lane-packed [8,16]^T */
    int64_t     total_rows;        /* input_batch * tokens */
    int32_t     q_heads;
} Sm75GdnPackQkArgs;

typedef struct {
    const void*    q;              /* FP16 [input_batch, tokens, q_heads, 128] */
    const void*    k;              /* FP16 [input_batch, tokens, q_heads, 128] */
    const void*    v;              /* FP16 [input_batch, tokens, v_heads, 128] */
    const float*   gate;           /* FP32 [input_batch, tokens, v_heads] */
    const float*   beta;           /* FP32 [input_batch, tokens, v_heads] */
    const float*   initial_state;  /* optional FP32 [batch, v_heads, 128, 128] */
    void*          output;         /* FP16 [input_batch, tokens, v_heads, 128] */
    float*         final_state;    /* FP32 [batch, v_heads, 128, 128] */
    const int32_t* cu_seqlens;     /* optional I32 [batch + 1] */
    const int32_t* ckpt_offsets;   /* optional I32 [batch] */
    const int32_t* ckpt_rows;      /* optional I32 [batch] */
    float*         ckpt_state;     /* optional FP32 [ckpt_capacity, v_heads, 128, 128] */
    int32_t        ckpt_capacity;
    int32_t        input_batch;
    int32_t        batch;
    int32_t        tokens;
    int32_t        q_heads;
    int32_t        v_heads;
    int32_t        warps_per_block; /* 1, 2, 4, or 8 (default 2 on SM75) */
    int32_t        packed_qk;       /* 1 if q/k are pre-packed [8,16]^T, 0 for raw layout */
    float          scale;
    int64_t        q_stride_b, q_stride_t, q_stride_h, q_stride_d;
    int64_t        k_stride_b, k_stride_t, k_stride_h, k_stride_d;
    int64_t        v_stride_b, v_stride_t, v_stride_h, v_stride_d;
    int64_t        gate_stride_b, gate_stride_t, gate_stride_h;
    int64_t        beta_stride_b, beta_stride_t, beta_stride_h;
    int64_t        state_stride_b, state_stride_h, state_stride_row, state_stride_col;
    int64_t        ckpt_stride_b, ckpt_stride_h, ckpt_stride_row, ckpt_stride_col;
} Sm75GdnForwardArgs;

Sm75Status sm75_gdn_pack_qk_fp16(const Sm75GdnPackQkArgs* args, Sm75Stream stream);
Sm75Status sm75_gdn_forward_fp16(const Sm75GdnForwardArgs* args, Sm75Stream stream);

/* ========================================================================= */
/* 5. GDN Tensor-Core Chunked Prefill (verified against gdn_chunk.cu)        */
/* ========================================================================= */
int gdn_wu_fp16(const void* k, const void* v, const void* beta, const void* g,
                void* w, void* u, const void* cu_seqlens, const void* chunk_indices,
                int NT_total, int T, int H, int Hg, void* stream);
int gdn_h_fp16(const void* k, const void* w, const void* u, const void* g,
               const void* h0, void* h, void* v_new, void* ht,
               const void* cu_seqlens, const void* chunk_offsets,
               void* ckpt_state, const void* ckpt_offsets, int ckpt_is_fp16,
               int N, int T, int H, int Hg, int V, void* stream);
int gdn_o_fp16(const void* q, const void* k, const void* v, const void* h,
               const void* g, void* o, const void* cu_seqlens, const void* chunk_indices,
               float scale, int NT_total, int T, int H, int Hg, int V, void* stream);

/* ========================================================================= */
/* 6. Agent-1: Humming SM75 Offline AOT GEMM & GPU Weight Repack             */
/* ========================================================================= */
typedef enum {
    SM75_HUMMING_DENSE       = 0,
    SM75_HUMMING_MOE_INDEXED = 1
} Sm75HummingGemmKind;

typedef enum {
    SM75_HUMMING_W_FP8_E4M3   = 0,
    SM75_HUMMING_W_NVFP4_E2M1 = 1
} Sm75HummingWeightDType;

typedef struct {
    const void*     a;                 /* FP16 [M, K] */
    const void*     b;                 /* Humming-repacked weights */
    void*           c;                 /* FP16 [M, N] or [M*top_k, N] */
    const void*     bs;                /* weight scales (E4M3 or FP32) */
    const void*     bs2;               /* optional per-tensor FP32 scale2 (NVFP4) */
    const uint32_t* sorted_ids;        /* MoE sorted token ids */
    const uint32_t* expert_ids;        /* MoE block expert ids */
    const uint32_t* num_tokens_padded; /* MoE device scalar */
    const uint32_t* expert_layout;     /* MoE expert offsets */
    const void*     routed_scale;      /* optional FP32/FP16 routed output scale (w2) */
    int32_t*        locks;             /* pre-allocated zeroed Stream-K lock buffer */
    uint32_t        shape_m;
    uint32_t        shape_n;
    uint32_t        shape_k;
    uint32_t        num_experts;       /* 0 for dense, >0 for MoE */
    uint32_t        top_k;             /* 1 for dense */
    uint32_t        num_sms;           /* 0 -> auto (56 on T10) */
    int32_t         gemm_kind;         /* Sm75HummingGemmKind */
    int32_t         weight_dtype;      /* Sm75HummingWeightDType */
    int32_t         use_routed_scale;  /* 0 or 1 */
    int32_t         use_stream_k;      /* 0 or 1 */
} Sm75HummingGemmArgs;

typedef struct {
    const void* src_weight;     /* [E, N, K_packed] uint8/int32 safetensors layout */
    void*       dst_repacked;   /* [E, K/16, N*16*bits/32] Humming SM75 int32 layout */
    int32_t     num_experts;    /* 1 for dense */
    int32_t     shape_n;
    int32_t     shape_k;
    int32_t     weight_bits;    /* 4 (NVFP4) or 8 (FP8) */
} Sm75HummingRepackArgs;

Sm75Status sm75_humming_gemm(const Sm75HummingGemmArgs* args, Sm75Stream stream);
Sm75Status sm75_humming_repack_weight(const Sm75HummingRepackArgs* args, Sm75Stream stream);
int32_t    sm75_humming_registered_kernel_count(void);

/* ========================================================================= */
/* 7. Agent-1: FlashInfer / SM75 AOT Attention (Full / SWA / DFlash2 / ViT)  */
/* ========================================================================= */
typedef enum {
    SM75_ATTN_CAUSAL_PAGED       = 0,  /* Qwen3.8 Full Attention */
    SM75_ATTN_SWA_PAGED          = 1,  /* Sliding Window Attention */
    SM75_ATTN_BIDIR_VARLEN_VIT   = 2,  /* ViT unpadded non-causal varlen */
    SM75_ATTN_DFLASH2_BLOCK      = 3   /* DFlash2/DSpark draft block attention */
} Sm75FlashAttnMode;

typedef struct {
    const void*    q;               /* FP16 [num_qo_tokens, num_qo_heads, head_dim] */
    const void*    k;               /* paged cache or varlen [num_kv_tokens, num_kv_heads, head_dim] */
    const void*    v;               /* paged cache or varlen */
    const int32_t* cu_seqlens_q;    /* [batch + 1] */
    const int32_t* cu_seqlens_kv;   /* [batch + 1] (varlen mode) */
    const int32_t* block_table;     /* [batch, max_blocks_per_seq] (paged mode) */
    const int32_t* seq_lens_kv;     /* [batch] (paged mode) */
    const void*    kv_lut;          /* optional FP16[256] LUT for FP8 KV */
    void*          output;          /* FP16 [num_qo_tokens, num_qo_heads, head_dim] */
    float*         lse;             /* optional FP32 [num_qo_tokens, num_qo_heads] */
    void*          workspace;       /* pre-allocated StaticArena scratch */
    size_t         workspace_bytes;
    int32_t        batch_size;
    int32_t        num_qo_tokens;
    int32_t        num_kv_tokens;
    int32_t        num_qo_heads;
    int32_t        num_kv_heads;
    int32_t        head_dim;        /* 72 (ViT), 128 (DFlash2/DSpark), 256 (Qwen3.8 Full) */
    int32_t        page_size;       /* 16 for paged mode */
    int32_t        max_blocks_per_seq;
    int32_t        window_left;     /* <= 0 disables SWA */
    int32_t        kv_dtype;        /* Sm75QsaKvFormat: FP16 or FP8 */
    int32_t        mode;            /* Sm75FlashAttnMode */
    float          softmax_scale;
} Sm75FlashAttnArgs;

Sm75Status sm75_flash_attn_forward(const Sm75FlashAttnArgs* args, Sm75Stream stream);

/* ========================================================================= */
/* 8. Agent-2: Qwen4 HC x5, PLE/Engram, QSA Prep, GDN Spec, P2P, Common Ops  */
/* ========================================================================= */

/* 8a. HyperConnection (HC_COUNT=4, HC_LOWRANK=256) */
Sm75Status sm75_hc_expand_streams_fp16(
    const void* hidden_in, void* streams_out, int64_t num_tokens,
    int32_t hidden_size, int32_t hc_count, Sm75Stream stream);

Sm75Status sm75_hc_pre_mix_fp16(
    const void* streams_in, const float* alpha_pre, const float* beta_pre,
    void* branch_out, int64_t num_tokens, int32_t hidden_size, int32_t hc_count,
    Sm75Stream stream);

Sm75Status sm75_hc_post_mix_fp16(
    const void* streams_in, const void* branch_in, const float* h_res,
    const float* beta_post, void* streams_out, int64_t num_tokens,
    int32_t hidden_size, int32_t hc_count, Sm75Stream stream);

Sm75Status sm75_hc_collapse_streams_fp16(
    const void* streams_in, const float* weights, void* hidden_out,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, Sm75Stream stream);

Sm75Status sm75_hc_dynamic_gates_fp16(
    const void* normed_streams, const void* phi_pre, const void* phi_post,
    const void* phi_res, const float* bias_pre, const float* bias_post,
    const float* bias_res, float alpha_scale, float* out_pre, float* out_post,
    float* out_res, int64_t num_tokens, int32_t hc_count, int32_t lowrank,
    Sm75Stream stream);

/* 8b. PLE / Engram (Pinned CPU Table Gather + Dilated Conv1d + Gate) */
Sm75Status sm75_ple_engram_gate_fuse_fp16(
    const void* hidden, const void* engram_embed, const void* w_k, const void* w_v,
    const void* rms_h_weight, const void* rms_e_weight, void* out_hidden,
    int64_t num_tokens, int32_t hidden_size, float eps, Sm75Stream stream);

Sm75Status sm75_ple_dilated_conv1d_fp16(
    const void* x_in, const void* conv_weight, void* conv_state,
    const int32_t* state_indices, void* y_out, int32_t num_tokens,
    int32_t channels, int32_t kernel_size, int32_t dilation,
    int32_t is_prefill, const int32_t* cu_seqlens, Sm75Stream stream);

/* 8c. QSA Pipeline (KV Quant Store + FP16 MQA Indexer + Persistent Top-K) */
Sm75Status sm75_qsa_kv_quant_store(
    const void* k_in, const void* v_in, const int64_t* slot_mapping,
    void* k_cache, void* v_cache, int32_t num_tokens, int32_t kv_heads,
    int32_t head_dim, int32_t page_size, int32_t kv_format,
    float k_scale, float v_scale, Sm75Stream stream);

Sm75Status sm75_qsa_mqa_indexer_fp16(
    const void* q_idx, const void* k_idx_cache, const int32_t* block_table,
    const int32_t* token_to_req, const int32_t* seq_lens, float* scores_out,
    int32_t num_tokens, int32_t idx_heads, int32_t idx_dim, int32_t page_size,
    int32_t max_blocks_per_seq, int32_t max_seq_len, float scale,
    Sm75Stream stream);

Sm75Status sm75_qsa_persistent_topk(
    const float* scores_in, const int32_t* seq_lens, int32_t* indices_out,
    int32_t num_tokens, int32_t max_seq_len, int32_t top_k, Sm75Stream stream);

/* 8d. GDN Speculative Ops (Causal Conv1d + Fused Sigmoid Gating + Rollback + DFlash2 Conv) */
Sm75Status sm75_gdn_causal_conv1d_fp16(
    const void* x_in, const void* weight, const void* bias,
    void* conv_state, const int32_t* state_indices, void* y_out,
    int32_t num_tokens, int32_t channels, int32_t kernel_size,
    int32_t silu_activation, int32_t is_prefill, const int32_t* cu_seqlens,
    Sm75Stream stream);

Sm75Status sm75_gdn_fused_sigmoid_gating(
    const void* a_in, const void* b_in, const float* a_log, const float* dt_bias,
    float* g_out, float* beta_out, int64_t num_tokens, int32_t v_heads,
    Sm75Stream stream);

Sm75Status sm75_gdn_state_rollback(
    const void* src_conv_state, void* dst_conv_state,
    const float* src_ssm_state, float* dst_ssm_state,
    const int32_t* src_slots, const int32_t* dst_slots,
    int32_t num_seqs, int32_t conv_elems_per_slot, int32_t ssm_elems_per_slot,
    Sm75Stream stream);

Sm75Status sm75_dflash2_grouped_conv_fp16(
    const void* x_in, const void* weight, void* y_out,
    int32_t batch_size, int32_t block_size, int32_t hidden_size,
    int32_t kernel_size, int32_t group_size, Sm75Stream stream);

/* 8e. Direct UVA P2P Collectives (ZERO NCCL inside Decode CUDA Graphs!) */
typedef struct {
    const void*     local_input;       /* FP16 [num_tokens, hidden_size] */
    void*           local_residual;    /* FP16 [num_tokens, hidden_size] (in/out if fused) */
    const void*     rmsnorm_weight;    /* optional FP16 [hidden_size] (NULL -> pure AR) */
    void*           output;            /* FP16 [num_tokens, hidden_size] */
    const uint64_t* peer_buf_ptrs;     /* device [world_size] UVA ptrs to staging buffers */
    const uint64_t* peer_flag_ptrs;    /* device [world_size] UVA ptrs to signal flags */
    void*           local_staging;     /* FP16 [2, world_size, max_elems] */
    uint32_t*       local_flags;       /* [2, world_size] */
    uint64_t*       epoch;             /* device [1] monotonic counter */
    int64_t         num_tokens;
    int32_t         hidden_size;
    int32_t         world_size;        /* 2, 4, or 8 */
    int32_t         rank;
    int32_t         pix_group_size;    /* 2 on Switchtec 4052 pairs, else world_size */
    float           eps;
} Sm75P2pAllReduceArgs;

Sm75Status sm75_p2p_allreduce_fp16_residual_rmsnorm(
    const Sm75P2pAllReduceArgs* args, Sm75Stream stream);

/* 8f. Common Elementwise, RoPE 3D Interleaved, Sampler */
Sm75Status sm75_rmsnorm_fp16(
    const void* x, const void* weight, void* out,
    int64_t num_tokens, int32_t hidden_size, float eps, int32_t add_unit_offset,
    Sm75Stream stream);

Sm75Status sm75_fused_add_rmsnorm_fp16(
    void* x_inout, void* residual_inout, const void* weight,
    int64_t num_tokens, int32_t hidden_size, float eps, int32_t add_unit_offset,
    Sm75Stream stream);

Sm75Status sm75_qk_rmsnorm_fp16(
    void* qk_inout, const void* weight, int64_t num_tokens,
    int32_t num_heads, int32_t head_dim, float eps, int32_t add_unit_offset,
    Sm75Stream stream);

Sm75Status sm75_silu_and_mul_fp16(
    const void* gate_up, void* out, int64_t num_tokens, int32_t inter_size,
    Sm75Stream stream);

Sm75Status sm75_interleaved_mrope_3d_fp16(
    void* q_inout, void* k_inout, const int32_t* pos_ids_3d, /* [3, num_tokens] */
    const float* cos_sin_cache, /* [max_pos, rotary_dim] interleaved (cos, sin) */
    int64_t num_tokens, int32_t num_q_heads, int32_t num_k_heads,
    int32_t head_dim, int32_t rotary_dim,
    int32_t mrope_sec_t, int32_t mrope_sec_h, int32_t mrope_sec_w,
    Sm75Stream stream);

Sm75Status sm75_argmax_fp16(
    const void* logits, int32_t* out_ids, int32_t batch_size, int32_t vocab_size,
    Sm75Stream stream);

/* ========================================================================= */
/* 9. Agent-5 / R2-04: Vision ViT Helper Kernels (8-Image Multimodal)        */
/* ========================================================================= */
Sm75Status sm75_vit_pos_embed_bilinear_fp16(
    const void* patch_in, const void* pos_table, const int32_t* grid_thw,
    void* out, int32_t num_images, int32_t total_patches,
    int32_t hidden_size, int32_t table_grid_h, int32_t table_grid_w,
    int32_t spatial_merge_size, Sm75Stream stream);

Sm75Status sm75_vit_rope_2d_fp16(
    void* q_inout, void* k_inout, const float* cos_sin_2d,
    int32_t total_patches, int32_t num_heads, int32_t head_dim,
    Sm75Stream stream);

Sm75Status sm75_vit_deepstack_inject_fp16(
    void* hidden_inout, const void* visual_embeds, const int32_t* visual_token_indices,
    int32_t num_visual_tokens, int32_t hidden_size, Sm75Stream stream);

/* 9b. R2-04 (Contract C-R2): Exact ViT LayerNorm + Fused Bias/GELU Kernels  */
Sm75Status sm75_vit_layernorm_fp16(
    const void* x,          /* FP16 [num_rows, hidden_size] */
    const void* weight,     /* optional FP16 [hidden_size] (NULL -> 1.0f) */
    const void* bias,       /* optional FP16 [hidden_size] (NULL -> 0.0f) */
    void*       out,        /* FP16 [num_rows, hidden_size] (may alias x) */
    int64_t     num_rows,
    int32_t     hidden_size,
    float       eps,
    Sm75Stream  stream);

/* act_mode: 0 = identity (bias add only),
 *           1 = gelu_pytorch_tanh (0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))),
 *           2 = gelu_exact (0.5*x*(1 + erff(x * rsqrt(2)))) */
Sm75Status sm75_vit_bias_act_fp16(
    void*       x_inout,    /* FP16 [num_rows, cols] in-place */
    const void* bias,       /* optional FP16 [cols] (NULL -> skip bias add) */
    int64_t     num_rows,
    int32_t     cols,
    int32_t     act_mode,
    Sm75Stream  stream);

/* ========================================================================= */
/* 10. Phase 4: Full 40L Qwen4-35B-A3B / 64L Qwen3.8 Real-Weight Glue Ops    */
/* ========================================================================= */

/* 10a. Embedding lookup + HC multi-stream replicate ([T] -> [T, hc_count * H]) */
Sm75Status sm75_embedding_lookup_hc_fp16(
    const void* embed_table, const int32_t* token_ids, void* out_hc_streams,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, Sm75Stream stream);

/* 10b. Exact NVIDIA GatedResidual HyperConnection ops (ops/hc.py) */
Sm75Status sm75_hc_combine_norm_fp16(
    const void* residual,       /* FP16 [T, hc_count * H] */
    const void* block_out,      /* optional FP16 [T, H]; NULL skips combine (.mix()) */
    const void* inj_logits,     /* optional FP16 [T, hc_count]; NULL uses unit weight */
    const void* norm_w,         /* optional FP16 [hc_count * H]; NULL skips norm (.combine()) */
    void*       out_res,        /* optional FP16 [T, hc_count * H] (may alias residual) */
    void*       out_xn,         /* optional FP16 [T, hc_count * H] (requires norm_w != NULL) */
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, float eps, Sm75Stream stream);

Sm75Status sm75_hc_silu_div_fp16(
    const void* x_in, void* y_out, int64_t num_tokens, int32_t dim,
    int32_t hc_count, Sm75Stream stream);

Sm75Status sm75_hc_gate_mix_fp16(
    const void* xn, const void* gate, void* block_out,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, Sm75Stream stream);

/* 10c. Exact Layer-1 PLE/Engram gate + dilated causal short conv1d (common/ops/ple.py) */
Sm75Status sm75_ple_gate_fp16(
    const void* key,            /* FP16 [T, hc_count * H] */
    const void* value,          /* FP16 [T, H] */
    const void* hidden,         /* FP16 [T, hc_count * H] */
    const void* norm_key_w,     /* FP16 [hc_count * H] */
    const void* norm_query_w,   /* FP16 [hc_count * H] */
    const void* norm_conv_w,    /* FP16 [hc_count * H] */
    void*       gated_out,      /* FP16 [T, hc_count * H] */
    void*       conv_in_out,    /* FP16 [T, hc_count * H] */
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, float eps, Sm75Stream stream);

Sm75Status sm75_ple_dilated_conv_add_fp16(
    const void*    conv_in,        /* FP16 [T, C] */
    const void*    conv_w,         /* FP16 [C, kernel_size] */
    void*          conv_state,     /* FP16 [max_seqs, (kernel_size - 1) * dilation, C] */
    const void*    gated_in,       /* FP16 [T, C] */
    void*          hidden_inout,   /* FP16 [T, C] (in-place += gated_in + silu(conv_out)) */
    const int32_t* state_indices,  /* I32 [num_seqs] */
    const int32_t* cu_seqlens,     /* optional I32 [num_seqs + 1] (required when is_prefill != 0) */
    int32_t num_tokens, int32_t num_seqs, int32_t channels,
    int32_t kernel_size, int32_t dilation, int32_t is_prefill, Sm75Stream stream);

/* 10d. Exact GDN split + L2-norm on Q/K + RMSNormGated(o, z) */
Sm75Status sm75_gdn_split_l2norm_fp16(
    const void* conv_qkv, void* q_out, void* k_out, void* v_out,
    int64_t num_tokens, int32_t q_heads, int32_t v_heads, int32_t head_dim,
    float eps, Sm75Stream stream);

Sm75Status sm75_gdn_rmsnorm_silu_gate_fp16(
    const void* o_in, const void* z_in, const void* norm_w, void* out,
    int64_t num_tokens, int32_t v_heads, int32_t head_dim, float eps, Sm75Stream stream);

Sm75Status sm75_gdn_rmsnorm_sigmoid_gate_fp16(
    const void* o_in, const void* z_in, const void* norm_w, void* out,
    int64_t num_tokens, int32_t v_heads, int32_t head_dim, float eps, Sm75Stream stream);

/* 10e. Exact QSA Q/Gate split + NeoX partial RoPE (up to 1M positions, zero table) */
Sm75Status sm75_qsa_split_qgate_fp16(
    const void* q_gate_in, void* q_out, void* gate_out,
    int64_t num_tokens, int32_t num_heads, int32_t head_dim, Sm75Stream stream);

Sm75Status sm75_qsa_neox_partial_rope_fp16(
    void* q_inout, void* k_inout, const int32_t* positions,
    int64_t num_tokens, int32_t num_q_heads, int32_t num_k_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, Sm75Stream stream);

/* 10f. Exact EP4 MoE token alignment (Humming INDEXED block_m=16) + scatter-add + shared expert */
Sm75Status sm75_moe_align_ep_tokens(
    const int32_t* topk_ids,          /* I32 [num_tokens, top_k] */
    uint32_t*      sorted_ids,        /* U32 [max_padded_tokens] (sentinel = num_tokens * top_k) */
    uint32_t*      expert_ids,        /* U32 [max_padded_tokens / block_size] (local 0..num_local-1) */
    uint32_t*      num_tokens_padded, /* U32 [1] */
    int32_t num_tokens, int32_t top_k, int32_t expert_start,
    int32_t num_local_experts, int32_t block_size, Sm75Stream stream);

Sm75Status sm75_moe_scatter_add_shared_fp16(
    const void*    moe_w2_out,        /* FP16 [num_tokens, top_k, H] (already router-weighted) */
    const int32_t* topk_ids,          /* I32 [num_tokens, top_k] */
    const void*    shared_out,        /* optional FP16 [num_tokens, H] */
    const void*    shared_gate_logit, /* optional FP16 [num_tokens] (sigmoid applied) */
    void*          out_hidden,        /* FP16 [num_tokens, H] */
    int64_t num_tokens, int32_t top_k, int32_t hidden_size,
    int32_t expert_start, int32_t num_local_experts, Sm75Stream stream);

/* 10g. Local vocab-sharded argmax with max logit value (TP4 8-byte reduce) + FP8 block dequant */
Sm75Status sm75_argmax_with_val_fp16(
    const void* logits, int32_t* out_ids, float* out_vals,
    int32_t batch_size, int32_t vocab_size, int32_t vocab_offset, Sm75Stream stream);

Sm75Status sm75_fp8_dequant_f16(
    const uint8_t* src_fp8, const void* scale_inv, int32_t scale_is_bf16,
    void* dst_f16, int32_t rows, int32_t cols, int32_t block_r, int32_t block_c,
    Sm75Stream stream);

/* ========================================================================= */
/* 11. Waves 1-3: Prefill, Decode Fusion, DCP2/4, Speculative & DFlash2-7    */
/* ========================================================================= */

/* 11a. Wave 1: GDN chunk-local cumsum (BT=64) + optional chunk metadata     */
Sm75Status sm75_gdn_chunk_local_cumsum_fp32(
    const float*   g_in,          /* FP32 [total_tokens, num_v_heads] */
    float*         g_cumsum,      /* FP32 [total_tokens, num_v_heads] (may alias g_in) */
    const int32_t* cu_seqlens,    /* optional I32 [num_seqs + 1] (NULL -> equal/single seq) */
    int32_t*       chunk_indices, /* optional output I32 [2 * nt_total] = (seq_id, local_chunk_id) */
    int32_t*       chunk_offsets, /* optional output I32 [num_seqs + 1] */
    int32_t        total_tokens,
    int32_t        num_seqs,
    int32_t        num_v_heads,
    int32_t        nt_total,      /* total chunks across all seqs (0 -> auto when chunk_indices==NULL) */
    Sm75Stream     stream);

/* 11b. Wave 1: QSA Tensor-Core Prefill & Indexer helpers                    */
Sm75Status sm75_qsa_relu_sum_4heads_fp16(
    const void*    raw_scores,      /* FP16 [num_rows, 4, kv_len] */
    const int32_t* vis_lens,        /* optional I32 [num_rows] (NULL -> unmasked) */
    float*         out_scores,      /* FP32 [num_rows, total_kv_stride] */
    int32_t        num_rows,
    int32_t        kv_len,
    int32_t        kv_offset,
    int32_t        total_kv_stride,
    float          scale,
    Sm75Stream     stream);

Sm75Status sm75_qsa_dequant_kv_range_fp16(
    const void*    k_cache,         /* paged [num_blocks, page_size, kv_heads, row_elems] */
    const void*    v_cache,         /* optional paged V cache (NULL -> K-only gather/dequant) */
    const int32_t* block_table_row, /* I32 [table_width] for one sequence */
    const int32_t* token_indices,   /* optional I32 [kv_tile] logical pos (NULL -> kv_start + i) */
    const void*    lut,             /* optional FP16 [256] LUT for FP8/NVFP4 (NULL -> software FP8) */
    void*          k_out,           /* FP16 [kv_tile, head_dim] */
    void*          v_out,           /* optional FP16 [kv_tile, head_dim] */
    int32_t        kv_start,
    int32_t        kv_tile,
    int32_t        num_blocks,
    int32_t        page_size,
    int32_t        table_width,
    int32_t        kv_heads,
    int32_t        kv_head_idx,
    int32_t        head_dim,
    int32_t        kv_format,       /* Sm75QsaKvFormat */
    Sm75Stream     stream);

Sm75Status sm75_qsa_prefill_softmax_mask_fp16(
    const void*    scores_in,       /* FP16 (scores_is_fp32==0) or FP32 (scores_is_fp32!=0) [q_tile*H, kv_tile] */
    const int32_t* q_positions,     /* optional I32 [q_tile] (NULL -> q_start_pos + q) */
    const int32_t* kv_positions,    /* optional I32 [kv_tile] (NULL -> kv_start_pos + j; <0 masked) */
    float*         row_max,         /* FP32 [q_tile * num_heads] running max (log2 scale) */
    float*         row_sum,         /* FP32 [q_tile * num_heads] running exp2 sum */
    void*          p_out_f16,       /* FP16 [q_tile * num_heads, kv_tile] probabilities */
    float*         o_acc_f32,       /* optional FP32 [q_tile * num_heads, head_dim] rescaled in-place */
    int32_t        q_tile,
    int32_t        num_heads,
    int32_t        kv_tile,
    int32_t        head_dim,
    int32_t        q_start_pos,
    int32_t        kv_start_pos,
    int32_t        causal,          /* 1 -> mask kv_pos > q_pos, 0 -> only mask kv_pos < 0 */
    int32_t        is_first_tile,   /* 1 -> init row_max/row_sum & zero o_acc_f32 */
    int32_t        scores_is_fp32,  /* 0 -> FP16 scores_in, 1 -> FP32 scores_in */
    float          softmax_scale,
    Sm75Stream     stream);

Sm75Status sm75_qsa_online_softmax_update_fp32(
    const float*   scores_f32,      /* FP32 [q_tile * num_heads, kv_tile] */
    const int32_t* q_positions,     /* optional I32 [q_tile] */
    const int32_t* kv_positions,    /* optional I32 [kv_tile] */
    float*         row_max,         /* FP32 [q_tile * num_heads] */
    float*         row_sum,         /* FP32 [q_tile * num_heads] */
    void*          p_out_f16,       /* FP16 [q_tile * num_heads, kv_tile] */
    float*         o_acc_f32,       /* optional FP32 [q_tile * num_heads, head_dim] */
    int32_t        q_tile,
    int32_t        num_heads,
    int32_t        kv_tile,
    int32_t        head_dim,
    int32_t        q_start_pos,
    int32_t        kv_start_pos,
    int32_t        causal,
    int32_t        is_first_tile,
    float          softmax_scale,
    Sm75Stream     stream);

Sm75Status sm75_qsa_prefill_finalize_gate_fp16(
    const float* o_acc_f32,         /* FP32 [num_rows, head_dim] (num_rows = q_tile * num_heads) */
    const float* row_max,           /* FP32 [num_rows] (log2 scale) */
    const float* row_sum,           /* FP32 [num_rows] */
    const void*  output_gate,       /* optional FP16 [num_rows, head_dim] (used when return_lse == 0) */
    void*        output,            /* FP32 if return_lse else FP16 [num_rows, head_dim] */
    float*       out_lse,           /* optional FP32 [num_rows] (log2 base, used when return_lse == 1) */
    int32_t      num_rows,
    int32_t      head_dim,
    float        output_scale,
    int32_t      return_lse,        /* 0 -> gated FP16, 1 -> FP32 + log2 LSE */
    Sm75Stream   stream);

/* 11c. Wave 1: Compact Multi-CTA EP MoE Align, Gather, SiLU*Mul & Scatter-Add */
Sm75Status sm75_moe_align_ep_compact(
    const int32_t* topk_ids,            /* I32 [num_tokens, top_k] */
    const float*   topk_weights,        /* optional FP32 [num_tokens, top_k] */
    uint32_t*      sorted_ids,          /* U32 [max_padded] (compact_id or sentinel=compact_cap) */
    uint32_t*      expert_ids,          /* U32 [max_padded / block_size] (local 0..num_local-1) */
    uint32_t*      num_tokens_padded,   /* U32 [1] */
    uint32_t*      num_local_routes,    /* U32 [1] (exact unpadded local route count) */
    int32_t*       token_compact_slots, /* I32 [num_tokens * top_k] (compact_id if local else -1) */
    int32_t*       compact_src_tokens,  /* optional I32 [compact_cap] (orig token index 0..num_tokens-1) */
    float*         compact_weights,     /* optional FP32 [compact_cap] (router weight per compact route) */
    uint32_t*      workspace,           /* optional U32 [3 * num_local_experts] (NULL -> single-CTA) */
    int32_t        num_tokens,
    int32_t        top_k,
    int32_t        expert_start,
    int32_t        num_local_experts,
    int32_t        block_size,          /* 16 or 64 */
    int32_t        compact_cap,         /* <=0 defaults to num_tokens * top_k */
    Sm75Stream     stream);

Sm75Status sm75_moe_gather_compact_fp16(
    const void*     x_in,               /* FP16 [num_tokens, hidden_size] */
    const int32_t*  compact_src_tokens, /* I32 [compact_cap] */
    const uint32_t* num_local_routes,   /* device U32 [1] */
    void*           a_compact_out,      /* FP16 [compact_cap, hidden_size] */
    int32_t         compact_cap,
    int32_t         hidden_size,
    Sm75Stream      stream);

Sm75Status sm75_silu_and_mul_compact_fp16(
    const void*     gate_up,            /* FP16 [compact_cap, 2 * inter_size] */
    void*           out,                /* FP16 [compact_cap, inter_size] */
    const uint32_t* num_local_routes,   /* device U32 [1] */
    int32_t         compact_cap,
    int32_t         inter_size,
    Sm75Stream      stream);

Sm75Status sm75_moe_scatter_add_compact_fp16(
    const void*    moe_w2_compact,      /* FP16 [compact_cap, hidden_size] (router-weighted) */
    const int32_t* token_compact_slots, /* I32 [num_tokens, top_k] (>=0 compact_id, -1 non-local) */
    const void*    shared_out,          /* optional FP16 [num_tokens, hidden_size] */
    const void*    shared_gate_logit,   /* optional FP16 [num_tokens] (sigmoid applied) */
    void*          out_hidden,          /* FP16 [num_tokens, hidden_size] */
    int64_t        num_tokens,
    int32_t        top_k,
    int32_t        hidden_size,
    Sm75Stream     stream);

/* 11d. Wave 1: M-Bucketed Humming AOT Tile Selection & Block-M Launch       */
uint32_t sm75_humming_select_block_m(
    int32_t  gemm_kind,
    int32_t  weight_dtype,
    uint32_t num_experts,
    uint32_t shape_m,
    uint32_t shape_n,
    uint32_t shape_k,
    int32_t  use_routed_scale,
    int32_t  use_stream_k);

Sm75Status sm75_humming_gemm_bm(
    const Sm75HummingGemmArgs* args,
    uint32_t                   preferred_block_m, /* 0 -> auto M-bucket; 16 or 64 -> explicit */
    Sm75Stream                 stream);

/* 11e. Wave 2: Indexed GDN Forward (1-Launch CUDA Graph + Fast Decode-1)    */
Sm75Status sm75_gdn_forward_indexed_fp16(
    const Sm75GdnForwardArgs* args,
    const int32_t*            state_indices,  /* optional I32 [args->batch] (<0 skips; NULL -> 0..batch-1) */
    int32_t                   max_seq_tokens, /* 1 -> zero-pack fast decode path; <=0 -> general */
    Sm75Stream                stream);

/* 11f. Wave 2: Single-CTA Fused P2P AR+HC, FP32 P2P AR, FP16 P2P AllGather  */
Sm75Status sm75_p2p_allreduce_hc_combine_norm_fp16(
    const Sm75P2pAllReduceArgs* p2p_args, /* local_input, optional output, peer ptrs, staging, flags, epoch */
    const void*                 residual, /* optional FP16 [T, hc_count * H] (NULL -> pure 1-CTA AR) */
    const void*                 inj_logits, /* optional FP16 [T, hc_count] (NULL -> 1.0) */
    const void*                 norm_w,   /* optional FP16 [hc_count * H] (NULL -> skip norm) */
    void*                       out_res,  /* optional FP16 [T, hc_count * H] (may alias residual) */
    void*                       out_xn,   /* optional FP16 [T, hc_count * H] (requires norm_w != NULL) */
    int32_t                     hc_count,
    Sm75Stream                  stream);

Sm75Status sm75_p2p_allreduce_fp32(
    const float*    local_input,    /* FP32 [elems] */
    float*          output,         /* FP32 [elems] (may alias local_input) */
    const uint64_t* peer_buf_ptrs,  /* device [world_size] UVA ptrs to FP32 staging */
    const uint64_t* peer_flag_ptrs, /* device [world_size] UVA ptrs to uint32 flags */
    float*          local_staging,  /* FP32 [2, world_size, max_elems] */
    uint32_t*       local_flags,    /* [2, world_size] */
    uint64_t*       epoch,          /* device [1] monotonic counter */
    int64_t         elems,
    int32_t         world_size,
    int32_t         rank,
    Sm75Stream      stream);

Sm75Status sm75_p2p_allgather_fp16(
    const void*     local_input,    /* FP16 [num_rows, local_row_elems] */
    void*           output,         /* FP16 [num_rows, world_size * local_row_elems] */
    const uint64_t* peer_buf_ptrs,  /* device [world_size] UVA ptrs to FP16 staging */
    const uint64_t* peer_flag_ptrs, /* device [world_size] UVA ptrs to uint32 flags */
    void*           local_staging,  /* FP16 [2, world_size, max_elems] */
    uint32_t*       local_flags,    /* [2, world_size] */
    uint64_t*       epoch,          /* device [1] monotonic counter */
    int64_t         num_rows,
    int32_t         local_row_elems,
    int32_t         world_size,
    int32_t         rank,
    Sm75Stream      stream);

/* 11g. Wave 2: Decode GEMV, Vocab-Parallel Embed, GPU Top-K & Sampling      */
Sm75Status sm75_fp16_gemv_nt(
    const void* a, /* FP16 [M, K] row-major */
    const void* b, /* FP16 [N, K] row-major */
    void*       c, /* FP16 [M, N] row-major */
    int32_t     m,
    int32_t     n,
    int32_t     k,
    Sm75Stream  stream);

Sm75Status sm75_vocab_parallel_embed_hc_fp16(
    const void*    embed_table,    /* FP16 [vocab_end - vocab_start, hidden_size] */
    const int32_t* token_ids,      /* I32 [num_tokens] */
    void*          out_hc_streams, /* FP16 [num_tokens, hc_count * hidden_size] */
    int64_t        num_tokens,
    int32_t        hidden_size,
    int32_t        hc_count,
    int32_t        vocab_start,
    int32_t        vocab_end,
    Sm75Stream     stream);

Sm75Status sm75_topk_vocab_fp16(
    const void* logits,       /* FP16 [batch_size, vocab_size] */
    int32_t*    out_ids,      /* I32 [batch_size, top_k] (global ids = vocab_offset + local_idx) */
    float*      out_vals,     /* FP32 [batch_size, top_k] (sorted descending) */
    int32_t     batch_size,
    int32_t     vocab_size,
    int32_t     vocab_offset,
    int32_t     top_k,        /* 1 <= top_k <= 256 */
    Sm75Stream  stream);

Sm75Status sm75_apply_rep_penalty_and_sample_fp16(
    void*           logits_inout,      /* FP16 [batch_size, vocab_size] */
    const int32_t*  penalty_token_ids, /* optional I32 [batch_size, max_penalty_len] */
    const int32_t*  penalty_lens,      /* optional I32 [batch_size] */
    const float*    rep_penalties,     /* optional FP32 [batch_size] (NULL -> 1.0) */
    const float*    temperatures,      /* optional FP32 [batch_size] (NULL -> 0.0 greedy) */
    const int32_t*  top_ks,            /* optional I32 [batch_size] (NULL or <=0 -> 256) */
    const float*    top_ps,            /* optional FP32 [batch_size] (NULL -> 1.0) */
    const float*    min_ps,            /* optional FP32 [batch_size] (NULL -> 0.0) */
    const uint64_t* seeds,             /* optional U64 [batch_size] */
    int32_t*        out_token_ids,     /* optional I32 [batch_size] (full GPU sample) */
    float*          out_probs,         /* optional FP32 [batch_size] */
    int32_t*        out_topk_ids,      /* optional I32 [batch_size, extract_k] (TP merge) */
    float*          out_topk_vals,     /* optional FP32 [batch_size, extract_k] (TP merge) */
    int32_t         batch_size,
    int32_t         vocab_size,
    int32_t         vocab_offset,
    int32_t         max_penalty_len,
    int32_t         extract_k,
    Sm75Stream      stream);

/* 11h. Wave 2: QSA DCP2/4 Index Localization & FP32->FP16 Output Gate       */
Sm75Status sm75_qsa_dcp_localize_packed_i32(
    const int32_t* src_indices,    /* I32 [num_rows, stride_src_row], valid_count at [row, sel_width] */
    int32_t*       dst_indices,    /* I32 [num_rows, stride_dst_row], kept written at [row, sel_width] */
    int32_t*       dst_counts,     /* optional I32 [num_rows] */
    int64_t        stride_src_row,
    int64_t        stride_dst_row,
    int32_t        num_rows,
    int32_t        sel_width,
    int32_t        dcp_world_size,
    int32_t        dcp_rank,
    int32_t        interleave_size,
    Sm75Stream     stream);

Sm75Status sm75_qsa_dcp_gate_f32_to_f16(
    const float* merged_f32,   /* FP32 [total_elems] */
    const void*  output_gate,  /* FP16 (gate_is_fp32==0) or FP32 (gate_is_fp32!=0) [total_elems] */
    void*        out_f16,      /* FP16 [total_elems] */
    int64_t      total_elems,
    int32_t      gate_is_fp32,
    Sm75Stream   stream);

/* 11i. Wave 3: Zero-Copy Speculative Verify (GDN SSM, GDN Conv, PLE Conv)   */
Sm75Status sm75_gdn_spec_verify_fp16(
    const void*    q,                   /* FP16 [total_tokens, q_heads, 128] */
    const void*    k,                   /* FP16 [total_tokens, q_heads, 128] */
    const void*    v,                   /* FP16 [total_tokens, v_heads, 128] */
    const float*   gate,                /* FP32 [total_tokens, v_heads] */
    const float*   beta,                /* FP32 [total_tokens, v_heads] */
    float*         ssm_state,           /* FP32 [max_spec_seqs, max_spec_slots, v_heads, 128, 128] */
    void*          output,              /* FP16 [total_tokens, v_heads, 128] */
    const int32_t* seq_state_indices,   /* optional I32 [num_seqs] (NULL -> 0..num_seqs-1; <0 skips) */
    const int32_t* prev_accepted_slots, /* I32 [num_seqs] (<0 -> zero initial state) */
    const int32_t* cu_seqlens,          /* optional I32 [num_seqs + 1] (NULL -> uniform tokens_per_seq) */
    int32_t        num_seqs,
    int32_t        tokens_per_seq,
    int32_t        max_spec_slots,
    int32_t        q_heads,
    int32_t        v_heads,
    float          scale,
    Sm75Stream     stream);

Sm75Status sm75_gdn_causal_conv1d_spec_fp16(
    const void*    x_in,                /* FP16 [total_tokens, channels] */
    const void*    weight,              /* FP16 [channels, kernel_size] */
    const void*    bias,                /* optional FP16 [channels] */
    void*          conv_state,          /* FP16 [max_seqs, state_buf_len, channels] */
    const int32_t* state_indices,       /* optional I32 [num_seqs] (NULL -> 0..num_seqs-1; <0 skips) */
    const int32_t* prev_accepted_slots, /* I32 [num_seqs] (<0 -> zero history) */
    const int32_t* cu_seqlens,          /* optional I32 [num_seqs + 1] (NULL -> uniform tokens_per_seq) */
    void*          y_out,               /* FP16 [total_tokens, channels] */
    int32_t        num_seqs,
    int32_t        tokens_per_seq,
    int32_t        channels,
    int32_t        kernel_size,
    int32_t        state_buf_len,       /* >= (kernel_size - 1) + max_spec_tokens */
    int32_t        silu_activation,
    Sm75Stream     stream);

Sm75Status sm75_ple_dilated_conv_spec_fp16(
    const void*    conv_in,             /* FP16 [total_tokens, channels] */
    const void*    conv_w,              /* FP16 [channels, kernel_size] */
    void*          conv_state,          /* FP16 [max_seqs, state_buf_len, channels] */
    const void*    gated_in,            /* FP16 [total_tokens, channels] */
    void*          hidden_inout,        /* FP16 [total_tokens, channels] (in-place += gated_in + silu(conv)) */
    const int32_t* state_indices,       /* optional I32 [num_seqs] */
    const int32_t* prev_accepted_slots, /* I32 [num_seqs] (<0 -> zero history) */
    const int32_t* cu_seqlens,          /* optional I32 [num_seqs + 1] */
    int32_t        num_seqs,
    int32_t        tokens_per_seq,
    int32_t        channels,
    int32_t        kernel_size,
    int32_t        dilation,
    int32_t        state_buf_len,       /* >= (kernel_size - 1) * dilation + max_spec_tokens */
    Sm75Stream     stream);

/* 11j. Wave 3: DFlash2-7 Exact Kernels                                      */
Sm75Status sm75_dflash2_dynamic_grouped_conv_fp16(
    const void* x_in,        /* FP16 [num_rows, hidden_size] */
    const void* base,        /* FP16 [taps, hidden_size] */
    const void* delta,       /* FP16 [num_rows, taps, hidden_size / group_size] */
    void*       y_out,       /* FP16 (output_fp32==0) or FP32 (output_fp32!=0) [num_rows, hidden_size] */
    int32_t     num_rows,
    int32_t     block_size,
    int32_t     hidden_size,
    int32_t     taps,
    int32_t     group_size,
    int32_t     output_fp32,
    Sm75Stream  stream);

Sm75Status sm75_dflash2_residual_rmsnorm_f32(
    const void*  x,            /* FP16 (x_is_fp32==0) or FP32 (x_is_fp32!=0) [num_rows, hidden_size] */
    const float* residual_in,  /* optional FP32 [num_rows, hidden_size] (NULL -> res = x * x_scale) */
    const void*  weight,       /* FP16 [hidden_size] (plain w, NOT 1+w) */
    void*        out_f16,      /* FP16 [num_rows, hidden_size] */
    float*       residual_out, /* optional FP32 [num_rows, hidden_size] (may alias residual_in) */
    int64_t      num_rows,
    int32_t      hidden_size,
    float        eps,
    int32_t      x_is_fp32,
    float        x_scale,
    Sm75Stream   stream);

Sm75Status sm75_dflash2_kv_ring_store_fp16(
    const void*    k_in,       /* FP16 [num_tokens, kv_heads, head_dim] */
    const void*    v_in,       /* FP16 [num_tokens, kv_heads, head_dim] */
    const int32_t* ring_slots, /* I32 [num_tokens] (flat slot in [0, total_ring_slots); <0 skips) */
    void*          k_ring,     /* FP16 [total_ring_slots, kv_heads, head_dim] */
    void*          v_ring,     /* FP16 [total_ring_slots, kv_heads, head_dim] */
    int32_t        num_tokens,
    int32_t        kv_heads,
    int32_t        head_dim,
    Sm75Stream     stream);

Sm75Status sm75_dflash2_swa_attn_fp16(
    const void*    q_block,    /* FP16 [batch_size, block_size, q_heads, head_dim] */
    const void*    k_block,    /* FP16 [batch_size, block_size, kv_heads, head_dim] */
    const void*    v_block,    /* FP16 [batch_size, block_size, kv_heads, head_dim] */
    const void*    k_ring,     /* optional FP16 [max_seqs, window_size, kv_heads, head_dim] */
    const void*    v_ring,     /* optional FP16 [max_seqs, window_size, kv_heads, head_dim] */
    const int32_t* seq_slots,  /* optional I32 [batch_size] (NULL -> 0..batch_size-1) */
    const int32_t* ctx_lens,   /* optional I32 [batch_size] (NULL -> 0 context tokens) */
    const float*   sink_bias,  /* optional FP32 [q_heads] (NULL -> no sink) */
    void*          out_block,  /* FP16 [batch_size, block_size, q_heads, head_dim] */
    int32_t        batch_size,
    int32_t        block_size,
    int32_t        q_heads,
    int32_t        kv_heads,
    int32_t        head_dim,
    int32_t        window_size,
    int32_t        causal,     /* 1 -> causal within block (0..=q_idx), 0 -> full block */
    float          softmax_scale,
    Sm75Stream     stream);

Sm75Status sm75_dflash2_candidate_edge_partial_f32(
    const int32_t* prev_token_ids, /* I32 [num_rows * num_preds] */
    const int32_t* cand_ids,       /* I32 [num_rows, top_k] */
    const void*    hidden_proj,    /* FP16 [num_rows, rank_local] */
    const void*    pred_codebook,  /* FP16 [vocab_size, rank_local] */
    const void*    succ_codebook,  /* FP16 [vocab_size, rank_local] */
    float*         out_partial,    /* FP32 [num_rows * num_preds, top_k] */
    int32_t        num_rows,
    int32_t        num_preds,      /* 1 for [B, K]; K for [B*L, K, K] Viterbi */
    int32_t        top_k,
    int32_t        rank_local,
    int32_t        vocab_size,
    Sm75Stream     stream);

/* 11k. R1A-02/03: QSA Compress4 Store, Single-Kernel Paged MQA Decode & Expand */
Sm75Status sm75_qsa_compress_store_fp16(
    const void*    raw_k_in,           /* FP16 [num_tokens, idx_dim] (pre-norm, pre-RoPE) */
    const int64_t* positions,          /* I64  [num_tokens] (logical KV pos; <0 skips) */
    const int64_t* rope_positions,     /* optional I64 [num_tokens] (NULL -> use positions) */
    const int32_t* token_to_req,       /* optional I32 [num_tokens] (NULL -> req = t) */
    void*          raw_k_ring,         /* FP16 [max_reqs, ring_cap, idx_dim] */
    const void*    k_ln_weight,        /* optional FP16 [idx_dim] (NULL -> skip RMSNorm) */
    const int32_t* comp_block_table,   /* I32  [max_reqs, comp_table_width] */
    void*          compressed_k_cache, /* FP16 [num_blocks, page_size, idx_dim] (1 MQA head) */
    int32_t        num_tokens,
    int32_t        idx_dim,
    int32_t        compress_ratio,     /* 4 for Qwen4 */
    int32_t        ring_cap,           /* e.g. 16 (>= compress_ratio - 1 + max_spec_tokens) */
    int32_t        page_size,
    int32_t        comp_table_width,
    int32_t        rotary_dim,         /* 64 for Qwen4 */
    float          rope_theta,         /* 10000000.0f for Qwen4 */
    float          rms_eps,            /* 1e-6f for Qwen4 */
    int32_t        gemma_mode,         /* 1 -> (1.0f + w[d]), 0 -> w[d] */
    Sm75Stream     stream);

Sm75Status sm75_qsa_mqa_paged_decode_fp16(
    const void*    q_idx,              /* FP16 [num_tokens, idx_heads, idx_dim] */
    const void*    compressed_k_cache, /* FP16 [num_blocks, page_size, idx_dim] (1 MQA head) */
    const int32_t* comp_block_table,   /* I32  [max_reqs, comp_table_width] */
    const int32_t* token_to_req,       /* optional I32 [num_tokens] (NULL -> req = group_idx) */
    const int32_t* visible_blocks,     /* optional I32 [num_tokens] (NULL -> max_comp_blocks) */
    float*         scores_out,         /* FP32 [num_tokens, max_comp_blocks] */
    int32_t        num_tokens,
    int32_t        num_reqs,           /* <=0 -> infer from num_tokens / decode_query_len */
    int32_t        decode_query_len,   /* uniform tokens/req (1..8) for K reuse; <=0 -> 1 */
    int32_t        idx_heads,          /* 4 for Qwen4 */
    int32_t        idx_dim,            /* 128 for Qwen4 */
    int32_t        page_size,
    int32_t        comp_table_width,
    int32_t        max_comp_blocks,    /* scores_out row stride (e.g. comp_table_width * page_size) */
    float          scale,
    Sm75Stream     stream);

Sm75Status sm75_qsa_expand_block_indices(
    const int32_t* block_indices,        /* I32 [num_tokens, block_indices_stride] (-1 padded) */
    const int64_t* query_positions,      /* I64 [num_tokens] (logical pos; <0 -> padding) */
    const int32_t* visible_blocks,       /* optional I32 [num_tokens] (NULL -> (pos + 1) / compress_ratio) */
    int32_t*       out_indices,          /* I32 [num_tokens, output_width + 1], output_width = block_topk*R + R - 1 */
    int32_t        num_tokens,
    int32_t        block_topk,           /* 512 for Qwen4 */
    int32_t        block_indices_stride, /* >= block_topk (e.g. 512 or 513 from persistent_topk); <=0 -> block_topk */
    int32_t        compress_ratio,       /* 4 for Qwen4 */
    Sm75Stream     stream);

/* 11l. R1A-05: Fused Decode HyperConnection GEMV & Fused Gated Direct DCP   */
Sm75Status sm75_hc_down_inj_silu_gemv_fp16(
    const void* x_norm,        /* FP16 [m, k] (k % 8 == 0, 16B aligned) */
    const void* w_down_inj,    /* FP16 [lowrank + (out_next_inj ? hc_count : 0), k] (16B aligned) */
    void*       out_down_act,  /* FP16 [m, lowrank] */
    void*       out_next_inj,  /* optional FP16 [m, hc_count] (NULL -> skip inj rows) */
    int32_t     m,             /* 0 -> no-op; 1..8 -> fused GEMV; >8 -> SM75_ERR_UNSUPPORTED */
    int32_t     lowrank,       /* e.g. 256 */
    int32_t     hc_count,      /* e.g. 4 */
    int32_t     k,             /* e.g. 8192 */
    Sm75Stream  stream);

Sm75Status sm75_hc_up_gate_mix_gemv_fp16(
    const void* down_act,      /* FP16 [m, lowrank] (lowrank % 8 == 0, 16B aligned) */
    const void* w_up,          /* FP16 [hc_count * hidden, lowrank] (16B aligned) */
    const void* x_norm,        /* FP16 [m, hc_count, hidden] */
    void*       out_block_in,  /* FP16 [m, hidden] */
    int32_t     m,             /* 0 -> no-op; 1..8 -> fused GEMV; >8 -> SM75_ERR_UNSUPPORTED */
    int32_t     hidden,        /* e.g. 2048 */
    int32_t     hc_count,      /* e.g. 4 */
    int32_t     lowrank,       /* e.g. 256 */
    Sm75Stream  stream);

Sm75Status sm75_dcp_direct_a2a_lse_reduce_gated_fp16(
    const Sm75DirectDcpArgs* args,        /* args->combined_output may be NULL */
    const void*              output_gate, /* optional [T, H_rank, D] FP16 (gate_mode==0) or FP32 (gate_mode==1); NULL if gate_mode==-1 */
    void*                    out_fp16,    /* [T, H_rank, D] FP16 contiguous */
    int32_t                  gate_mode,   /* 0 = sigmoid(FP16 gate), 1 = sigmoid(FP32 gate), -1 = direct FP32->FP16 (no gate) */
    Sm75Stream               stream);

/* 11m. R1-A.3: Fast Multi-CTA QSA Top-K, Strided Row Scatter & Exact Vocab LSE */
#define SM75_QSA_TOPK_FAST_WS_PER_TOKEN 73856

Sm75Status sm75_qsa_topk_fast(
    const float*   scores_in,        /* FP32 [num_tokens, max_seq_len] */
    const int32_t* seq_lens,         /* optional I32 [num_tokens] (NULL -> max_seq_len) */
    int32_t*       indices_out,      /* I32 [num_tokens, top_k + 1] */
    void*          workspace,        /* optional scratch (>= num_tokens * SM75_QSA_TOPK_FAST_WS_PER_TOKEN, 16B aligned) */
    int32_t        workspace_bytes,
    int32_t        num_tokens,
    int32_t        max_seq_len,
    int32_t        top_k,
    Sm75Stream     stream);

Sm75Status sm75_copy_strided_rows_fp16(
    const void* src,                 /* FP16 [num_rows, row_elems] */
    void*       dst,                 /* FP16 [num_rows, dst_stride_elems] */
    int64_t     num_rows,
    int32_t     row_elems,
    int32_t     dst_stride_elems,
    int32_t     dst_col_offset,      /* e.g., feat_idx * hidden_size */
    Sm75Stream  stream);

Sm75Status sm75_vocab_row_lse_fp16(
    const void* logits,              /* FP16 [num_rows, vocab_local] */
    float*      out_max,             /* FP32 [num_rows] */
    float*      out_sum_exp,         /* FP32 [num_rows] = sum_j exp(logits[r, j] - out_max[r]) */
    int32_t     num_rows,
    int32_t     vocab_local,
    Sm75Stream  stream);

/* 11n. R1A-4B: DFlash2-7 SM75 BF16 Transport, Scaled SWA/Conv & Batched All-Edges */
Sm75Status sm75_dflash2_dynamic_grouped_conv_scaled_fp16(
    const void*  x_in,              /* FP16 [num_rows, hidden_size] */
    const void*  base,              /* FP16 [taps, hidden_size] */
    const void*  delta,             /* FP16 [num_rows, delta_row_stride] (first taps * num_groups used) */
    const float* x_row_scales,      /* optional FP32 [num_rows] (NULL -> 1.0f per row) */
    void*        y_out,             /* FP16 (output_fp32==0) or FP32 (output_fp32!=0) [num_rows, hidden_size] */
    int32_t      num_rows,
    int32_t      block_size,
    int32_t      hidden_size,
    int32_t      taps,
    int32_t      group_size,
    int32_t      delta_row_stride,  /* <=0 defaults to taps * (hidden_size / group_size) */
    int32_t      output_fp32,
    float        in_scale,          /* applied to x_in (multiplied with x_row_scales[src_row] if non-NULL) */
    float        out_scale,         /* applied to final conv accumulator before store */
    Sm75Stream   stream);

Sm75Status sm75_dflash2_residual_rmsnorm_bf16_f32(
    const void*  x,                 /* FP16 (x_is_fp32==0) or FP32 (x_is_fp32!=0) [num_rows, hidden_size] */
    const float* residual_in,       /* optional FP32 [num_rows, hidden_size] (NULL -> state = x * x_scale) */
    const void*  weight,            /* FP16 [hidden_size] (plain w, BF16-RNE matched) */
    void*        out_f16,           /* FP16 [num_rows, hidden_size] */
    float*       residual_out,      /* optional FP32 [num_rows, hidden_size] (may alias residual_in) */
    int64_t      num_rows,
    int32_t      hidden_size,
    float        eps,
    int32_t      x_is_fp32,
    float        x_scale,
    Sm75Stream   stream);

Sm75Status sm75_dflash2_swa_attn_scaled_fp16(
    const void*    q_block,         /* FP16 [batch_size, block_size, q_heads, head_dim] */
    const void*    k_block,         /* FP16 [batch_size, block_size, kv_heads, head_dim] */
    const void*    v_block,         /* FP16 [batch_size, block_size, kv_heads, head_dim] */
    const void*    k_ring,          /* optional FP16 [max_seqs, window_size, kv_heads, head_dim] */
    const void*    v_ring,          /* optional FP16 [max_seqs, window_size, kv_heads, head_dim] */
    const int32_t* seq_slots,       /* optional I32 [batch_size] (NULL -> 0..batch_size-1) */
    const int32_t* ctx_lens,        /* optional I32 [batch_size] (NULL -> 0 context tokens) */
    const float*   sink_bias,       /* optional FP32 [q_heads] (NULL -> no sink) */
    void*          out_block,       /* FP16 [batch_size, block_size, q_heads, head_dim] */
    int32_t        batch_size,
    int32_t        block_size,
    int32_t        q_heads,
    int32_t        kv_heads,
    int32_t        head_dim,
    int32_t        window_size,
    int32_t        causal,          /* 1 -> causal within block (0..=q_idx), 0 -> bidirectional block */
    float          softmax_scale,   /* 0.0f -> 1 / sqrt(head_dim) */
    float          out_scale,       /* 0.0f -> 1.0f; e.g. attention_value_scale / 256.0f */
    Sm75Stream     stream);

Sm75Status sm75_dflash2_mlp_encode_bf16_fp16(
    const void* gate_up,            /* FP16 [num_rows, 2 * inter_local] */
    void*       payload_out,        /* FP16 [num_rows, inter_local] */
    float*      scales_out,         /* FP32 [num_rows] (exact pow2 >= 1.0f) */
    int64_t     num_rows,
    int32_t     inter_local,
    float       activation_gain,    /* 32.0f */
    float       payload_limit,      /* 32752.0f */
    float       down_proj_l2_bound, /* max_r ||W_down_local[r,:]||_2 (>= 0.0f) */
    float       accumulation_limit, /* 32752.0f / tp_size (> 0.0f) */
    Sm75Stream  stream);

Sm75Status sm75_dflash2_mlp_sync_scales_fp16(
    void*        payload_inout,     /* FP16 [num_rows, inter_local] (rescaled in-place when ratio != 1) */
    const float* local_scales,      /* FP32 [num_rows] */
    const float* gathered_scales,   /* FP32 [num_rows, world_size] */
    float*       shared_scales_out, /* FP32 [num_rows] (may alias local_scales) */
    int64_t      num_rows,
    int32_t      inter_local,
    int32_t      world_size,
    Sm75Stream   stream);

Sm75Status sm75_dflash2_all_edges_partial_f32(
    const int32_t* anchor_ids,      /* I32 [batch_size] */
    const int32_t* cand_ids,        /* I32 [batch_size, num_steps, top_k] */
    const void*    hidden_proj,     /* FP16 [batch_size, num_steps, rank_local] */
    const void*    pred_codebook,   /* FP16 [vocab_size, rank_local] */
    const void*    succ_codebook,   /* FP16 [vocab_size, rank_local] */
    float*         out_partial,     /* FP32 [batch_size, 1 + (num_steps - 1) * top_k, top_k] */
    int32_t        batch_size,
    int32_t        num_steps,       /* K = num_spec_tokens (e.g. 7) */
    int32_t        top_k,           /* e.g. 16 */
    int32_t        rank_local,      /* e.g. 64 on TP4 */
    int32_t        vocab_size,
    Sm75Stream     stream);

/* 11o. R1A-5A: Prefill Copy-Engine DMA Hierarchical PIX+NODE AllGather & ReduceScatter */
Sm75Status sm75_p2p_dma_allgather_fp16(
    const void*     local_input,        /* FP16 [shard_elems] contiguous */
    void*           output,             /* FP16 [world_size * shard_elems] contiguous */
    const uint64_t* host_peer_bufs,     /* HOST [world_size] UVA ptrs to staging buffers */
    const uint64_t* dev_peer_flag_ptrs, /* DEVICE [world_size] UVA ptrs to signal flags */
    void*           local_staging,      /* FP16 [2, world_size, slot_stride_elems] */
    uint32_t*       local_flags,        /* DEVICE [2, world_size] */
    uint64_t        epoch_val,          /* HOST monotonic epoch >= 1 (parity = epoch_val & 1) */
    int64_t         shard_elems,        /* FP16 elements per rank */
    int64_t         slot_stride_elems,  /* FP16 elements per staging slot (>= shard_elems, 8-aligned) */
    int32_t         world_size,         /* 1, 2, 4, or 8 */
    int32_t         rank,
    int32_t         pix_group_size,     /* 2 on Switchtec 4052 pairs, else world_size */
    Sm75Stream      stream);

Sm75Status sm75_p2p_dma_reducescatter_fp16(
    const void*     local_input,        /* FP16 [world_size * shard_elems] contiguous */
    void*           output,             /* FP16 [shard_elems] contiguous */
    const uint64_t* host_peer_bufs,     /* HOST [world_size] UVA ptrs to staging buffers */
    const uint64_t* dev_peer_flag_ptrs, /* DEVICE [world_size] UVA ptrs to signal flags */
    void*           local_staging,      /* FP16 [2, world_size, slot_stride_elems] */
    uint32_t*       local_flags,        /* DEVICE [2, world_size] */
    uint64_t        epoch_val,          /* HOST monotonic epoch >= 1 (parity = epoch_val & 1) */
    int64_t         shard_elems,        /* FP16 elements per output shard */
    int64_t         slot_stride_elems,  /* FP16 elements per staging slot (>= shard_elems, 8-aligned) */
    int32_t         world_size,         /* 1, 2, 4, or 8 */
    int32_t         rank,
    int32_t         pix_group_size,     /* 2 on Switchtec 4052 pairs, else world_size */
    Sm75Stream      stream);

/* 11p. R1-B (Contract C-R1B): SM75 Native INT8 Group128 Humming & __dp4a GEMV */
#ifndef SM75_HUMMING_INT8_GEMM_ARGS_DEFINED
#define SM75_HUMMING_INT8_GEMM_ARGS_DEFINED 1
typedef struct {
    const int8_t*   a;                 /* INT8 [M, K] row-major */
    const float*    as;                /* FP32 [M, K/128] row-major DynamicGroup128 input scales */
    const int8_t*   b;                 /* INT8 [E, K/16, N, 16] Humming flat-weight layout */
    void*           c;                 /* FP16 [M, N] or [M*top_k, N] output */
    const float*    bs;                /* FP32 [E, K/128, N] Humming 8x8-permuted weight scales */
    const uint32_t* sorted_ids;        /* MoE sorted token ids (NULL for dense) */
    const uint32_t* expert_ids;        /* MoE block expert ids (NULL for dense) */
    const uint32_t* num_tokens_padded; /* MoE device scalar (NULL for dense) */
    const uint32_t* expert_layout;     /* MoE expert offsets (NULL for dense) */
    const void*     routed_scale;      /* optional FP32/FP16 routed output scale (NULL for dense) */
    int32_t*        locks;             /* pre-allocated zeroed Stream-K lock buffer */
    uint32_t        shape_m;
    uint32_t        shape_n;
    uint32_t        shape_k;
    uint32_t        num_experts;       /* 0 for dense, >0 for MoE */
    uint32_t        top_k;             /* 1 for dense */
    uint32_t        num_sms;           /* 0 -> auto (56 on T10) */
    int32_t         gemm_kind;         /* SM75_HUMMING_DENSE (0) or SM75_HUMMING_MOE_INDEXED (1) */
    int32_t         use_routed_scale;  /* 0 or 1 */
    int32_t         use_stream_k;      /* 0 or 1 */
    uint32_t        preferred_block_m; /* 0=auto (<=32->16, >32->64), or explicit 16/64 */
} Sm75HummingInt8GemmArgs;
#endif

Sm75Status sm75_humming_gemm_int8_group128(
    const Sm75HummingInt8GemmArgs* args, Sm75Stream stream);

int32_t sm75_humming_int8_registered_kernel_count(void);

Sm75Status sm75_humming_register_int8_fallback_kernel(
    int32_t     gemm_kind,
    uint32_t    num_experts,
    uint32_t    shape_n,
    uint32_t    shape_k,
    int32_t     use_routed_scale,
    int32_t     use_stream_k,
    uint32_t    block_m,
    uint32_t    block_n,
    uint32_t    block_k,
    void*       launch_fn_ptr,
    const char* symbol_name);

Sm75Status sm75_int8_gemv_w8a8_group128(
    const int8_t* a_int8,
    const float*  a_scale,
    const int8_t* b_flat,
    const float*  b_scale,
    void*         c_fp16,
    int32_t       M,
    int32_t       N,
    int32_t       K,
    int32_t       bs_is_humming_layout,
    Sm75Stream    stream);

Sm75Status sm75_int8_gemv_w8a16_group128(
    const void*   a_fp16,
    const int8_t* b_flat,
    const float*  b_scale,
    void*         c_fp16,
    int32_t       M,
    int32_t       N,
    int32_t       K,
    int32_t       bs_is_humming_layout,
    Sm75Stream    stream);

Sm75Status sm75_quantize_dynamic_group128_fp16_to_int8(
    const void* x_fp16,
    int8_t*     q_out,
    float*      s_out,
    int32_t     M,
    int32_t     K,
    Sm75Stream  stream);

Sm75Status sm75_rmsnorm_to_int8_g128(
    const void* x_fp16,
    const void* norm_weight_fp16,
    int8_t*     q_out,
    float*      s_out,
    int32_t     M,
    int32_t     K,
    float       eps,
    int32_t     add_unit_offset,
    Sm75Stream  stream);

Sm75Status sm75_hc_mix_to_int8_g128(
    const void*  streams_in_fp16,
    const float* alpha_pre,
    const float* beta_pre,
    const void*  norm_weight_fp16,
    int8_t*      q_out,
    float*       s_out,
    int32_t      M,
    int32_t      K,
    int32_t      hc_count,
    float        eps,
    int32_t      add_unit_offset,
    Sm75Stream   stream);

Sm75Status sm75_silu_mul_to_int8_g128(
    const void* gate_up_fp16,
    int8_t*     q_out,
    float*      s_out,
    int32_t     M,
    int32_t     inter_size,
    Sm75Stream  stream);

Sm75Status sm75_int8_repack_flat_weight(
    const int8_t* src_rowmajor,
    int8_t*       dst_flat,
    int32_t       num_experts,
    int32_t       N,
    int32_t       K,
    Sm75Stream    stream);

/* 11q. R1-B.2 (Contract C-R1B.2): Fused HyperConnection W8A16 GEMV & INT8 Quant */
Sm75Status sm75_hc_down_inj_gemv_w8a16(
    const void*   x_norm_fp16,
    const int8_t* w_down_flat,
    const float*  w_down_scale,
    const void*   w_inj_fp16,
    float*        down_partial_fp32,
    void*         out_inj_fp16,
    int32_t       M,
    int32_t       hc_hidden,
    int32_t       lowrank,
    int32_t       hc_count,
    int32_t       bs_is_humming_layout,
    int32_t       split_k,
    Sm75Stream    stream);

Sm75Status sm75_hc_up_gate_mix_gemv_w8a16(
    const float*  down_partial_fp32,
    const int8_t* w_up_flat,
    const float*  w_up_scale,
    const void*   x_norm_fp16,
    void*         out_block_in_fp16,
    int32_t       M,
    int32_t       hidden_size,
    int32_t       lowrank,
    int32_t       hc_count,
    int32_t       bs_is_humming_layout,
    int32_t       split_k,
    Sm75Stream    stream);

Sm75Status sm75_hc_combine_norm_to_int8_g128(
    const void* residual_fp16,
    const void* block_out_fp16,
    const void* inj_logits_fp16,
    const void* norm_weight_fp16,
    void*       out_res_fp16,
    void*       x_norm_fp16_out,
    int8_t*     q_out,
    float*      s_out,
    int32_t     M,
    int32_t     hidden_size,
    int32_t     hc_count,
    float       eps,
    Sm75Stream  stream);

Sm75Status sm75_hc_silu_div_to_int8_g128(
    const void* down_fp16,
    int8_t*     q_out,
    float*      s_out,
    int32_t     M,
    int32_t     lowrank,
    int32_t     hc_count,
    Sm75Stream  stream);

/* 11r. v0.3.0 Wave W2 (Contract C-V030-W2): SM75 Native Tensor-Core & Fused Kernels
 *      Additive C-ABI v1 extension (SM75_AOT_ABI_VERSION remains 1 for zero breakage). */

/* 11r.1 #2019 Fused QK-RMSNorm + NeoX Partial RoPE + Vectorized KV Quant Store */
Sm75Status sm75_fused_qknorm_rope_kv_store(
    void*          q_inout,         /* optional FP16 [num_tokens, num_q_heads, head_dim] in-place */
    const void*    k_in,            /* optional FP16 [num_tokens, num_kv_heads, head_dim] */
    const void*    v_in,            /* optional FP16 [num_tokens, num_kv_heads, head_dim] */
    const void*    q_norm_weight,   /* optional FP16 [head_dim] (NULL -> skip Q RMSNorm) */
    const void*    k_norm_weight,   /* optional FP16 [head_dim] (NULL -> skip K RMSNorm) */
    const int32_t* positions,       /* I32 [num_tokens] (required when rotary_dim > 0) */
    const int64_t* slot_mapping,    /* I64 [num_tokens] (<0 skips; required when K or V stored) */
    void*          k_cache,         /* optional paged K cache (FP16 / FP8 / NVFP4) */
    void*          v_cache,         /* optional paged V cache (FP16 / FP8 / NVFP4) */
    int32_t        num_tokens,
    int32_t        num_q_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    int32_t        rotary_dim,      /* even, 0 <= rotary_dim <= head_dim */
    int32_t        page_size,
    int32_t        kv_format,       /* Sm75QsaKvFormat: FP16(0) / FP8(1) / NVFP4(2) */
    int32_t        add_unit_offset, /* 1 -> Gemma (1 + w), 0 -> plain w */
    float          rms_eps,
    float          rope_theta,
    float          k_scale,         /* <=0 -> 1.0f */
    float          v_scale,         /* <=0 -> 1.0f */
    Sm75Stream     stream);

/* 11r.2 GDN Native m16n8k8 Fused WY Prefill (BT=64, D=128, 0 h/w/u/v_new HBM writes) */
Sm75Status sm75_gdn_wy_prep_ap_fp16(
    const void*    q,               /* FP16 [total_tokens, Hg, 128] */
    const void*    k,               /* FP16 [total_tokens, Hg, 128] */
    const float*   beta,            /* FP32 [total_tokens, H] */
    const float*   g_in,            /* FP32 [total_tokens, H] (raw g if g_cumsum_out!=NULL else cumsum) */
    float*         g_cumsum_out,    /* optional FP32 [total_tokens, H] (non-NULL -> fused BT=64 cumsum) */
    void*          a_bar_out,       /* FP16 [H, total_tokens, 64] head-major T * diag(beta) */
    void*          p_out,           /* FP16 [H, total_tokens, 64] head-major causal gated QK^T */
    const int32_t* cu_seqlens,      /* optional I32 [num_seqs + 1] (NULL -> equal-length seqs) */
    const int32_t* chunk_indices,   /* optional I32 [2 * nt_total] = (seq_id, local_chunk_id) */
    int32_t        total_tokens,
    int32_t        num_seqs,
    int32_t        nt_total,        /* <=0 -> auto */
    int32_t        H,               /* num_v_heads (H % Hg == 0) */
    int32_t        Hg,              /* num_qk_heads */
    Sm75Stream     stream);

Sm75Status sm75_gdn_wy_recurrent_o_fp16(
    const void*    q,               /* FP16 [total_tokens, Hg, 128] */
    const void*    k,               /* FP16 [total_tokens, Hg, 128] */
    const void*    v,               /* FP16 [total_tokens, H, V] */
    const void*    a_bar,           /* FP16 [H, total_tokens, 64] from sm75_gdn_wy_prep_ap_fp16 */
    const void*    p_mat,           /* FP16 [H, total_tokens, 64] from sm75_gdn_wy_prep_ap_fp16 */
    const float*   g_cumsum,        /* FP32 [total_tokens, H] chunk-local inclusive cumsum */
    const float*   h_state_in,      /* optional FP32 [max_slots, H, V, 128] */
    void*          out,             /* FP16 [total_tokens, H, V] */
    float*         h_state_out,     /* optional FP32 [max_slots, H, V, 128] (may alias h_state_in) */
    const int32_t* cu_seqlens,      /* optional I32 [num_seqs + 1] */
    const int32_t* state_indices,   /* optional I32 [num_seqs] (<0 skips; NULL -> 0..num_seqs-1) */
    float*         ckpt_state,      /* optional FP32 [num_seqs, H, V, 128] */
    const int32_t* ckpt_offsets,    /* optional I32 [num_seqs] (multiple of 64) */
    int64_t        state_stride_seq,/* <=0 -> H * V * 128 */
    float          scale,           /* <=0 -> 1 / sqrt(128) */
    int32_t        total_tokens,
    int32_t        num_seqs,
    int32_t        H,
    int32_t        Hg,
    int32_t        V,               /* V % 8 == 0 */
    int32_t        bv_hint,         /* 0 -> auto 56-SM wave scheduler, or explicit 16 / 24 / 32 */
    Sm75Stream     stream);

/* 11r.3 SM75 Native m16n8k8 FlashAttention-2 D=256 Paged Prefill (BM=32, BN=32, 2 CTAs/SM) */
Sm75Status sm75_fa2_d256_paged_prefill_fp16(
    const void*    q,               /* FP16 [num_qo_tokens, num_qo_heads, 256] */
    const void*    k_cache,         /* paged [num_blocks, page_size, num_kv_heads, 256] or varlen */
    const void*    v_cache,         /* paged or varlen V cache (FP16 or FP8 E4M3fn) */
    const int32_t* cu_seqlens_q,    /* optional I32 [batch_size + 1] (NULL -> equal-length seqs) */
    const int32_t* block_table,     /* optional I32 [batch_size, max_blocks_per_seq] (NULL -> varlen) */
    const int32_t* seq_lens_kv,     /* paged: I32 [batch_size]; varlen: optional cu_seqlens_kv */
    const void*    kv_lut,          /* optional FP16 [256] LUT for FP8 (NULL -> exact software decode) */
    const void*    gate_opt,        /* optional FP16 [num_qo_tokens, num_qo_heads, 256] sigmoid gate */
    void*          output,          /* FP32 if output_is_fp32 else FP16 [num_qo_tokens, num_qo_heads, 256] */
    float*         lse_opt,         /* optional FP32 [num_qo_tokens, num_qo_heads] */
    void*          workspace,       /* optional scratch for multi-seq LPT tile descriptors */
    size_t         workspace_bytes, /* >= 16 + ((num_qo_tokens + 31)/32 + batch_size) * 16 */
    int32_t        batch_size,
    int32_t        num_qo_tokens,
    int32_t        num_qo_heads,
    int32_t        num_kv_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        window_left,     /* <=0 disables SWA */
    int32_t        kv_dtype,        /* Sm75QsaKvFormat: FP16(0) or FP8(1) */
    int32_t        causal,          /* 1 -> causal, 0 -> bidirectional */
    int32_t        lse_is_base_e,   /* 1 -> natural log LSE, 0 -> log2 LSE */
    int32_t        output_is_fp32,  /* 1 -> FP32 output (DCP ready), 0 -> FP16 (+ optional gate) */
    float          softmax_scale,   /* <=0 -> 1 / sqrt(256) */
    float          output_scale,    /* <=0 -> 1.0f */
    Sm75Stream     stream);

/* 11r.4 Skinny NVFP4 MoE (M <= 8): VEC4 Repack + Transposed m16n8k8 W13/SwiGLU & W2/Shared */
Sm75Status sm75_nvfp4_repack_vec4(
    const uint8_t* src_qweight,        /* U8 [num_experts, N, K/2] row-major E2M1 nibbles */
    const uint8_t* src_scale,          /* U8 [num_experts, N, K/16] row-major FP8 E4M3fn scales */
    void*          dst_qweight_vec4,   /* 16B-aligned [num_experts, N/32, K/32, 32] uint4 (0% overhead) */
    void*          dst_scale_vec4,     /* 4B-aligned  [num_experts, N/32, K/32, 16] uint32 (0% overhead) */
    int32_t        num_experts,
    int32_t        N,                  /* N % 32 == 0 */
    int32_t        K,                  /* K % 32 == 0 */
    int32_t        interleave_gate_up, /* 1 -> interleave Gate+Up (W13), 0 -> linear (W2) */
    Sm75Stream     stream);

Sm75Status sm75_skinny_moe_nvfp4_w13_swiglu(
    const void*     a_fp16,             /* 16B-aligned FP16 [num_tokens, hidden_size] */
    const void*     w13_vec4,           /* 16B-aligned VEC4 repacked W13 (interleave_gate_up=1) */
    const void*     w13_scale_vec4,     /* 4B-aligned  VEC4 repacked W13 scales */
    const float*    w13_scale2,         /* optional FP32 [num_local_experts] (NULL -> 1.0f) */
    const uint32_t* sorted_ids,         /* U32 [max_blocks * block_size] from moe_align_ep_compact */
    const uint32_t* expert_ids,         /* U32 [max_blocks] local expert IDs */
    const uint32_t* num_tokens_padded,  /* device U32 [1] */
    const int32_t*  compact_src_tokens, /* optional I32 [compact_cap] (NULL -> direct cid indexing) */
    void*           out_act_fp16,       /* FP16 [compact_cap, inter_size] SwiGLU output */
    int32_t         max_blocks,
    int32_t         block_size,
    int32_t         compact_cap,
    int32_t         num_local_experts,
    int32_t         inter_size,         /* inter_size % 16 == 0 */
    int32_t         hidden_size,        /* hidden_size % 32 == 0 */
    Sm75Stream      stream);

Sm75Status sm75_skinny_moe_nvfp4_w2_shared_reduce(
    const void*     act_fp16,           /* 16B-aligned FP16 [compact_cap, inter_size] */
    const void*     w2_vec4,            /* 16B-aligned VEC4 repacked W2 (interleave_gate_up=0) */
    const void*     w2_scale_vec4,      /* 4B-aligned  VEC4 repacked W2 scales */
    const float*    w2_scale2,          /* optional FP32 [num_local_experts] (NULL -> 1.0f) */
    const uint32_t* sorted_ids,         /* U32 [max_blocks * block_size] */
    const uint32_t* expert_ids,         /* U32 [max_blocks] */
    const uint32_t* num_tokens_padded,  /* device U32 [1] */
    const int32_t*  compact_src_tokens, /* I32 [compact_cap] */
    const float*    compact_weights,    /* optional FP32 [compact_cap] (NULL -> 1.0f) */
    const void*     shared_out_fp16,    /* optional FP16 [num_tokens, hidden_size] */
    const void*     shared_gate_logit,  /* optional FP16 [num_tokens] (sigmoid applied) */
    void*           out_hidden_fp16,    /* FP16 [num_tokens, hidden_size] */
    int32_t         num_tokens,         /* 0..8 (>8 -> SM75_ERR_UNSUPPORTED) */
    int32_t         top_k,              /* 1..16 */
    int32_t         max_blocks,
    int32_t         block_size,
    int32_t         compact_cap,
    int32_t         num_local_experts,
    int32_t         hidden_size,        /* hidden_size % 32 == 0 */
    int32_t         inter_size,         /* inter_size % 32 == 0 */
    Sm75Stream      stream);

/* 11r.5 #2012 Zero-SMEM-Load Transposed TC GEMM (M = 1..8): FP16 m16n8k8 & INT8 m8n8k16 */
Sm75Status sm75_transposed_tc_gemm_fp16_m2_8(
    const void* a_fp16,          /* FP16 [M, K] row-major */
    const void* b_fp16_rowmajor, /* FP16 [N, K] row-major */
    void*       c_fp16,          /* FP16 [M, N] row-major = A @ B^T */
    int32_t     M,               /* 0..8 (>8 -> SM75_ERR_UNSUPPORTED) */
    int32_t     N,
    int32_t     K,
    Sm75Stream  stream);

Sm75Status sm75_transposed_tc_gemm_int8_g128_m2_8(
    const int8_t* a_int8,               /* INT8 [M, K] row-major */
    const float*  a_scale,              /* FP32 [M, K/128] row-major */
    const int8_t* b_flat,               /* 16B-aligned INT8 [K/16, N, 16] Humming flat layout */
    const float*  b_scale,              /* FP32 [K/128, N] (raw or 8x8 Humming permuted) */
    void*         c_fp16,               /* FP16 [M, N] row-major */
    int32_t       M,                    /* 0..8 (>8 -> SM75_ERR_UNSUPPORTED) */
    int32_t       N,                    /* N % 64 == 0 if bs_is_humming_layout != 0 */
    int32_t       K,                    /* K % 128 == 0 */
    int32_t       bs_is_humming_layout, /* 0 -> raw [K/128, N], 1 -> 64-col 8x8 involution */
    Sm75Stream    stream);

/* 11r.6 #2040 QSA Union-Page Verify (M <= 8) & HMMA m16n8k8 Compressed-4 Indexer Scorer */
Sm75Status sm75_qsa_union_page_verify_m2_8(
    const Sm75QsaPagedArgs* args,            /* exact Sm75QsaPagedArgs (FP16/FP8/NVFP4, Split-K/DCP) */
    int32_t                 group_query_len, /* 1..8 (>8 -> SM75_ERR_UNSUPPORTED) */
    Sm75Stream              stream);

Sm75Status sm75_qsa_scorer_hmma_m16n8k8(
    const void*    q_idx,              /* FP16 [num_tokens, idx_heads, idx_dim] */
    const void*    compressed_k_cache, /* FP16 [num_blocks, page_size, idx_dim] (1 MQA head) */
    const int32_t* comp_block_table,   /* I32 [max_reqs, comp_table_width] */
    const int32_t* token_to_req,       /* optional I32 [num_tokens] (NULL -> group/tok index) */
    const int32_t* visible_blocks,     /* optional I32 [num_tokens] (NULL -> max_comp_blocks) */
    const float*   index_weights,      /* optional FP32 [num_tokens, idx_heads] (NULL -> 1.0f) */
    float*         scores_out,         /* FP32 [num_tokens, max_comp_blocks] */
    int32_t        num_tokens,
    int32_t        num_reqs,           /* <=0 -> infer from num_tokens / decode_query_len */
    int32_t        decode_query_len,   /* uniform tokens/req (1..8) for HMMA grouping; <=0 -> 1 */
    int32_t        idx_heads,          /* 4 for fast HMMA path */
    int32_t        idx_dim,            /* <=128, %32==0 for fast HMMA path (128 for Qwen4) */
    int32_t        page_size,
    int32_t        comp_table_width,
    int32_t        max_comp_blocks,
    float          scale,
    Sm75Stream     stream);

/* 11s. v0.3.0 Wave W3 (Contract C-V030-W3): Zero-Bubble Spec/Graph P2P & 2-Graph MTP4 Super-Graph
 *      Additive C-ABI v1 extension (SM75_AOT_ABI_VERSION remains 1 for zero breakage). */

/* 11s.1 In-Graph 4/8-GPU Direct UVA P2P Global Argmax, Spec Selector & INT4-QPN4 Certified LM-Head */
Sm75Status sm75_p2p_top1_reduce_fp16(
    const int32_t*  local_best_ids,    /* I32 [num_rows] per-rank local argmax token IDs */
    const float*    local_best_vals,   /* FP32 [num_rows] per-rank local max logit values */
    int32_t*        global_best_ids,   /* I32 [num_rows] globally reduced argmax token IDs */
    float*          global_best_vals,  /* optional FP32 [num_rows] global max logit values */
    const uint64_t* peer_buf_ptrs,     /* device [world_size] UVA ptrs to staging buffers (NULL if world_size==1) */
    const uint64_t* peer_flag_ptrs,    /* device [world_size] UVA ptrs to signal flags (NULL if world_size==1) */
    void*           local_staging,     /* local P2P staging buffer (NULL if world_size==1) */
    uint32_t*       local_flags,       /* device [2, world_size] signal flags (NULL if world_size==1) */
    uint64_t*       epoch_ptr,         /* device [2] epoch[0]=monotonic counter, epoch[1]=cap_fp16 mask */
    int32_t         num_rows,
    int32_t         world_size,        /* 1..8 */
    int32_t         rank,              /* 0..world_size-1 */
    Sm75Stream      stream);

Sm75Status sm75_p2p_spec_selector_graph(
    const int32_t*  anchor_ids,         /* I32 [batch_size] anchor token IDs */
    const int32_t*  local_topk_ids,     /* I32 [batch_size * num_steps, eff_top_k] local top-k IDs */
    const float*    local_topk_vals,    /* FP32 [batch_size * num_steps, eff_top_k] local top-k values */
    const void*     hidden_proj_fp16,   /* FP16 [batch_size, num_steps, rank_local] */
    const void*     pred_codebook_fp16, /* FP16 [vocab_size, rank_local] */
    const void*     succ_codebook_fp16, /* FP16 [vocab_size, rank_local] */
    int32_t*        out_draft_tokens,   /* I32 [batch_size, num_steps] selected draft token IDs */
    int32_t*        out_cand_ids,       /* I32 [batch_size, num_steps, top_k] merged candidate IDs */
    float*          scratch_edges_f32,  /* FP32 [batch_size * (1 + (num_steps-1)*top_k) * top_k + batch_size * num_steps * top_k] */
    const uint64_t* peer_buf_ptrs,      /* device [world_size] UVA ptrs to staging buffers (NULL if world_size==1) */
    const uint64_t* peer_flag_ptrs,     /* device [world_size] UVA ptrs to signal flags (NULL if world_size==1) */
    void*           local_staging,      /* local P2P staging buffer (NULL if world_size==1) */
    uint32_t*       local_flags,        /* device [2, world_size] signal flags (NULL if world_size==1) */
    uint64_t*       epoch_ptr,          /* device [2] epoch[0]=monotonic counter, epoch[1]=cap_fp16 mask */
    int32_t         batch_size,
    int32_t         num_steps,          /* 1..16 */
    int32_t         top_k,              /* 1..16 */
    int32_t         eff_top_k,          /* 1..16 */
    int32_t         rank_local,         /* >0 */
    int32_t         vocab_size,         /* >0 */
    float           output_multiplier,
    float           logit_softcap,      /* <=0 disables softcap */
    int32_t         path_mode,          /* 0 -> greedy Markov walk, 1 -> exact Viterbi DP */
    int32_t         world_size,         /* 1..8 */
    int32_t         rank,               /* 0..world_size-1 */
    Sm75Stream      stream);

Sm75Status sm75_lm_head_int4_qpn4_certify_fp16(
    const void*    a_fp16,                       /* FP16 [m, k] row-major hidden states */
    const uint8_t* qweight_qpn4,                 /* U8 [n, k/2] symmetric group-128 INT4-QPN4 (+8 offset) */
    const void*    w_scale_qpn4_fp16,            /* FP16 [n, k/128] per-group-128 scales */
    const void*    certify_weight,               /* kind=0: FP16 [n, k]; kind=1: INT8 [k/16, n, 16] flat */
    const float*   certify_scale_opt,            /* kind=0: NULL; kind=1: FP32 [k/128, n] scales */
    int32_t*       out_best_ids,                 /* optional I32 [m] certified global best token IDs */
    float*         out_best_vals,                /* optional FP32 [m] certified best logit values */
    int32_t*       out_top64_ids,                /* optional I32 [m, 64] certified top-64 global IDs (-1 pad) */
    float*         out_top64_vals,               /* optional FP32 [m, 64] certified top-64 values */
    void*          out_logits_fp16_opt,          /* optional FP16 [m, n] sparse top-64 scatter output */
    void*          workspace,                    /* scratch >= m * (min(32, ceil(n/256)) * 64 * 8 + 64 * 4) B */
    int32_t        workspace_bytes,
    int32_t        m,
    int32_t        n,                            /* n % 64 == 0 if kind==1 && bs_is_humming_layout!=0 */
    int32_t        k,                            /* k % 128 == 0 */
    int32_t        vocab_offset,
    int32_t        certify_weight_kind,          /* 0 -> FP16 [n, k], 1 -> W8A16 Int8FlatWeight */
    int32_t        certify_bs_is_humming_layout, /* 0 -> raw [k/128, n], 1 -> 64-col 8x8 involution */
    Sm75Stream     stream);

/* 11s.2 2-Graph MTP4 Super-Graph Step Advance, Anchor Compaction & Hot-Vocab NVFP4 LM Head */
Sm75Status sm75_mtp_advance_draft_step(
    const int32_t* step_token_ids,   /* I32 [batch_size] sampled/argmax token IDs for step_idx */
    int32_t*       draft_tokens_out, /* I32 [batch_size, num_spec_tokens] output draft token table */
    int32_t*       cur_token_ids,    /* I32 [batch_size] in-graph current token IDs (updated if step+1<K) */
    int32_t*       cur_positions,    /* I32 [batch_size] in-graph positions (incremented if step+1<K) */
    int32_t*       cur_kv_lens,      /* I32 [batch_size] in-graph visible KV lens (clamped to window) */
    int32_t*       cur_ring_pos,     /* I32 [batch_size] in-graph ring positions (mod window_tokens) */
    int64_t*       cur_kv_slots,     /* I64 [batch_size] flat KV slots = seq_slot * window + ring_pos */
    const int32_t* seq_slots,        /* I32 [batch_size] persistent sequence slot indices */
    const void*    next_hidden_in,   /* optional FP16 [batch_size, hidden_elems] source hidden */
    void*          cur_hidden_out,   /* optional FP16 [batch_size, hidden_elems] destination hidden */
    int32_t        batch_size,
    int32_t        num_spec_tokens,  /* K >= 1 */
    int32_t        step_idx,         /* 0 <= step_idx < num_spec_tokens */
    int32_t        window_tokens,    /* >0 */
    int32_t        hidden_elems,     /* >=0 */
    Sm75Stream     stream);

Sm75Status sm75_mtp_sync_compact(
    const void*    target_hidden,        /* optional FP16 [total_target_rows, hidden_elems] */
    const int32_t* target_pred_tokens,   /* optional I32 [total_target_rows] target predicted tokens */
    const int32_t* row_offsets,          /* I32 [batch_size] starting row per sequence in target batch */
    const int32_t* accepted_lens,        /* I32 [batch_size] accepted draft count per sequence */
    const int32_t* seq_slots,            /* I32 [batch_size] persistent sequence slot indices */
    const int32_t* start_positions,      /* I32 [batch_size] verify start positions */
    int32_t*       slot_kv_lens_inout,   /* I32 [max_seq_slots] persistent per-slot KV lengths */
    int32_t*       slot_ring_pos_inout,  /* I32 [max_seq_slots] persistent per-slot ring cursors */
    void*          compact_hidden_out,   /* optional FP16 [batch_size, hidden_elems] compacted anchor rows */
    int32_t*       anchor_tokens_out,    /* optional I32 [batch_size] compacted anchor token IDs */
    int32_t*       out_positions,        /* I32 [batch_size] next step-0 draft positions */
    int32_t*       out_kv_lens,          /* I32 [batch_size] next step-0 visible KV lens */
    int32_t*       out_ring_pos,         /* I32 [batch_size] next step-0 ring positions */
    int64_t*       out_kv_slots,         /* I64 [batch_size] next step-0 flat KV slots */
    int32_t        batch_size,
    int32_t        total_target_rows,
    int32_t        max_seq_slots,        /* >0 */
    int32_t        window_tokens,        /* >0 */
    int32_t        hidden_elems,         /* >=0 */
    int32_t        max_preserved_drafts, /* <0 -> delta_kv=0; >=0 -> delta_kv = 1 + min(acc, max_preserved) */
    Sm75Stream     stream);

Sm75Status sm75_lm_head_hot_vocab_nvfp4(
    const void*    x_fp16,            /* FP16 [M, K] row-major hidden states */
    const void*    w_hot_nvfp4,       /* NVFP4 hot-vocab weights (VEC4 if w_is_vec4!=0 else [hot_vocab, K/2]) */
    const void*    w_hot_scale,       /* FP8 E4M3fn scales (VEC4 if w_is_vec4!=0 else [hot_vocab, K/16]) */
    const float*   w_scale2,          /* optional FP32 [1] global tensor scale2 (NULL -> 1.0f) */
    const int32_t* hot_to_global_ids, /* optional I32 [hot_vocab_size] inverse map (NULL -> vocab_offset+col) */
    void*          logits_out_fp16,   /* optional FP16 [M, hot_vocab_size] logits output */
    int32_t*       out_token_ids,     /* optional I32 [M] fused argmax global token IDs */
    float*         out_max_vals,      /* optional FP32 [M] fused argmax max logit values */
    void*          workspace,         /* optional 4B-aligned scratch for 2-stage argmax (grid_x > 1) */
    size_t         workspace_bytes,
    int32_t        M,
    int32_t        hot_vocab_size,    /* % 32 == 0 when w_is_vec4 != 0 */
    int32_t        K,                 /* K % 32 == 0 */
    int32_t        vocab_offset,
    int32_t        w_is_vec4,         /* 1 -> VEC4 repacked layout, 0 -> row-major NVFP4 */
    Sm75Stream     stream);

/* ========================================================================= */
/* 12. v0.2.1.0 (Contracts C-001 / C-002 / C-003):                           */
/*     100% Lossless FP16 P2P, QSA Causal Indexer, Muse-Glimmer FA2 D=128    */
/* ========================================================================= */

/* 12a. Contract C-001: 100% Lossless FP16 Cross-GPU Collectives (ZERO FP8/INT8 AR) */
Sm75Status sm75_p2p_tp4_direct_rs_push4_fp16(
    void* const* peer_ptrs,      /* HOST (or device) [world_size] UVA FP16 buffers (>= num_elems FP16) */
    void*        local_buf,      /* FP16 [num_elems] in-place partial in / reduced out */
    void*        scratch_fp16,   /* FP16 [>= ceil(num_elems/world_size) aligned-8] local RS scratch */
    int32_t      rank,
    int32_t      world_size,     /* 1, 2, 4, or 8 */
    int64_t      num_elems,
    Sm75Stream   stream);

Sm75Status sm75_p2p_hier_pix_node_ar_fp16(
    void* const* peer_ptrs,        /* HOST (enables CE-DMA cross-RC) or device [world_size] UVA FP16 bufs */
    void*        local_buf,        /* FP16 [num_elems] in-place partial in / reduced out */
    void*        stage_buf,        /* FP16 [num_elems] local staging scratch */
    int32_t      rank,
    int32_t      world_size,       /* 1, 2, 4, or 8 */
    int32_t      intra_group_size, /* PIX group size (e.g. 2 on 4xT10 Dual-RC, 4/2 on 8xT10 Dual-RC) */
    int64_t      num_elems,
    Sm75Stream   stream);

Sm75Status sm75_p2p_ar_postnorm_res_prenorm_fp16(
    void* const* peer_ptrs,          /* HOST (or device) [world_size] UVA FP16 staging (>= rows*hidden) */
    const void*  partial_in,         /* FP16 [rows, hidden_size] local partial input */
    void*        residual_inout,     /* FP16 [rows, hidden_size] updated in-place: res += postnorm(ar) */
    const void*  post_w_fp32,        /* FP32 [hidden_size] post-norm weight */
    const void*  pre_w_fp32_or_null, /* optional FP32 [hidden_size] next-block pre-norm weight */
    void*        pre_out_or_null,    /* optional FP16 [rows, hidden_size] next-block pre-norm output */
    int32_t      rank,
    int32_t      world_size,         /* 1, 2, 4, or 8 */
    int32_t      rows,
    int32_t      hidden_size,
    float        post_eps,           /* 1e-8f for Muse-Glimmer post-norms */
    float        pre_eps,            /* 1e-5f for Muse-Glimmer pre-norms */
    int32_t      add_one_offset,     /* 1 -> Gemma (1.0f + w), 0 -> plain w */
    Sm75Stream   stream);

/* 12b. Contract C-002: QSA Causal Lower-Triangular Indexer Scorer (50% FLOPs skip) */
Sm75Status sm75_qsa_indexer_causal_scores_fp16(
    const void*  q_idx,          /* FP16 [num_q, num_heads, head_dim] */
    const void*  k_idx,          /* FP16 [num_k, head_dim] (1-head MQA indexer K) */
    const float* weights,        /* optional FP32 [num_q, num_heads] (NULL -> 1.0f per head) */
    float*       scores_out,     /* FP32 [num_q, num_k], -INF for k_pos > max_k_blk */
    int32_t      num_q,
    int32_t      num_k,
    int32_t      head_dim,
    int32_t      num_heads,
    int32_t      q_start_pos,    /* starting token position of q_idx[0] */
    int32_t      compress_ratio, /* <=1: k_pos <= q_start_pos+qi; >1: k_pos <= (q_start_pos+qi)/compress_ratio */
    Sm75Stream   stream);

/* 12c. Contract C-003: Muse-Glimmer-1.5-30B-NVFP4 Native SM75 FA2 D=128 & Ops */
/* kv_dtype: 0 = FP16, 1 = FP8_E4M3, 2 = NVFP4_UNIT_1X16 (72 B/head-tok: 64B nibbles + 8B E4M3 scales)
 * is_swa_ring != 0: direct ring indexing (ring_seq * swa_ring_cap + (pos % swa_ring_cap)),
 *   where ring_seq = (block_table != NULL && max_blocks_per_seq == 1) ? block_table[seq_id] : seq_id.
 * window_left >= 0: sliding window [q_pos - window_left, q_pos] (e.g. 2047 for SWA-2048); <0: full causal.
 * lse_opt: optional FP32 [total_q_tokens, num_q_heads] natural-log (ln) LSE for DCP2. */
Sm75Status sm75_fa2_d128_paged_prefill_fp16(
    const void*    q,                  /* FP16 [total_q_tokens, num_q_heads, 128] */
    const void*    k_cache,            /* paged [num_blocks, page_size, num_kv_heads, ...] or SWA ring */
    const void*    v_cache,            /* paged or SWA ring V cache */
    const int32_t* block_table,        /* paged: I32 [num_seqs, max_blocks_per_seq]; SWA ring: optional [num_seqs] */
    const int32_t* seq_lens,           /* I32 [num_seqs] total KV length per sequence */
    const int32_t* q_cu_seqlens,       /* optional I32 [num_seqs + 1] (NULL -> uniform max_q_len) */
    void*          out,                /* FP16 [total_q_tokens, num_q_heads, 128] */
    float*         lse_opt,            /* optional FP32 [total_q_tokens, num_q_heads] (natural log) */
    int32_t        num_seqs,
    int32_t        max_q_len,
    int32_t        num_q_heads,
    int32_t        num_kv_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        window_left,
    int32_t        kv_dtype,
    int32_t        is_swa_ring,
    int32_t        swa_ring_cap,
    float          softmax_scale,
    Sm75Stream     stream);

/* split_scratch: optional FP32 scratch for Split-KV (size >= num_seqs*num_q_heads*max_splits*129*4 B,
 *   16B aligned). Low 8b of max_splits supports 1..128 (56/112 wave-snapped for 56-SM T10).
 *   When max_splits <= 1 or split_scratch == NULL, runs single-launch non-split Decode. */
Sm75Status sm75_fa2_d128_decode_fp16(
    const void*    q,                  /* FP16 [num_seqs, num_q_heads, 128] */
    const void*    k_cache,            /* paged or SWA ring K cache */
    const void*    v_cache,            /* paged or SWA ring V cache */
    const int32_t* block_table,        /* paged: I32 [num_seqs, max_blocks_per_seq]; SWA ring: optional [num_seqs] */
    const int32_t* seq_lens,           /* I32 [num_seqs] total KV length per sequence */
    void*          out,                /* FP16 [num_seqs, num_q_heads, 128] */
    float*         lse_opt,            /* optional FP32 [num_seqs, num_q_heads] (natural log) */
    void*          split_scratch,      /* optional Split-KV scratch workspace */
    int32_t        num_seqs,
    int32_t        num_q_heads,
    int32_t        num_kv_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        window_left,
    int32_t        kv_dtype,
    int32_t        is_swa_ring,
    int32_t        swa_ring_cap,
    float          softmax_scale,
    int32_t        max_splits,
    Sm75Stream     stream);

Sm75Status sm75_nvfp4_embedding_lookup_fp16(
    const int32_t* token_ids,          /* I32 [num_tokens] (<0 -> zero row) */
    const void*    w_packed,           /* U8 [V, hidden_size / 2] E2M1 packed nibbles */
    const void*    w_scale_fp8,        /* U8 [V, hidden_size / 16] FP8 E4M3fn group scales */
    float          w_scale2,           /* FP32 global tensor scale2 */
    void*          out_fp16,           /* FP16 [num_tokens, hidden_size] */
    int32_t        num_tokens,
    int32_t        hidden_size,        /* hidden_size % 16 == 0 */
    int32_t        apply_unit_rmsnorm, /* !=0 -> fused RMSNorm(gamma=1.0, rms_eps) */
    float          rms_eps,
    Sm75Stream     stream);

Sm75Status sm75_muse_qknorm_rope_kv_store_fp16(
    void*          qkv_gate_buf,       /* FP16 [num_tokens, qkv_gate_stride]: [Q | K | V | Gate] */
    int32_t        qkv_gate_stride,    /* >= (num_q_heads + 2 * num_kv_heads) * head_dim */
    const int32_t* positions,          /* I32 [num_tokens] */
    const int32_t* slot_indices,       /* paged: flat KV slot; SWA ring: optional seq_slot (NULL -> 0) */
    void*          k_cache,            /* optional K cache (FP16 / FP8_E4M3 / NVFP4_UNIT_1X16) */
    void*          v_cache,            /* optional V cache (FP16 / FP8_E4M3 / NVFP4_UNIT_1X16) */
    int32_t        num_tokens,
    int32_t        num_q_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          qk_scale_factor,    /* 3.87f for Muse-Glimmer Q */
    float          rope_theta,         /* 500000.0f for local SWA layers */
    int32_t        apply_rope,         /* 1 -> HF rotate-half RoPE, 0 -> strict NoPE */
    float          rms_eps,            /* 1e-5f */
    int32_t        kv_dtype,           /* 0=FP16, 1=FP8_E4M3, 2=NVFP4_UNIT_1X16 */
    int32_t        is_swa_ring,        /* 1 -> (seq_slot * swa_ring_cap + pos % swa_ring_cap) */
    int32_t        swa_ring_cap,
    Sm75Stream     stream);

Sm75Status sm75_muse_sigmoid_gate_mul_strided_fp16(
    void*       attn_out,      /* FP16 [rows, cols] in-place *= sigmoid(gate) */
    const void* qkv_gate_buf,  /* FP16 [rows, gate_stride] */
    int32_t     rows,
    int32_t     cols,
    int32_t     gate_stride,
    int32_t     gate_offset,
    Sm75Stream  stream);

Sm75Status sm75_muse_postnorm_res_prenorm_fp16(
    const void* proj_in,            /* FP16 [rows, hidden_size] */
    void*       residual_inout,     /* FP16 [rows, hidden_size] updated in-place */
    const void* post_w_fp32,        /* FP32 [hidden_size] */
    const void* pre_w_fp32_or_null, /* optional FP32 [hidden_size] */
    void*       pre_out_or_null,    /* optional FP16 [rows, hidden_size] */
    int32_t     rows,
    int32_t     hidden_size,
    float       post_eps,
    float       pre_eps,
    int32_t     add_one_offset,     /* 1 -> Gemma (1.0f + w), 0 -> plain w */
    Sm75Stream  stream);

Sm75Status sm75_softcap_logits_fp32(
    float*     logits,            /* FP32 [num_elems] in-place */
    int64_t    num_elems,
    float      output_multiplier, /* 0.19611613513818404f for Muse-Glimmer */
    float      softcap,           /* 20.0f for Muse-Glimmer (<=0 disables tanh cap) */
    Sm75Stream stream);

/* ========================================================================= */
/* 13. v0.2.2.0 (Contracts C-101 & C-102): Native SM75 Prefill QSA/GDN/HC/   */
/*     Fused MoE Prefill, Lossless PIX P2P Push4 & DFlash Peer Sum           */
/* ========================================================================= */

/* 13a. Contract C-101: QSA BQ=4 Sparse Prefill, Indexer, TopK-512, DCP2 & GDN Conv1D */
Sm75Status sm75_qsa_plan_direct_bq4_dcp2(
    const int32_t* sorted_block_indices,
    const int32_t* query_positions,
    int32_t        num_queries,
    int32_t        top_k_blocks,
    int32_t        dcp_rank,
    int32_t*       plan_blocks,
    uint8_t*       plan_masks8,
    int32_t*       plan_counts,
    int32_t        max_union_blocks,
    Sm75Stream     stream);

Sm75Status sm75_qsa_flash_bq4_g8_bn32_ptx(
    const void*    q_fp16,
    const void*    k_cache_fp8,
    const void*    v_cache_fp8,
    const float*   k_scales,
    const float*   v_scales,
    const int32_t* block_table,
    const int32_t* plan_blocks,
    const uint8_t* plan_masks8,
    const int32_t* plan_counts,
    void*          local_o_fp16,
    float*         local_lse_f32_2,
    int32_t        num_queries,
    int32_t        num_q_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        max_union_blocks,
    int32_t        group_offset,
    int32_t        group_count,
    float          softmax_scale,
    Sm75Stream     stream);

Sm75Status sm75_qsa_indexer_causal_smem_fp16out(
    const void*    q_idx_fp16,
    const void*    k_idx_cache,
    const int32_t* block_table,
    const float*   head_weights_fp32,
    uint16_t*      scores_ord15_u16,
    int32_t        row_start,
    int32_t        num_rows,
    int32_t        seq_start_pos,
    int32_t        total_vis_blocks,
    int32_t        page_size,
    int32_t        kv_dtype,
    Sm75Stream     stream);

Sm75Status sm75_qsa_topk512_2pass_sorted(
    const uint16_t* scores_ord15_u16,
    const int32_t*  vis_block_counts,
    int32_t*        out_sorted_blocks,
    int32_t         num_rows,
    int32_t         score_stride,
    int32_t         k_select,
    Sm75Stream      stream);

Sm75Status sm75_dcp2_a2a_lse_reduce_fp16_gated(
    void* const*  peer_o_fp16,
    float* const* peer_lse_f32_2,
    const void*   gate_fp16,
    void*         out_fp16,
    int32_t       dcp_rank,
    int32_t       num_queries,
    int32_t       num_q_heads,
    int32_t       head_dim,
    int32_t       group_offset,
    int32_t       group_count,
    Sm75Stream    stream);

Sm75Status sm75_gdn_conv1d_split_l2norm_fp16(
    const void*    x_qkv_fp16,
    const void*    conv_w_fp16,
    const void*    conv_b_fp16,
    void*          conv_state_fp16,
    const int32_t* cu_seqlens,
    const int32_t* state_indices,
    void*          out_q_fp16,
    void*          out_k_fp16,
    void*          out_v_fp16,
    int32_t        num_seqs,
    int32_t        total_tokens,
    int32_t        q_heads,
    int32_t        v_heads,
    int32_t        head_dim,
    int32_t        kernel_size,
    float          l2_eps,
    Sm75Stream     stream);

/* 13b. Contract C-102: Fused HC INT8 IMMA, 3-Stage Fused MoE Prefill,
 *      100% Lossless PIX P2P Push4 & DFlash Vectorized Peer Sum */
/* Note: norm_w_fp16 consumes Qwen4 hc_norm FP16 [4 * hidden_dim] with (1.0f + w) offset. */
Sm75Status sm75_hc_stage1_norm_int8_inj_sm75(
    void*       hc_streams_fp16,
    const void* block_out_fp16,
    const void* norm_w_fp16,
    const void* w_inj_fp16,
    int8_t*     out_q_int8,
    float*      out_s_fp32,
    float*      out_rrms_fp32,
    void*       out_inj_fp16,
    int32_t     rows,
    int32_t     hidden_dim,
    float       eps,
    Sm75Stream  stream);

Sm75Status sm75_hc_stage2_up_imma_gate_mix_sm75(
    const int8_t* down_q_int8,
    const float*  down_s_fp32,
    const int8_t* w_up_int8,
    const float*  w_up_s_fp32,
    const void*   hc_streams_fp16,
    const float*  rrms_fp32,
    const void*   norm_w_fp16,
    const void*   inj_fp16,
    void*         out_block_in_fp16,
    int32_t       rows,
    int32_t       hidden_dim,
    int32_t       bottleneck_dim,
    Sm75Stream    stream);

/* quant_kind: 0=NVFP4_HUMMING_1x16, 1=FP8_E4M3_BLOCK_128
 * accum_mode: 0=FP32_EXACT (default), 1=FP16_PRESCALED (1/128 prescaled 2x HMMA)
 * down_band_n_tiles: L2-banding N-tile width (default 2 when <= 0). */
Sm75Status sm75_moe_prefill_fused_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const float*   topk_weights,
    const void*    w13_packed,
    const void*    w13_scales,
    const float*   w13_gscales,
    const void*    w2_packed,
    const void*    w2_scales,
    const float*   w2_gscales,
    void*          out_with_shared_fp16,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    int32_t        quant_kind,
    int32_t        accum_mode,
    int32_t        down_band_n_tiles,
    Sm75Stream     stream);

Sm75Status sm75_p2p_push_reducescatter4_fp16(
    void* const*     peer_stage_ptrs,
    const void*      local_in_fp16,
    void*            local_shard_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t*        local_signal_ptr,
    uint32_t         step_seq,
    int32_t          rank,
    int32_t          world_size,
    int64_t          total_elems,
    Sm75Stream       stream);

Sm75Status sm75_p2p_push_allgather4_fp16(
    void* const*     peer_out_ptrs,
    const void*      local_shard_in_fp16,
    void*            local_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t*        local_signal_ptr,
    uint32_t         step_seq,
    int32_t          rank,
    int32_t          world_size,
    int64_t          shard_elems,
    Sm75Stream       stream);

Sm75Status sm75_dflash_sum_peer_fp16(
    const void* const* peer_ptrs,
    void*              out_fp16,
    int32_t            num_peers,
    int64_t            num_elems,
    Sm75Stream         stream);

/* ========================================================================= */
/* 14. v0.2.1-beta3 (Contracts C-201 & C-202):                               */
/*     INT8-g128 Fused MoE & Dense Prefill, GDN 2-CTA/SM, Pair P2P & DCP2    */
/* ========================================================================= */

/* 14a. Contract C-201.1: 3-Stage Fused Prefill MoE for Int8Group128
 * accum_mode: 0=FP32_EXACT (Humming 8x8 scales, default),
 *             1=FP16_PRESCALED (Humming 8x8 scales),
 *             2=FP32_EXACT (raw scales), 3=FP16_PRESCALED (raw scales).
 * down_band_n_tiles: L2-banding N-tile width (default 2 when <= 0). */
Sm75Status sm75_moe_prefill_fused_int8_g128_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const float*   topk_weights,
    const int8_t*  w13_int8,
    const float*   w13_scales_f32,
    const int8_t*  w2_int8,
    const float*   w2_scales_f32,
    void*          out_with_shared_fp16,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    int32_t        accum_mode,
    int32_t        down_band_n_tiles,
    Sm75Stream     stream);

/* 14b. Contract C-201.2: GDN 2-CTA/SM Fused WY Prefill (2-phase KD=64, BV=16, SMEM <= 28 KiB) */
Sm75Status sm75_gdn_wy_prep_ap_2cta_sm75(
    const void*    q,
    const void*    k,
    const float*   beta,
    const float*   g_in,
    float*         g_cumsum_out,
    void*          a_bar_out,
    void*          p_out,
    const int32_t* cu_seqlens,
    const int32_t* chunk_indices,
    int32_t        total_tokens,
    int32_t        num_seqs,
    int32_t        nt_total,
    int32_t        H,
    int32_t        Hg,
    Sm75Stream     stream);

Sm75Status sm75_gdn_wy_recurrent_o_2cta_sm75(
    const void*    q,
    const void*    k,
    const void*    v,
    const void*    a_bar,
    const void*    p_mat,
    const float*   g_cumsum,
    const float*   h_state_in,
    void*          out,
    float*         h_state_out,
    const int32_t* cu_seqlens,
    const int32_t* state_indices,
    float*         ckpt_state,
    const int32_t* ckpt_offsets,
    int64_t        state_stride_seq,
    float          scale,
    int32_t        total_tokens,
    int32_t        num_seqs,
    int32_t        H,
    int32_t        Hg,
    int32_t        V,
    int32_t        bv_hint,
    Sm75Stream     stream);

/* 14c. Contract C-201.3: Fused Dense Prefill INT8 Group128 -> FP16 (zero d_c_i32 HBM bounce) */
Sm75Status sm75_dense_prefill_int8_g128_fp16out_sm75(
    const void*   x_fp16,
    const int8_t* w_int8,
    const float*  w_scales_f32,
    void*         out_fp16,
    int32_t       m,
    int32_t       n,
    int32_t       k,
    int32_t       accum_mode,
    Sm75Stream    stream);

/* 14d. Contract C-202: 100% Lossless FP16+FP32 Pair P2P & Pair DCP2 Gated LSE Reduce */
Sm75Status sm75_p2p_pair_reduce_fp16(
    void*       local_dst_fp16,
    const void* peer_src_fp16,
    int64_t     count,
    Sm75Stream  stream);

Sm75Status sm75_p2p_pair_copy_fp16(
    void*       peer_dst_fp16,
    const void* local_src_fp16,
    int64_t     count,
    Sm75Stream  stream);

Sm75Status sm75_dcp2_pair_p2p_lse_fp16_gated(
    const void*  local_o_fp16,
    const float* local_lse_f32_2,
    const void*  peer_o_fp16,
    const float* peer_lse_f32_2,
    const void*  gate_fp16,
    void*        out_fp16,
    int32_t      num_queries,
    int32_t      num_q_heads,
    int32_t      head_dim,
    int32_t      group_offset,
    int32_t      group_count,
    Sm75Stream   stream);

/* ========================================================================= */
/* 15. v0.2.1 (Contract C-403): Flat-Curve Lossless Prefill Optimization     */
/*     QSA Bq=2 Union Planner + Flash PTX & 2-CTA/SM FP32_EXACT NVFP4 MoE    */
/* ========================================================================= */

/* 15a. Contract C-403.1: QSA Bq=2 Union Planner (2 queries/group) + Flash PTX */
Sm75Status sm75_qsa_plan_bq2_union_blocks(
    const int32_t* sorted_block_indices,
    const int32_t* query_positions,
    int32_t        num_queries,
    int32_t        top_k_blocks,
    int32_t        dcp_rank,
    int32_t*       plan_blocks,
    uint8_t*       plan_masks8,
    int32_t*       plan_counts,
    int32_t        max_union_blocks,
    Sm75Stream     stream);

Sm75Status sm75_qsa_flash_bq2_g8_bn32_ptx(
    const void*    q_fp16,
    const void*    k_cache_fp8,
    const void*    v_cache_fp8,
    const float*   k_scales,
    const float*   v_scales,
    const int32_t* block_table,
    const int32_t* plan_blocks,
    const uint8_t* plan_masks8,
    const int32_t* plan_counts,
    void*          local_o_fp16,
    float*         local_lse_f32_2,
    int32_t        num_queries,
    int32_t        num_q_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        max_union_blocks,
    int32_t        group_offset,
    int32_t        group_count,
    float          softmax_scale,
    Sm75Stream     stream);

/* 15b. Contract C-403.2: 2-CTA/SM Lossless FP32_EXACT NVFP4 Prefill MoE (BM=64) */
Sm75Status sm75_moe_nvfp4_gateup_bm64_fp32_2cta(
    const void*    x_fp16,
    const void*    w13_packed,
    const void*    w13_scales,
    const float*   w13_gscales,
    void*          out_act_sorted_fp16,
    const int32_t* sorted_tasks,
    const int32_t* tile_experts_64,
    const int32_t* tile_starts_64,
    const int32_t* tile_lens_64,
    const int32_t* num_tiles_64_ptr,
    int32_t*       work_counter,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        top_k,
    Sm75Stream     stream);

Sm75Status sm75_moe_nvfp4_prefill_2cta_fp32_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const float*   topk_weights,
    const void*    w13_packed,
    const void*    w13_scales,
    const float*   w13_gscales,
    const void*    w2_packed,
    const void*    w2_scales,
    const float*   w2_gscales,
    void*          out_with_shared_fp16,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    int32_t        down_band_n_tiles,
    Sm75Stream     stream);

/* ========================================================================= */
/* 16. v0.2.2-beta9: Fused FP16 HC Prefill, QSA Rev32K Indexer, Strided/Gated */
/*     MoE & GDN Helpers, and Split GateUp/Down Prefill MoE Entrypoints      */
/* ========================================================================= */

/* 16a. Fused FP16 Prefill HyperConnection HMMA Kernels (hc_prefill_fp16_sm75.cu) */
Sm75Status sm75_hc_stage1_combine_norm_inj_fp16(
    void*       hc_streams_fp16,
    const void* block_out_fp16,
    const void* prev_inj_fp16,
    const void* norm_w_fp16,
    const void* w_inj_fp16,
    void*       out_rrms_fp32,
    void*       out_inj_fp16,
    void*       out_xn_fp16_opt,
    int32_t     num_tokens,
    int32_t     hidden_size,
    float       eps,
    Sm75Stream  stream);

Sm75Status sm75_hc_stage2a_down_hmma_fp16(
    const void* hc_streams_fp16,
    const void* rrms_fp32,
    const void* norm_w_fp16,
    const void* w_down_fp16,
    void*       out_down_fp16,
    void*       workspace_fp32_opt,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     rank_dim,
    int32_t     split_k,
    Sm75Stream  stream);

Sm75Status sm75_hc_stage2_up_hmma_gate_mix_fp16(
    const void* down_fp16,
    const void* w_up_fp16,
    const void* hc_streams_fp16,
    const void* rrms_fp32,
    const void* norm_w_fp16,
    const void* xn_fp16_opt,
    void*       out_block_in_fp16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     rank_dim,
    Sm75Stream  stream);

/* 16b. QSA10 Reverse-Latest-32K Lossless Indexer + Top-512 (qsa_indexer_rev32k_sm75.cu) */
Sm75Status sm75_qsa_indexer_rev32k_workspace_bytes(
    int32_t   max_row_chunk,
    int32_t   max_vis_blocks,
    uint64_t* out_bytes);

Sm75Status sm75_qsa_indexer_rev32k_topk512_fp16(
    const void*    q_idx_fp16,
    const void*    comp_k_cache_fp16,
    const int32_t* block_table,
    const void*    head_weights_fp32_opt,
    int32_t*       out_sorted_blocks_i32,
    void*          workspace,
    uint64_t       workspace_bytes,
    int32_t        num_rows,
    int32_t        row_start_offset,
    int32_t        seq_start_pos,
    int32_t        max_vis_blocks,
    int32_t        comp_page_size,
    int32_t        max_blocks_per_seq,
    int32_t        idx_dim,
    float          scale,
    Sm75Stream     stream);

/* 16c. Strided & Gated MoE / GDN Kernels (beta9_moe_gdn_strided_sm75.cu) */
Sm75Status sm75_topk_softmax_strided_fp16(
    const void* gating_fp16,
    int32_t     gate_row_stride,
    void*       out_weights_fp32,
    int32_t*    out_ids_i32,
    int32_t     num_tokens,
    int32_t     num_experts,
    int32_t     top_k,
    int32_t     renormalize,
    Sm75Stream  stream);

Sm75Status sm75_silu_and_mul_gated_fp16(
    const void* gate_up_fp16,
    const void* scalar_gate_fp16,
    int32_t     gate_row_stride,
    void*       out_fp16,
    int32_t     num_tokens,
    int32_t     inter_dim,
    Sm75Stream  stream);

Sm75Status sm75_silu_mul_gated_to_int8_g128(
    const void* gate_up_fp16,
    const void* scalar_gate_fp16,
    int32_t     gate_row_stride,
    int8_t*     out_q_i8,
    void*       out_scale_fp32,
    int32_t     num_tokens,
    int32_t     inter_dim,
    Sm75Stream  stream);

Sm75Status sm75_gdn_conv1d_split_l2norm_strided_fp16(
    const void*    x_qkv_fp16,
    int32_t        x_row_stride,
    const void*    conv_w_fp16,
    const void*    conv_b_fp16,
    void*          conv_state_fp16,
    const int32_t* cu_seqlens,
    const int32_t* state_indices,
    void*          out_q_fp16,
    void*          out_k_fp16,
    void*          out_v_fp16,
    int32_t        num_seqs,
    int32_t        total_tokens,
    int32_t        q_heads,
    int32_t        v_heads,
    int32_t        head_dim,
    int32_t        kernel_size,
    float          l2_eps,
    Sm75Stream     stream);

Sm75Status sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16(
    const void* o_in,
    const void* z_in,
    int32_t     z_tok_stride,
    const void* norm_w,
    void*       out,
    int64_t     num_tokens,
    int32_t     v_heads,
    int32_t     head_dim,
    float       eps,
    Sm75Stream  stream);

Sm75Status sm75_gdn_fused_sigmoid_gating_strided_fp16(
    const void*  ab_in,
    int32_t      ab_tok_stride,
    const float* a_log,
    const float* dt_bias,
    float*       g_out,
    float*       beta_out,
    int64_t      num_tokens,
    int32_t      v_heads,
    Sm75Stream   stream);

/* 16d. Split GateUp / Down Prefill MoE Entrypoints (shared-expert overlap) */
Sm75Status sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const void*    w13_packed,
    const void*    w13_scales,
    const float*   w13_gscales,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    Sm75Stream     stream);

Sm75Status sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75(
    const float* topk_weights,
    const void*  w2_packed,
    const void*  w2_scales,
    const float* w2_gscales,
    void*        out_with_shared_fp16,
    void*        workspace,
    size_t       ws_bytes,
    int32_t      num_tokens,
    int32_t      hidden_size,
    int32_t      inter_size,
    int32_t      num_experts_local,
    int32_t      top_k,
    int32_t      down_band_n_tiles,
    Sm75Stream   stream);

Sm75Status sm75_moe_prefill_fused_gateup_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const void*    w13_packed,
    const void*    w13_scales,
    const float*   w13_gscales,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    int32_t        quant_kind,
    int32_t        accum_mode,
    Sm75Stream     stream);

Sm75Status sm75_moe_prefill_fused_down_sm75(
    const float* topk_weights,
    const void*  w2_packed,
    const void*  w2_scales,
    const float* w2_gscales,
    void*        out_with_shared_fp16,
    void*        workspace,
    size_t       ws_bytes,
    int32_t      num_tokens,
    int32_t      hidden_size,
    int32_t      inter_size,
    int32_t      num_experts_local,
    int32_t      top_k,
    int32_t      quant_kind,
    int32_t      accum_mode,
    int32_t      down_band_n_tiles,
    Sm75Stream   stream);

Sm75Status sm75_moe_prefill_fused_int8_g128_gateup_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const int8_t*  w13_int8,
    const float*   w13_scales_f32,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    int32_t        accum_mode,
    Sm75Stream     stream);

Sm75Status sm75_moe_prefill_fused_int8_g128_down_sm75(
    const float*  topk_weights,
    const int8_t* w2_int8,
    const float*  w2_scales_f32,
    void*         out_with_shared_fp16,
    void*         workspace,
    size_t        ws_bytes,
    int32_t       num_tokens,
    int32_t       hidden_size,
    int32_t       inter_size,
    int32_t       num_experts_local,
    int32_t       top_k,
    int32_t       accum_mode,
    int32_t       down_band_n_tiles,
    Sm75Stream    stream);

/* ========================================================================= */
/* === Section 17: v0.2.2-beta10 QSA Head-Split DCP2 Flash Prefill ===       */
/* ========================================================================= */

Sm75Status sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx(
    const void*    q_fp16,
    const void*    k_cache_fp8,
    const void*    v_cache_fp8,
    const float*   k_scales,
    const float*   v_scales,
    const int32_t* block_table,
    const int32_t* plan_blocks,
    const uint8_t* plan_masks8,
    const int32_t* plan_counts,
    void*          local_o_headsplit_fp16,
    float*         local_lse_headsplit_f32_2,
    int32_t        num_queries,
    int32_t        num_q_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        max_union_blocks,
    int32_t        group_offset,
    int32_t        group_count,
    int32_t        out_row_offset,
    int32_t        out_row_stride,
    float          softmax_scale,
    Sm75Stream     stream);

Sm75Status sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx(
    const void*    q_fp16,
    const void*    k_cache_fp8,
    const void*    v_cache_fp8,
    const float*   k_scales,
    const float*   v_scales,
    const int32_t* block_table,
    const int32_t* plan_blocks,
    const uint8_t* plan_masks8,
    const int32_t* plan_counts,
    void*          local_o_headsplit_fp16,
    float*         local_lse_headsplit_f32_2,
    int32_t        num_queries,
    int32_t        num_q_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        max_union_blocks,
    int32_t        group_offset,
    int32_t        group_count,
    int32_t        out_row_offset,
    int32_t        out_row_stride,
    float          softmax_scale,
    Sm75Stream     stream);

/* ========================================================================= */
/* === Section 18: v0.2.2-beta11 PR #797 Full INT8 Turbo (Opt-In Mode) ===   */
/* ========================================================================= */

/* 18a. Pillar A: INT8-g128 Compressed Prefill AR / RS / AG (p2p_int8_ar_sm75.cu) */
Sm75Status sm75_ar_quant_fp16_to_int8_g128(
    const void* in_fp16,
    void*       out_packed,
    int64_t     num_elems,
    Sm75Stream  stream);

Sm75Status sm75_ar_dequant_int8_g128_to_fp16(
    const void* in_packed,
    void*       out_fp16,
    int64_t     num_elems,
    Sm75Stream  stream);

Sm75Status sm75_p2p_pair_reduce_int8_g128_to_int8_g128(
    const void* local_a_packed,
    const void* peer_b_packed,
    void*       out_packed,
    int64_t     num_elems,
    Sm75Stream  stream);

Sm75Status sm75_p2p_pair_reduce_int8_g128_to_fp16(
    const void* local_a_packed,
    const void* peer_b_packed,
    void*       out_fp16,
    int64_t     num_elems,
    Sm75Stream  stream);

Sm75Status sm75_p2p_push_reducescatter4_int8_g128(
    void* const*     peer_stage_ptrs,
    const void*      local_in_fp16,
    void*            local_shard_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t*        local_signal_ptr,
    uint32_t         step_seq,
    int32_t          rank,
    int32_t          world_size,
    int64_t          total_elems,
    Sm75Stream       stream);

Sm75Status sm75_p2p_push_allgather4_int8_g128(
    void* const*     peer_out_ptrs,
    const void*      local_shard_in_fp16,
    void*            local_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t*        local_signal_ptr,
    uint32_t         step_seq,
    int32_t          rank,
    int32_t          world_size,
    int64_t          shard_elems,
    Sm75Stream       stream);

/* 18b. Pillar B: QSA10 Pool-2 Page-Local SoA INT8 (132 B/blk) + 130-TOPS IMMA */
Sm75Status sm75_qsa_compress_store_int8_soa(
    const void*    raw_k_in,
    const int64_t* positions,
    const int64_t* rope_positions,
    const int32_t* token_to_req,
    void*          raw_k_ring,
    const void*    k_ln_weight,
    const int32_t* comp_block_table,
    void*          compressed_k_cache,
    int32_t        num_tokens,
    int32_t        idx_dim,
    int32_t        compress_ratio,
    int32_t        ring_cap,
    int32_t        page_size,
    int32_t        comp_table_width,
    int32_t        rotary_dim,
    float          rope_theta,
    float          rms_eps,
    int32_t        gemma_mode,
    Sm75Stream     stream);

Sm75Status sm75_qsa_scorer_dp4a_int8_soa(
    const void*    q_idx,
    const void*    compressed_k_cache,
    const int32_t* comp_block_table,
    const int32_t* token_to_req,
    const int32_t* visible_blocks,
    const float*   index_weights,
    float*         scores_out,
    int32_t        num_tokens,
    int32_t        num_reqs,
    int32_t        decode_query_len,
    int32_t        idx_heads,
    int32_t        idx_dim,
    int32_t        page_size,
    int32_t        comp_table_width,
    int32_t        max_comp_blocks,
    float          scale,
    Sm75Stream     stream);

Sm75Status sm75_qsa_dequant_pool2_int8_soa_to_fp16(
    const void*    compressed_k_cache,
    const int32_t* block_table,
    void*          out_fp16,
    int32_t        k_start,
    int32_t        num_blocks_out,
    int32_t        num_kv_blocks,
    int32_t        comp_page_size,
    int32_t        max_blocks_per_seq,
    int32_t        idx_dim,
    Sm75Stream     stream);

Sm75Status sm75_qsa_indexer_rev32k_int8_soa_sm75(
    const void*    q_idx_fp16,
    const void*    comp_k_cache_int8_soa,
    const int32_t* block_table,
    const void*    head_weights_fp32_opt,
    int32_t*       out_sorted_blocks_i32,
    void*          workspace,
    uint64_t       workspace_bytes,
    int32_t        num_rows,
    int32_t        row_start_offset,
    int32_t        seq_start_pos,
    int32_t        max_vis_blocks,
    int32_t        comp_page_size,
    int32_t        max_blocks_per_seq,
    int32_t        idx_dim,
    float          scale,
    Sm75Stream     stream);

/* 18c. Pillar C-1: Fused 130-TOPS HC Stage 2a Down IMMA + SiLU/hc + Group128 Quant */
Sm75Status sm75_hc_stage2a_down_imma_silu_sm75(
    const int8_t* x_q_int8,
    const float*  x_s_fp32,
    const int8_t* w_down_int8,
    const float*  w_down_s_fp32,
    int8_t*       out_down_q_int8,
    float*        out_down_s_fp32,
    int32_t       rows,
    int32_t       bottleneck_dim,
    int32_t       k_dim,
    int32_t       hc_count,
    int32_t       bs_is_humming_layout,
    Sm75Stream    stream);

#ifdef __cplusplus
}
#endif

#endif /* SM75_AOT_H */
