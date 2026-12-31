//! Exact `#[repr(C)]` POD mirrors for `rt/csrc/include/sm75_aot.h` (ABI v1).

use libc::c_void;

pub const SM75_AOT_ABI_VERSION: i32 = 1;

pub type Sm75Status = i32;
pub type Sm75Stream = *mut c_void;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm75StatusCode {
    Ok = 0,
    ErrInvalidArg = -1,
    ErrUnsupported = -2,
    ErrCuda = -3,
    ErrDeviceArch = -4,
}

impl Sm75StatusCode {
    pub fn from_raw(code: Sm75Status) -> Option<Self> {
        match code {
            0 => Some(Self::Ok),
            -1 => Some(Self::ErrInvalidArg),
            -2 => Some(Self::ErrUnsupported),
            -3 => Some(Self::ErrCuda),
            -4 => Some(Self::ErrDeviceArch),
            _ => None,
        }
    }
}

pub const SM75_OK: Sm75Status = 0;
pub const SM75_ERR_INVALID_ARG: Sm75Status = -1;
pub const SM75_ERR_UNSUPPORTED: Sm75Status = -2;
pub const SM75_ERR_CUDA: Sm75Status = -3;
pub const SM75_ERR_DEVICE_ARCH: Sm75Status = -4;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm75DType {
    F16 = 0,
    F32 = 1,
    Bf16 = 2,
    I32 = 3,
    I64 = 4,
    U8 = 5,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm75QsaKvFormat {
    Fp16 = 0,
    Fp8 = 1,
    Nvfp4 = 2,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm75HummingGemmKind {
    Dense = 0,
    MoeIndexed = 1,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm75HummingWeightDType {
    Fp8E4M3 = 0,
    Nvfp4E2M1 = 1,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm75FlashAttnMode {
    CausalPaged = 0,
    SwaPaged = 1,
    BidirVarlenVit = 2,
    Dflash2Block = 3,
}

/* ========================================================================= */
/* 1. Fused SM75 Warp-Level MoE Top-K Softmax + token_alpha (0 B LMEM)       */
/* ========================================================================= */

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75TopkSoftmaxArgs {
    pub gating_output: *const c_void,
    pub topk_weights: *mut f32,
    pub topk_ids: *mut c_void,
    pub num_tokens: i64,
    pub num_experts: i32,
    pub top_k: i32,
    pub k_train: i32,
    pub gate_dtype: i32,
    pub id_dtype: i32,
    pub alpha_max: f32,
}

impl Default for Sm75TopkSoftmaxArgs {
    fn default() -> Self {
        Self {
            gating_output: std::ptr::null(),
            topk_weights: std::ptr::null_mut(),
            topk_ids: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            k_train: 0,
            gate_dtype: Sm75DType::F16 as i32,
            id_dtype: Sm75DType::I32 as i32,
            alpha_max: 0.0,
        }
    }
}

/* ========================================================================= */
/* 2. Direct UVA/IPC Symmetric-Memory DCP2/4 FP32 LSE All-to-All Reduce      */
/* ========================================================================= */

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75DirectDcpArgs {
    pub partial_output: *const f32,
    pub partial_lse: *const c_void,
    pub seq_lens: *const i32,
    pub query_start_loc: *const i32,
    pub peer_output_ptrs: *const i64,
    pub peer_lse_ptrs: *const i64,
    pub peer_signal_ptrs: *const i64,
    pub received_output: *const f32,
    pub received_lse: *const f32,
    pub received_signal: *const u32,
    pub epoch: *mut i64,
    pub combined_output: *mut f32,
    pub num_tokens: i64,
    pub max_num_tokens: i64,
    pub num_seqs: i64,
    pub total_heads: i64,
    pub head_dim: i64,
    pub output_token_stride: i64,
    pub lse_token_stride: i64,
    pub world_size: i32,
    pub rank: i32,
    pub lse_dtype: i32,
    pub is_lse_base_on_e: i32,
}

impl Default for Sm75DirectDcpArgs {
    fn default() -> Self {
        Self {
            partial_output: std::ptr::null(),
            partial_lse: std::ptr::null(),
            seq_lens: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            peer_output_ptrs: std::ptr::null(),
            peer_lse_ptrs: std::ptr::null(),
            peer_signal_ptrs: std::ptr::null(),
            received_output: std::ptr::null(),
            received_lse: std::ptr::null(),
            received_signal: std::ptr::null(),
            epoch: std::ptr::null_mut(),
            combined_output: std::ptr::null_mut(),
            num_tokens: 0,
            max_num_tokens: 0,
            num_seqs: 0,
            total_heads: 0,
            head_dim: 0,
            output_token_stride: 0,
            lse_token_stride: 0,
            world_size: 0,
            rank: 0,
            lse_dtype: Sm75DType::F32 as i32,
            is_lse_base_on_e: 0,
        }
    }
}

/* ========================================================================= */
/* 3. SM75 WMMA QSA Sparse Paged Attention (FP16 / FP8 / NVFP4) + Split-K    */
/* ========================================================================= */

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75QsaPagedArgs {
    pub q: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub indices: *const i32,
    pub block_table: *const i32,
    pub token_to_req: *const i32,
    pub partial_output: *mut c_void,
    pub partial_lse: *mut c_void,
    pub output: *mut c_void,
    pub output_gate: *const c_void,
    pub lut: *const c_void,
    pub softmax_scale: f32,
    pub output_scale: f32,
    pub stride_q_row: i64,
    pub stride_q_head: i64,
    pub stride_k_block: i64,
    pub stride_k_page: i64,
    pub stride_k_head: i64,
    pub stride_v_block: i64,
    pub stride_v_page: i64,
    pub stride_v_head: i64,
    pub stride_indices_row: i64,
    pub stride_table_req: i64,
    pub stride_out_row: i64,
    pub stride_out_head: i64,
    pub stride_gate_row: i64,
    pub stride_gate_head: i64,
    pub rows: i32,
    pub num_blocks: i32,
    pub num_requests: i32,
    pub sel_width: i32,
    pub page_size: i32,
    pub table_width: i32,
    pub kv_heads: i32,
    pub heads: i32,
    pub num_splits: i32,
    pub kv_format: i32,
    pub return_lse: i32,
}

impl Default for Sm75QsaPagedArgs {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            indices: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_req: std::ptr::null(),
            partial_output: std::ptr::null_mut(),
            partial_lse: std::ptr::null_mut(),
            output: std::ptr::null_mut(),
            output_gate: std::ptr::null(),
            lut: std::ptr::null(),
            softmax_scale: 0.0,
            output_scale: 1.0,
            stride_q_row: 0,
            stride_q_head: 0,
            stride_k_block: 0,
            stride_k_page: 0,
            stride_k_head: 0,
            stride_v_block: 0,
            stride_v_page: 0,
            stride_v_head: 0,
            stride_indices_row: 0,
            stride_table_req: 0,
            stride_out_row: 0,
            stride_out_head: 0,
            stride_gate_row: 0,
            stride_gate_head: 0,
            rows: 0,
            num_blocks: 0,
            num_requests: 0,
            sel_width: 0,
            page_size: 16,
            table_width: 0,
            kv_heads: 0,
            heads: 0,
            num_splits: 1,
            kv_format: Sm75QsaKvFormat::Fp16 as i32,
            return_lse: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75QsaMergeSplitkArgs {
    pub partial_output: *const f32,
    pub partial_lse: *const f32,
    pub output_gate: *const c_void,
    pub output: *mut c_void,
    pub out_lse: *mut f32,
    pub stride_out_row: i64,
    pub stride_out_head: i64,
    pub stride_gate_row: i64,
    pub stride_gate_head: i64,
    pub rows: i32,
    pub heads: i32,
    pub num_splits: i32,
    pub return_lse: i32,
}

impl Default for Sm75QsaMergeSplitkArgs {
    fn default() -> Self {
        Self {
            partial_output: std::ptr::null(),
            partial_lse: std::ptr::null(),
            output_gate: std::ptr::null(),
            output: std::ptr::null_mut(),
            out_lse: std::ptr::null_mut(),
            stride_out_row: 0,
            stride_out_head: 0,
            stride_gate_row: 0,
            stride_gate_head: 0,
            rows: 0,
            heads: 0,
            num_splits: 1,
            return_lse: 0,
        }
    }
}

/* ========================================================================= */
/* 4. GDN Legacy Recurrent Forward + Lane-Pack (FP16 D=128 + PR#16 Ckpt)     */
/* ========================================================================= */

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75GdnPackQkArgs {
    pub q_in: *const c_void,
    pub k_in: *const c_void,
    pub q_packed: *mut c_void,
    pub k_packed: *mut c_void,
    pub total_rows: i64,
    pub q_heads: i32,
}

impl Default for Sm75GdnPackQkArgs {
    fn default() -> Self {
        Self {
            q_in: std::ptr::null(),
            k_in: std::ptr::null(),
            q_packed: std::ptr::null_mut(),
            k_packed: std::ptr::null_mut(),
            total_rows: 0,
            q_heads: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75GdnForwardArgs {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub gate: *const f32,
    pub beta: *const f32,
    pub initial_state: *const f32,
    pub output: *mut c_void,
    pub final_state: *mut f32,
    pub cu_seqlens: *const i32,
    pub ckpt_offsets: *const i32,
    pub ckpt_rows: *const i32,
    pub ckpt_state: *mut f32,
    pub ckpt_capacity: i32,
    pub input_batch: i32,
    pub batch: i32,
    pub tokens: i32,
    pub q_heads: i32,
    pub v_heads: i32,
    pub warps_per_block: i32,
    pub packed_qk: i32,
    pub scale: f32,
    pub q_stride_b: i64,
    pub q_stride_t: i64,
    pub q_stride_h: i64,
    pub q_stride_d: i64,
    pub k_stride_b: i64,
    pub k_stride_t: i64,
    pub k_stride_h: i64,
    pub k_stride_d: i64,
    pub v_stride_b: i64,
    pub v_stride_t: i64,
    pub v_stride_h: i64,
    pub v_stride_d: i64,
    pub gate_stride_b: i64,
    pub gate_stride_t: i64,
    pub gate_stride_h: i64,
    pub beta_stride_b: i64,
    pub beta_stride_t: i64,
    pub beta_stride_h: i64,
    pub state_stride_b: i64,
    pub state_stride_h: i64,
    pub state_stride_row: i64,
    pub state_stride_col: i64,
    pub ckpt_stride_b: i64,
    pub ckpt_stride_h: i64,
    pub ckpt_stride_row: i64,
    pub ckpt_stride_col: i64,
}

impl Default for Sm75GdnForwardArgs {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k: std::ptr::null(),
            v: std::ptr::null(),
            gate: std::ptr::null(),
            beta: std::ptr::null(),
            initial_state: std::ptr::null(),
            output: std::ptr::null_mut(),
            final_state: std::ptr::null_mut(),
            cu_seqlens: std::ptr::null(),
            ckpt_offsets: std::ptr::null(),
            ckpt_rows: std::ptr::null(),
            ckpt_state: std::ptr::null_mut(),
            ckpt_capacity: 0,
            input_batch: 0,
            batch: 0,
            tokens: 0,
            q_heads: 0,
            v_heads: 0,
            warps_per_block: 2,
            packed_qk: 0,
            scale: 0.0,
            q_stride_b: 0,
            q_stride_t: 0,
            q_stride_h: 0,
            q_stride_d: 1,
            k_stride_b: 0,
            k_stride_t: 0,
            k_stride_h: 0,
            k_stride_d: 1,
            v_stride_b: 0,
            v_stride_t: 0,
            v_stride_h: 0,
            v_stride_d: 1,
            gate_stride_b: 0,
            gate_stride_t: 0,
            gate_stride_h: 1,
            beta_stride_b: 0,
            beta_stride_t: 0,
            beta_stride_h: 1,
            state_stride_b: 0,
            state_stride_h: 0,
            state_stride_row: 128,
            state_stride_col: 1,
            ckpt_stride_b: 0,
            ckpt_stride_h: 0,
            ckpt_stride_row: 128,
            ckpt_stride_col: 1,
        }
    }
}

/* ========================================================================= */
/* 6. Agent-1: Humming SM75 Offline AOT GEMM & GPU Weight Repack             */
/* ========================================================================= */

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75HummingGemmArgs {
    pub a: *const c_void,
    pub b: *const c_void,
    pub c: *mut c_void,
    pub bs: *const c_void,
    pub bs2: *const c_void,
    pub sorted_ids: *const u32,
    pub expert_ids: *const u32,
    pub num_tokens_padded: *const u32,
    pub expert_layout: *const u32,
    pub routed_scale: *const c_void,
    pub locks: *mut i32,
    pub shape_m: u32,
    pub shape_n: u32,
    pub shape_k: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub num_sms: u32,
    pub gemm_kind: i32,
    pub weight_dtype: i32,
    pub use_routed_scale: i32,
    pub use_stream_k: i32,
}

impl Default for Sm75HummingGemmArgs {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            b: std::ptr::null(),
            c: std::ptr::null_mut(),
            bs: std::ptr::null(),
            bs2: std::ptr::null(),
            sorted_ids: std::ptr::null(),
            expert_ids: std::ptr::null(),
            num_tokens_padded: std::ptr::null(),
            expert_layout: std::ptr::null(),
            routed_scale: std::ptr::null(),
            locks: std::ptr::null_mut(),
            shape_m: 0,
            shape_n: 0,
            shape_k: 0,
            num_experts: 0,
            top_k: 1,
            num_sms: 0,
            gemm_kind: Sm75HummingGemmKind::Dense as i32,
            weight_dtype: Sm75HummingWeightDType::Fp8E4M3 as i32,
            use_routed_scale: 0,
            use_stream_k: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75HummingRepackArgs {
    pub src_weight: *const c_void,
    pub dst_repacked: *mut c_void,
    pub num_experts: i32,
    pub shape_n: i32,
    pub shape_k: i32,
    pub weight_bits: i32,
}

impl Default for Sm75HummingRepackArgs {
    fn default() -> Self {
        Self {
            src_weight: std::ptr::null(),
            dst_repacked: std::ptr::null_mut(),
            num_experts: 1,
            shape_n: 0,
            shape_k: 0,
            weight_bits: 8,
        }
    }
}

/* ========================================================================= */
/* 7. Agent-1: FlashInfer / SM75 AOT Attention (Full / SWA / DFlash2 / ViT)  */
/* ========================================================================= */

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75FlashAttnArgs {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub cu_seqlens_q: *const i32,
    pub cu_seqlens_kv: *const i32,
    pub block_table: *const i32,
    pub seq_lens_kv: *const i32,
    pub kv_lut: *const c_void,
    pub output: *mut c_void,
    pub lse: *mut f32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub batch_size: i32,
    pub num_qo_tokens: i32,
    pub num_kv_tokens: i32,
    pub num_qo_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub page_size: i32,
    pub max_blocks_per_seq: i32,
    pub window_left: i32,
    pub kv_dtype: i32,
    pub mode: i32,
    pub softmax_scale: f32,
}

impl Default for Sm75FlashAttnArgs {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k: std::ptr::null(),
            v: std::ptr::null(),
            cu_seqlens_q: std::ptr::null(),
            cu_seqlens_kv: std::ptr::null(),
            block_table: std::ptr::null(),
            seq_lens_kv: std::ptr::null(),
            kv_lut: std::ptr::null(),
            output: std::ptr::null_mut(),
            lse: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            batch_size: 0,
            num_qo_tokens: 0,
            num_kv_tokens: 0,
            num_qo_heads: 0,
            num_kv_heads: 0,
            head_dim: 256,
            page_size: 16,
            max_blocks_per_seq: 0,
            window_left: 0,
            kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
            mode: Sm75FlashAttnMode::CausalPaged as i32,
            softmax_scale: 0.0,
        }
    }
}

/* ========================================================================= */
/* 8e. Direct UVA P2P Collectives (ZERO NCCL inside Decode CUDA Graphs!)     */
/* ========================================================================= */

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75P2pAllReduceArgs {
    pub local_input: *const c_void,
    pub local_residual: *mut c_void,
    pub rmsnorm_weight: *const c_void,
    pub output: *mut c_void,
    pub peer_buf_ptrs: *const u64,
    pub peer_flag_ptrs: *const u64,
    pub local_staging: *mut c_void,
    pub local_flags: *mut u32,
    pub epoch: *mut u64,
    pub num_tokens: i64,
    pub hidden_size: i32,
    pub world_size: i32,
    pub rank: i32,
    pub pix_group_size: i32,
    pub eps: f32,
}

impl Default for Sm75P2pAllReduceArgs {
    fn default() -> Self {
        Self {
            local_input: std::ptr::null(),
            local_residual: std::ptr::null_mut(),
            rmsnorm_weight: std::ptr::null(),
            output: std::ptr::null_mut(),
            peer_buf_ptrs: std::ptr::null(),
            peer_flag_ptrs: std::ptr::null(),
            local_staging: std::ptr::null_mut(),
            local_flags: std::ptr::null_mut(),
            epoch: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            world_size: 1,
            rank: 0,
            pix_group_size: 1,
            eps: 1e-6,
        }
    }
}

/* ========================================================================= */
/* 11p. R1-B (Contract C-R1B): SM75 Native INT8 Group128 Humming GEMM Args   */
/* ========================================================================= */

/// Mirrors `Sm75HummingInt8GemmArgs` from `sm75_aot.h` §11p (128 bytes, align 8 on 64-bit).
/// Note: C field `as` is named `as_` in Rust because `as` is a keyword.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sm75HummingInt8GemmArgs {
    pub a: *const i8,
    pub as_: *const f32,
    pub b: *const i8,
    pub c: *mut c_void,
    pub bs: *const f32,
    pub sorted_ids: *const u32,
    pub expert_ids: *const u32,
    pub num_tokens_padded: *const u32,
    pub expert_layout: *const u32,
    pub routed_scale: *const c_void,
    pub locks: *mut i32,
    pub shape_m: u32,
    pub shape_n: u32,
    pub shape_k: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub num_sms: u32,
    pub gemm_kind: i32,
    pub use_routed_scale: i32,
    pub use_stream_k: i32,
    pub preferred_block_m: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<Sm75HummingInt8GemmArgs>() == 128);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::align_of::<Sm75HummingInt8GemmArgs>() == 8);

impl Default for Sm75HummingInt8GemmArgs {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            as_: std::ptr::null(),
            b: std::ptr::null(),
            c: std::ptr::null_mut(),
            bs: std::ptr::null(),
            sorted_ids: std::ptr::null(),
            expert_ids: std::ptr::null(),
            num_tokens_padded: std::ptr::null(),
            expert_layout: std::ptr::null(),
            routed_scale: std::ptr::null(),
            locks: std::ptr::null_mut(),
            shape_m: 0,
            shape_n: 0,
            shape_k: 0,
            num_experts: 0,
            top_k: 1,
            num_sms: 0,
            gemm_kind: Sm75HummingGemmKind::Dense as i32,
            use_routed_scale: 0,
            use_stream_k: 0,
            preferred_block_m: 0,
        }
    }
}

/* ========================================================================= */
/* 11r. v0.3.0 Wave W2 (Contract C-V030-W2): SM75 Tensor-Core Kernel Limits  */
/* ========================================================================= */

/// Chunk length (BT=64) for `sm75_gdn_wy_prep_ap_fp16` / `sm75_gdn_wy_recurrent_o_fp16`.
pub const SM75_GDN_WY_CHUNK_BT: i32 = 64;
/// Query tile height (BM=32) for `sm75_fa2_d256_paged_prefill_fp16`.
pub const SM75_FA2_D256_BM: i32 = 32;
/// KV tile width (BN=32) for `sm75_fa2_d256_paged_prefill_fp16`.
pub const SM75_FA2_D256_BN: i32 = 32;
/// Max decode/verify tokens supported by `sm75_skinny_moe_nvfp4_w2_shared_reduce`.
pub const SM75_SKINNY_MOE_MAX_M: i32 = 8;
/// Max tokens supported by `sm75_transposed_tc_gemm_{fp16,int8_g128}_m2_8`.
pub const SM75_TRANSPOSED_TC_MAX_M: i32 = 8;
/// Max grouped tokens per request for `sm75_qsa_union_page_verify_m2_8` / `sm75_qsa_scorer_hmma_m16n8k8`.
pub const SM75_QSA_UNION_MAX_M: i32 = 8;

/// Required device workspace bytes for multi-sequence LPT tile scheduling in
/// `sm75_fa2_d256_paged_prefill_fp16` (`16 + max_tiles * sizeof(int4)`).
#[inline]
pub const fn sm75_fa2_d256_lpt_workspace_bytes(batch_size: usize, num_qo_tokens: usize) -> usize {
    let bm = SM75_FA2_D256_BM as usize;
    let max_tiles = num_qo_tokens.div_ceil(bm) + batch_size;
    16 + max_tiles * 16
}

/* ========================================================================= */
/* 11t. v0.2.2 Wave M1-N1 (Contract C-V022-MT1): P2P Canary & F02/F05        */
/* ========================================================================= */

/// Default 64-bit canary pattern for `sm75_p2p_sm_uva_canary` SM-initiated UVA P2P probes.
pub const SM75_P2P_UVA_CANARY_DEFAULT_PATTERN: u64 = 0x5A3C_96A5_7E1D_C33Cu64;

/* ========================================================================= */
/* 12. v0.2.1.0 (Contracts C-001 / C-002 / C-003): FA2 D=128 & Muse Limits   */
/* ========================================================================= */

/// Query tile height (BM=64) for `sm75_fa2_d128_paged_prefill_fp16`.
pub const SM75_FA2_D128_BM: i32 = 64;
/// KV tile width (BN=32) for `sm75_fa2_d128_paged_prefill_fp16` / `sm75_fa2_d128_decode_fp16`.
pub const SM75_FA2_D128_BN: i32 = 32;
/// Maximum Split-KV partitions supported by `sm75_fa2_d128_decode_fp16`.
pub const SM75_FA2_D128_MAX_SPLITS: i32 = 64;
/// Exact row stride in bytes for `kv_dtype = 2` (NVFP4_UNIT_1X16, D=128: 64B E2M1 + 8B E4M3fn).
pub const SM75_FA2_D128_NVFP4_ROW_BYTES: usize = 72;

/// Required device scratch bytes for Split-KV `sm75_fa2_d128_decode_fp16`
/// (`partial_o[total_slots * 128]` + `partial_lse[total_slots]`, FP32, 16B aligned).
/// Clamps `max_splits` to `SM75_FA2_D128_MAX_SPLITS` (64).
#[inline]
pub const fn sm75_fa2_d128_decode_scratch_bytes(
    num_seqs: usize,
    num_q_heads: usize,
    max_splits: usize,
) -> usize {
    let max_s = SM75_FA2_D128_MAX_SPLITS as usize;
    let eff_splits = if max_splits > max_s { max_s } else { max_splits };
    num_seqs * num_q_heads * eff_splits * (128 + 1) * 4
}

/* ========================================================================= */
/* 13. v0.2.2.0 (Contracts C-101 & C-102): 56-SM Limits & Fused MoE Prefill  */
/* ========================================================================= */

/// 56-SM wave-snapped max splits (1-wave=56, 2-wave=112, cap=128) for `sm75_fa2_d128_decode_fp16`.
pub const SM75_FA2_D128_MAX_SPLITS_56SM: i32 = 128;
/// Extended max rows (M <= 16) supported by v0.2.2.0 `sm75_skinny_moe_nvfp4_{w13_swiglu,w2_shared_reduce}`.
pub const SM75_SKINNY_MOE_MAX_M_V0220: i32 = 16;
/// `quant_kind` for `sm75_moe_prefill_fused_sm75`: Qwen4 NVFP4 (Humming/ModelOpt 1x16 packed).
pub const SM75_MOE_PREFILL_QUANT_NVFP4: i32 = 0;
/// `quant_kind` for `sm75_moe_prefill_fused_sm75`: Qwen4 FP8 E4M3 128x128 block-scaled.
pub const SM75_MOE_PREFILL_QUANT_FP8_BLK128: i32 = 1;
/// `accum_mode` for `sm75_moe_prefill_fused_sm75`: default FP32 exact HMMA accumulation.
pub const SM75_MOE_PREFILL_ACCUM_FP32_EXACT: i32 = 0;
/// `accum_mode` for `sm75_moe_prefill_fused_sm75`: 1/128 prescaled FP16 HMMA (2x throughput).
pub const SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED: i32 = 1;
/// Default L2-banding N-tile width for `sm75_moe_prefill_fused_sm75` Stage-3 Down.
pub const SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES: i32 = 2;

/// Required device scratch bytes for 56-SM Split-KV `sm75_fa2_d128_decode_fp16`
/// (clamps `max_splits` to `SM75_FA2_D128_MAX_SPLITS_56SM` = 128).
#[inline]
pub const fn sm75_fa2_d128_decode_scratch_bytes_56sm(
    num_seqs: usize,
    num_q_heads: usize,
    max_splits: usize,
) -> usize {
    let max_s = SM75_FA2_D128_MAX_SPLITS_56SM as usize;
    let eff_splits = if max_splits > max_s { max_s } else { max_splits };
    num_seqs * num_q_heads * eff_splits * (128 + 1) * 4
}

#[inline]
const fn align_up_256(n: usize) -> usize {
    (n + 255) & !255
}

/// Exact device workspace bytes required by `sm75_moe_prefill_fused_sm75`
/// (matches the 256B-aligned partition inside `moe_prefill_fused_sm75.cu` byte-for-byte).
#[inline]
pub const fn sm75_moe_prefill_fused_workspace_bytes(
    num_tokens: usize,
    inter_size: usize,
    num_experts_local: usize,
    top_k: usize,
) -> usize {
    let total_tasks = num_tokens * top_k;
    let e = num_experts_local;
    let max_big = (total_tasks + e * 63 + 63) / 64 + e;
    let max_32 = e;
    let max_64 = (total_tasks + 63) / 64 + e + 64;
    let sz_e = align_up_256(e * 4);
    let sz_big = align_up_256(max_big * 4);
    let sz_32 = align_up_256(max_32 * 4);
    let sz_64 = align_up_256(max_64 * 4);
    3 * sz_e
        + 3 * sz_big
        + 3 * sz_32
        + 3 * sz_64
        + align_up_256(total_tasks * 4)
        + align_up_256(8 * 4)
        + align_up_256(64 * 4)
        + align_up_256(total_tasks * inter_size * 2)
}

/* ========================================================================= */
/* 14. v0.2.1-beta3 (Contracts C-201 & C-202): INT8-g128 Fused Prefill       */
/* ========================================================================= */

/// Optional `accum_mode` flag bit (`| 2`) selecting raw unpermuted `[..., K/128, N]`
/// FP32 scales in `sm75_moe_prefill_fused_int8_g128_sm75` and
/// `sm75_dense_prefill_int8_g128_fp16out_sm75` (default `0`/`1` uses Humming 8x8 scales).
pub const SM75_INT8_SCALE_RAW_LAYOUT_BIT: i32 = 2;

/// Exact device workspace bytes required by `sm75_moe_prefill_fused_int8_g128_sm75`
/// (identical 256B-aligned triple-bucket partition as `sm75_moe_prefill_fused_sm75`).
#[inline]
pub const fn sm75_moe_prefill_fused_int8_g128_workspace_bytes(
    num_tokens: usize,
    inter_size: usize,
    num_experts_local: usize,
    top_k: usize,
) -> usize {
    sm75_moe_prefill_fused_workspace_bytes(num_tokens, inter_size, num_experts_local, top_k)
}

/* ========================================================================= */
/* 15. v0.2.1 (Contract C-403): QSA Bq=2 & 2-CTA/SM FP32_EXACT NVFP4 MoE     */
/* ========================================================================= */

/// Queries per union group for `sm75_qsa_plan_bq2_union_blocks` / `sm75_qsa_flash_bq2_g8_bn32_ptx`.
pub const SM75_QSA_BQ2_GROUP_SIZE: i32 = 2;
/// Zero-overflow union block capacity for `Bq=2` (`2 * (512 + 1) = 1026`, 8-aligned to 1032).
pub const SM75_QSA_BQ2_MAX_UNION_BLOCKS: usize = 1032;

/// Exact device workspace bytes required by `sm75_moe_nvfp4_prefill_2cta_fp32_sm75`
/// (256B-aligned unified all-BM=64 partition; strictly `<= sm75_moe_prefill_fused_workspace_bytes`).
#[inline]
pub const fn sm75_moe_nvfp4_prefill_2cta_workspace_bytes(
    num_tokens: usize,
    inter_size: usize,
    num_experts_local: usize,
    top_k: usize,
) -> usize {
    let total_tasks = num_tokens * top_k;
    let e = num_experts_local;
    let max_64 = (total_tasks + 63) / 64 + e + 64;
    let sz_e = align_up_256(e * 4);
    let sz_64 = align_up_256(max_64 * 4);
    3 * sz_e
        + 3 * sz_64
        + align_up_256(total_tasks * 4)
        + align_up_256(8 * 4)
        + align_up_256(64 * 4)
        + align_up_256(total_tasks * inter_size * 2)
}

/* ========================================================================= */
/* 16. v0.2.2-beta9: QSA Reverse-Latest-32K Workspace Sizing                 */
/* ========================================================================= */

/// Top-K selected compressed blocks for `sm75_qsa_indexer_rev32k_topk512_fp16`.
pub const SM75_QSA_REV32K_TOPK: usize = 512;
/// Reverse-latest-32K initial window in compressed blocks (32,768 tokens / 4).
pub const SM75_QSA_REV32K_W_INIT: usize = 8192;
/// Per-row overflow candidate buffer capacity (`CandPair` = 8 B each).
pub const SM75_QSA_REV32K_CAND_MAX: usize = 2048;

/// Exact device workspace bytes required by `sm75_qsa_indexer_rev32k_topk512_fp16`
/// (matches `compute_workspace_layout` in `qsa_indexer_rev32k_sm75.cu` byte-for-byte,
/// always 256B-aligned or `0` when `max_row_chunk == 0 || max_vis_blocks <= 512`).
#[inline]
pub const fn qsa_indexer_rev32k_workspace_bytes(
    max_row_chunk: usize,
    max_vis_blocks: usize,
) -> usize {
    if max_row_chunk == 0 || max_vis_blocks <= SM75_QSA_REV32K_TOPK {
        return 0;
    }
    let w_cap = if max_vis_blocks < SM75_QSA_REV32K_W_INIT {
        max_vis_blocks
    } else {
        SM75_QSA_REV32K_W_INIT
    };
    let init_stride = (w_cap + 7) & !7;
    let init_bytes = align_up_256(max_row_chunk * init_stride * 4);
    if max_vis_blocks <= SM75_QSA_REV32K_W_INIT {
        return init_bytes;
    }
    let cand_bytes = align_up_256(max_row_chunk * SM75_QSA_REV32K_CAND_MAX * 8);
    let scratch_bytes = if init_bytes > cand_bytes {
        init_bytes
    } else {
        cand_bytes
    };
    scratch_bytes
        + align_up_256(max_row_chunk * SM75_QSA_REV32K_TOPK * 8)
        + 3 * align_up_256(max_row_chunk * 4)
        + 256
}

/* ========================================================================= */
/* 18. v0.2.2-beta11: PR #797 Full INT8 Turbo Sizing Constants               */
/* ========================================================================= */

/// Packed dual-section INT8-g128 payload bytes per 128 elements (`128 B int8 + 4 B f32 scale`).
pub const SM75_INT8_AR_GROUP_BYTES: usize = 132;
/// Page-Local SoA Pool-2 compressed K bytes per 128-dim block (`128 B int8 + 4 B f32 scale`).
pub const SM75_QSA_POOL2_INT8_SOA_BLOCK_BYTES: usize = 132;

/// Packed dual-section `[int8_t q[n] | float scale[n/128]]` byte size (`n` must be a multiple of 128).
#[inline]
pub const fn sm75_ar_packed_int8_g128_bytes(num_elems: usize) -> usize {
    (num_elems / 128) * SM75_INT8_AR_GROUP_BYTES
}

/// Page-Local SoA Pool-2 byte size per physical page (`comp_page_size` must be a multiple of 4).
#[inline]
pub const fn sm75_qsa_pool2_int8_soa_page_bytes(comp_page_size: usize) -> usize {
    comp_page_size * SM75_QSA_POOL2_INT8_SOA_BLOCK_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn humming_int8_gemm_args_layout_and_defaults_64bit() {
        if size_of::<usize>() != 8 {
            return;
        }
        assert_eq!(size_of::<Sm75HummingInt8GemmArgs>(), 128);
        assert_eq!(align_of::<Sm75HummingInt8GemmArgs>(), 8);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, a), 0);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, as_), 8);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, b), 16);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, c), 24);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, bs), 32);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, sorted_ids), 40);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, expert_ids), 48);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, num_tokens_padded), 56);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, expert_layout), 64);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, routed_scale), 72);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, locks), 80);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, shape_m), 88);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, shape_n), 92);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, shape_k), 96);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, num_experts), 100);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, top_k), 104);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, num_sms), 108);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, gemm_kind), 112);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, use_routed_scale), 116);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, use_stream_k), 120);
        assert_eq!(offset_of!(Sm75HummingInt8GemmArgs, preferred_block_m), 124);

        let d = Sm75HummingInt8GemmArgs::default();
        assert_eq!(d.top_k, 1);
        assert_eq!(d.gemm_kind, Sm75HummingGemmKind::Dense as i32);
        assert_eq!(d.preferred_block_m, 0);
        assert!(d.a.is_null() && d.as_.is_null() && d.b.is_null() && d.c.is_null() && d.bs.is_null());
    }

    #[test]
    fn v030_w2_constants_and_lpt_workspace_bytes() {
        assert_eq!(SM75_AOT_ABI_VERSION, 1);
        assert_eq!(SM75_GDN_WY_CHUNK_BT, 64);
        assert_eq!(SM75_FA2_D256_BM, 32);
        assert_eq!(SM75_FA2_D256_BN, 32);
        assert_eq!(SM75_SKINNY_MOE_MAX_M, 8);
        assert_eq!(SM75_TRANSPOSED_TC_MAX_M, 8);
        assert_eq!(SM75_QSA_UNION_MAX_M, 8);
        // batch=4, qo_tokens=4096 -> max_tiles = 128 + 4 = 132 -> 16 + 132*16 = 2128 B
        assert_eq!(sm75_fa2_d256_lpt_workspace_bytes(4, 4096), 2128);
        assert_eq!(sm75_fa2_d256_lpt_workspace_bytes(2, 33), 16 + (2 + 2) * 16);
    }

    #[test]
    fn v0210_fa2_d128_constants_and_decode_scratch_bytes() {
        assert_eq!(SM75_FA2_D128_BM, 64);
        assert_eq!(SM75_FA2_D128_BN, 32);
        assert_eq!(SM75_FA2_D128_MAX_SPLITS, 64);
        assert_eq!(SM75_FA2_D128_NVFP4_ROW_BYTES, 72);
        // num_seqs=4, num_q_heads=32, max_splits=16 -> 4 * 32 * 16 * 129 * 4 = 1_056_768 B
        assert_eq!(sm75_fa2_d128_decode_scratch_bytes(4, 32, 16), 1_056_768);
        // max_splits clamped at 64
        assert_eq!(
            sm75_fa2_d128_decode_scratch_bytes(1, 32, 128),
            sm75_fa2_d128_decode_scratch_bytes(1, 32, 64)
        );
    }

    #[test]
    fn v0220_c102_constants_and_workspace_bytes() {
        assert_eq!(SM75_FA2_D128_MAX_SPLITS_56SM, 128);
        assert_eq!(SM75_SKINNY_MOE_MAX_M_V0220, 16);
        assert_eq!(SM75_MOE_PREFILL_QUANT_NVFP4, 0);
        assert_eq!(SM75_MOE_PREFILL_QUANT_FP8_BLK128, 1);
        assert_eq!(SM75_MOE_PREFILL_ACCUM_FP32_EXACT, 0);
        assert_eq!(SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED, 1);
        assert_eq!(SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES, 2);
        assert_eq!(
            sm75_fa2_d128_decode_scratch_bytes_56sm(1, 32, 112),
            32 * 112 * 129 * 4
        );
        assert_eq!(
            sm75_fa2_d128_decode_scratch_bytes_56sm(1, 32, 200),
            sm75_fa2_d128_decode_scratch_bytes_56sm(1, 32, 128)
        );
        let ws = sm75_moe_prefill_fused_workspace_bytes(4096, 128, 128, 8);
        assert_eq!(ws % 256, 0);
        assert!(ws > 4096 * 8 * 128 * 2);
        assert_eq!(
            sm75_moe_prefill_fused_int8_g128_workspace_bytes(4096, 128, 128, 8),
            ws
        );
        assert_eq!(SM75_INT8_SCALE_RAW_LAYOUT_BIT, 2);
        assert_eq!(SM75_QSA_BQ2_GROUP_SIZE, 2);
        assert_eq!(SM75_QSA_BQ2_MAX_UNION_BLOCKS, 1032);
        let ws_2cta = sm75_moe_nvfp4_prefill_2cta_workspace_bytes(4096, 128, 128, 8);
        assert_eq!(ws_2cta % 256, 0);
        assert!(ws_2cta <= ws);
        assert!(ws_2cta > 4096 * 8 * 128 * 2);
    }

    #[test]
    fn v022_beta9_qsa_indexer_rev32k_workspace_bytes() {
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(0, 4096), 0);
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(16, 0), 0);
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(16, 512), 0);

        // Short window (512 < max_vis_blocks <= 8192): init_stride rounded up to multiple of 8
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(1, 513), 2304);
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(1, 513) % 256, 0);
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(1, 8192), 32768);
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(1, 8192) % 256, 0);

        // Long window (> 8192): O(1) in context length, exact 256B-aligned layout
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(1, 8193), 37888);
        assert_eq!(qsa_indexer_rev32k_workspace_bytes(1024, 8193), 37_761_280);
        assert_eq!(
            qsa_indexer_rev32k_workspace_bytes(1024, 65_536),
            qsa_indexer_rev32k_workspace_bytes(1024, 8193)
        );
        assert_eq!(
            qsa_indexer_rev32k_workspace_bytes(1024, 262_144),
            qsa_indexer_rev32k_workspace_bytes(1024, 8193)
        );
        for rows in [1usize, 17, 33, 255, 1024] {
            for vis in [513usize, 1024, 8192, 8193, 65_536] {
                assert_eq!(qsa_indexer_rev32k_workspace_bytes(rows, vis) % 256, 0);
            }
        }
    }

    #[test]
    fn v022_beta11_int8_turbo_sizing_constants() {
        assert_eq!(SM75_AOT_ABI_VERSION, 1);
        assert_eq!(SM75_INT8_AR_GROUP_BYTES, 132);
        assert_eq!(SM75_QSA_POOL2_INT8_SOA_BLOCK_BYTES, 132);
        assert_eq!(sm75_ar_packed_int8_g128_bytes(128), 132);
        assert_eq!(sm75_ar_packed_int8_g128_bytes(1_048_576), 1_081_344);
        assert_eq!(sm75_qsa_pool2_int8_soa_page_bytes(4), 528);
        assert_eq!(sm75_qsa_pool2_int8_soa_page_bytes(8), 1056);
        assert_eq!(sm75_qsa_pool2_int8_soa_page_bytes(16), 2112);
        for ps in [4usize, 8, 16] {
            assert_eq!(sm75_qsa_pool2_int8_soa_page_bytes(ps) % 16, 0);
        }
    }
}
