//! Shared zero-overhead Gated DeltaNet (GDN) sequence-mixing primitives for BOTH Qwen4
//! (`30` GDN layers, sigmoid gate) and Qwen3.8 (`48` GDN layers, SiLU/sigmoid gate).
//!
//! Closes Drift D6 by giving Qwen3.8 direct access to Qwen4's fused `Conv1D + Split + L2Norm`
//! prefill kernel (`sm75_gdn_conv1d_split_l2norm_fp16`) and 2-CTA/SM fused WY prefill chunk
//! recurrence (`sm75_gdn_wy_prep_ap_2cta_sm75` + `sm75_gdn_wy_recurrent_o_2cta_sm75`), with
//! compile-time const-generic `GATE_SILU` monomorphization and `#[inline(always)]` hot paths
//! so Qwen4 stays bit-identical with zero regression.

use sm75_aot_sys::{Sm75AotLibrary, Sm75GdnForwardArgs, Sm75GdnPackQkArgs, SM75_ERR_UNSUPPORTED};
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, StaticArena};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

/// Contract C-106 Fused GDN Conv1D + Split + L2Norm Prefill toggle (`SM75_GDN_FUSED_CONV_L2=1`, default ON).
#[inline(always)]
pub fn env_gdn_fused_conv_l2_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("SM75_GDN_FUSED_CONV_L2")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0" | "false" | "no" | "off" | "disabled")
        )
    })
}

/// Contract C-201.2 GDN 2-CTA/SM Fused WY Prefill toggle (`SM75_GDN_WY_2CTA=1`, default ON).
#[inline(always)]
pub fn env_gdn_wy_2cta_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("SM75_GDN_WY_2CTA")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0" | "false" | "no" | "off" | "disabled")
        )
    })
}

/// Per-rank GDN recurrent state geometry and exact byte-stride calculators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnStateLayout {
    pub q_heads: usize,
    pub v_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub max_spec_slots: usize,
    pub conv_state_len: usize,
}

impl GdnStateLayout {
    #[inline(always)]
    pub const fn new(
        q_heads: usize,
        v_heads: usize,
        head_dim: usize,
        conv_kernel: usize,
        max_spec_slots: usize,
    ) -> Self {
        let spec_s = if max_spec_slots == 0 { 1 } else { max_spec_slots };
        let k_hist = conv_kernel.saturating_sub(1);
        let conv_state_len = if spec_s > 1 {
            k_hist + spec_s.saturating_sub(1)
        } else {
            k_hist
        };
        Self {
            q_heads,
            v_heads,
            head_dim,
            conv_kernel,
            max_spec_slots: spec_s,
            conv_state_len,
        }
    }

    #[inline(always)]
    pub const fn conv_channels(&self) -> usize {
        (2 * self.q_heads + self.v_heads) * self.head_dim
    }

    #[inline(always)]
    pub const fn v_span(&self) -> usize {
        self.v_heads * self.head_dim
    }

    /// Bytes of one standard `conv_kernel - 1` (typically 3) FP16 conv state slice.
    #[inline(always)]
    pub const fn conv_hist_bytes(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.conv_channels() * 2
    }

    /// Bytes of one per-sequence wide conv state slot (`conv_state_len * conv_channels * 2`).
    #[inline(always)]
    pub const fn conv_wide_slot_bytes(&self) -> usize {
        self.conv_state_len * self.conv_channels() * 2
    }

    /// Bytes of one FP32 SSM state (`v_heads * head_dim * head_dim * 4`).
    #[inline(always)]
    pub const fn ssm_one_slot_bytes(&self) -> usize {
        self.v_heads * self.head_dim * self.head_dim * 4
    }

    /// Bytes of one per-sequence SSM state bank (`max_spec_slots * ssm_one_slot_bytes`).
    #[inline(always)]
    pub const fn ssm_seq_slot_bytes(&self) -> usize {
        self.max_spec_slots * self.ssm_one_slot_bytes()
    }

    /// FP32 element stride between consecutive sequence slots in `ssm_state`.
    #[inline(always)]
    pub const fn ssm_seq_slot_elems(&self) -> usize {
        self.max_spec_slots * self.v_heads * self.head_dim * self.head_dim
    }
}

/// Per-layer GDN GPU recurrent pool (`conv_state` FP16 + `ssm_state` FP32).
pub struct GdnRecurrentPool {
    pub conv_state: DeviceBuffer,
    pub ssm_state: DeviceBuffer,
}

impl GdnRecurrentPool {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        max_seq_slots: usize,
        layout: GdnStateLayout,
    ) -> Result<Self> {
        let slots = max_seq_slots.max(1);
        let mut conv_state = runtime.alloc_device((slots * layout.conv_wide_slot_bytes()).max(16))?;
        let mut ssm_state = runtime.alloc_device((slots * layout.ssm_seq_slot_bytes()).max(16))?;
        conv_state.zero_async(stream)?;
        ssm_state.zero_async(stream)?;
        Ok(Self {
            conv_state,
            ssm_state,
        })
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.conv_state.len() + self.ssm_state.len()
    }
}

/// Optional host-side eager metadata required for multi-sequence prefill conv staging,
/// WY chunk recurrence, and Pool3 mid-chunk checkpoint capture.
#[derive(Clone, Copy)]
pub struct GdnEagerHostRefs<'a> {
    pub cu_seqlens: &'a [i32],
    pub state_indices: &'a [i32],
    pub prev_accepted_slots: &'a [i32],
    pub mid_ckpt_rel_offsets: &'a [i32],
    pub mid_ckpt_slots: &'a [i32],
}

/// Optional target Pool3 checkpoint buffers for one GDN layer.
#[derive(Clone, Copy)]
pub struct GdnLayerCkptDst {
    pub conv_ckpt_base: *mut u8,
    pub ssm_ckpt_base: *mut u8,
    pub capacity_slots: usize,
}

impl GdnLayerCkptDst {
    #[inline(always)]
    pub const fn none() -> Self {
        Self {
            conv_ckpt_base: std::ptr::null_mut(),
            ssm_ckpt_base: std::ptr::null_mut(),
            capacity_slots: 0,
        }
    }
}

/// Zero-allocation parameter block describing one GDN layer forward execution.
#[derive(Clone, Copy)]
pub struct GdnStepParams<'a> {
    pub layout: GdnStateLayout,
    pub total_tokens: usize,
    pub num_seqs: usize,
    pub max_seq_tokens: usize,
    pub eps: f32,
    pub in_cuda_graph: bool,
    pub has_prefill: bool,
    pub is_spec_verify: bool,
    pub is_all_single_token: bool,
    pub allow_prefill_fast: bool,
    pub use_spec_state_kernels: bool,
    pub conv_is_prefill: i32,
    pub d_cu_seqlens: *const i32,
    pub conv_cu_ptr: *const i32,
    pub d_state_indices: *const i32,
    pub d_prev_accepted_slots: *const i32,
    pub eager: Option<GdnEagerHostRefs<'a>>,
    pub ckpt_dst: GdnLayerCkptDst,
}

/// Capture Pool3 mid-chunk GDN Conv1D checkpoint from an arbitrarily strided FP16 input
/// (`[total_tokens, x_row_stride]`, e.g., fused `d_qkvz` stride `3072` or `d_qkvz_ab` stride
/// `3088`) BEFORE causal conv overwrites `conv_state`.
///
/// When `x_row_stride == conv_ch`, performs a single contiguous D2D copy per sequence; when
/// `x_row_stride != conv_ch`, copies each of the last `d_conv - 1` rows individually via
/// `row * x_row_stride * 2` offsets into packed `conv_ch` layout so mid-chunk checkpoints remain
/// bit-exact.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
pub unsafe fn gdn_capture_mid_chunk_conv_ckpt_strided(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    params: &GdnStepParams<'_>,
    d_qkv_ptr: *const c_void,
    conv_state_ptr: *const c_void,
    x_row_stride: usize,
) -> Result<()> {
    let conv_ch = params.layout.conv_channels();
    if x_row_stride < conv_ch {
        return Err(Sm75Error::InvalidConfig(format!(
            "gdn_capture_mid_chunk_conv_ckpt_strided: x_row_stride ({x_row_stride}) < conv_ch ({conv_ch})"
        )));
    }
    let Some(em) = params.eager else {
        return Ok(());
    };
    if params.ckpt_dst.conv_ckpt_base.is_null() || params.ckpt_dst.capacity_slots == 0 {
        return Ok(());
    }
    let row_bytes = conv_ch * 2;
    let x_stride_bytes = x_row_stride * 2;
    let st_hist = params.layout.conv_kernel.saturating_sub(1);
    let st3_bytes = st_hist * row_bytes;
    let wide_bytes = params.layout.conv_wide_slot_bytes();
    for s in 0..params.num_seqs {
        let rel = em.mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
        let cslot = em.mid_ckpt_slots.get(s).copied().unwrap_or(-1);
        if rel > 0 && cslot >= 0 && (cslot as usize) < params.ckpt_dst.capacity_slots {
            let rel_u = rel as usize;
            let seq_base = em.cu_seqlens[s] as usize;
            let live_slot = em.state_indices[s] as usize;
            let prev = em.prev_accepted_slots[s] as usize;
            let dst_base = params.ckpt_dst.conv_ckpt_base.add((cslot as usize) * st3_bytes);
            if rel_u >= st_hist {
                let start_row = seq_base + rel_u - st_hist;
                if x_row_stride == conv_ch {
                    let src = (d_qkv_ptr as *const u8).add(start_row * row_bytes) as *const c_void;
                    runtime.memcpy_d2d_async(dst_base as *mut c_void, src, st3_bytes, stream)?;
                } else {
                    for k in 0..st_hist {
                        let src = (d_qkv_ptr as *const u8)
                            .add((start_row + k) * x_stride_bytes)
                            as *const c_void;
                        let dst = dst_base.add(k * row_bytes) as *mut c_void;
                        runtime.memcpy_d2d_async(dst, src, row_bytes, stream)?;
                    }
                }
            } else {
                let keep_old = st_hist - rel_u;
                let old_src = (conv_state_ptr as *const u8)
                    .add(live_slot * wide_bytes + (prev + rel_u) * row_bytes)
                    as *const c_void;
                runtime.memcpy_d2d_async(
                    dst_base as *mut c_void,
                    old_src,
                    keep_old * row_bytes,
                    stream,
                )?;
                if x_row_stride == conv_ch {
                    let new_src =
                        (d_qkv_ptr as *const u8).add(seq_base * row_bytes) as *const c_void;
                    runtime.memcpy_d2d_async(
                        dst_base.add(keep_old * row_bytes) as *mut c_void,
                        new_src,
                        rel_u * row_bytes,
                        stream,
                    )?;
                } else {
                    for k in 0..rel_u {
                        let new_src = (d_qkv_ptr as *const u8)
                            .add((seq_base + k) * x_stride_bytes)
                            as *const c_void;
                        let dst = dst_base.add((keep_old + k) * row_bytes) as *mut c_void;
                        runtime.memcpy_d2d_async(dst, new_src, row_bytes, stream)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Capture Pool3 mid-chunk GDN Conv1D checkpoint BEFORE causal conv overwrites `conv_state`.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
pub unsafe fn gdn_capture_mid_chunk_conv_ckpt(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    params: &GdnStepParams<'_>,
    d_qkv_ptr: *const c_void,
    conv_state_ptr: *const c_void,
) -> Result<()> {
    gdn_capture_mid_chunk_conv_ckpt_strided(
        runtime,
        stream,
        params,
        d_qkv_ptr,
        conv_state_ptr,
        params.layout.conv_channels(),
    )
}

/// Run fused `Conv1D + Split Q/K/V + L2Norm` on prefill when enabled (skipping `d_conv_qkv` HBM
/// round-trip), or fall back cleanly to the exact 2-kernel `gdn_causal_conv1d*` + `gdn_split_l2norm_fp16`
/// path on decode, CUDA Graph capture, or unsupported AOT builds.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_conv1d_and_split_l2(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    params: &GdnStepParams<'_>,
    d_qkv_ptr: *const c_void,
    conv1d_w: *const c_void,
    conv_state: *mut c_void,
    d_q_out: *mut c_void,
    d_k_out: *mut c_void,
    d_v_out: *mut c_void,
) -> Result<()> {
    let q_h = params.layout.q_heads;
    let v_h = params.layout.v_heads;
    let hd = params.layout.head_dim;
    let ksz = params.layout.conv_kernel;
    let conv_ch = params.layout.conv_channels();

    let use_fused = params.allow_prefill_fast
        && !params.use_spec_state_kernels
        && env_gdn_fused_conv_l2_enabled()
        && aot.has_gdn_conv1d_split_l2norm_fp16();

    let mut fused_done = false;
    if use_fused {
        let fconv_mark = arena.checkpoint();
        let fused_res = if params.layout.max_spec_slots > 1 {
            let row_bytes = conv_ch * 2;
            let st3_bytes = params.layout.conv_hist_bytes();
            let wide_bytes = params.layout.conv_wide_slot_bytes();
            let d_tmp_c = arena.alloc(params.num_seqs * st3_bytes)?;
            let em = params
                .eager
                .ok_or_else(|| Sm75Error::Internal("eager host meta required for fused prefill conv".into()))?;
            for s in 0..params.num_seqs {
                let slot = em.state_indices[s] as usize;
                let prev = em.prev_accepted_slots[s] as usize;
                let src = (conv_state as *const u8).add(slot * wide_bytes + prev * row_bytes)
                    as *const c_void;
                let dst = (d_tmp_c.as_mut_ptr() as *mut u8).add(s * st3_bytes) as *mut c_void;
                runtime.memcpy_d2d_async(dst, src, st3_bytes, stream)?;
            }
            let r = aot.gdn_conv1d_split_l2norm_fp16(
                d_qkv_ptr,
                conv1d_w,
                std::ptr::null(),
                d_tmp_c.as_mut_ptr(),
                params.d_cu_seqlens,
                std::ptr::null(),
                d_q_out,
                d_k_out,
                d_v_out,
                params.num_seqs as i32,
                params.total_tokens as i32,
                q_h as i32,
                v_h as i32,
                hd as i32,
                ksz as i32,
                params.eps,
                stream.raw(),
            );
            if r.is_ok() {
                for s in 0..params.num_seqs {
                    let slot = em.state_indices[s] as usize;
                    let src = (d_tmp_c.as_ptr() as *const u8).add(s * st3_bytes) as *const c_void;
                    let dst = (conv_state as *mut u8).add(slot * wide_bytes) as *mut c_void;
                    runtime.memcpy_d2d_async(dst, src, st3_bytes, stream)?;
                }
            }
            r
        } else {
            aot.gdn_conv1d_split_l2norm_fp16(
                d_qkv_ptr,
                conv1d_w,
                std::ptr::null(),
                conv_state,
                params.d_cu_seqlens,
                params.d_state_indices,
                d_q_out,
                d_k_out,
                d_v_out,
                params.num_seqs as i32,
                params.total_tokens as i32,
                q_h as i32,
                v_h as i32,
                hd as i32,
                ksz as i32,
                params.eps,
                stream.raw(),
            )
        };
        arena.restore(fconv_mark);
        match fused_res {
            Ok(()) => fused_done = true,
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }

    if !fused_done {
        let conv_mark = arena.checkpoint();
        let d_conv_qkv = arena.alloc(params.total_tokens * conv_ch * 2)?;
        if params.use_spec_state_kernels {
            aot.gdn_causal_conv1d_spec_fp16(
                d_qkv_ptr,
                conv1d_w,
                std::ptr::null(),
                conv_state,
                params.d_state_indices,
                params.d_prev_accepted_slots,
                params.d_cu_seqlens,
                d_conv_qkv.as_mut_ptr(),
                params.num_seqs as i32,
                0,
                conv_ch as i32,
                ksz as i32,
                params.layout.conv_state_len as i32,
                1,
                stream.raw(),
            )?;
        } else if params.layout.max_spec_slots > 1 {
            let row_bytes = conv_ch * 2;
            let st3_bytes = params.layout.conv_hist_bytes();
            let wide_bytes = params.layout.conv_wide_slot_bytes();
            let d_tmp_c = arena.alloc(params.num_seqs * st3_bytes)?;
            let em = params
                .eager
                .ok_or_else(|| Sm75Error::Internal("eager host meta required for long prefill conv".into()))?;
            for s in 0..params.num_seqs {
                let slot = em.state_indices[s] as usize;
                let prev = em.prev_accepted_slots[s] as usize;
                let src = (conv_state as *const u8).add(slot * wide_bytes + prev * row_bytes)
                    as *const c_void;
                let dst = (d_tmp_c.as_mut_ptr() as *mut u8).add(s * st3_bytes) as *mut c_void;
                runtime.memcpy_d2d_async(dst, src, st3_bytes, stream)?;
            }
            aot.gdn_causal_conv1d_fp16(
                d_qkv_ptr,
                conv1d_w,
                std::ptr::null(),
                d_tmp_c.as_mut_ptr(),
                std::ptr::null(),
                d_conv_qkv.as_mut_ptr(),
                params.total_tokens as i32,
                conv_ch as i32,
                ksz as i32,
                1,
                1,
                params.d_cu_seqlens,
                stream.raw(),
            )?;
            for s in 0..params.num_seqs {
                let slot = em.state_indices[s] as usize;
                let src = (d_tmp_c.as_ptr() as *const u8).add(s * st3_bytes) as *const c_void;
                let dst = (conv_state as *mut u8).add(slot * wide_bytes) as *mut c_void;
                runtime.memcpy_d2d_async(dst, src, st3_bytes, stream)?;
            }
        } else {
            aot.gdn_causal_conv1d_fp16(
                d_qkv_ptr,
                conv1d_w,
                std::ptr::null(),
                conv_state,
                params.d_state_indices,
                d_conv_qkv.as_mut_ptr(),
                params.total_tokens as i32,
                conv_ch as i32,
                ksz as i32,
                1,
                params.conv_is_prefill,
                params.conv_cu_ptr,
                stream.raw(),
            )?;
        }

        aot.gdn_split_l2norm_fp16(
            d_conv_qkv.as_ptr(),
            d_q_out,
            d_k_out,
            d_v_out,
            params.total_tokens as i64,
            q_h as i32,
            v_h as i32,
            hd as i32,
            params.eps,
            stream.raw(),
        )?;
        arena.restore(conv_mark);
    }
    Ok(())
}

/// Fused GDN sigmoid/softplus gating producing FP32 `(g, beta)` vectors.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_sigmoid_gating(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    d_a_ptr: *const c_void,
    d_b_ptr: *const c_void,
    a_log: *const f32,
    dt_bias: *const f32,
    d_g_out: *mut f32,
    d_beta_out: *mut f32,
    total_tokens: usize,
    v_heads: usize,
) -> Result<()> {
    aot.gdn_fused_sigmoid_gating(
        d_a_ptr,
        d_b_ptr,
        a_log,
        dt_bias,
        d_g_out,
        d_beta_out,
        total_tokens as i64,
        v_heads as i32,
        stream.raw(),
    )
}

/// Chunked GDN prefill recurrence supporting:
/// 1. 2-CTA/SM Fused WY (`gdn_wy_prep_ap_2cta_sm75` + `gdn_wy_recurrent_o_2cta_sm75`, Contract C-201.2)
/// 2. 1-CTA Fused WY (`gdn_wy_prep_ap_fp16` + `gdn_wy_recurrent_o_fp16`, F04)
/// 3. Legacy 4-kernel chunked GDN (`gdn_chunk_local_cumsum_fp32` + `gdn_wu_fp16` + `gdn_h_fp16` + `gdn_o_fp16`)
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_prefill_wy_chunk_recurrence(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    params: &GdnStepParams<'_>,
    d_q: *const c_void,
    d_k: *const c_void,
    d_v: *const c_void,
    d_g: *const f32,
    d_beta: *const f32,
    ssm_state: *mut f32,
    d_o_raw: *mut c_void,
    has_mid_ckpt: bool,
) -> Result<()> {
    let em = params
        .eager
        .ok_or_else(|| Sm75Error::Internal("eager host meta required for chunked GDN".into()))?;
    let q_h = params.layout.q_heads;
    let v_h = params.layout.v_heads;
    let hd = params.layout.head_dim;
    let v_span = params.layout.v_span();
    let scale = 1.0f32 / (hd as f32).sqrt();

    let nt_total: usize = (0..params.num_seqs)
        .map(|s| {
            let sl = (em.cu_seqlens[s + 1] - em.cu_seqlens[s]).max(0) as usize;
            sl.div_ceil(64)
        })
        .sum();
    let gdn_cmark = arena.checkpoint();
    let one_ssm_bytes = params.layout.ssm_one_slot_bytes();
    let slot_ssm_bytes = params.layout.ssm_seq_slot_bytes();

    let use_gdn_wy_2cta = !params.in_cuda_graph
        && params.has_prefill
        && env_gdn_wy_2cta_enabled()
        && aot.has_gdn_wy_2cta_prefill();

    let res = (|| -> Result<()> {
        if use_gdn_wy_2cta || aot.has_gdn_wy_prefill() {
            let d_g_cumsum = arena.alloc_typed::<f32>(params.total_tokens * v_h)?;
            let d_a_bar = arena.alloc(params.total_tokens * v_h * 64 * 2)?;
            let d_p_mat = arena.alloc(params.total_tokens * v_h * 64 * 2)?;

            if use_gdn_wy_2cta {
                aot.gdn_wy_prep_ap_2cta_sm75(
                    d_q,
                    d_k,
                    d_beta,
                    d_g,
                    d_g_cumsum.as_mut_ptr() as *mut f32,
                    d_a_bar.as_mut_ptr(),
                    d_p_mat.as_mut_ptr(),
                    params.d_cu_seqlens,
                    std::ptr::null(),
                    params.total_tokens as i32,
                    params.num_seqs as i32,
                    nt_total as i32,
                    v_h as i32,
                    q_h as i32,
                    stream.raw(),
                )?;
            } else {
                aot.gdn_wy_prep_ap_fp16(
                    d_q,
                    d_k,
                    d_beta,
                    d_g,
                    d_g_cumsum.as_mut_ptr() as *mut f32,
                    d_a_bar.as_mut_ptr(),
                    d_p_mat.as_mut_ptr(),
                    params.d_cu_seqlens,
                    std::ptr::null(),
                    params.total_tokens as i32,
                    params.num_seqs as i32,
                    nt_total as i32,
                    v_h as i32,
                    q_h as i32,
                    stream.raw(),
                )?;
            }

            let all_prev_zero = em.prev_accepted_slots[..params.num_seqs]
                .iter()
                .all(|&p| p == 0);
            let (h0_ptr, ht_ptr, st_idx_ptr, st_stride_elems, need_scatter) = if all_prev_zero {
                (
                    ssm_state as *const f32,
                    ssm_state,
                    params.d_state_indices,
                    (slot_ssm_bytes / 4) as i64,
                    false,
                )
            } else if params.num_seqs == 1 {
                let slot0 = em.state_indices[0] as usize;
                let prev0 = em.prev_accepted_slots[0] as usize;
                (
                    (ssm_state as *const u8)
                        .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                        as *const f32,
                    (ssm_state as *mut u8).add(slot0 * slot_ssm_bytes) as *mut f32,
                    std::ptr::null(),
                    (one_ssm_bytes / 4) as i64,
                    false,
                )
            } else {
                let d_h_pack = arena.alloc(params.num_seqs * one_ssm_bytes)?;
                for s in 0..params.num_seqs {
                    let slot = em.state_indices[s] as usize;
                    let prev = em.prev_accepted_slots[s] as usize;
                    runtime.memcpy_d2d_async(
                        (d_h_pack.as_mut_ptr() as *mut u8).add(s * one_ssm_bytes) as *mut c_void,
                        (ssm_state as *const u8)
                            .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                            as *const c_void,
                        one_ssm_bytes,
                        stream,
                    )?;
                }
                (
                    d_h_pack.as_ptr() as *const f32,
                    d_h_pack.as_mut_ptr() as *mut f32,
                    std::ptr::null(),
                    (one_ssm_bytes / 4) as i64,
                    true,
                )
            };

            let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                let d_ck_tmp = arena.alloc(params.num_seqs * one_ssm_bytes)?;
                let d_ck_offs = arena.alloc_typed::<i32>(params.num_seqs)?;
                runtime.memcpy_h2d_async(
                    d_ck_offs.as_mut_ptr(),
                    bytemuck::cast_slice(&em.mid_ckpt_rel_offsets[..params.num_seqs]),
                    stream,
                )?;
                (
                    d_ck_tmp.as_mut_ptr() as *mut f32,
                    d_ck_offs.as_ptr() as *const i32,
                )
            } else {
                (std::ptr::null_mut(), std::ptr::null())
            };

            if use_gdn_wy_2cta {
                aot.gdn_wy_recurrent_o_2cta_sm75(
                    d_q,
                    d_k,
                    d_v,
                    d_a_bar.as_ptr(),
                    d_p_mat.as_ptr(),
                    d_g_cumsum.as_ptr() as *const f32,
                    h0_ptr,
                    d_o_raw,
                    ht_ptr,
                    params.d_cu_seqlens,
                    st_idx_ptr,
                    chunk_ckpt_ptr,
                    chunk_ckpt_offs_ptr,
                    st_stride_elems,
                    scale,
                    params.total_tokens as i32,
                    params.num_seqs as i32,
                    v_h as i32,
                    q_h as i32,
                    hd as i32,
                    0,
                    stream.raw(),
                )?;
            } else {
                aot.gdn_wy_recurrent_o_fp16(
                    d_q,
                    d_k,
                    d_v,
                    d_a_bar.as_ptr(),
                    d_p_mat.as_ptr(),
                    d_g_cumsum.as_ptr() as *const f32,
                    h0_ptr,
                    d_o_raw,
                    ht_ptr,
                    params.d_cu_seqlens,
                    st_idx_ptr,
                    chunk_ckpt_ptr,
                    chunk_ckpt_offs_ptr,
                    st_stride_elems,
                    scale,
                    params.total_tokens as i32,
                    params.num_seqs as i32,
                    v_h as i32,
                    q_h as i32,
                    hd as i32,
                    0,
                    stream.raw(),
                )?;
            }

            if has_mid_ckpt && !params.ckpt_dst.ssm_ckpt_base.is_null() {
                for s in 0..params.num_seqs {
                    let rel = em.mid_ckpt_rel_offsets[s];
                    let cslot = em.mid_ckpt_slots[s];
                    if rel > 0 && cslot >= 0 && (cslot as usize) < params.ckpt_dst.capacity_slots {
                        runtime.memcpy_d2d_async(
                            params
                                .ckpt_dst
                                .ssm_ckpt_base
                                .add((cslot as usize) * one_ssm_bytes)
                                as *mut c_void,
                            (chunk_ckpt_ptr as *const u8).add(s * one_ssm_bytes) as *const c_void,
                            one_ssm_bytes,
                            stream,
                        )?;
                    }
                }
            }

            if need_scatter {
                for s in 0..params.num_seqs {
                    let slot = em.state_indices[s] as usize;
                    runtime.memcpy_d2d_async(
                        (ssm_state as *mut u8).add(slot * slot_ssm_bytes) as *mut c_void,
                        (ht_ptr as *const u8).add(s * one_ssm_bytes) as *const c_void,
                        one_ssm_bytes,
                        stream,
                    )?;
                }
            }
        } else {
            let d_g_cumsum = arena.alloc_typed::<f32>(params.total_tokens * v_h)?;
            let d_chunk_indices = arena.alloc_typed::<i32>(2 * nt_total.max(1))?;
            let d_chunk_offsets = arena.alloc_typed::<i32>(params.num_seqs + 1)?;
            let d_w = arena.alloc(params.total_tokens * v_span * 2)?;
            let d_u = arena.alloc(params.total_tokens * v_span * 2)?;
            let d_v_new = arena.alloc(params.total_tokens * v_span * 2)?;
            let d_h_chunks = arena.alloc(nt_total.max(1) * v_h * hd * hd * 2)?;

            aot.gdn_chunk_local_cumsum_fp32(
                d_g,
                d_g_cumsum.as_mut_ptr() as *mut f32,
                params.d_cu_seqlens,
                d_chunk_indices.as_mut_ptr() as *mut i32,
                d_chunk_offsets.as_mut_ptr() as *mut i32,
                params.total_tokens as i32,
                params.num_seqs as i32,
                v_h as i32,
                nt_total as i32,
                stream.raw(),
            )?;

            aot.gdn_wu_fp16(
                d_k,
                d_v,
                d_beta as *const c_void,
                d_g_cumsum.as_ptr(),
                d_w.as_mut_ptr(),
                d_u.as_mut_ptr(),
                params.d_cu_seqlens as *const c_void,
                d_chunk_indices.as_ptr(),
                nt_total as i32,
                params.total_tokens as i32,
                v_h as i32,
                q_h as i32,
                stream.raw(),
            )?;

            let (h0_ptr, ht_ptr, need_scatter) = if params.num_seqs == 1 {
                let slot0 = em.state_indices[0] as usize;
                let prev0 = em.prev_accepted_slots[0] as usize;
                let src = (ssm_state as *const u8)
                    .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                    as *const c_void;
                let dst = (ssm_state as *mut u8).add(slot0 * slot_ssm_bytes) as *mut c_void;
                (src, dst, false)
            } else {
                let d_h_pack = arena.alloc(params.num_seqs * one_ssm_bytes)?;
                for s in 0..params.num_seqs {
                    let slot = em.state_indices[s] as usize;
                    let prev = em.prev_accepted_slots[s] as usize;
                    runtime.memcpy_d2d_async(
                        (d_h_pack.as_mut_ptr() as *mut u8).add(s * one_ssm_bytes) as *mut c_void,
                        (ssm_state as *const u8)
                            .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                            as *const c_void,
                        one_ssm_bytes,
                        stream,
                    )?;
                }
                (d_h_pack.as_ptr(), d_h_pack.as_mut_ptr(), true)
            };

            let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                let d_ck_tmp = arena.alloc(params.num_seqs * one_ssm_bytes)?;
                let d_ck_offs = arena.alloc_typed::<i32>(params.num_seqs)?;
                runtime.memcpy_h2d_async(
                    d_ck_offs.as_mut_ptr(),
                    bytemuck::cast_slice(&em.mid_ckpt_rel_offsets[..params.num_seqs]),
                    stream,
                )?;
                (d_ck_tmp.as_mut_ptr(), d_ck_offs.as_ptr() as *const c_void)
            } else {
                (std::ptr::null_mut(), std::ptr::null())
            };

            aot.gdn_h_fp16(
                d_k,
                d_w.as_ptr(),
                d_u.as_ptr(),
                d_g_cumsum.as_ptr(),
                h0_ptr,
                d_h_chunks.as_mut_ptr(),
                d_v_new.as_mut_ptr(),
                ht_ptr,
                params.d_cu_seqlens as *const c_void,
                d_chunk_offsets.as_ptr(),
                chunk_ckpt_ptr,
                chunk_ckpt_offs_ptr,
                0,
                params.num_seqs as i32,
                params.total_tokens as i32,
                v_h as i32,
                q_h as i32,
                hd as i32,
                stream.raw(),
            )?;

            if has_mid_ckpt && !params.ckpt_dst.ssm_ckpt_base.is_null() {
                for s in 0..params.num_seqs {
                    let rel = em.mid_ckpt_rel_offsets[s];
                    let cslot = em.mid_ckpt_slots[s];
                    if rel > 0 && cslot >= 0 && (cslot as usize) < params.ckpt_dst.capacity_slots {
                        runtime.memcpy_d2d_async(
                            params
                                .ckpt_dst
                                .ssm_ckpt_base
                                .add((cslot as usize) * one_ssm_bytes)
                                as *mut c_void,
                            (chunk_ckpt_ptr as *const u8).add(s * one_ssm_bytes) as *const c_void,
                            one_ssm_bytes,
                            stream,
                        )?;
                    }
                }
            }

            if need_scatter {
                for s in 0..params.num_seqs {
                    let slot = em.state_indices[s] as usize;
                    runtime.memcpy_d2d_async(
                        (ssm_state as *mut u8).add(slot * slot_ssm_bytes) as *mut c_void,
                        (ht_ptr as *const u8).add(s * one_ssm_bytes) as *const c_void,
                        one_ssm_bytes,
                        stream,
                    )?;
                }
            }

            aot.gdn_o_fp16(
                d_q,
                d_k,
                d_v_new.as_ptr(),
                d_h_chunks.as_ptr(),
                d_g_cumsum.as_ptr(),
                d_o_raw,
                params.d_cu_seqlens as *const c_void,
                d_chunk_indices.as_ptr(),
                scale,
                nt_total as i32,
                params.total_tokens as i32,
                v_h as i32,
                q_h as i32,
                hd as i32,
                stream.raw(),
            )?;
        }
        Ok(())
    })();
    arena.restore(gdn_cmark);
    res
}

/// GDN speculative verify (`gdn_spec_verify_fp16`) or recurrent decode/short-prefill
/// (`gdn_pack_qk_fp16` + `gdn_forward_indexed_fp16`).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_decode_or_spec_step(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    params: &GdnStepParams<'_>,
    d_q: *const c_void,
    d_k: *const c_void,
    d_v: *const c_void,
    d_g: *const f32,
    d_beta: *const f32,
    ssm_state: *mut f32,
    d_o_raw: *mut c_void,
    has_mid_ckpt: bool,
) -> Result<()> {
    let q_h = params.layout.q_heads;
    let v_h = params.layout.v_heads;
    let hd = params.layout.head_dim;
    let v_span = params.layout.v_span();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let ssm_per_slot_elems = params.layout.ssm_seq_slot_elems();

    if params.use_spec_state_kernels {
        return aot.gdn_spec_verify_fp16(
            d_q,
            d_k,
            d_v,
            d_g,
            d_beta,
            ssm_state,
            d_o_raw,
            params.d_state_indices,
            params.d_prev_accepted_slots,
            params.d_cu_seqlens,
            params.num_seqs as i32,
            0,
            params.layout.max_spec_slots as i32,
            q_h as i32,
            v_h as i32,
            scale,
            stream.raw(),
        );
    }

    let fmark = arena.checkpoint();
    let res = (|| -> Result<()> {
        let (q_arg, k_arg, packed_flag, max_seq_arg) = if params.is_all_single_token {
            (d_q, d_k, 0i32, 1i32)
        } else {
            let d_q_pack = arena.alloc(params.total_tokens * q_h * hd * 2)?;
            let d_k_pack = arena.alloc(params.total_tokens * q_h * hd * 2)?;
            let pack_args = Sm75GdnPackQkArgs {
                q_in: d_q,
                k_in: d_k,
                q_packed: d_q_pack.as_mut_ptr(),
                k_packed: d_k_pack.as_mut_ptr(),
                total_rows: params.total_tokens as i64,
                q_heads: q_h as i32,
            };
            aot.gdn_pack_qk_fp16(&pack_args, stream.raw())?;
            (d_q_pack.as_ptr(), d_k_pack.as_ptr(), 1i32, 0i32)
        };

        let (ck_offs, ck_rows, ck_st, ck_cap, ck_sb, ck_sh) =
            if has_mid_ckpt && !params.ckpt_dst.ssm_ckpt_base.is_null() {
                let em = params
                    .eager
                    .ok_or_else(|| Sm75Error::Internal("eager meta required for GDN ckpt".into()))?;
                let d_co = arena.alloc_typed::<i32>(params.num_seqs)?;
                let d_cr = arena.alloc_typed::<i32>(params.num_seqs)?;
                runtime.memcpy_h2d_async(
                    d_co.as_mut_ptr(),
                    bytemuck::cast_slice(&em.mid_ckpt_rel_offsets[..params.num_seqs]),
                    stream,
                )?;
                runtime.memcpy_h2d_async(
                    d_cr.as_mut_ptr(),
                    bytemuck::cast_slice(&em.mid_ckpt_slots[..params.num_seqs]),
                    stream,
                )?;
                (
                    d_co.as_ptr() as *const i32,
                    d_cr.as_ptr() as *const i32,
                    params.ckpt_dst.ssm_ckpt_base as *mut f32,
                    params.ckpt_dst.capacity_slots as i32,
                    (v_h * hd * hd) as i64,
                    (hd * hd) as i64,
                )
            } else {
                (
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                )
            };

        let stage_spec_ssm = !params.use_spec_state_kernels
            && params.layout.max_spec_slots > 1
            && params.eager.is_some_and(|em| {
                params.num_seqs > 1
                    || em.prev_accepted_slots.first().copied().unwrap_or(0) != 0
            });

        if stage_spec_ssm {
            let em = params
                .eager
                .ok_or_else(|| Sm75Error::Internal("eager host meta required for spec SSM stage".into()))?;
            let one_ssm_elems = v_h * hd * hd;
            let one_ssm_bytes = params.layout.ssm_one_slot_bytes();
            let slot_ssm_bytes = params.layout.ssm_seq_slot_bytes();
            let d_h_pack = arena.alloc_typed::<f32>(params.num_seqs * one_ssm_elems)?;
            for s in 0..params.num_seqs {
                let slot = em.state_indices[s] as usize;
                let prev = em.prev_accepted_slots[s] as usize;
                let src = (ssm_state as *const u8)
                    .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                    as *const c_void;
                let dst =
                    (d_h_pack.as_mut_ptr() as *mut u8).add(s * one_ssm_bytes) as *mut c_void;
                runtime.memcpy_d2d_async(dst, src, one_ssm_bytes, stream)?;
            }

            let fargs = Sm75GdnForwardArgs {
                q: q_arg,
                k: k_arg,
                v: d_v,
                gate: d_g,
                beta: d_beta,
                initial_state: d_h_pack.as_ptr() as *const f32,
                output: d_o_raw,
                final_state: d_h_pack.as_mut_ptr() as *mut f32,
                cu_seqlens: params.d_cu_seqlens,
                ckpt_offsets: ck_offs,
                ckpt_rows: ck_rows,
                ckpt_state: ck_st,
                ckpt_capacity: ck_cap,
                input_batch: 1,
                batch: params.num_seqs as i32,
                tokens: params.total_tokens as i32,
                q_heads: q_h as i32,
                v_heads: v_h as i32,
                warps_per_block: 2,
                packed_qk: packed_flag,
                scale,
                q_stride_b: (params.total_tokens * q_h * hd) as i64,
                q_stride_t: (q_h * hd) as i64,
                q_stride_h: hd as i64,
                q_stride_d: 1,
                k_stride_b: (params.total_tokens * q_h * hd) as i64,
                k_stride_t: (q_h * hd) as i64,
                k_stride_h: hd as i64,
                k_stride_d: 1,
                v_stride_b: (params.total_tokens * v_span) as i64,
                v_stride_t: v_span as i64,
                v_stride_h: hd as i64,
                v_stride_d: 1,
                gate_stride_b: (params.total_tokens * v_h) as i64,
                gate_stride_t: v_h as i64,
                gate_stride_h: 1,
                beta_stride_b: (params.total_tokens * v_h) as i64,
                beta_stride_t: v_h as i64,
                beta_stride_h: 1,
                state_stride_b: one_ssm_elems as i64,
                state_stride_h: (hd * hd) as i64,
                state_stride_row: hd as i64,
                state_stride_col: 1,
                ckpt_stride_b: ck_sb,
                ckpt_stride_h: ck_sh,
                ckpt_stride_row: hd as i64,
                ckpt_stride_col: 1,
            };
            aot.gdn_forward_indexed_fp16(&fargs, std::ptr::null(), max_seq_arg, stream.raw())?;

            for s in 0..params.num_seqs {
                let slot = em.state_indices[s] as usize;
                let src = (d_h_pack.as_ptr() as *const u8).add(s * one_ssm_bytes) as *const c_void;
                let dst = (ssm_state as *mut u8).add(slot * slot_ssm_bytes) as *mut c_void;
                runtime.memcpy_d2d_async(dst, src, one_ssm_bytes, stream)?;
            }
            Ok(())
        } else {
            let fargs = Sm75GdnForwardArgs {
                q: q_arg,
                k: k_arg,
                v: d_v,
                gate: d_g,
                beta: d_beta,
                initial_state: ssm_state as *const f32,
                output: d_o_raw,
                final_state: ssm_state,
                cu_seqlens: params.d_cu_seqlens,
                ckpt_offsets: ck_offs,
                ckpt_rows: ck_rows,
                ckpt_state: ck_st,
                ckpt_capacity: ck_cap,
                input_batch: 1,
                batch: params.num_seqs as i32,
                tokens: params.total_tokens as i32,
                q_heads: q_h as i32,
                v_heads: v_h as i32,
                warps_per_block: 2,
                packed_qk: packed_flag,
                scale,
                q_stride_b: (params.total_tokens * q_h * hd) as i64,
                q_stride_t: (q_h * hd) as i64,
                q_stride_h: hd as i64,
                q_stride_d: 1,
                k_stride_b: (params.total_tokens * q_h * hd) as i64,
                k_stride_t: (q_h * hd) as i64,
                k_stride_h: hd as i64,
                k_stride_d: 1,
                v_stride_b: (params.total_tokens * v_span) as i64,
                v_stride_t: v_span as i64,
                v_stride_h: hd as i64,
                v_stride_d: 1,
                gate_stride_b: (params.total_tokens * v_h) as i64,
                gate_stride_t: v_h as i64,
                gate_stride_h: 1,
                beta_stride_b: (params.total_tokens * v_h) as i64,
                beta_stride_t: v_h as i64,
                beta_stride_h: 1,
                state_stride_b: ssm_per_slot_elems as i64,
                state_stride_h: (hd * hd) as i64,
                state_stride_row: hd as i64,
                state_stride_col: 1,
                ckpt_stride_b: ck_sb,
                ckpt_stride_h: ck_sh,
                ckpt_stride_row: hd as i64,
                ckpt_stride_col: 1,
            };
            aot.gdn_forward_indexed_fp16(&fargs, params.d_state_indices, max_seq_arg, stream.raw())
        }
    })();
    arena.restore(fmark);
    res
}

/// Const-generic GDN gated RMSNorm output stage:
/// - `GATE_SILU = false`: Qwen4 `sm75_gdn_rmsnorm_sigmoid_gate_fp16`
/// - `GATE_SILU = true`: Qwen3.8 `sm75_gdn_rmsnorm_silu_gate_fp16`
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_output_norm_gate<const GATE_SILU: bool>(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    d_o_raw: *const c_void,
    d_z_ptr: *const c_void,
    norm_w: *const c_void,
    d_o_gated: *mut c_void,
    total_tokens: usize,
    v_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<()> {
    if GATE_SILU {
        aot.gdn_rmsnorm_silu_gate_fp16(
            d_o_raw,
            d_z_ptr,
            norm_w,
            d_o_gated,
            total_tokens as i64,
            v_heads as i32,
            head_dim as i32,
            eps,
            stream.raw(),
        )
    } else {
        aot.gdn_rmsnorm_sigmoid_gate_fp16(
            d_o_raw,
            d_z_ptr,
            norm_w,
            d_o_gated,
            total_tokens as i64,
            v_heads as i32,
            head_dim as i32,
            eps,
            stream.raw(),
        )
    }
}

/// Complete zero-overhead GDN sequence-mixing pipeline (Conv1D + L2 -> Gating -> WY 2-CTA /
/// Spec / Decode recurrence -> Gated RMSNorm) parameterized by compile-time `GATE_SILU`.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_sequence_mix<const GATE_SILU: bool>(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    params: &GdnStepParams<'_>,
    d_qkv_ptr: *const c_void,
    d_z_ptr: *const c_void,
    d_a_ptr: *const c_void,
    d_b_ptr: *const c_void,
    conv1d_w: *const c_void,
    a_log: *const f32,
    dt_bias: *const f32,
    norm_w: *const c_void,
    pool: &GdnRecurrentPool,
    d_o_gated: *mut c_void,
) -> Result<()> {
    let q_h = params.layout.q_heads;
    let v_h = params.layout.v_heads;
    let hd = params.layout.head_dim;
    let v_span = params.layout.v_span();

    let mark = arena.checkpoint();
    let res = (|| -> Result<()> {
        let d_q = arena.alloc(params.total_tokens * q_h * hd * 2)?;
        let d_k = arena.alloc(params.total_tokens * q_h * hd * 2)?;
        let d_v = arena.alloc(params.total_tokens * v_span * 2)?;
        let d_g = arena.alloc_typed::<f32>(params.total_tokens * v_h)?;
        let d_beta = arena.alloc_typed::<f32>(params.total_tokens * v_h)?;
        let d_o_raw = arena.alloc(params.total_tokens * v_span * 2)?;

        gdn_capture_mid_chunk_conv_ckpt(
            runtime,
            stream,
            params,
            d_qkv_ptr,
            pool.conv_state.as_ptr(),
        )?;

        gdn_conv1d_and_split_l2(
            runtime,
            aot,
            stream,
            arena,
            params,
            d_qkv_ptr,
            conv1d_w,
            pool.conv_state.raw_mut_ptr(),
            d_q.as_mut_ptr(),
            d_k.as_mut_ptr(),
            d_v.as_mut_ptr(),
        )?;

        gdn_sigmoid_gating(
            aot,
            stream,
            d_a_ptr,
            d_b_ptr,
            a_log,
            dt_bias,
            d_g.as_mut_ptr() as *mut f32,
            d_beta.as_mut_ptr() as *mut f32,
            params.total_tokens,
            v_h,
        )?;

        let has_mid_ckpt = params.eager.is_some_and(|em| {
            em.mid_ckpt_rel_offsets
                .iter()
                .zip(em.mid_ckpt_slots.iter())
                .any(|(&o, &s)| o > 0 && s >= 0)
        });
        let mid_ckpt_all_chunk64 = !has_mid_ckpt
            || params.eager.is_some_and(|em| {
                em.mid_ckpt_rel_offsets
                    .iter()
                    .zip(em.mid_ckpt_slots.iter())
                    .all(|(&o, &s)| o <= 0 || s < 0 || (o % 64) == 0)
            });

        if !params.in_cuda_graph
            && !params.is_spec_verify
            && params.max_seq_tokens >= 64
            && params.total_tokens >= 64
            && mid_ckpt_all_chunk64
        {
            gdn_prefill_wy_chunk_recurrence(
                runtime,
                aot,
                stream,
                arena,
                params,
                d_q.as_ptr(),
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_g.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                pool.ssm_state.raw_mut_ptr() as *mut f32,
                d_o_raw.as_mut_ptr(),
                has_mid_ckpt,
            )?;
        } else {
            gdn_decode_or_spec_step(
                runtime,
                aot,
                stream,
                arena,
                params,
                d_q.as_ptr(),
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_g.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                pool.ssm_state.raw_mut_ptr() as *mut f32,
                d_o_raw.as_mut_ptr(),
                has_mid_ckpt,
            )?;
        }

        gdn_output_norm_gate::<GATE_SILU>(
            aot,
            stream,
            d_o_raw.as_ptr(),
            d_z_ptr,
            norm_w,
            d_o_gated,
            params.total_tokens,
            v_h,
            hd,
            params.eps,
        )
    })();
    arena.restore(mark);
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdn_state_layout_matches_qwen4_and_qwen38_exact() {
        // Qwen4 TP4: q_h=4, v_h=8, d=128, conv_k=4, max_spec_slots=8
        let q4 = GdnStateLayout::new(4, 8, 128, 4, 8);
        assert_eq!(q4.conv_channels(), 2048);
        assert_eq!(q4.conv_state_len, 10);
        assert_eq!(q4.conv_hist_bytes(), 3 * 2048 * 2);
        assert_eq!(q4.ssm_one_slot_bytes(), 8 * 128 * 128 * 4);
        assert_eq!(q4.ssm_seq_slot_bytes(), 8 * 8 * 128 * 128 * 4);

        // Qwen3.8 TP4: q_h=4, v_h=12, d=128, conv_k=4, max_spec_slots=1
        let q38 = GdnStateLayout::new(4, 12, 128, 4, 1);
        assert_eq!(q38.conv_channels(), 2560);
        assert_eq!(q38.conv_state_len, 3);
        assert_eq!(q38.ssm_one_slot_bytes(), 12 * 128 * 128 * 4);
    }
}
