//! GPU weight representations, hybrid Pool 1A / Pool 1B KV & checkpoint bank structures,
//! ephemeral ViT-G/14 holder with 2 GiB content-hashed LRU [`VisionEmbedCache`] (Drift D9),
//! and Safetensors NVFP4 1x16 loaders for `Muse-Glimmer-1.5-30B-NVFP4`.
//!
//! All quantization codecs, NVFP4 slicing/repacking, and checkpoint banks delegate directly
//! to `crate::common::weights`, `crate::common::cache_state`, and `crate::common::vision_mrope`.

use crate::common::cache_state::CheckpointBank;
use crate::common::vision_mrope::{
    build_vision_embed_cache, resolve_vision_embed_mode, VisionEmbedCache, VisionEmbedMode,
};
use crate::common::weights::{
    f32_add_unit_offset_to_f16, f32_plain_to_f16, fuse_nvfp4_multi_scales, has_nvfp4_stem,
    prep_fused_nvfp4_gate_up, repack_nvfp4_to_device, repack_nvfp4_to_device_deferred,
    slice_nvfp4_cols_with_prefetch, slice_nvfp4_rows, slice_nvfp4_rows_with_prefetch,
    upload_bytes, upload_f16, upload_f32, DeferredSyncDrop, Nvfp4LinearWeight,
};
use crate::models::muse::config::{
    MuseRuntimeMeta, MuseTpShardLayout, MUSE_HEAD_DIM, MUSE_HIDDEN_SIZE, MUSE_NUM_SWA_LAYERS,
};
use rayon::prelude::*;
use sm75_aot_sys::Sm75AotLibrary;
use sm75_core::{Result, Sm75Config, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer};
use sm75_loader::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_f16_bits_clamped, prefetch_budget_gb_to_bytes,
    transform_humming_nvfp4_weight_scale, BoundedLayerRawPrefetch, PrefetchedLayerRaw,
    RealCheckpointInspector, SafeDType, StreamingLoadBudget,
};
use sm75_vision::{
    MuseDenseWeight, MuseMxfp8Weight, MuseNvfp4Weight, MuseVisionConfig, MuseVisionHostWeights,
    MuseVisionLayerWeights, MuseVisionMode, MuseVisionTransformer, MuseVisionWeightKeys,
    MAX_VISION_IMAGES,
};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/* ========================================================================= */
/* 1. GPU Weight & Hybrid KV Pool Structures                                 */
/* ========================================================================= */

pub(crate) enum MuseEmbedTable {
    /// Production ModelOpt NVFP4 embedding table (`[V, H/2]` packed + `[V, H/16]` FP8 E4M3 scales + scalar `s2`).
    Nvfp4 {
        w_packed: DeviceBuffer,
        w_scale_fp8: DeviceBuffer,
        w_scale2: f32,
    },
    /// Fallback FP16 embedding table for unquantized synthetic checkpoints.
    Fp16(DeviceBuffer),
}

impl MuseEmbedTable {
    #[inline]
    pub(crate) fn vram_bytes(&self) -> u64 {
        match self {
            Self::Nvfp4 {
                w_packed,
                w_scale_fp8,
                ..
            } => (w_packed.len() + w_scale_fp8.len()) as u64,
            Self::Fp16(buf) => buf.len() as u64,
        }
    }

    #[inline(always)]
    pub(crate) fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4 { .. })
    }

    #[inline(always)]
    pub(crate) fn scale2(&self) -> f32 {
        match self {
            Self::Nvfp4 { w_scale2, .. } => *w_scale2,
            Self::Fp16(_) => 1.0,
        }
    }
}

/// GPU-resident ModelOpt NVFP4 1x16 W4A16 linear projection (Humming-repacked via
/// `common::weights::Nvfp4LinearWeight`) with FP16 fallback.
pub(crate) enum MuseLinearWeight {
    Nvfp4(Nvfp4LinearWeight),
    Fp16 {
        weight: DeviceBuffer,
        shape_n: usize,
        shape_k: usize,
    },
}

impl MuseLinearWeight {
    #[inline]
    pub(crate) fn vram_bytes(&self) -> u64 {
        match self {
            Self::Nvfp4(w) => (w.repacked.len() + w.scale.len() + w.scale2.len()) as u64,
            Self::Fp16 { weight, .. } => weight.len() as u64,
        }
    }
}

pub(crate) struct MuseLayerWeights {
    pub(crate) layer_idx: usize,
    pub(crate) is_global: bool,
    /// Pool index (`0..39` for SWA layers, `0..13` for Global layers).
    pub(crate) pool_idx: usize,
    /// Raw FP32 weights (Gemma `+1.0` applied inside `muse_postnorm_res_prenorm_fp16` / `p2p_ar_postnorm_res_prenorm_fp16`).
    pub(crate) input_layernorm_f32: DeviceBuffer,
    pub(crate) post_attention_layernorm_f32: DeviceBuffer,
    pub(crate) pre_feedforward_layernorm_f32: DeviceBuffer,
    pub(crate) post_feedforward_layernorm_f32: DeviceBuffer,
    /// Fused `[Q, K, V, Gate]` projection (`[qkv_gate_dim_local, 6656]`).
    pub(crate) qkv_gate_proj: MuseLinearWeight,
    /// Row-parallel `o_proj` (`[6656, q_dim_local]`).
    pub(crate) o_proj: MuseLinearWeight,
    /// Fused `[gate_proj, up_proj]` (`[2 * inter_local, 6656]`).
    pub(crate) gate_up_proj: MuseLinearWeight,
    /// Row-parallel `down_proj` (`[6656, inter_local]`, TP8 `K=2496` exact `bk=64`).
    pub(crate) down_proj: MuseLinearWeight,
}

impl MuseLayerWeights {
    #[inline]
    pub(crate) fn vram_bytes(&self) -> u64 {
        (self.input_layernorm_f32.len()
            + self.post_attention_layernorm_f32.len()
            + self.pre_feedforward_layernorm_f32.len()
            + self.post_feedforward_layernorm_f32.len()) as u64
            + self.qkv_gate_proj.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()
    }
}

/// Pool 1A: 39-layer fixed FP16 SWA-2048 ring buffer (`[max_swa_slots, 2064, local_kv_heads, 128]`).
/// Either owned per-rank `DeviceBuffer`s or sliced directly from an externally injected
/// `KvPoolKind::SwaRing` base address.
pub(crate) enum MuseSwaRingPool {
    Owned {
        k_rings: Vec<DeviceBuffer>,
        v_rings: Vec<DeviceBuffer>,
    },
    External {
        base_addr: usize,
        one_ring_bytes: usize,
        num_swa_layers: usize,
    },
}

impl MuseSwaRingPool {
    #[inline(always)]
    pub(crate) fn num_layers(&self) -> usize {
        match self {
            Self::Owned { k_rings, .. } => k_rings.len(),
            Self::External { num_swa_layers, .. } => *num_swa_layers,
        }
    }

    #[inline(always)]
    pub(crate) fn layer_ptrs(&self, swa_idx: usize) -> (*mut c_void, *mut c_void) {
        match self {
            Self::Owned { k_rings, v_rings } => (
                k_rings[swa_idx].raw_mut_ptr(),
                v_rings[swa_idx].raw_mut_ptr(),
            ),
            Self::External {
                base_addr,
                one_ring_bytes,
                ..
            } => {
                let k_addr = base_addr + (2 * swa_idx) * one_ring_bytes;
                let v_addr = base_addr + (2 * swa_idx + 1) * one_ring_bytes;
                (k_addr as *mut c_void, v_addr as *mut c_void)
            }
        }
    }

    #[inline]
    pub(crate) fn owned_vram_bytes(&self) -> u64 {
        match self {
            Self::Owned { k_rings, v_rings } => k_rings
                .iter()
                .chain(v_rings.iter())
                .map(|b| b.len() as u64)
                .sum(),
            Self::External {
                one_ring_bytes,
                num_swa_layers,
                ..
            } => (2 * num_swa_layers * one_ring_bytes) as u64,
        }
    }
}

/// Pool 1B: 13-layer Global NoPE paged KV pool (`[num_blocks, 16, local_kv_heads, row_bytes]`).
pub(crate) struct MuseGlobalKvLayer {
    pub(crate) k_cache: DeviceBuffer,
    pub(crate) v_cache: DeviceBuffer,
}

/* ========================================================================= */
/* 2. Pool 1A SWA-2048 Checkpoint Bank (Backed by `common::CheckpointBank`)  */
/* ========================================================================= */

pub(crate) fn resolve_muse_swa_max_host_spill_slots(
    config: &Sm75Config,
    swa_snapshot_bytes_per_rank: usize,
    tp: usize,
) -> usize {
    let prefix_on = config
        .effective_tuning
        .as_ref()
        .map(|e| e.enable_prefix_caching)
        .unwrap_or(config.enable_prefix_caching);
    if !prefix_on || swa_snapshot_bytes_per_rank == 0 {
        return 0;
    }
    if let Ok(v) = std::env::var("SM75_MUSE_SWA_MAX_HOST_SPILL_SLOTS") {
        if let Ok(parsed) = v.trim().parse::<usize>() {
            return parsed;
        }
    }
    let offload_gib = if config.cpu_kv_offload_gib > 0.0 && config.cpu_kv_offload_gib.is_finite() {
        config.cpu_kv_offload_gib as f64
    } else {
        return 0;
    };
    // Dedicate 25% of per-island `cpu_kv_offload_gib` to Pool 1A SWA L2 checkpoints
    // (the remaining 75% backs Pool 1B Global KV `CpuKvOffloadStore`), split across TP ranks
    // and DP islands so aggregate pinned Host RAM stays strictly within user/auto offload budget.
    let dp = config.topology.dp.max(1) as f64;
    let tp_f = tp.max(1) as f64;
    let swa_budget_bytes_per_rank =
        (offload_gib * 0.25 * 1024.0 * 1024.0 * 1024.0) / (dp * tp_f);
    let slots = (swa_budget_bytes_per_rank / (swa_snapshot_bytes_per_rank as f64)).floor() as usize;
    slots.min(64)
}

/// Bounded single-allocation GPU Pool 1A SWA-2048 checkpoint bank + lazy-pinned `HostStateSlab`
/// L2 spill cache built directly on `crate::common::cache_state::CheckpointBank<39>` (`0 B` pinned
/// at startup, async D2D / D2H / H2D DMA with `CudaEvent` ordering, fail-closed L2 spill).
pub(crate) struct MuseSwaCheckpointBank {
    bank: CheckpointBank<MUSE_NUM_SWA_LAYERS>,
    max_host_spill_slots: usize,
}

impl MuseSwaCheckpointBank {
    pub(crate) fn new(
        num_swa_layers: usize,
        swa_ring_cap: usize,
        swa_row_bytes: usize,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        Self {
            bank: CheckpointBank::<MUSE_NUM_SWA_LAYERS>::new_swa(
                num_swa_layers,
                swa_ring_cap,
                swa_row_bytes,
                max_slots,
                max_host_spill_slots,
            ),
            max_host_spill_slots,
        }
    }

    #[inline(always)]
    pub(crate) fn max_slots(&self) -> usize {
        self.bank.max_slots()
    }

    #[inline(always)]
    pub(crate) fn seq_ring_bytes(&self) -> usize {
        self.bank.primary_slot_bytes()
    }

    #[inline(always)]
    pub(crate) fn has_committed(&self, ckpt_slot: usize, expected_offset: u32) -> bool {
        let off = if expected_offset == 0 {
            -1i32
        } else {
            expected_offset as i32
        };
        self.bank.has_committed(ckpt_slot, off)
    }

    #[inline(always)]
    pub(crate) fn gpu_slot_matches_hash(
        &self,
        ckpt_slot: usize,
        block_hash: u64,
        expected_offset: u32,
    ) -> bool {
        let off = if expected_offset == 0 {
            -1i32
        } else {
            expected_offset as i32
        };
        self.bank
            .gpu_slot_matches_hash_and_offset(ckpt_slot, block_hash, off)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn has_host_spill(&self, block_hash: u64) -> bool {
        self.bank.has_host_spill(block_hash)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn host_spill_len(&self) -> usize {
        self.bank.host_spill_len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn host_pinned_bytes(&self) -> usize {
        self.bank.host_pinned_bytes()
    }

    fn ensure_slot_checked(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
    ) -> Result<()> {
        self.bank.ensure_slot(runtime, stream, ckpt_slot).map_err(|err| match err {
            Sm75Error::Cuda { msg, .. } => Sm75Error::CapacityUnavailable(format!(
                "MuseSwaCheckpointBank GPU alloc unavailable (cap={}): {msg}",
                self.bank.max_slots()
            )),
            other => other,
        })
    }

    /// Fast D2D copy (`< 0.2 ms` on T10) of all 39 SWA layers from live `swa_pool[swa_ring_slot]`
    /// into GPU checkpoint slot `ckpt_slot`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_from_swa_pool(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        swa_pool: &MuseSwaRingPool,
        max_swa_slots: usize,
        swa_ring_slot: usize,
        ckpt_slot: usize,
        token_offset: u32,
        block_hash: u64,
    ) -> Result<bool> {
        let num_layers = self.bank.num_layers();
        let seq_bytes = self.seq_ring_bytes();
        if swa_ring_slot >= max_swa_slots || num_layers == 0 || seq_bytes == 0 {
            return Ok(false);
        }
        self.ensure_slot_checked(runtime, stream, ckpt_slot)?;
        let src_off = swa_ring_slot * seq_bytes;
        let dst_off = ckpt_slot * seq_bytes;
        unsafe {
            for l in 0..num_layers {
                let (pool_k, pool_v) = swa_pool.layer_ptrs(l);
                let src_k = (pool_k as *const u8).add(src_off) as *const c_void;
                let dst_k =
                    (self.bank.primary[l].raw_mut_ptr() as *mut u8).add(dst_off) as *mut c_void;
                runtime.memcpy_d2d_async(dst_k, src_k, seq_bytes, stream)?;

                let src_v = (pool_v as *const u8).add(src_off) as *const c_void;
                let dst_v =
                    (self.bank.secondary[l].raw_mut_ptr() as *mut u8).add(dst_off) as *mut c_void;
                runtime.memcpy_d2d_async(dst_v, src_v, seq_bytes, stream)?;
            }
        }
        let key = (block_hash != 0).then_some(block_hash);
        self.bank
            .mark_committed_with_hash(ckpt_slot, token_offset as i32, key);
        Ok(true)
    }

    /// Spill an occupied GPU SWA checkpoint slot into lazy-pinned `HostStateSlab` via async D2H
    /// DMA + `CudaEvent`. Fail-closed: returns `Ok(false)` when `max_host_spill_slots == 0` so
    /// callers never mark unbacked L2 host residency.
    pub(crate) fn spill_slot_to_host(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        if self.max_host_spill_slots == 0 || self.bank.slot_total_bytes() == 0 {
            self.bank.evict(ckpt_slot);
            return Ok(false);
        }
        self.bank
            .spill_slot_to_host(runtime, stream, block_hash, ckpt_slot)
    }

    /// Restore an exact committed SWA-2048 checkpoint from GPU `ckpt_slot` (promoting H2D from
    /// L2 Host RAM first if `from_host_payload` and not already resident in `ckpt_slot`) into
    /// live `swa_pool[swa_ring_slot]` via fast D2D copy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_to_swa_pool(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        swa_pool: &MuseSwaRingPool,
        max_swa_slots: usize,
        swa_ring_slot: i32,
        ckpt_slot: usize,
        expected_offset: u32,
        block_hash: u64,
        from_host_payload: bool,
    ) -> Result<bool> {
        if from_host_payload && !self.gpu_slot_matches_hash(ckpt_slot, block_hash, expected_offset)
        {
            if !self
                .bank
                .restore_host_to_gpu_slot(runtime, stream, Some(block_hash), ckpt_slot)?
            {
                return Ok(false);
            }
        }
        if !self.has_committed(ckpt_slot, expected_offset) {
            return Ok(false);
        }
        if swa_ring_slot < 0 {
            // Pure L2 -> L1 promotion op without target live sequence slot yet.
            return Ok(true);
        }
        let target_slot = swa_ring_slot as usize;
        if target_slot >= max_swa_slots || ckpt_slot >= self.bank.capacity_slots() {
            return Ok(false);
        }
        let num_layers = self.bank.num_layers();
        let seq_bytes = self.seq_ring_bytes();
        let src_off = ckpt_slot * seq_bytes;
        let dst_off = target_slot * seq_bytes;
        unsafe {
            for l in 0..num_layers {
                let (pool_k, pool_v) = swa_pool.layer_ptrs(l);
                let src_k =
                    (self.bank.primary[l].as_ptr() as *const u8).add(src_off) as *const c_void;
                let dst_k = (pool_k as *mut u8).add(dst_off) as *mut c_void;
                runtime.memcpy_d2d_async(dst_k, src_k, seq_bytes, stream)?;

                let src_v =
                    (self.bank.secondary[l].as_ptr() as *const u8).add(src_off) as *const c_void;
                let dst_v = (pool_v as *mut u8).add(dst_off) as *mut c_void;
                runtime.memcpy_d2d_async(dst_v, src_v, seq_bytes, stream)?;
            }
        }
        Ok(true)
    }
}

/* ========================================================================= */
/* 3. Ephemeral ViT-G/14 Holder + 2 GiB Content-Hashed Cache (Drift D9)      */
/* ========================================================================= */

/// Map unified `common::vision_mrope::VisionEmbedMode` onto `MuseVisionMode`.
#[inline(always)]
pub(crate) fn vision_embed_mode_to_muse(mode: VisionEmbedMode) -> MuseVisionMode {
    match mode {
        VisionEmbedMode::Ephemeral => MuseVisionMode::Ephemeral,
        VisionEmbedMode::Resident => MuseVisionMode::Resident,
        VisionEmbedMode::Disabled => MuseVisionMode::Disabled,
    }
}

/// Ephemeral ViT-G/14 holder on Rank 0 (`VisionEmbedMode::Ephemeral` default -> **0 GiB VRAM idle**)
/// paired with the shared 2 GiB content-hashed LRU [`VisionEmbedCache`] (closes Drift D9).
pub(crate) struct MuseVisionHolder {
    model_dir: PathBuf,
    mode: MuseVisionMode,
    max_images_per_prompt: u32,
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    device_id: i32,
    embed_cache: Arc<VisionEmbedCache>,
    encoder: Option<MuseVisionTransformer>,
}

impl MuseVisionHolder {
    pub(crate) fn new(
        model_dir: PathBuf,
        config: &Sm75Config,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        device_id: i32,
    ) -> Option<Self> {
        let mode = vision_embed_mode_to_muse(resolve_vision_embed_mode(config));
        if !mode.is_enabled() {
            return None;
        }
        let max_images_per_prompt = config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES);
        let ssd_dir = config.ssd_cache.ssd_cache_dir.as_deref().map(Path::new);
        let embed_cache = build_vision_embed_cache(Some(config.image_embed_cache_mb), ssd_dir, None);
        Some(Self {
            model_dir,
            mode,
            max_images_per_prompt,
            runtime,
            aot,
            device_id,
            embed_cache,
            encoder: None,
        })
    }

    #[inline]
    pub(crate) fn mode(&self) -> MuseVisionMode {
        self.mode
    }

    #[inline]
    pub(crate) fn embed_cache(&self) -> Arc<VisionEmbedCache> {
        Arc::clone(&self.embed_cache)
    }

    pub(crate) fn ensure_loaded(&mut self) -> Result<&MuseVisionTransformer> {
        if !self.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Muse-Glimmer vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        if self.encoder.is_none() {
            let inspector = RealCheckpointInspector::open(&self.model_dir)?;
            let cfg_text = inspector.read_config_json()?;
            let vcfg = match cfg_text.as_deref() {
                Some(txt) => MuseVisionConfig::from_config_json(txt)
                    .unwrap_or_else(|_| MuseVisionConfig::muse_glimmer_1_5_default()),
                None => MuseVisionConfig::muse_glimmer_1_5_default(),
            };
            let mut vit = MuseVisionTransformer::new(vcfg.clone(), self.mode)?
                .with_max_images(self.max_images_per_prompt)?
                .with_embed_cache(Arc::clone(&self.embed_cache));
            if inspector.has_tensor(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT) {
                let host_weights = load_muse_vision_host_weights(&inspector, &vcfg)?;
                vit = vit.with_host_weights(Arc::new(host_weights))?;
            }
            vit = vit.with_gpu_runtime(
                Arc::clone(&self.runtime),
                Some(Arc::clone(&self.aot)),
                self.device_id,
            )?;
            self.encoder = Some(vit);
        }
        self.encoder
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("failed to initialize MuseVisionTransformer".into()))
    }
}

fn load_muse_vision_dense(
    inspector: &RealCheckpointInspector,
    name: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseDenseWeight> {
    let (raw, meta) = inspector.read_tensor_bytes(name)?;
    let n = meta.shape.first().copied().unwrap_or(exp_n);
    let k: usize = if meta.shape.len() > 1 {
        meta.shape[1..].iter().product()
    } else {
        exp_k
    };
    match meta.dtype {
        SafeDType::BF16 => {
            let data: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok(MuseDenseWeight::Bf16 { data, n, k })
        }
        SafeDType::F32 => {
            let data: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(MuseDenseWeight::F32 { data, n, k })
        }
        SafeDType::F16 => {
            let data: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            Ok(MuseDenseWeight::F32 { data, n, k })
        }
        other => Err(Sm75Error::Vision(format!(
            "unsupported dense vision tensor '{name}' dtype {other:?}"
        ))),
    }
}

fn load_muse_vision_mxfp8(
    inspector: &RealCheckpointInspector,
    stem: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseMxfp8Weight> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale_inv");
    let b_name = format!("{stem}.bias");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let n = w_meta.shape.first().copied().unwrap_or(exp_n);
    let k = w_meta.shape.get(1).copied().unwrap_or(exp_k);
    let bias = if inspector.has_tensor(&b_name) {
        Some(inspector.read_tensor_as_f32(&b_name)?.0)
    } else {
        None
    };
    Ok(MuseMxfp8Weight {
        weight_e4m3: w_bytes.to_vec(),
        scales_e8m0: s_bytes.to_vec(),
        bias,
        n,
        k,
    })
}

fn load_muse_vision_nvfp4(
    inspector: &RealCheckpointInspector,
    stem: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseNvfp4Weight> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let b_name = format!("{stem}.bias");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
    let n = w_meta.shape.first().copied().unwrap_or(exp_n);
    let k = w_meta.shape.get(1).map(|c| c * 2).unwrap_or(exp_k);
    let bias = if inspector.has_tensor(&b_name) {
        Some(inspector.read_tensor_as_f32(&b_name)?.0)
    } else {
        None
    };
    Ok(MuseNvfp4Weight {
        packed: w_bytes.to_vec(),
        scales_e4m3: s_bytes.to_vec(),
        weight_scale_2: s2_vals.first().copied().unwrap_or(1.0),
        bias,
        n,
        k,
    })
}

fn load_muse_vision_host_weights(
    inspector: &RealCheckpointInspector,
    cfg: &MuseVisionConfig,
) -> Result<MuseVisionHostWeights> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let pw = cfg.patch_width();
    let merged = cfg.merged_dim();
    let ah = cfg.adapter_hidden_size;
    let out_h = cfg.out_hidden_size;

    let patch_embed_weight =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::PATCH_EMBED_WEIGHT, h, pw)?;
    let (pos_table, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::POS_EMBED_TABLE)?;
    let (ln_pre_weight, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_PRE_WEIGHT)?;
    let (ln_pre_bias, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_PRE_BIAS)?;
    let (ln_post_weight, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_POST_WEIGHT)?;
    let (ln_post_bias, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_POST_BIAS)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let p = MuseVisionWeightKeys::layer_prefix(l);
        layers.push(MuseVisionLayerWeights {
            norm1_weight: inspector.read_tensor_as_f32(&format!("{p}.norm1.weight"))?.0,
            norm1_bias: inspector.read_tensor_as_f32(&format!("{p}.norm1.bias"))?.0,
            q_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.q_proj"), h, h)?,
            k_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.k_proj"), h, h)?,
            v_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.v_proj"), h, h)?,
            o_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.proj"), h, h)?,
            norm2_weight: inspector.read_tensor_as_f32(&format!("{p}.norm2.weight"))?.0,
            norm2_bias: inspector.read_tensor_as_f32(&format!("{p}.norm2.bias"))?.0,
            mlp_fc1: load_muse_vision_nvfp4(inspector, &format!("{p}.mlp.fc1"), inter, h)?,
            mlp_fc2: load_muse_vision_mxfp8(inspector, &format!("{p}.mlp.fc2"), h, inter)?,
        });
    }

    let adapter_fc1 =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::ADAPTER_FC1_WEIGHT, ah, merged)?;
    let adapter_fc2 =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::ADAPTER_FC2_WEIGHT, ah, ah)?;
    let vision_projection =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::PROJECTION_WEIGHT, out_h, ah)?;

    let weights = MuseVisionHostWeights {
        patch_embed_weight,
        pos_table,
        ln_pre_weight,
        ln_pre_bias,
        ln_post_weight,
        ln_post_bias,
        layers,
        adapter_fc1,
        adapter_fc2,
        vision_projection,
    };
    weights.validate(cfg)?;
    Ok(weights)
}

/* ========================================================================= */
/* 4. Safetensors -> Humming NVFP4 1x16 Loaders (via `common::weights`)      */
/* ========================================================================= */

/// CPU-prepare fused `[Q, K, V, Gate]` NVFP4 1x16 projection (no CUDA sync).
fn prep_muse_fused_qkv_gate(
    inspector: &RealCheckpointInspector,
    layer_prefix: &str,
    shard: &MuseTpShardLayout,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let q_stem = format!("{layer_prefix}.self_attn.q_proj");
    let k_stem = format!("{layer_prefix}.self_attn.k_proj");
    let v_stem = format!("{layer_prefix}.self_attn.v_proj");
    let g_stem = format!("{layer_prefix}.self_attn.gate_proj");

    let q_start = shard.rank * shard.q_dim_local;
    let q_end = q_start + shard.q_dim_local;
    let kv_start = shard.kv_head_idx * MUSE_HEAD_DIM;
    let kv_end = kv_start + shard.kv_dim_local;

    let (qw, qs, qs2, k_dim) =
        slice_nvfp4_rows_with_prefetch(inspector, &q_stem, q_start, q_end, prefetched)?;
    let (kw, ks, ks2, _) =
        slice_nvfp4_rows_with_prefetch(inspector, &k_stem, kv_start, kv_end, prefetched)?;
    let (vw, vs, vs2, _) =
        slice_nvfp4_rows_with_prefetch(inspector, &v_stem, kv_start, kv_end, prefetched)?;
    let (gw, gs, gs2, _) =
        slice_nvfp4_rows_with_prefetch(inspector, &g_stem, q_start, q_end, prefetched)?;

    let mut packed = Vec::with_capacity(qw.len() + kw.len() + vw.len() + gw.len());
    packed.extend_from_slice(&qw);
    packed.extend_from_slice(&kw);
    packed.extend_from_slice(&vw);
    packed.extend_from_slice(&gw);

    let (fused_scales, s2_fused) =
        fuse_nvfp4_multi_scales(&[(&qs, qs2), (&ks, ks2), (&vs, vs2), (&gs, gs2)]);
    let scale_humming = transform_humming_nvfp4_weight_scale(
        &fused_scales,
        shard.qkv_gate_dim_local,
        k_dim / 16,
    )?;
    Ok((
        packed,
        scale_humming,
        s2_fused,
        shard.qkv_gate_dim_local,
        k_dim,
    ))
}

/// CPU-prepare fused MLP `[gate_proj, up_proj]` NVFP4 1x16 projection (no CUDA sync).
fn prep_muse_fused_gate_up(
    inspector: &RealCheckpointInspector,
    layer_prefix: &str,
    shard: &MuseTpShardLayout,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let g_stem = format!("{layer_prefix}.mlp.gate_proj");
    let u_stem = format!("{layer_prefix}.mlp.up_proj");
    let r_start = shard.inter_start;
    let r_end = r_start + shard.inter_local;
    prep_fused_nvfp4_gate_up(inspector, &g_stem, &u_stem, r_start, r_end, prefetched)
}

/// CPU-prepare a column-sharded NVFP4 Row-Parallel projection (`o_proj` or `down_proj`).
fn prep_muse_col_sharded_nvfp4(
    inspector: &RealCheckpointInspector,
    stem: &str,
    col_start: usize,
    col_end: usize,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let (packed, scales, s2, shape_n) =
        slice_nvfp4_cols_with_prefetch(inspector, stem, col_start, col_end, prefetched)?;
    let shape_k = col_end - col_start;
    let scale_humming = transform_humming_nvfp4_weight_scale(&scales, shape_n, shape_k / 16)?;
    Ok((packed, scale_humming, s2, shape_n, shape_k))
}

/// Load a row-sharded NVFP4 projection (vocab-sharded 64-aligned `lm_head`).
fn load_muse_row_sharded_nvfp4(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    stem: &str,
    row_start: usize,
    row_end: usize,
) -> Result<MuseLinearWeight> {
    let (packed, scales, s2, shape_k) = slice_nvfp4_rows(inspector, stem, row_start, row_end)?;
    let shape_n = row_end - row_start;
    let scale_humming = transform_humming_nvfp4_weight_scale(&scales, shape_n, shape_k / 16)?;
    let w = repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2,
        shape_n,
        shape_k,
    )?;
    Ok(MuseLinearWeight::Nvfp4(w))
}

/// Load `lm_head` (ModelOpt NVFP4 primary, BF16/FP16 row-sharded fallback).
fn load_muse_lm_head(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    lm_prefix: &str,
    shard: &MuseTpShardLayout,
) -> Result<MuseLinearWeight> {
    let candidates = [
        "lm_head".to_string(),
        format!("{lm_prefix}lm_head"),
        "model.language_model.lm_head".to_string(),
    ];
    let stem = candidates
        .iter()
        .find(|s| inspector.has_tensor(&format!("{s}.weight")))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing lm_head.weight (tried: {})",
                candidates.join(", ")
            ))
        })?;
    if has_nvfp4_stem(inspector, &stem) {
        return load_muse_row_sharded_nvfp4(
            inspector,
            runtime,
            aot,
            stream,
            &stem,
            shard.vocab_offset,
            shard.vocab_end,
        );
    }
    let w_name = format!("{stem}.weight");
    let (raw, meta) = inspector.read_tensor_bytes(&w_name)?;
    let shape_k = meta.shape.get(1).copied().unwrap_or(MUSE_HIDDEN_SIZE);
    let shape_n = shard.vocab_local;
    let row_bytes = shape_k * meta.dtype.element_bytes();
    let slice = &raw[shard.vocab_offset * row_bytes..shard.vocab_end * row_bytes];
    let f16_vals: Vec<u16> = match meta.dtype {
        SafeDType::BF16 => slice
            .chunks_exact(2)
            .map(|c| f32_to_f16_bits_clamped(bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        SafeDType::F16 => slice
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        SafeDType::F32 => slice
            .chunks_exact(4)
            .map(|c| f32_to_f16_bits_clamped(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported lm_head dtype {other:?} for '{w_name}'"
            )));
        }
    };
    Ok(MuseLinearWeight::Fp16 {
        weight: upload_f16(runtime, &f16_vals)?,
        shape_n,
        shape_k,
    })
}

/// Load `embed_tokens` as ModelOpt NVFP4 (Invariant 1) or FP16 fallback.
fn load_muse_embed_tokens(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    lm_prefix: &str,
) -> Result<MuseEmbedTable> {
    let candidates = [
        format!("{lm_prefix}embed_tokens"),
        "model.language_model.embed_tokens".to_string(),
        "model.embed_tokens".to_string(),
    ];
    let stem = candidates
        .iter()
        .find(|s| inspector.has_tensor(&format!("{s}.weight")))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing embed_tokens.weight (tried: {})",
                candidates.join(", ")
            ))
        })?;
    if has_nvfp4_stem(inspector, &stem) {
        let (w_bytes, w_meta) = inspector.read_tensor_bytes(&format!("{stem}.weight"))?;
        let (s_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
        let (s2_vals, _) = inspector.read_tensor_as_f32_any(&format!("{stem}.weight_scale_2"))?;
        if w_meta.dtype != SafeDType::U8 || w_meta.shape.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{stem}.weight: expected 2D U8 NVFP4 embed_tokens, got {:?} {:?}",
                w_meta.dtype, w_meta.shape
            )));
        }
        let w_scale2 = s2_vals.first().copied().unwrap_or(1.0);
        if !w_scale2.is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "{stem}.weight_scale_2 is non-finite ({w_scale2})"
            )));
        }
        return Ok(MuseEmbedTable::Nvfp4 {
            w_packed: upload_bytes(runtime, w_bytes)?,
            w_scale_fp8: upload_bytes(runtime, s_bytes)?,
            w_scale2,
        });
    }
    let (f16_vals, _) = inspector.read_tensor_as_f16(&format!("{stem}.weight"))?;
    Ok(MuseEmbedTable::Fp16(upload_f16(runtime, &f16_vals)?))
}

fn muse_layer_nvfp4_prefetch_names(lm_prefix: &str, layer_idx: usize) -> Vec<String> {
    let p = format!("{lm_prefix}layers.{layer_idx}");
    let mut names = Vec::with_capacity(24);
    for stem in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.gate_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        names.push(format!("{p}.{stem}.weight"));
        names.push(format!("{p}.{stem}.weight_scale"));
        names.push(format!("{p}.{stem}.weight_scale_2"));
    }
    names
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_muse_weights_from_safetensors(
    inspector: &RealCheckpointInspector,
    lm_prefix: &str,
    meta: &MuseRuntimeMeta,
    shard: &MuseTpShardLayout,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    load_prefetch_budget_gb: f32,
) -> Result<(
    MuseEmbedTable,
    DeviceBuffer,
    DeviceBuffer,
    MuseLinearWeight,
    Vec<MuseLayerWeights>,
)> {
    // Prefetch all language-model shards in parallel.
    let mut prefetch_names = Vec::with_capacity(meta.num_layers * 16 + 8);
    prefetch_names.push(format!("{lm_prefix}embed_tokens.weight"));
    prefetch_names.push(format!("{lm_prefix}norm.weight"));
    prefetch_names.push("lm_head.weight".to_string());
    for l in 0..meta.num_layers {
        let p = format!("{lm_prefix}layers.{l}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            prefetch_names.push(format!("{p}.{suffix}"));
        }
    }
    let _ = inspector.prefetch_shards_for_tensors(&prefetch_names);

    let embed_tokens = load_muse_embed_tokens(inspector, runtime, lm_prefix)?;

    // Invariant 7: Final norm is PLAIN RMSNorm (NEVER +1.0!).
    let final_norm_candidates = [
        format!("{lm_prefix}norm.weight"),
        "model.language_model.norm.weight".to_string(),
        "model.norm.weight".to_string(),
    ];
    let final_norm_name = final_norm_candidates
        .iter()
        .find(|n| inspector.has_tensor(n))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing final norm.weight (tried: {})",
                final_norm_candidates.join(", ")
            ))
        })?;
    let (final_norm_raw_f32, _) = inspector.read_tensor_as_f32(&final_norm_name)?;
    let final_norm_f16 = upload_f16(runtime, &f32_plain_to_f16(&final_norm_raw_f32))?;

    let lm_head_tp = load_muse_lm_head(inspector, runtime, aot, stream, lm_prefix, shard)?;

    // Layer 0 input_layernorm FP16 pre-offset `(1.0 + w)` for initial `rmsnorm_fp16(..., add_unit_offset=0)`.
    let (l0_in_f32, _) =
        inspector.read_tensor_as_f32(&format!("{lm_prefix}layers.0.input_layernorm.weight"))?;
    let layer0_input_norm_f16 = upload_f16(
        runtime,
        &if meta.use_gemma_layer_norm_offset {
            f32_add_unit_offset_to_f16(&l0_in_f32)
        } else {
            f32_plain_to_f16(&l0_in_f32)
        },
    )?;

    // Parallel CPU decode of all 52 layers' FP32 norm tensors.
    let norm_vecs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = (0..meta.num_layers)
        .into_par_iter()
        .map(|l| -> Result<_> {
            let p = format!("{lm_prefix}layers.{l}");
            let n_in = inspector
                .read_tensor_as_f32(&format!("{p}.input_layernorm.weight"))?
                .0;
            let n_post_attn = inspector
                .read_tensor_as_f32(&format!("{p}.post_attention_layernorm.weight"))?
                .0;
            let n_pre_ffn = inspector
                .read_tensor_as_f32(&format!("{p}.pre_feedforward_layernorm.weight"))?
                .0;
            let n_post_ffn = inspector
                .read_tensor_as_f32(&format!("{p}.post_feedforward_layernorm.weight"))?
                .0;
            Ok((n_in, n_post_attn, n_pre_ffn, n_post_ffn))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut layers = Vec::with_capacity(meta.num_layers);
    let mut swa_idx = 0usize;
    let mut global_idx = 0usize;
    let o_col_start = shard.rank * shard.q_dim_local;
    let o_col_end = o_col_start + shard.q_dim_local;
    let down_col_start = shard.inter_start;
    let down_col_end = down_col_start + shard.inter_local;

    // Contract C-502: overlap layer `l+1` raw NVFP4 disk reads under `StreamingLoadBudget`,
    // prepare all 4 projections of layer `l` in parallel with Rayon, and sync GPU ONCE per layer!
    let prefetch_budget = StreamingLoadBudget::shared_for_process(prefetch_budget_gb_to_bytes(
        load_prefetch_budget_gb,
    ));
    let raw_prefetch = if prefetch_budget.limit_bytes() > 0 {
        Some(BoundedLayerRawPrefetch::new(prefetch_budget, 2))
    } else {
        None
    };
    let submit_layer_pf = |layer_idx: usize| {
        raw_prefetch.as_ref().map(|pf| {
            let names = muse_layer_nvfp4_prefetch_names(lm_prefix, layer_idx);
            let reqs = inspector.resolve_prefetch_requests_present(&names);
            pf.submit_layer(reqs)
        })
    };
    let mut next_pf = if meta.num_layers > 0 {
        submit_layer_pf(0)
    } else {
        None
    };

    for (l, (n_in, n_post_attn, n_pre_ffn, n_post_ffn)) in norm_vecs.into_iter().enumerate() {
        let cur_pf: Option<PrefetchedLayerRaw> =
            next_pf.take().and_then(|h| h.take()).and_then(|r| r.ok());
        if l + 1 < meta.num_layers {
            next_pf = submit_layer_pf(l + 1);
        }
        let pf_ref = cur_pf.as_ref();

        let p = format!("{lm_prefix}layers.{l}");
        let is_global = meta.is_global_layer(l);
        let pool_idx = if is_global {
            let id = global_idx;
            global_idx += 1;
            id
        } else {
            let id = swa_idx;
            swa_idx += 1;
            id
        };

        let o_stem = format!("{p}.self_attn.o_proj");
        let down_stem = format!("{p}.mlp.down_proj");
        let ((qkv_res, o_res), (gu_res, down_res)) = rayon::join(
            || {
                rayon::join(
                    || prep_muse_fused_qkv_gate(inspector, &p, shard, pf_ref),
                    || {
                        prep_muse_col_sharded_nvfp4(
                            inspector,
                            &o_stem,
                            o_col_start,
                            o_col_end,
                            pf_ref,
                        )
                    },
                )
            },
            || {
                rayon::join(
                    || prep_muse_fused_gate_up(inspector, &p, shard, pf_ref),
                    || {
                        prep_muse_col_sharded_nvfp4(
                            inspector,
                            &down_stem,
                            down_col_start,
                            down_col_end,
                            pf_ref,
                        )
                    },
                )
            },
        );
        let (qkv_w, qkv_s, qkv_s2, qkv_n, qkv_k) = qkv_res?;
        let (o_w, o_s, o_s2, o_n, o_k) = o_res?;
        let (gu_w, gu_s, gu_s2, gu_n, gu_k) = gu_res?;
        let (dn_w, dn_s, dn_s2, dn_n, dn_k) = down_res?;
        drop(cur_pf);

        let mut repack_guard = DeferredSyncDrop::new(stream);
        let qkv_gate_proj = MuseLinearWeight::Nvfp4(repack_nvfp4_to_device_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &qkv_w,
            &qkv_s,
            qkv_s2,
            qkv_n,
            qkv_k,
        )?);
        let o_proj = MuseLinearWeight::Nvfp4(repack_nvfp4_to_device_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &o_w,
            &o_s,
            o_s2,
            o_n,
            o_k,
        )?);
        let gate_up_proj = MuseLinearWeight::Nvfp4(repack_nvfp4_to_device_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &gu_w,
            &gu_s,
            gu_s2,
            gu_n,
            gu_k,
        )?);
        let down_proj = MuseLinearWeight::Nvfp4(repack_nvfp4_to_device_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &dn_w,
            &dn_s,
            dn_s2,
            dn_n,
            dn_k,
        )?);
        let input_layernorm_f32 = upload_f32(runtime, &n_in)?;
        let post_attention_layernorm_f32 = upload_f32(runtime, &n_post_attn)?;
        let pre_feedforward_layernorm_f32 = upload_f32(runtime, &n_pre_ffn)?;
        let post_feedforward_layernorm_f32 = upload_f32(runtime, &n_post_ffn)?;
        repack_guard.sync_and_release()?;

        layers.push(MuseLayerWeights {
            layer_idx: l,
            is_global,
            pool_idx,
            input_layernorm_f32,
            post_attention_layernorm_f32,
            pre_feedforward_layernorm_f32,
            post_feedforward_layernorm_f32,
            qkv_gate_proj,
            o_proj,
            gate_up_proj,
            down_proj,
        });
    }
    drop(next_pf);
    drop(raw_prefetch);

    Ok((
        embed_tokens,
        layer0_input_norm_f16,
        final_norm_f16,
        lm_head_tp,
        layers,
    ))
}
