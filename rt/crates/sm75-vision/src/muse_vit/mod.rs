//! Muse-Glimmer-1.5 ViT-G/14 Vision Encoder (`MuseVisionTransformer`) implementing
//! `sm75_core::VisionEncoder` with ModelOpt `W4A16_NVFP4 + MXFP8` native packed weights and
//! `SM75_VISION=ephemeral|resident|0` lifecycle (default `ephemeral`: **0 GiB GPU VRAM idle**).
//!
//! Strictly aligned pixel-for-pixel and layer-for-layer with `fastllm_muse_glimmer_vision.cpp`,
//! `config.json`, `processor_config.json`, and `nvfp4_qat_spec.json`:
//! - 50 layers (`3:1 window_attention / full_attention` for L0..L47, L48=`window`, L49=`full`)
//! - `hidden_size = 1536`, `intermediate_size = 8960` (GELU), `num_heads = 16`, `head_dim = 96`
//! - `layer_norm_eps = 1e-5`, `pos_emb_height = pos_emb_width = 32`, `rope_theta = 10000.0`
//! - `32x32` window packing; 2D RoPE uses 1-indexed `(x = c + 1, y = r + 1)` with NeoX half-split
//! - `use_ij_pos_encoding`: transposed spatial grid, half-pixel bilinear interpolation, zero pad
//! - `2x2` channel-first fold `[n/4, 6144]` -> `vision_adapter.fc1` (`6144->4096`) -> GELU
//!   -> `vision_adapter.fc2` (`4096->4096`) -> GELU -> `vision_projection` (`4096->6656`)
//! - NEVER dispatches `flashinfer_aot_dispatch` (which restricts `head_dim` to `{64,72,128,256}`).

use crate::decode::{compute_decoded_image_hash, validate_image_count, MAX_VISION_IMAGES};
use crate::embed_cache::{CachedVisionOutput, VisionEmbedCache, VisionEmbedKey};
use crate::mrope::build_vision_only_mrope_3d_positions;
use crate::preprocess::{
    preprocess_muse_image, PreprocessedImage, MUSE_MAX_IMAGE_TOKENS, MUSE_MERGE_SIZE,
    MUSE_PATCH_SIZE, MUSE_TEMPORAL_PATCH_SIZE,
};
use crate::vit::{f16_to_f32, f32_to_f16, gelu_exact_f32, VIT_ACT_GELU_EXACT, VIT_ACT_IDENTITY};
use sha2::{Digest, Sha256};
use sm75_aot_sys::{Sm75AotLibrary, Sm75Stream};
use sm75_core::{DecodedImage, Result, Sm75Error, VisionBatch, VisionEncoder};
use sm75_cuda::{CublasHandle, CudaBackend, CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Maximum worker threads used for zero-dependency `std::thread::scope` dequant/attention.
pub(super) const MUSE_MAX_DEQUANT_THREADS: usize = 14;
/// Minimum tensor element count before spawning parallel dequantization threads.
pub(super) const MUSE_PARALLEL_MIN_ELEMS: usize = 65_536;
/// Minimum patch count before spawning parallel per-head attention threads.
pub(super) const MUSE_ATTN_PARALLEL_MIN_PATCHES: usize = 64;

#[inline]
pub(super) fn muse_num_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, MUSE_MAX_DEQUANT_THREADS)
}

#[inline]
pub(super) fn fp8_e4m3fn_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = fp8_e4m3fn_to_f32(i as u8);
        }
        table
    })
}

/// Muse-Glimmer-1.5 ViT-G/14 layer count.
pub const MUSE_VISION_NUM_LAYERS: usize = 50;
/// Muse-Glimmer-1.5 ViT hidden width.
pub const MUSE_VISION_HIDDEN_SIZE: usize = 1536;
/// Muse-Glimmer-1.5 ViT MLP intermediate width.
pub const MUSE_VISION_INTERMEDIATE_SIZE: usize = 8960;
/// Muse-Glimmer-1.5 ViT attention head count (`head_dim = 1536 / 16 = 96`).
pub const MUSE_VISION_NUM_HEADS: usize = 16;
/// Muse-Glimmer-1.5 ViT attention head dimension (`96`; NOT in flashinfer `{64,72,128,256}`).
pub const MUSE_VISION_HEAD_DIM: usize = 96;
/// Muse-Glimmer-1.5 LayerNorm epsilon (`1e-5`).
pub const MUSE_VISION_NORM_EPS: f32 = 1e-5;
/// Muse-Glimmer-1.5 learned positional table grid side (`32x32 = 1024`).
pub const MUSE_VISION_POS_EMB_SIDE: usize = 32;
/// Muse-Glimmer-1.5 2D RoPE base frequency (`10000.0`).
pub const MUSE_VISION_ROPE_THETA: f64 = 10_000.0;
/// Muse-Glimmer-1.5 vision adapter input width (`4 * 1536 = 6144`).
pub const MUSE_VISION_ADAPTER_IN_DIM: usize = 4 * MUSE_VISION_HIDDEN_SIZE;
/// Muse-Glimmer-1.5 vision adapter hidden width (`4096`).
pub const MUSE_VISION_ADAPTER_HIDDEN_SIZE: usize = 4096;
/// Muse-Glimmer-1.5 final vision projection output width (`text_config.hidden_size = 6656`).
pub const MUSE_VISION_OUT_HIDDEN_SIZE: usize = 6656;
/// Muse-Glimmer-1.5 `<image>` placeholder token ID.
pub const MUSE_IMAGE_TOKEN_ID: u32 = 200_092;
/// Muse-Glimmer-1.5 `<video>` placeholder token ID.
pub const MUSE_VIDEO_TOKEN_ID: u32 = 200_091;
/// Safety margin added to estimated ephemeral ViT GPU VRAM (cuBLAS workspace + CUDA stream).
pub const MUSE_EPHEMERAL_SAFETY_MARGIN_BYTES: usize = 128 * 1024 * 1024;
/// Patch chunk size for feed-forward layers (matches `fastllm_muse_glimmer_vision.cpp`).
pub(super) const MUSE_MLP_CHUNK_PATCHES: usize = 1024;

/// Compute the required free VRAM (exact transient `DeviceBuffer` peak + 128 MiB safety margin)
/// for running `encode_frame_ephemeral_gpu` on a single image with `num_patches` patches.
pub fn estimate_muse_ephemeral_vram_bytes(cfg: &MuseVisionConfig, num_patches: usize) -> usize {
    let width = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let pw = cfg.patch_width();
    let merged_dim = cfg.merged_dim();
    let ah = cfg.adapter_hidden_size;
    let out_h = cfg.out_hidden_size;
    let max_chunk = num_patches.min(MUSE_MLP_CHUNK_PATCHES);
    let max_w_elems = (width * pw)
        .max(width * width)
        .max(inter * width)
        .max(ah * merged_dim)
        .max(ah * ah)
        .max(out_h * ah);
    let max_bias_elems = width.max(inter);

    let weight_bytes = max_w_elems.saturating_mul(2);
    let bias_ln_bytes = max_bias_elems
        .saturating_add(width)
        .saturating_add(width)
        .saturating_add(width)
        .saturating_mul(2);
    let act_bytes = num_patches
        .saturating_mul(width)
        .saturating_mul(3)
        .saturating_mul(2);
    let mid_bytes = max_chunk.saturating_mul(inter).saturating_mul(2);
    let fc2_extra_bytes = if num_patches > MUSE_MLP_CHUNK_PATCHES {
        width.saturating_mul(inter).saturating_mul(2)
    } else {
        0
    };
    let patch_bytes = num_patches.saturating_mul(pw).saturating_mul(2);
    // Adapter phase allocates only after dropping encoder activations; take the larger phase.
    let merge_side = cfg.merge_size.max(1);
    let num_tokens = num_patches / (merge_side * merge_side);
    let adapter_act_bytes = num_tokens
        .saturating_mul(merged_dim.saturating_add(ah.saturating_mul(2)))
        .saturating_mul(2)
        .max(
            num_tokens
                .saturating_mul(ah.saturating_add(out_h))
                .saturating_mul(2),
        );
    let encoder_peak = bias_ln_bytes
        .saturating_add(act_bytes)
        .saturating_add(mid_bytes)
        .saturating_add(fc2_extra_bytes)
        .saturating_add(patch_bytes);

    weight_bytes
        .saturating_add(encoder_peak.max(adapter_act_bytes))
        .saturating_add(MUSE_EPHEMERAL_SAFETY_MARGIN_BYTES)
}

#[inline]
pub(super) fn is_cuda_oom(err: &Sm75Error) -> bool {
    match err {
        Sm75Error::Cuda { code, msg } => {
            *code == 2 || msg.to_ascii_lowercase().contains("out of memory") || msg.contains("OOM")
        }
        _ => false,
    }
}


mod encode;
mod ops_cpu;
mod quant;
mod weights;

pub use ops_cpu::*;
pub use quant::*;
pub use weights::*;
use encode::*;

/// Vision encoder memory lifecycle controlled by `SM75_VISION=ephemeral|resident|0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MuseVisionMode {
    /// Packed quantized weights reside strictly in Host RAM; idle GPU VRAM is **0 bytes**.
    /// Transient GPU buffers are allocated only while encoding an image request and freed on exit.
    #[default]
    Ephemeral,
    /// Dequantized FP16 weights stay resident on the target CUDA device for lowest image latency.
    Resident,
    /// Vision encoding is disabled (`SM75_VISION=0|off|false|no|disabled`).
    Disabled,
}

impl MuseVisionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ephemeral => "ephemeral",
            Self::Resident => "resident",
            Self::Disabled => "disabled",
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

/// Pure helper parsing `SM75_VISION` (`ephemeral` default, `resident`, `0|off|false|no|disabled`).
pub fn parse_muse_vision_mode(raw: Option<&str>) -> MuseVisionMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no" | "disabled") => MuseVisionMode::Disabled,
        Some("resident") => MuseVisionMode::Resident,
        Some("ephemeral" | "auto" | "1" | "true" | "on" | "") | None => MuseVisionMode::Ephemeral,
        Some(_) => MuseVisionMode::Ephemeral,
    }
}

/// Read `SM75_VISION` from the process environment (defaults to `MuseVisionMode::Ephemeral`).
pub fn parse_muse_vision_mode_env() -> MuseVisionMode {
    parse_muse_vision_mode(std::env::var("SM75_VISION").ok().as_deref())
}



struct MuseResidentLayerGpu {
    norm1_weight: DeviceBuffer,
    norm1_bias: DeviceBuffer,
    q_proj: DeviceBuffer,
    q_bias: Option<DeviceBuffer>,
    k_proj: DeviceBuffer,
    k_bias: Option<DeviceBuffer>,
    v_proj: DeviceBuffer,
    v_bias: Option<DeviceBuffer>,
    o_proj: DeviceBuffer,
    o_bias: Option<DeviceBuffer>,
    norm2_weight: DeviceBuffer,
    norm2_bias: DeviceBuffer,
    mlp_fc1: DeviceBuffer,
    mlp_fc1_bias: Option<DeviceBuffer>,
    mlp_fc2: DeviceBuffer,
    mlp_fc2_bias: Option<DeviceBuffer>,
}

struct MuseResidentGpuWeights {
    patch_embed: DeviceBuffer,
    ln_pre_weight: DeviceBuffer,
    ln_pre_bias: DeviceBuffer,
    ln_post_weight: DeviceBuffer,
    ln_post_bias: DeviceBuffer,
    layers: Vec<MuseResidentLayerGpu>,
    adapter_fc1: DeviceBuffer,
    adapter_fc2: DeviceBuffer,
    vision_projection: DeviceBuffer,
    total_bytes: usize,
}

struct MuseGpuContext {
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    device_id: i32,
    /// Populated ONLY when `mode == MuseVisionMode::Resident`.
    resident_weights: Option<MuseResidentGpuWeights>,
}

/// RAII guard ensuring transient ephemeral GPU byte counters always drop back to `0` on scope exit.
struct EphemeralScopeGuard<'a> {
    active: &'a AtomicUsize,
}

impl Drop for EphemeralScopeGuard<'_> {
    fn drop(&mut self) {
        self.active.store(0, Ordering::Release);
    }
}

/// Reusable host staging buffer (`cudaHostAlloc` pinned DMA on RealCuda, fallback heap `Vec`).
enum EphemeralHostStage {
    Pinned(PinnedBuffer),
    Heap(Vec<u16>),
}

impl EphemeralHostStage {
    fn new(runtime: &Arc<CudaRuntime>, max_elems: usize) -> Self {
        let bytes = max_elems.saturating_mul(2);
        if bytes > 0 {
            if let Ok(pb) = runtime.alloc_pinned(bytes) {
                if (pb.as_ptr() as usize) % std::mem::align_of::<u16>() == 0 {
                    return Self::Pinned(pb);
                }
            }
        }
        Self::Heap(vec![0u16; max_elems])
    }

    #[inline]
    fn as_mut_u16(&mut self, elems: usize) -> &mut [u16] {
        match self {
            Self::Pinned(pb) => {
                let raw = pb.as_mut_slice();
                debug_assert!(elems * 2 <= raw.len());
                // SAFETY: Alignment >= 2 checked in `new`, and caller bounds `elems <= max_elems`.
                unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u16>(), elems) }
            }
            Self::Heap(v) => &mut v[..elems],
        }
    }

    #[inline]
    fn as_bytes(&self, elems: usize) -> &[u8] {
        match self {
            Self::Pinned(pb) => &pb.as_slice()[..elems * 2],
            Self::Heap(v) => u16_as_bytes(&v[..elems]),
        }
    }
}

/// Tracks transient `DeviceBuffer` bytes allocated during one ephemeral GPU forward call.
struct EphemeralBuffer {
    buf: DeviceBuffer,
    active: *const AtomicUsize,
    bytes: usize,
}

impl EphemeralBuffer {
    fn alloc_uninit(
        runtime: &Arc<CudaRuntime>,
        bytes: usize,
        active: &AtomicUsize,
        peak: &AtomicUsize,
    ) -> Result<Self> {
        let buf = runtime.alloc_device(bytes)?;
        let actual = buf.len();
        let now = active.fetch_add(actual, Ordering::AcqRel) + actual;
        peak.fetch_max(now, Ordering::Relaxed);
        Ok(Self {
            buf,
            active: active as *const AtomicUsize,
            bytes: actual,
        })
    }
}

impl Drop for EphemeralBuffer {
    fn drop(&mut self) {
        // SAFETY: `active` points to `MuseVisionTransformer::ephemeral_active_gpu_bytes`,
        // which strictly outlives every local `EphemeralBuffer` created inside `encode_images`.
        unsafe {
            let _ = (*self.active).fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(self.bytes))
            });
        }
    }
}

/// strictly in Host RAM and **0 bytes** of GPU VRAM are held while idle.
pub struct MuseVisionTransformer {
    config: MuseVisionConfig,
    mode: MuseVisionMode,
    max_images_per_prompt: u32,
    host_weights: Option<Arc<MuseVisionHostWeights>>,
    gpu_ctx: Option<MuseGpuContext>,
    embed_cache: Option<Arc<VisionEmbedCache>>,
    model_tag: Option<String>,
    weights_fingerprint: Option<[u8; 32]>,
    resident_gpu_bytes: AtomicUsize,
    ephemeral_active_gpu_bytes: AtomicUsize,
    ephemeral_peak_gpu_bytes: AtomicUsize,
}

impl std::fmt::Debug for MuseVisionTransformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuseVisionTransformer")
            .field("mode", &self.mode)
            .field("num_layers", &self.config.num_layers)
            .field("hidden_size", &self.config.hidden_size)
            .field("out_hidden_size", &self.config.out_hidden_size)
            .field("has_host_weights", &self.host_weights.is_some())
            .field("cache_attached", &self.embed_cache.is_some())
            .field("resident_gpu_bytes", &self.resident_gpu_bytes())
            .field("ephemeral_active_gpu_bytes", &self.ephemeral_active_gpu_bytes())
            .finish()
    }
}

impl MuseVisionTransformer {
    /// Construct a new `MuseVisionTransformer` (`SM75_VISION` mode defaults to `Ephemeral`).
    pub fn new(config: MuseVisionConfig, mode: MuseVisionMode) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            mode,
            max_images_per_prompt: MAX_VISION_IMAGES,
            host_weights: None,
            gpu_ctx: None,
            embed_cache: None,
            model_tag: None,
            weights_fingerprint: None,
            resident_gpu_bytes: AtomicUsize::new(0),
            ephemeral_active_gpu_bytes: AtomicUsize::new(0),
            ephemeral_peak_gpu_bytes: AtomicUsize::new(0),
        })
    }

    /// Construct with default `Muse-Glimmer-1.5-30B-NVFP4` 50-layer ViT-G/14 configuration.
    pub fn muse_glimmer_default(mode: MuseVisionMode) -> Result<Self> {
        Self::new(MuseVisionConfig::muse_glimmer_1_5_default(), mode)
    }

    /// Construct from HuggingFace `config.json` contents.
    pub fn from_config_json(config_json: &str, mode: MuseVisionMode) -> Result<Self> {
        Self::new(MuseVisionConfig::from_config_json(config_json)?, mode)
    }

    /// Override maximum images per prompt (`1..=MAX_VISION_IMAGES`, i.e. `1..=128`).
    pub fn with_max_images(mut self, max_images: u32) -> Result<Self> {
        if max_images == 0 || max_images > MAX_VISION_IMAGES {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_images_per_prompt={max_images} must be in [1, {MAX_VISION_IMAGES}]"
            )));
        }
        self.max_images_per_prompt = max_images;
        Ok(self)
    }

    /// Attach a content-hashed `VisionEmbedCache` so `encode_images` skips ViT execution on hits.
    pub fn with_embed_cache(mut self, cache: Arc<VisionEmbedCache>) -> Self {
        self.embed_cache = Some(cache);
        self
    }

    /// Override the model/checkpoint identity tag included in Muse `VisionEmbedKey`.
    pub fn with_model_tag(mut self, tag: impl Into<String>) -> Self {
        self.model_tag = Some(tag.into());
        self
    }

    /// Attach packed host weights (`W4A16_NVFP4 + MXFP8 + BF16/FP32`).
    ///
    /// - `Ephemeral`: keeps weights strictly in Host RAM (**0 bytes GPU VRAM**).
    /// - `Resident`: uploads dequantized FP16 weights to GPU immediately if a runtime is attached.
    /// - `Disabled`: validates and skips GPU upload.
    pub fn with_host_weights(mut self, weights: Arc<MuseVisionHostWeights>) -> Result<Self> {
        weights.validate(&self.config)?;
        self.weights_fingerprint = Some(compute_muse_weights_fingerprint(&weights));
        self.host_weights = Some(weights);
        self.maybe_upload_resident_weights()?;
        Ok(self)
    }

    /// Attach an optional CUDA runtime / AOT library bound to `device_id`.
    ///
    /// - `Ephemeral`: stores the handle only (**0 bytes GPU VRAM allocated**!).
    /// - `Resident`: immediately uploads host weights (if attached) to `device_id`.
    /// - `Disabled`: no GPU allocation occurs.
    pub fn with_gpu_runtime(
        mut self,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        device_id: i32,
    ) -> Result<Self> {
        if matches!(self.mode, MuseVisionMode::Disabled) {
            return Ok(self);
        }
        self.gpu_ctx = Some(MuseGpuContext {
            runtime,
            aot,
            device_id,
            resident_weights: None,
        });
        self.resident_gpu_bytes.store(0, Ordering::Release);
        self.maybe_upload_resident_weights()?;
        Ok(self)
    }

    fn maybe_upload_resident_weights(&mut self) -> Result<()> {
        if !matches!(self.mode, MuseVisionMode::Resident) {
            self.resident_gpu_bytes.store(0, Ordering::Release);
            if let Some(ctx) = self.gpu_ctx.as_mut() {
                ctx.resident_weights = None;
            }
            return Ok(());
        }
        let (Some(weights), Some(ctx)) = (self.host_weights.as_ref(), self.gpu_ctx.as_mut()) else {
            return Ok(());
        };
        let uploaded = upload_muse_resident_weights(&ctx.runtime, ctx.device_id, weights)?;
        self.resident_gpu_bytes
            .store(uploaded.total_bytes, Ordering::Release);
        ctx.resident_weights = Some(uploaded);
        Ok(())
    }

    #[inline]
    pub fn mode(&self) -> MuseVisionMode {
        self.mode
    }

    #[inline]
    pub fn config(&self) -> &MuseVisionConfig {
        &self.config
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.mode.is_enabled()
    }

    #[inline]
    pub fn has_host_weights(&self) -> bool {
        self.host_weights.is_some()
    }

    #[inline]
    pub fn embed_cache(&self) -> Option<&Arc<VisionEmbedCache>> {
        self.embed_cache.as_ref()
    }

    /// Canonical Muse-Glimmer model/weight identity tag used in `VisionEmbedKey`.
    pub fn model_tag(&self) -> String {
        if let Some(ref tag) = self.model_tag {
            return tag.clone();
        }
        compute_muse_model_tag(&self.config, self.weights_fingerprint)
    }

    /// Packed host RAM bytes occupied by vision weights.
    #[inline]
    pub fn host_weight_bytes(&self) -> usize {
        self.host_weights.as_ref().map_or(0, |w| w.host_bytes())
    }

    /// Persistent GPU VRAM bytes held by this encoder (strictly `0` in `Ephemeral` and `Disabled`).
    #[inline]
    pub fn resident_gpu_bytes(&self) -> usize {
        self.resident_gpu_bytes.load(Ordering::Acquire)
    }

    /// Live transient GPU VRAM bytes currently allocated during an in-flight `Ephemeral` encode
    /// (strictly `0` whenever idle).
    #[inline]
    pub fn ephemeral_active_gpu_bytes(&self) -> usize {
        self.ephemeral_active_gpu_bytes.load(Ordering::Acquire)
    }

    /// Peak transient GPU VRAM bytes observed across `Ephemeral` encode calls.
    #[inline]
    pub fn ephemeral_peak_gpu_bytes(&self) -> usize {
        self.ephemeral_peak_gpu_bytes.load(Ordering::Acquire)
    }

    /// Release any resident GPU weight buffers, dropping `resident_gpu_bytes()` back to `0`.
    pub fn release_gpu_weights(&mut self) {
        if let Some(ctx) = self.gpu_ctx.as_mut() {
            ctx.resident_weights = None;
        }
        self.resident_gpu_bytes.store(0, Ordering::Release);
    }
}


impl VisionEncoder for MuseVisionTransformer {
    fn max_images_per_prompt(&self) -> u32 {
        self.max_images_per_prompt
    }

    fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        if let Some(ref cache) = self.embed_cache {
            return self.encode_images_with_cache(images, cache);
        }
        self.encode_images_uncached(images)
    }
}

#[cfg(test)]
mod tests;
