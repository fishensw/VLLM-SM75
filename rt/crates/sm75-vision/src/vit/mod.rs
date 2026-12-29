//! Qwen4 / Qwen3.8 Vision Transformer (`Qwen3VisionTransformer`) implementing
//! `sm75_core::VisionEncoder` for up to `MAX_VISION_IMAGES` (128) images per prompt.
//!
//! Pipeline:
//!   `smart_resize` + `CatmullRom` bicubic + Qwen `[0.5, 0.5, 0.5]` norm + spatial-merge patchify
//!   -> Conv3d patch embed (`model.visual.patch_embed.proj.{weight,bias}`)
//!   -> `sm75_vit_pos_embed_bilinear_fp16` (`model.visual.pos_embed.weight`, 48x48 = 2304 grid)
//!   -> 27 ViT blocks (exact `LayerNorm` + QKV w/ bias + `sm75_vit_rope_2d_fp16`
//!      + `sm75_flash_attn_forward(SM75_ATTN_BIDIR_VARLEN_VIT)` per-frame `cu_seqlens`
//!      + proj w/ bias + residual + exact `LayerNorm` + MLP `linear_fc1` w/ bias
//!      + `gelu_pytorch_tanh` + `linear_fc2` w/ bias + residual,
//!      optionally tapping `deepstack_visual_indexes` via `use_postshuffle_norm=true` mergers)
//!   -> `VisionPatchMerger` (`use_postshuffle_norm=false`: `LayerNorm(1152)` -> 2x2 reshape `4608`
//!      -> `linear_fc1` w/ bias -> exact `GELU` -> `linear_fc2` w/ bias -> `out_hidden_size`)
//!   -> `VisionBatch` (`num_images`, `tokens_per_image`, `grid_thw`, `patch_embeds_f16`,
//!      `deepstack_embeds`, `mrope_pos_ids`, `mm_block_hashes`).
//!
//! Supports:
//!   1. Real SM75 GPU execution (`with_gpu_backend` + `CudaBackend::RealCuda` + `StaticArena`),
//!      with automatic image-level micro-batch streaming when high-resolution multi-image prompts
//!      exceed arena capacity (O(1) host-RAM preprocessed patch residency);
//!   2. Real-weight exact FP16 CPU reference execution (`with_host_weights`) for bit-exact parity
//!      testing without a GPU;
//!   3. Deterministic lightweight CPU/mock fallback when no weights are attached.

use crate::decode::{
    compute_decoded_image_hash, decode_image_sources, validate_image_count, MAX_VISION_IMAGES,
};
use crate::embed_cache::{
    compute_qwen_geom_digest, compute_qwen_video_geom_digest, CachedVisionOutput, VisionCacheStats,
    VisionEmbedCache, VisionEmbedKey,
};
use crate::mrope::{
    apply_vit_rope_2d_f32, build_mrope_3d_positions, build_mrope_3d_positions_with_delta,
    build_mrope_3d_positions_with_delta_multi, build_vision_only_mrope_3d_positions,
    build_vit_rope_2d_cos_sin, compute_mrope_position_delta, DEFAULT_VIT_ROPE_THETA,
};
use crate::muse_vit::MuseVisionMode;
use crate::preprocess::{
    compute_video_pair_hash, plan_video_frames, preprocess_image, preprocess_video_pair,
    PreprocessConfig, PreprocessedImage, VideoPreprocessConfig,
};
use crate::video_decode::validate_video_count;
use sha2::{Digest, Sha256};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75QsaKvFormat, Sm75Stream,
};
use sm75_core::config::MAX_CONFIG_VIDEOS_PER_PROMPT;
use sm75_core::step::MediaInput;
use sm75_core::{
    DecodedImage, Result, Sm75Error, VisionBatch, VisionEncoder, VisionGeometry,
};
use sm75_cuda::{
    align_up, ArenaSlice, CublasHandle, CudaBackend, CudaRuntime, CudaStream, DeviceBuffer,
    StaticArena, ARENA_ALIGNMENT,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Default learned 2D positional embedding table grid size (`48 x 48 = 2304` positions).
pub const DEFAULT_POS_TABLE_GRID: u32 = 48;
/// Default LayerNorm epsilon for Qwen4 / Qwen3.8 ViT blocks (`nn.LayerNorm(eps=1e-6)`).
pub const DEFAULT_VIT_NORM_EPS: f32 = 1e-6;
/// Pre-allocated GPU StaticArena size for Vision ViT activations (128 MiB).
pub const DEFAULT_VIT_ARENA_BYTES: usize = 128 * 1024 * 1024;
/// Automatically expanded ephemeral GPU StaticArena size (192 MiB) for high-width
/// 3-tap DeepStack geometries (`deepstack_visual_indexes.len() >= 3 && out_hidden_size >= 4096`),
/// preventing overflow on 1024x1024 Qwen3.8 DeepStack encodes.
pub const DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES: usize = 192 * 1024 * 1024;

/// Compute the effective ViT `StaticArena` byte capacity for `geom`.
///
/// Keeps `DEFAULT_VIT_ARENA_BYTES` (128 MiB) for standard geometries and automatically bumps
/// to `DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES` (192 MiB) when
/// `deepstack_visual_indexes.len() >= 3 && out_hidden_size >= 4096`.
#[inline]
pub fn effective_vit_arena_bytes(geom: &VisionGeometry, requested_arena_bytes: usize) -> usize {
    let base = requested_arena_bytes.max(1024 * 1024);
    if geom.deepstack_visual_indexes.len() >= 3 && geom.out_hidden_size >= 4096 {
        base.max(DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES)
    } else {
        base
    }
}
/// Activation mode for `sm75_vit_bias_act_fp16`: identity (bias add only).
pub const VIT_ACT_IDENTITY: i32 = 0;
/// Activation mode for `sm75_vit_bias_act_fp16`: `gelu_pytorch_tanh` (ViT block MLP).
pub const VIT_ACT_GELU_TANH: i32 = 1;
/// Activation mode for `sm75_vit_bias_act_fp16`: exact `nn.GELU()` / `erf` (`VisionPatchMerger`).
pub const VIT_ACT_GELU_EXACT: i32 = 2;
/// Patch threshold for full O(N^2) attention in CPU mock mode; larger images use O(N) global mix.
pub(super) const CPU_MOCK_EXACT_ATTN_MAX_PATCHES: usize = 32;
/// Fixed FlashAttention workspace size allocated inside `StaticArena` (64 KiB).
pub(super) const VIT_FLASH_ATTN_WS_BYTES: usize = 64 * 1024;
/// Safety margin reserved when checking free VRAM before ephemeral Qwen4 ViT upload (64 MiB).
pub(super) const EPHEMERAL_VRAM_SAFETY_MARGIN_BYTES: usize = 64 * 1024 * 1024;
/// Threshold below which `compute_fast_weights_fingerprint` hashes 100% of every weight byte.
pub(super) const FULL_FINGERPRINT_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Vision encoder GPU VRAM residency lifecycle controlled by `SM75_VISION=ephemeral|resident|0`.
///
/// Defaults to `Ephemeral` (**0 GiB GPU VRAM idle**), matching Muse-Glimmer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VisionResidencyMode {
    /// Keep Qwen4 ViT weights in host RAM (`0` idle GPU VRAM). On cache-miss media requests,
    /// upload to Rank-0 GPU inside an RAII scope, execute ViT + DeepStack, store in
    /// `VisionEmbedCache`, and immediately drop GPU allocations (`active_ephemeral_bytes() == 0`).
    #[default]
    Ephemeral,
    /// Retain eager Rank-0 GPU weights and `StaticArena` for lowest uncached image latency.
    Resident,
    /// Vision encoding is disabled (`SM75_VISION=0|off|false|no|disabled`).
    Disabled,
}

impl VisionResidencyMode {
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

    pub fn from_muse_mode(mode: MuseVisionMode) -> Self {
        match mode {
            MuseVisionMode::Ephemeral => Self::Ephemeral,
            MuseVisionMode::Resident => Self::Resident,
            MuseVisionMode::Disabled => Self::Disabled,
        }
    }

    pub fn to_muse_mode(self) -> MuseVisionMode {
        match self {
            Self::Ephemeral => MuseVisionMode::Ephemeral,
            Self::Resident => MuseVisionMode::Resident,
            Self::Disabled => MuseVisionMode::Disabled,
        }
    }
}

/// Pure helper parsing `SM75_VISION` (`ephemeral` default, `resident`, `0|off|false|no|disabled`).
pub fn parse_vision_residency_mode(raw: Option<&str>) -> VisionResidencyMode {
    VisionResidencyMode::from_muse_mode(crate::muse_vit::parse_muse_vision_mode(raw))
}

/// Read `SM75_VISION` from the process environment (defaults to `VisionResidencyMode::Ephemeral`).
pub fn parse_vision_residency_mode_env() -> VisionResidencyMode {
    parse_vision_residency_mode(std::env::var("SM75_VISION").ok().as_deref())
}

/// RAII guard tracking transient ephemeral GPU VRAM bytes.
///
/// Guarantees tracked bytes are subtracted from `active` on normal return, `?` error exit, or
/// panic unwind so `active_ephemeral_bytes() == 0` whenever idle.
pub struct EphemeralScopeGuard<'a> {
    active: &'a AtomicUsize,
    peak: Option<&'a AtomicUsize>,
    tracked: usize,
}

impl<'a> EphemeralScopeGuard<'a> {
    pub fn enter(active: &'a AtomicUsize, peak: Option<&'a AtomicUsize>, bytes: usize) -> Self {
        if bytes > 0 {
            let now = active.fetch_add(bytes, Ordering::AcqRel).saturating_add(bytes);
            if let Some(p) = peak {
                p.fetch_max(now, Ordering::Relaxed);
            }
        }
        Self {
            active,
            peak,
            tracked: bytes,
        }
    }

    /// Adjust the tracked byte count in place (e.g. from estimated size to exact allocated bytes).
    pub fn set_bytes(&mut self, new_bytes: usize) {
        if new_bytes == self.tracked {
            return;
        }
        if new_bytes > self.tracked {
            let delta = new_bytes - self.tracked;
            let now = self.active.fetch_add(delta, Ordering::AcqRel).saturating_add(delta);
            if let Some(p) = self.peak {
                p.fetch_max(now, Ordering::Relaxed);
            }
        } else {
            let delta = self.tracked - new_bytes;
            let _ = self.active.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(delta))
            });
        }
        self.tracked = new_bytes;
    }

    #[inline]
    pub fn tracked_bytes(&self) -> usize {
        self.tracked
    }
}

impl Drop for EphemeralScopeGuard<'_> {
    fn drop(&mut self) {
        if self.tracked > 0 {
            let delta = self.tracked;
            self.tracked = 0;
            let _ = self.active.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(delta))
            });
        }
    }
}

mod encode;
mod ops_cpu;
mod weights;

pub use ops_cpu::*;
pub use weights::*;
use encode::*;

struct QwenEphemeralGpuCtx {
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    device_id: i32,
    arena_bytes: usize,
    /// Serializes transient GPU uploads so concurrent cache misses never double-allocate VRAM.
    upload_lock: Mutex<()>,
}

struct VisionGpuBackend {
    device_id: i32,
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    stream: CudaStream,
    cublas: Mutex<CublasHandle>,
    arena: Mutex<StaticArena>,
    weights: VisionGpuWeights,
}

/// Pure-Rust + SM75-AOT Qwen4 / Qwen3.8 Vision Transformer supporting up to `MAX_VISION_IMAGES`
/// (128) images per prompt, `SM75_VISION=ephemeral|resident|0` residency lifecycle, and
/// `VisionEmbedCache` reuse with O(1) host-RAM micro-batch streaming.
pub struct Qwen3VisionTransformer {
    geometry: VisionGeometry,
    preprocess: PreprocessConfig,
    video_preprocess: VideoPreprocessConfig,
    max_images_per_prompt: u32,
    pos_table_grid_h: u32,
    pos_table_grid_w: u32,
    rope_theta: f64,
    norm_eps: f32,
    residency_mode: VisionResidencyMode,
    gpu: Mutex<Option<VisionGpuBackend>>,
    gpu_resident_real_cuda: AtomicBool,
    ephemeral_ctx: Option<QwenEphemeralGpuCtx>,
    host_weights: Option<Arc<VisionHostWeights>>,
    embed_cache: Option<Arc<VisionEmbedCache>>,
    model_tag: Option<String>,
    weights_fingerprint: Option<[u8; 32]>,
    resident_gpu_bytes: AtomicUsize,
    ephemeral_active_bytes: AtomicUsize,
    ephemeral_peak_bytes: AtomicUsize,
}

impl std::fmt::Debug for Qwen3VisionTransformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3VisionTransformer")
            .field("geometry", &self.geometry)
            .field("preprocess", &self.preprocess)
            .field("max_images_per_prompt", &self.max_images_per_prompt)
            .field("pos_table_grid", &(self.pos_table_grid_h, self.pos_table_grid_w))
            .field("residency_mode", &self.residency_mode)
            .field("gpu_enabled", &self.is_gpu_enabled())
            .field("host_weights_loaded", &self.host_weights.is_some())
            .field("resident_gpu_bytes", &self.resident_gpu_bytes())
            .field("active_ephemeral_bytes", &self.active_ephemeral_bytes())
            .field("cache_attached", &self.embed_cache.is_some())
            .finish()
    }
}

impl Qwen3VisionTransformer {
    /// Create a new `Qwen3VisionTransformer` for the given `VisionGeometry`.
    /// Defaults to deterministic CPU/mock execution until `with_gpu_backend` or `with_host_weights` is attached.
    pub fn new(geometry: VisionGeometry) -> Result<Self> {
        if geometry.depth == 0 {
            return Err(Sm75Error::InvalidConfig(
                "VisionGeometry.depth must be > 0".to_string(),
            ));
        }
        if geometry.hidden_size == 0
            || geometry.num_heads == 0
            || geometry.hidden_size % geometry.num_heads != 0
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGeometry hidden_size={} must be positive and divisible by num_heads={}",
                geometry.hidden_size, geometry.num_heads
            )));
        }
        let head_dim = geometry.head_dim();
        if head_dim == 0 || head_dim % 4 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGeometry head_dim={head_dim} must be > 0 and divisible by 4 for 2D RoPE"
            )));
        }
        if geometry.patch_size == 0
            || geometry.spatial_merge_size == 0
            || geometry.temporal_patch_size == 0
            || geometry.out_hidden_size == 0
            || geometry.intermediate_size == 0
        {
            return Err(Sm75Error::InvalidConfig(
                "VisionGeometry patch/merge/temporal/output/intermediate sizes must be > 0"
                    .to_string(),
            ));
        }
        for (i, &idx) in geometry.deepstack_visual_indexes.iter().enumerate() {
            if idx >= geometry.depth {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionGeometry.deepstack_visual_indexes contains {idx} >= depth {}",
                    geometry.depth
                )));
            }
            if geometry.deepstack_visual_indexes[..i].contains(&idx) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionGeometry.deepstack_visual_indexes contains duplicate layer {idx}"
                )));
            }
        }
        let preprocess = PreprocessConfig::from_geometry(&geometry);
        let video_preprocess = VideoPreprocessConfig::from_geometry(&geometry);
        Ok(Self {
            geometry,
            preprocess,
            video_preprocess,
            max_images_per_prompt: MAX_VISION_IMAGES,
            pos_table_grid_h: DEFAULT_POS_TABLE_GRID,
            pos_table_grid_w: DEFAULT_POS_TABLE_GRID,
            rope_theta: DEFAULT_VIT_ROPE_THETA,
            norm_eps: DEFAULT_VIT_NORM_EPS,
            residency_mode: VisionResidencyMode::Ephemeral,
            gpu: Mutex::new(None),
            gpu_resident_real_cuda: AtomicBool::new(false),
            ephemeral_ctx: None,
            host_weights: None,
            embed_cache: None,
            model_tag: None,
            weights_fingerprint: None,
            resident_gpu_bytes: AtomicUsize::new(0),
            ephemeral_active_bytes: AtomicUsize::new(0),
            ephemeral_peak_bytes: AtomicUsize::new(0),
        })
    }

    /// Construct from a HuggingFace `config.json` string (supporting Qwen4 `2048` & Qwen3.8 `5120`).
    pub fn from_config_json(config_json: &str) -> Result<Self> {
        let (geom, grid_h, grid_w) = parse_vision_geometry_from_config_json(config_json)?;
        Self::new(geom)?.with_pos_table_grid(grid_h, grid_w)
    }

    /// Default Qwen4-35B-A3B ViT (`depth=27, hidden=1152, inter=4304, heads=16, head_dim=72, out=2048`).
    pub fn qwen4_default() -> Result<Self> {
        Self::new(VisionGeometry::qwen_default(2048))
    }

    /// Default Qwen3.8-27B ViT (`depth=27, hidden=1152, inter=4304, heads=16, head_dim=72, out=5120`).
    pub fn qwen38_default() -> Result<Self> {
        Self::new(VisionGeometry::qwen_default(5120))
    }

    pub fn with_preprocess(mut self, preprocess: PreprocessConfig) -> Self {
        self.preprocess = preprocess;
        self
    }

    pub fn with_video_preprocess(mut self, video_preprocess: VideoPreprocessConfig) -> Self {
        self.video_preprocess = video_preprocess;
        self
    }

    /// Apply optional `<model_dir>/video_preprocessor_config.json` overrides if present on disk.
    pub fn with_optional_video_preprocessor_dir(mut self, model_dir: impl AsRef<Path>) -> Self {
        self.video_preprocess = load_video_preprocess_config(model_dir, &self.geometry);
        self
    }

    pub fn with_max_images(mut self, max_images: u32) -> Result<Self> {
        if max_images == 0 || max_images > MAX_VISION_IMAGES {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_images_per_prompt={max_images} must be in [1, {MAX_VISION_IMAGES}]"
            )));
        }
        self.max_images_per_prompt = max_images;
        Ok(self)
    }

    pub fn with_pos_table_grid(mut self, table_grid_h: u32, table_grid_w: u32) -> Result<Self> {
        if table_grid_h == 0 || table_grid_w == 0 {
            return Err(Sm75Error::InvalidConfig(
                "pos_table_grid dimensions must be > 0".to_string(),
            ));
        }
        self.pos_table_grid_h = table_grid_h;
        self.pos_table_grid_w = table_grid_w;
        Ok(self)
    }

    /// Set the GPU VRAM residency mode (`Ephemeral`, `Resident`, or `Disabled`).
    pub fn with_residency_mode(mut self, mode: VisionResidencyMode) -> Self {
        self.residency_mode = mode;
        self
    }

    /// Attach a content-hashed `VisionEmbedCache` to skip redundant ViT computation and GPU uploads.
    pub fn with_embed_cache(mut self, cache: Arc<VisionEmbedCache>) -> Self {
        self.embed_cache = Some(cache);
        self
    }

    /// Override the model/checkpoint identity tag included in `VisionEmbedKey`.
    pub fn with_model_tag(mut self, tag: impl Into<String>) -> Self {
        self.model_tag = Some(tag.into());
        self
    }

    /// Attach real host FP16 weights for exact real-weight CPU execution (bit-exact reference
    /// matching the SM75 GPU pipeline).
    pub fn with_host_weights(self, weights: VisionHostWeights) -> Result<Self> {
        self.with_host_weights_arc(Arc::new(weights))
    }

    /// Attach shared `Arc<VisionHostWeights>` without copying large weight buffers.
    pub fn with_host_weights_arc(mut self, weights: Arc<VisionHostWeights>) -> Result<Self> {
        weights.validate(&self.geometry, self.preprocess.patch_dim())?;
        self.pos_table_grid_h = weights.table_grid_h;
        self.pos_table_grid_w = weights.table_grid_w;
        self.weights_fingerprint = Some(compute_fast_weights_fingerprint(&weights));
        self.host_weights = Some(weights);
        Ok(self)
    }

    /// Configure `SM75_VISION=ephemeral` GPU execution with **0 bytes** GPU VRAM allocated at rest.
    ///
    /// Weights stay resident in host CPU RAM; on a cache-miss media request they are uploaded to
    /// `device_id` inside an RAII `EphemeralScopeGuard`, executed through ViT + DeepStack, cached,
    /// and freed immediately on return/error/panic.
    pub fn with_ephemeral_gpu_backend(
        mut self,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        host_weights: Arc<VisionHostWeights>,
        arena_bytes: usize,
        device_id: i32,
    ) -> Result<Self> {
        host_weights.validate(&self.geometry, self.preprocess.patch_dim())?;
        self.pos_table_grid_h = host_weights.table_grid_h;
        self.pos_table_grid_w = host_weights.table_grid_w;
        self.weights_fingerprint = Some(compute_fast_weights_fingerprint(&host_weights));
        self.host_weights = Some(host_weights);
        self.ephemeral_ctx = Some(QwenEphemeralGpuCtx {
            runtime,
            aot,
            device_id,
            arena_bytes: effective_vit_arena_bytes(&self.geometry, arena_bytes),
            upload_lock: Mutex::new(()),
        });
        self.residency_mode = VisionResidencyMode::Ephemeral;
        self.gpu = Mutex::new(None);
        self.gpu_resident_real_cuda.store(false, Ordering::Release);
        self.resident_gpu_bytes.store(0, Ordering::Release);
        Ok(self)
    }

    /// Unified mode-aware GPU backend initializer for `SM75_VISION=ephemeral|resident|0`.
    ///
    /// - `Ephemeral`: keeps weights in CPU RAM (**0 bytes VRAM idle**).
    /// - `Resident`: uploads eager GPU weights + `StaticArena` on `device_id` and drops the extra
    ///   host copy after computing the cache key fingerprint.
    /// - `Disabled`: skips both host retention and GPU allocation (**0 bytes VRAM**).
    pub fn with_gpu_backend_for_mode(
        mut self,
        mode: VisionResidencyMode,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        host_weights: Arc<VisionHostWeights>,
        arena_bytes: usize,
        device_id: i32,
    ) -> Result<Self> {
        match mode {
            VisionResidencyMode::Disabled => {
                self.residency_mode = VisionResidencyMode::Disabled;
                self.ephemeral_ctx = None;
                self.host_weights = None;
                self.gpu = Mutex::new(None);
                self.gpu_resident_real_cuda.store(false, Ordering::Release);
                self.resident_gpu_bytes.store(0, Ordering::Release);
                Ok(self)
            }
            VisionResidencyMode::Ephemeral => {
                self.with_ephemeral_gpu_backend(runtime, aot, host_weights, arena_bytes, device_id)
            }
            VisionResidencyMode::Resident => {
                host_weights.validate(&self.geometry, self.preprocess.patch_dim())?;
                self.weights_fingerprint = Some(compute_fast_weights_fingerprint(&host_weights));
                let gpu_weights = VisionGpuWeights::upload_from_host_on_device(
                    &runtime,
                    &self.geometry,
                    &host_weights,
                    device_id,
                )?;
                drop(host_weights);
                self.with_gpu_backend_on_device(runtime, aot, gpu_weights, arena_bytes, device_id)
            }
        }
    }

    /// Attach a real SM75 GPU backend (`CudaRuntime` + `Sm75AotLibrary` + pre-loaded device weights)
    /// backed by a pre-allocated `StaticArena` (ZERO dynamic `cudaMalloc` during ViT forward) on device 0.
    pub fn with_gpu_backend(
        self,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        weights: VisionGpuWeights,
        arena_bytes: usize,
    ) -> Result<Self> {
        let dev = weights.device_id;
        self.with_gpu_backend_on_device(runtime, aot, weights, arena_bytes, dev)
    }

    /// Attach a real SM75 GPU backend bound explicitly to `device_id`, setting the CUDA device
    /// context before creating streams, cuBLAS handles, and the `StaticArena` (G06).
    pub fn with_gpu_backend_on_device(
        mut self,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        weights: VisionGpuWeights,
        arena_bytes: usize,
        device_id: i32,
    ) -> Result<Self> {
        weights.validate(&self.geometry, self.preprocess.patch_dim())?;
        if weights.device_id != device_id {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGpuWeights device_id={} does not match requested backend device_id={device_id}",
                weights.device_id
            )));
        }
        runtime.set_device(device_id)?;
        let stream = runtime.create_stream()?;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let arena = StaticArena::new(&runtime, arena_bytes.max(1024 * 1024))?;
        let resident_bytes = weights.byte_len().saturating_add(arena.capacity_bytes());
        let is_real = runtime.backend() == CudaBackend::RealCuda;
        self.pos_table_grid_h = weights.table_grid_h;
        self.pos_table_grid_w = weights.table_grid_w;
        self.residency_mode = VisionResidencyMode::Resident;
        self.ephemeral_ctx = None;
        self.gpu_resident_real_cuda.store(is_real, Ordering::Release);
        self.resident_gpu_bytes.store(resident_bytes, Ordering::Release);
        self.gpu = Mutex::new(Some(VisionGpuBackend {
            device_id,
            runtime,
            aot,
            stream,
            cublas: Mutex::new(cublas),
            arena: Mutex::new(arena),
            weights,
        }));
        Ok(self)
    }

    #[inline]
    pub fn geometry(&self) -> &VisionGeometry {
        &self.geometry
    }

    #[inline]
    pub fn preprocess_config(&self) -> &PreprocessConfig {
        &self.preprocess
    }

    #[inline]
    pub fn video_preprocess_config(&self) -> &VideoPreprocessConfig {
        &self.video_preprocess
    }

    #[inline]
    pub fn pos_table_grid(&self) -> (u32, u32) {
        (self.pos_table_grid_h, self.pos_table_grid_w)
    }

    #[inline]
    pub fn residency_mode(&self) -> VisionResidencyMode {
        self.residency_mode
    }

    #[inline]
    pub fn embed_cache(&self) -> Option<&Arc<VisionEmbedCache>> {
        self.embed_cache.as_ref()
    }

    /// Canonical model/weight identity tag used in `VisionEmbedKey`.
    pub fn model_tag(&self) -> String {
        if let Some(ref tag) = self.model_tag {
            return tag.clone();
        }
        compute_qwen_model_tag(
            &self.geometry,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.weights_fingerprint,
        )
    }

    /// Returns true if a resident or ephemeral real SM75 GPU execution backend is attached.
    #[inline]
    pub fn is_gpu_enabled(&self) -> bool {
        self.gpu_resident_real_cuda.load(Ordering::Acquire)
            || self
                .ephemeral_ctx
                .as_ref()
                .is_some_and(|c| c.runtime.backend() == CudaBackend::RealCuda)
    }

    /// Returns true if real host FP16 weights are attached for CPU reference or ephemeral upload.
    #[inline]
    pub fn has_host_weights(&self) -> bool {
        self.host_weights.is_some()
    }

    /// Host RAM bytes occupied by retained FP16 weights.
    #[inline]
    pub fn host_weight_bytes(&self) -> usize {
        self.host_weights.as_ref().map_or(0, |w| w.byte_len())
    }

    /// Persistent GPU VRAM bytes held by resident weights + arena (`0` in `Ephemeral`/`Disabled`).
    #[inline]
    pub fn resident_gpu_bytes(&self) -> usize {
        self.resident_gpu_bytes.load(Ordering::Acquire)
    }

    /// Live transient GPU VRAM bytes currently allocated during an in-flight ephemeral encode
    /// (strictly `0` whenever idle).
    #[inline]
    pub fn active_ephemeral_bytes(&self) -> usize {
        self.ephemeral_active_bytes.load(Ordering::Acquire)
    }

    /// Peak transient GPU VRAM bytes observed across ephemeral encode calls.
    #[inline]
    pub fn peak_ephemeral_bytes(&self) -> usize {
        self.ephemeral_peak_bytes.load(Ordering::Acquire)
    }

    /// Release any resident GPU backend weights + arena, returning `resident_gpu_bytes()` to `0`.
    pub fn release_gpu_weights(&self) {
        if let Ok(mut guard) = self.gpu.lock() {
            guard.take();
        }
        self.gpu_resident_real_cuda.store(false, Ordering::Release);
        self.resident_gpu_bytes.store(0, Ordering::Release);
    }

}

impl VisionEncoder for Qwen3VisionTransformer {
    fn max_images_per_prompt(&self) -> u32 {
        self.max_images_per_prompt
    }

    fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        if let Some(ref cache) = self.embed_cache {
            return self.encode_images_with_cache(images, cache);
        }
        self.encode_images_uncached(images)
    }

    fn encode_media(&self, media: &[MediaInput]) -> Result<VisionBatch> {
        self.encode_media_slices(media, &self.video_preprocess)
    }
}

/// Non-blocking handle for a background image decode + ViT pre-encoding task.
///
/// Allows Rank 0 / `sm75-engine` to overlap image decoding and ViT execution with request
/// scheduling and decode steps without blocking the decode loop.
pub struct VisionPreencodeHandle {
    rx: mpsc::Receiver<Result<VisionBatch>>,
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
    done: Arc<AtomicBool>,
}

impl std::fmt::Debug for VisionPreencodeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionPreencodeHandle")
            .field("finished", &self.is_finished())
            .finish()
    }
}

impl VisionPreencodeHandle {
    fn finished_err(err: Sm75Error) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        let _ = tx.send(Err(err));
        Self {
            rx,
            join: Mutex::new(None),
            done: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Returns true once the background worker has completed (or panicked).
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Non-blocking poll for the pre-encoded `VisionBatch`.
    pub fn try_recv(&self) -> std::result::Result<Result<VisionBatch>, mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    /// Block until the background task finishes and join the worker thread cleanly.
    pub fn wait(self) -> Result<VisionBatch> {
        let recv_res = self.rx.recv();
        if let Ok(mut guard) = self.join.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
        recv_res.unwrap_or_else(|_| {
            Err(Sm75Error::Vision(
                "vision pre-encode worker thread terminated without producing a result".to_string(),
            ))
        })
    }

    /// Wait up to `timeout` for the background pre-encode task to finish.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<Result<VisionBatch>, mpsc::RecvTimeoutError> {
        self.rx.recv_timeout(timeout)
    }
}

struct DoneFlagGuard {
    done: Arc<AtomicBool>,
}

impl Drop for DoneFlagGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
    }
}

fn spawn_preencode_task<F>(task: F) -> VisionPreencodeHandle
where
    F: FnOnce() -> Result<VisionBatch> + Send + 'static,
{
    let (tx, rx) = mpsc::sync_channel(1);
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    match std::thread::Builder::new()
        .name("sm75-vit-preencode".to_string())
        .spawn(move || {
            let _flag = DoneFlagGuard { done: done_bg };
            let out = task();
            let _ = tx.send(out);
        }) {
        Ok(handle) => VisionPreencodeHandle {
            rx,
            join: Mutex::new(Some(handle)),
            done,
        },
        Err(err) => VisionPreencodeHandle::finished_err(Sm75Error::Vision(format!(
            "failed to spawn vision pre-encode thread: {err}"
        ))),
    }
}

/// Spawn a non-blocking background ViT pre-encoding task for already-decoded images.
pub fn spawn_preencode_vision(
    encoder: Arc<Qwen3VisionTransformer>,
    images: Vec<DecodedImage>,
    cache: Option<Arc<VisionEmbedCache>>,
) -> VisionPreencodeHandle {
    spawn_preencode_task(move || match cache {
        Some(ref c) => encoder.encode_images_with_cache(&images, c),
        None => encoder.encode_images(&images),
    })
}

/// Spawn a non-blocking background ViT pre-encoding task for mixed ordered `MediaInput`
/// (still images + decoded videos), releasing host RGB buffers per chunk as they are encoded.
pub fn spawn_preencode_media(
    encoder: Arc<Qwen3VisionTransformer>,
    media: Vec<MediaInput>,
    video_cfg: VideoPreprocessConfig,
    cache: Option<Arc<VisionEmbedCache>>,
) -> VisionPreencodeHandle {
    spawn_preencode_task(move || {
        encoder.encode_media_owned_with_cache(media, &video_cfg, cache.as_deref())
    })
}

/// Spawn a non-blocking background decode + ViT pre-encoding task for raw data-URL / file sources.
pub fn spawn_preencode_vision_sources(
    encoder: Arc<Qwen3VisionTransformer>,
    sources: Vec<String>,
    cache: Option<Arc<VisionEmbedCache>>,
) -> VisionPreencodeHandle {
    spawn_preencode_task(move || {
        if !encoder.residency_mode().is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
        let decoded = decode_image_sources(&refs)?;
        match cache {
            Some(ref c) => encoder.encode_images_with_cache(&decoded, c),
            None => encoder.encode_images(&decoded),
        }
    })
}

type QwenVisionLoader =
    dyn Fn(VisionResidencyMode) -> Result<Option<Qwen3VisionTransformer>> + Send + Sync;

struct QwenVisionHolderInner {
    mode: VisionResidencyMode,
    cache: Arc<VisionEmbedCache>,
    encoder: Mutex<Option<Arc<Qwen3VisionTransformer>>>,
    loader: Option<Arc<QwenVisionLoader>>,
}

/// Cloneable Rank-0 Qwen4/Qwen3.8 vision lifecycle holder matching `MuseVisionHolder`.
///
/// Supports `SM75_VISION=ephemeral|resident|0`, lazy host-weight initialization on first media
/// request, content-hashed `VisionEmbedCache` lookup (zero GPU upload on hit), and non-blocking
/// `spawn_preencode_vision` / `spawn_preencode_vision_sources`.
#[derive(Clone)]
pub struct QwenVisionHolder {
    inner: Arc<QwenVisionHolderInner>,
}

impl std::fmt::Debug for QwenVisionHolder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QwenVisionHolder")
            .field("mode", &self.inner.mode)
            .field("loaded", &self.is_loaded())
            .field("resident_gpu_bytes", &self.resident_gpu_bytes())
            .field("active_ephemeral_bytes", &self.active_ephemeral_bytes())
            .field("cache_stats", &self.cache_stats())
            .finish()
    }
}

impl QwenVisionHolder {
    /// Create an empty holder bound to `mode` and `cache`.
    pub fn new(mode: VisionResidencyMode, cache: Arc<VisionEmbedCache>) -> Self {
        Self {
            inner: Arc::new(QwenVisionHolderInner {
                mode,
                cache,
                encoder: Mutex::new(None),
                loader: None,
            }),
        }
    }

    /// Create a holder using `SM75_VISION` from the process environment (default `Ephemeral`).
    pub fn from_env_with_cache(cache: Arc<VisionEmbedCache>) -> Self {
        Self::new(parse_vision_residency_mode_env(), cache)
    }

    /// Wrap an already-constructed `Qwen3VisionTransformer` together with `cache`.
    pub fn from_encoder(
        encoder: Arc<Qwen3VisionTransformer>,
        cache: Arc<VisionEmbedCache>,
    ) -> Self {
        let mode = encoder.residency_mode();
        Self {
            inner: Arc::new(QwenVisionHolderInner {
                mode,
                cache,
                encoder: Mutex::new(Some(encoder)),
                loader: None,
            }),
        }
    }

    /// Create a lazily initialized holder; `loader` runs at most once on the first media request.
    pub fn with_lazy_loader<F>(
        mode: VisionResidencyMode,
        cache: Arc<VisionEmbedCache>,
        loader: F,
    ) -> Self
    where
        F: Fn(VisionResidencyMode) -> Result<Option<Qwen3VisionTransformer>> + Send + Sync + 'static,
    {
        Self {
            inner: Arc::new(QwenVisionHolderInner {
                mode,
                cache,
                encoder: Mutex::new(None),
                loader: Some(Arc::new(loader)),
            }),
        }
    }

    #[inline]
    pub fn mode(&self) -> VisionResidencyMode {
        self.inner.mode
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.mode.is_enabled()
    }

    #[inline]
    pub fn cache(&self) -> &Arc<VisionEmbedCache> {
        &self.inner.cache
    }

    pub fn is_loaded(&self) -> bool {
        self.inner
            .encoder
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    pub fn set_encoder(&self, encoder: Arc<Qwen3VisionTransformer>) {
        if let Ok(mut guard) = self.inner.encoder.lock() {
            *guard = Some(encoder);
        }
    }

    /// Return the active encoder, invoking the lazy loader if configured and not yet loaded.
    pub fn ensure_encoder(&self) -> Result<Arc<Qwen3VisionTransformer>> {
        if !self.inner.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let mut guard = self
            .inner
            .encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("QwenVisionHolder encoder mutex poisoned".to_string()))?;
        if let Some(ref enc) = *guard {
            return Ok(Arc::clone(enc));
        }
        let loader = self.inner.loader.as_ref().ok_or_else(|| {
            Sm75Error::Vision("Qwen vision encoder is not loaded on this rank".to_string())
        })?;
        let built = loader(self.inner.mode)?.ok_or_else(|| {
            Sm75Error::Vision("Qwen vision weights not found in model checkpoint".to_string())
        })?;
        let arc = Arc::new(built);
        *guard = Some(Arc::clone(&arc));
        Ok(arc)
    }

    pub fn active_ephemeral_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.active_ephemeral_bytes()))
            .unwrap_or(0)
    }

    pub fn peak_ephemeral_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.peak_ephemeral_bytes()))
            .unwrap_or(0)
    }

    pub fn resident_gpu_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.resident_gpu_bytes()))
            .unwrap_or(0)
    }

    pub fn host_weight_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.host_weight_bytes()))
            .unwrap_or(0)
    }

    #[inline]
    pub fn cache_stats(&self) -> VisionCacheStats {
        self.inner.cache.stats()
    }

    /// Release any resident GPU weight allocations, dropping `resident_gpu_bytes()` to `0`.
    pub fn release_gpu_weights(&self) {
        if let Ok(guard) = self.inner.encoder.lock() {
            if let Some(ref enc) = *guard {
                enc.release_gpu_weights();
            }
        }
    }

    /// Encode decoded images through `self.cache` with zero GPU upload on cache hit.
    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_images_with_cache(images, &self.inner.cache)
    }

    /// Encode decoded images through `self.cache` and compute full mixed text + image 3D MRoPE IDs.
    pub fn encode_images_with_prompt(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_images_with_prompt_and_cache(
            images,
            token_ids,
            image_token_id,
            vision_start_token_id,
            &self.inner.cache,
        )
    }

    /// Encode decoded images through `self.cache` and return `(VisionBatch, mrope_position_delta)`.
    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<(VisionBatch, i32)> {
        let enc = self.ensure_encoder()?;
        enc.encode_images_with_prompt_and_delta_and_cache(
            images,
            token_ids,
            image_token_id,
            vision_start_token_id,
            &self.inner.cache,
        )
    }

    /// Encode mixed ordered still images and decoded videos through `self.cache`.
    pub fn encode_media_slices(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
    ) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_media_slices_with_cache(media, video_cfg, &self.inner.cache)
    }

    /// Encode owned `Vec<MediaInput>` through `self.cache`, releasing host RGB buffers per chunk.
    pub fn encode_media_owned(
        &self,
        media: Vec<MediaInput>,
        video_cfg: &VideoPreprocessConfig,
    ) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_media_owned_with_cache(media, video_cfg, Some(&self.inner.cache))
    }

    /// Spawn non-blocking background ViT pre-encoding for mixed ordered `MediaInput`
    /// (still images + decoded videos), using `self.cache` and releasing host RGB buffers per chunk.
    pub fn spawn_preencode_media(
        &self,
        media: Vec<MediaInput>,
        video_cfg: VideoPreprocessConfig,
    ) -> VisionPreencodeHandle {
        let holder = self.clone();
        spawn_preencode_task(move || holder.encode_media_owned(media, &video_cfg))
    }

    /// Spawn non-blocking background ViT pre-encoding (including lazy load if not yet initialized).
    pub fn spawn_preencode_vision(&self, images: Vec<DecodedImage>) -> VisionPreencodeHandle {
        let holder = self.clone();
        spawn_preencode_task(move || holder.encode_images(&images))
    }

    /// Spawn non-blocking background decode + ViT pre-encoding for data-URL / file sources.
    pub fn spawn_preencode_vision_sources(&self, sources: Vec<String>) -> VisionPreencodeHandle {
        let holder = self.clone();
        spawn_preencode_task(move || {
            if !holder.is_enabled() {
                return Err(Sm75Error::Vision(
                    "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
                ));
            }
            let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
            let decoded = decode_image_sources(&refs)?;
            holder.encode_images(&decoded)
        })
    }
}

#[cfg(test)]
mod tests;
