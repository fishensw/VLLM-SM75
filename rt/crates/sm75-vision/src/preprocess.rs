//! PIL/torchvision-aligned Qwen-VL dynamic resolution `smart_resize`, bicubic (`CatmullRom`)
//! resizing, Qwen3/Qwen3.8/Qwen4 (`[0.5, 0.5, 0.5]`) & legacy CLIP normalization, temporal
//! duplication, and spatial-merge patchification.

use crate::decode::resolve_rgb;
use image::imageops::FilterType;
use image::{ImageBuffer, Rgb};
use sha2::{Digest, Sha256};
use sm75_core::step::DecodedVideo;
use sm75_core::{DecodedImage, Result, Sm75Error, VisionGeometry};
use std::path::Path;

/// Qwen3-VL / Qwen3.5 / Qwen3.8 / Qwen4 (`patch_size = 16`) per-channel normalization mean (RGB).
pub const QWEN3_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Qwen3-VL / Qwen3.5 / Qwen3.8 / Qwen4 (`patch_size = 16`) per-channel normalization std (RGB).
pub const QWEN3_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];
/// Legacy CLIP / Qwen2-VL / Qwen2.5-VL (`patch_size = 14`) per-channel normalization mean (RGB).
pub const QWEN_CLIP_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
/// Legacy CLIP / Qwen2-VL / Qwen2.5-VL (`patch_size = 14`) per-channel normalization std (RGB).
pub const QWEN_CLIP_IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
/// Default Qwen4 / Qwen3.8 per-channel normalization mean (RGB, matching `preprocessor_config.json`).
pub const QWEN_IMAGE_MEAN: [f32; 3] = QWEN3_IMAGE_MEAN;
/// Default Qwen4 / Qwen3.8 per-channel normalization std (RGB, matching `preprocessor_config.json`).
pub const QWEN_IMAGE_STD: [f32; 3] = QWEN3_IMAGE_STD;
/// Maximum permitted aspect ratio (`max(h, w) / min(h, w)`).
pub const MAX_ASPECT_RATIO: f64 = 200.0;
/// Qwen4 / Qwen3.8 patch factor: `patch_size (16) * spatial_merge_size (2) = 32`.
pub const QWEN4_SMART_RESIZE_FACTOR: u32 = 32;
/// Legacy Qwen2.5-VL patch factor: `patch_size (14) * spatial_merge_size (2) = 28`.
pub const QWEN25_SMART_RESIZE_FACTOR: u32 = 28;
/// Default minimum pixel budget for `PreprocessConfig::from_geometry` (`4 * 32^2 = 4096`).
pub const QWEN4_DEFAULT_MIN_PIXELS: u32 = 4 * QWEN4_SMART_RESIZE_FACTOR * QWEN4_SMART_RESIZE_FACTOR;
/// Default maximum pixel budget for `PreprocessConfig::from_geometry` (`1024 * 32^2 = 1_048_576`).
pub const QWEN4_DEFAULT_MAX_PIXELS: u32 =
    1024 * QWEN4_SMART_RESIZE_FACTOR * QWEN4_SMART_RESIZE_FACTOR;
/// Default Qwen4 video minimum pixel budget (`video_preprocessor_config.json`).
pub const QWEN4_VIDEO_DEFAULT_MIN_PIXELS: u32 = 4096;
/// Default Qwen4 video total maximum pixel budget (`video_preprocessor_config.json`).
pub const QWEN4_VIDEO_DEFAULT_MAX_PIXELS: u32 = 25_165_824;
/// Default Qwen4 video maximum merged visual tokens per frame pair (`256`).
pub const QWEN4_VIDEO_DEFAULT_MAX_TOKENS_PER_FRAME: u32 = 256;

/// Muse-Glimmer-1.5 ViT-G/14 patch size (`14x14`).
pub const MUSE_PATCH_SIZE: u32 = 14;
/// Muse-Glimmer-1.5 spatial merge factor (`2x2`).
pub const MUSE_MERGE_SIZE: u32 = 2;
/// Muse-Glimmer-1.5 temporal patch size (static images are duplicated 2x).
pub const MUSE_TEMPORAL_PATCH_SIZE: u32 = 2;
/// Muse-Glimmer-1.5 maximum merged visual tokens per image (`H_patch * W_patch / 4 <= 4096`).
pub const MUSE_MAX_IMAGE_TOKENS: u32 = 4096;
/// Muse-Glimmer-1.5 resolution divisibility factor (`14 * 2 = 28`).
pub const MUSE_SMART_RESIZE_FACTOR: u32 = MUSE_PATCH_SIZE * MUSE_MERGE_SIZE;
/// Muse-Glimmer-1.5 flattened patch width (`3 * 2 * 14 * 14 = 1176`).
pub const MUSE_PATCH_WIDTH: usize = 3
    * (MUSE_TEMPORAL_PATCH_SIZE as usize)
    * (MUSE_PATCH_SIZE as usize)
    * (MUSE_PATCH_SIZE as usize);
/// Muse-Glimmer-1.5 RGB normalization mean (`processor_config.json`).
pub const MUSE_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Muse-Glimmer-1.5 RGB normalization std (`processor_config.json`).
pub const MUSE_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];
/// Muse-Glimmer-1.5 minimum pixel budget (`1 * 28^2 = 784`, guaranteeing even `H_patch`/`W_patch >= 2`).
pub const MUSE_DEFAULT_MIN_PIXELS: u32 = MUSE_SMART_RESIZE_FACTOR * MUSE_SMART_RESIZE_FACTOR;
/// Muse-Glimmer-1.5 maximum pixel budget (`4096 * 28^2 = 3_211_264`).
pub const MUSE_DEFAULT_MAX_PIXELS: u32 =
    MUSE_MAX_IMAGE_TOKENS * MUSE_SMART_RESIZE_FACTOR * MUSE_SMART_RESIZE_FACTOR;

/// Preprocessing parameters for Qwen-VL dynamic resolution patchification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreprocessConfig {
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub temporal_patch_size: u32,
    pub min_pixels: u32,
    pub max_pixels: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl PreprocessConfig {
    /// Construct preprocessing settings matching a `VisionGeometry`.
    ///
    /// Automatically selects Qwen3/Qwen3.8/Qwen4 `[0.5, 0.5, 0.5]` normalization for
    /// `patch_size >= 16` and legacy CLIP normalization for `patch_size < 16` (Qwen2.5-VL `14`).
    pub fn from_geometry(geom: &VisionGeometry) -> Self {
        let factor = geom
            .patch_size
            .saturating_mul(geom.spatial_merge_size)
            .max(1);
        // Default budget: [4 * factor^2, 1024 * factor^2] -> [4096, 1_048_576] for factor=32.
        let min_pixels = 4u32.saturating_mul(factor).saturating_mul(factor);
        let max_pixels = 1024u32.saturating_mul(factor).saturating_mul(factor);
        let (mean, std) = if geom.patch_size >= 16 {
            (QWEN3_IMAGE_MEAN, QWEN3_IMAGE_STD)
        } else {
            (QWEN_CLIP_IMAGE_MEAN, QWEN_CLIP_IMAGE_STD)
        };
        Self {
            patch_size: geom.patch_size,
            spatial_merge_size: geom.spatial_merge_size,
            temporal_patch_size: geom.temporal_patch_size,
            min_pixels,
            max_pixels,
            mean,
            std,
        }
    }

    /// Default preprocessing config for Qwen4 / Qwen3.8 ViT (`patch=16, merge=2, factor=32`).
    pub fn qwen4_default() -> Self {
        Self::from_geometry(&VisionGeometry::qwen_default(2048))
    }

    /// Default preprocessing config for Muse-Glimmer-1.5 ViT-G/14
    /// (`patch=14, merge=2, temporal=2, factor=28, max_image_tokens=4096`).
    pub fn muse_default() -> Self {
        Self {
            patch_size: MUSE_PATCH_SIZE,
            spatial_merge_size: MUSE_MERGE_SIZE,
            temporal_patch_size: MUSE_TEMPORAL_PATCH_SIZE,
            min_pixels: MUSE_DEFAULT_MIN_PIXELS,
            max_pixels: MUSE_DEFAULT_MAX_PIXELS,
            mean: MUSE_IMAGE_MEAN,
            std: MUSE_IMAGE_STD,
        }
    }

    /// Override `(min_pixels, max_pixels)` dynamic resolution budget.
    pub fn with_pixel_budget(mut self, min_pixels: u32, max_pixels: u32) -> Self {
        self.min_pixels = min_pixels;
        self.max_pixels = max_pixels;
        self
    }

    /// Override per-channel RGB normalization `(mean, std)`.
    pub fn with_mean_std(mut self, mean: [f32; 3], std: [f32; 3]) -> Self {
        self.mean = mean;
        self.std = std;
        self
    }

    /// Apply overrides parsed from a HuggingFace `preprocessor_config.json` string
    /// (`patch_size`, `merge_size`/`spatial_merge_size`, `temporal_patch_size`,
    /// `shortest_edge`/`min_pixels`, `longest_edge`/`max_pixels`, `image_mean`, `image_std`).
    pub fn with_preprocessor_json_str(mut self, json: &str) -> Self {
        if let Some(v) = extract_json_u32(json, "patch_size") {
            if v > 0 {
                self.patch_size = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "merge_size")
            .or_else(|| extract_json_u32(json, "spatial_merge_size"))
        {
            if v > 0 {
                self.spatial_merge_size = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "temporal_patch_size") {
            if v > 0 {
                self.temporal_patch_size = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "max_image_tokens") {
            if v > 0 {
                let factor = self.factor().max(1);
                self.max_pixels = v.saturating_mul(factor).saturating_mul(factor);
            }
        }
        if let Some(v) = extract_json_u32(json, "min_pixels")
            .or_else(|| extract_json_u32(json, "shortest_edge"))
        {
            if v > 0 {
                self.min_pixels = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "max_pixels")
            .or_else(|| extract_json_u32(json, "longest_edge"))
        {
            if v > 0 {
                self.max_pixels = v;
            }
        }
        if let Some(arr) = extract_json_f32_array3(json, "image_mean") {
            self.mean = arr;
        }
        if let Some(arr) = extract_json_f32_array3(json, "image_std") {
            if arr.iter().all(|&s| s > 0.0 && s.is_finite()) {
                self.std = arr;
            }
        }
        self
    }

    /// Load and apply overrides from a HuggingFace `preprocessor_config.json` file on disk.
    pub fn with_preprocessor_json_file(self, path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Sm75Error::Vision(format!(
                "failed to read preprocessor config '{}': {e}",
                path.as_ref().display()
            ))
        })?;
        Ok(self.with_preprocessor_json_str(&raw))
    }

    /// Predict `(grid_thw, num_merged_tokens)` for an image of raw `(height, width)` without
    /// resizing or patchifying pixels (used by OpenAI chat prompt builders to reserve the exact
    /// `<|image_pad|>` span prior to ViT execution).
    pub fn estimate_image_tokens(&self, height: u32, width: u32) -> Result<([u32; 3], u32)> {
        if self.patch_size == 0 || self.spatial_merge_size == 0 || self.temporal_patch_size == 0 {
            return Err(Sm75Error::Vision(
                "PreprocessConfig patch_size, spatial_merge_size, and temporal_patch_size must be > 0"
                    .to_string(),
            ));
        }
        let (resized_h, resized_w) =
            smart_resize(height, width, self.factor(), self.min_pixels, self.max_pixels)?;
        let grid_t = 1u32;
        let grid_h = resized_h / self.patch_size;
        let grid_w = resized_w / self.patch_size;
        let num_merged =
            grid_t * (grid_h / self.spatial_merge_size) * (grid_w / self.spatial_merge_size);
        Ok(([grid_t, grid_h, grid_w], num_merged))
    }

    /// Resolution divisibility factor (`patch_size * spatial_merge_size`).
    #[inline]
    pub fn factor(&self) -> u32 {
        self.patch_size.saturating_mul(self.spatial_merge_size)
    }

    /// Flattened feature length per patch: `3 * temporal_patch_size * patch_size * patch_size`.
    #[inline]
    pub fn patch_dim(&self) -> usize {
        3 * (self.temporal_patch_size as usize)
            * (self.patch_size as usize)
            * (self.patch_size as usize)
    }
}

/// Predict `(grid_thw, num_merged_tokens)` for a `DecodedImage` (transparently decoding encoded
/// PNG/JPEG/WebP payloads if `img.rgb_bytes` has not yet been expanded to RGB8).
pub fn estimate_decoded_image_tokens(
    img: &DecodedImage,
    cfg: &PreprocessConfig,
) -> Result<([u32; 3], u32)> {
    let resolved = resolve_rgb(img)?;
    cfg.estimate_image_tokens(resolved.height(), resolved.width())
}

fn find_json_value_slice<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search_from = after_key;
    }
    None
}

fn extract_json_u32(json: &str, key: &str) -> Option<u32> {
    let val = find_json_value_slice(json, key)?;
    let end = val
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if end == 0 {
        return None;
    }
    val[..end].parse::<u32>().ok()
}

fn extract_json_f32_array3(json: &str, key: &str) -> Option<[f32; 3]> {
    let val = find_json_value_slice(json, key)?;
    let inner = val.strip_prefix('[')?;
    let close = inner.find(']')?;
    let body = &inner[..close];
    let mut nums = [0.0f32; 3];
    let mut count = 0usize;
    for part in body.split(',') {
        let t = part.trim();
        if t.is_empty() || count >= 3 {
            return None;
        }
        nums[count] = t.parse::<f32>().ok()?;
        count += 1;
    }
    if count == 3 {
        Some(nums)
    } else {
        None
    }
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self::qwen4_default()
    }
}

/// Output of resizing, normalizing, and spatial-merge patchifying a single image.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub resized_height: u32,
    pub resized_width: u32,
    /// Patch grid `(T, H, W)` before spatial merge.
    pub grid_thw: [u32; 3],
    /// Number of merged visual tokens: `T * (H / merge) * (W / merge)`.
    pub num_merged_tokens: u32,
    /// Spatial-merge-ordered normalized patches `[num_patches, C * T_patch * P * P]` in FP32.
    pub patches_f32: Vec<f32>,
    /// Patch dimension `C * T_patch * P * P`.
    pub patch_dim: usize,
    /// Canonical SHA-256 content hash for Radix prefix caching.
    pub content_hash: [u8; 32],
}

impl PreprocessedImage {
    #[inline]
    pub fn num_patches(&self) -> usize {
        (self.grid_thw[0] as usize) * (self.grid_thw[1] as usize) * (self.grid_thw[2] as usize)
    }
}

/// Python-exact round-half-to-even for positive finite `f64` values.
#[inline]
fn round_ties_even_f64(x: f64) -> f64 {
    let floor = x.floor();
    let diff = x - floor;
    if diff < 0.5 {
        floor
    } else if diff > 0.5 {
        floor + 1.0
    } else {
        let f_int = floor as i64;
        if (f_int & 1) == 0 {
            floor
        } else {
            floor + 1.0
        }
    }
}

#[inline]
fn round_by_factor(number: u32, factor: u32) -> u32 {
    let q = round_ties_even_f64((number as f64) / (factor as f64));
    (q.max(0.0) as u32).saturating_mul(factor)
}

#[inline]
fn floor_by_factor(number: f64, factor: u32) -> u32 {
    let q = (number / (factor as f64)).floor().max(0.0);
    (q as u32).saturating_mul(factor)
}

#[inline]
fn ceil_by_factor(number: f64, factor: u32) -> u32 {
    let q = (number / (factor as f64)).ceil().max(0.0);
    (q as u32).saturating_mul(factor)
}

/// Exact Qwen-VL dynamic resolution `smart_resize(height, width, factor, min_pixels, max_pixels)`.
///
/// Guarantees:
/// - `max(height, width) / min(height, width) <= 200.0` (else returns `Sm75Error::Vision`)
/// - Returned `(h_bar, w_bar)` are both positive multiples of `factor`
/// - Pixel budget scaling clamps to `[min_pixels, max_pixels]` while preserving aspect ratio.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 {
        return Err(Sm75Error::Vision(format!(
            "smart_resize requires positive dimensions, got {height}x{width}"
        )));
    }
    if factor == 0 {
        return Err(Sm75Error::Vision(
            "smart_resize factor must be > 0".to_string(),
        ));
    }
    if min_pixels > max_pixels {
        return Err(Sm75Error::Vision(format!(
            "smart_resize invalid pixel budget: min_pixels ({min_pixels}) > max_pixels ({max_pixels})"
        )));
    }
    let min_grid_pixels = (factor as u64) * (factor as u64);
    if (max_pixels as u64) < min_grid_pixels {
        return Err(Sm75Error::Vision(format!(
            "smart_resize max_pixels ({max_pixels}) < factor^2 ({min_grid_pixels})"
        )));
    }

    let max_side = height.max(width) as f64;
    let min_side = height.min(width) as f64;
    let aspect = max_side / min_side;
    if aspect > MAX_ASPECT_RATIO {
        return Err(Sm75Error::Vision(format!(
            "image aspect ratio {aspect:.2} ({height}x{width}) exceeds maximum {MAX_ASPECT_RATIO}"
        )));
    }

    let mut h_bar = round_by_factor(height, factor).max(factor);
    let mut w_bar = round_by_factor(width, factor).max(factor);
    let max_px_u64 = max_pixels as u64;
    let min_px_u64 = min_pixels as u64;

    if (h_bar as u64) * (w_bar as u64) > max_px_u64 {
        let beta = ((height as f64) * (width as f64) / (max_pixels as f64)).sqrt();
        h_bar = floor_by_factor((height as f64) / beta, factor).max(factor);
        w_bar = floor_by_factor((width as f64) / beta, factor).max(factor);
        // Guard extreme aspect ratios where one side was clamped up to `factor`.
        if (h_bar as u64) * (w_bar as u64) > max_px_u64 {
            if h_bar >= w_bar {
                h_bar = floor_by_factor((max_pixels as f64) / (w_bar as f64), factor).max(factor);
            } else {
                w_bar = floor_by_factor((max_pixels as f64) / (h_bar as f64), factor).max(factor);
            }
        }
    } else if (h_bar as u64) * (w_bar as u64) < min_px_u64 {
        let beta = ((min_pixels as f64) / ((height as f64) * (width as f64))).sqrt();
        h_bar = ceil_by_factor((height as f64) * beta, factor).max(factor);
        w_bar = ceil_by_factor((width as f64) * beta, factor).max(factor);
        // Guard tight [min_pixels, max_pixels] windows where ceil overshoots max_pixels.
        while (h_bar as u64) * (w_bar as u64) > max_px_u64 && (h_bar > factor || w_bar > factor) {
            if h_bar >= w_bar && h_bar > factor {
                h_bar -= factor;
            } else if w_bar > factor {
                w_bar -= factor;
            } else {
                break;
            }
        }
    }

    Ok((h_bar, w_bar))
}

/// Resize (`CatmullRom` bicubic), normalize with CLIP/Qwen mean & std, duplicate temporally
/// (`temporal_patch_size`), and pack into spatial-merge-ordered patches
/// `[num_patches, C * T_patch * P * P]` in `(t, h/merge, w/merge, merge, merge)` order.
pub fn preprocess_image(img: &DecodedImage, cfg: &PreprocessConfig) -> Result<PreprocessedImage> {
    if cfg.patch_size == 0 || cfg.spatial_merge_size == 0 || cfg.temporal_patch_size == 0 {
        return Err(Sm75Error::Vision(
            "PreprocessConfig patch_size, spatial_merge_size, and temporal_patch_size must be > 0"
                .to_string(),
        ));
    }
    if cfg.std.iter().any(|&s| s <= 0.0 || !s.is_finite())
        || cfg.mean.iter().any(|&m| !m.is_finite())
    {
        return Err(Sm75Error::Vision(
            "PreprocessConfig mean/std must be finite with std > 0".to_string(),
        ));
    }

    let resolved = resolve_rgb(img)?;
    let src_w = resolved.width();
    let src_h = resolved.height();
    let src_rgb = resolved.rgb_bytes();
    let content_hash = resolved.content_hash();

    let factor = cfg.factor();
    let (resized_h, resized_w) =
        smart_resize(src_h, src_w, factor, cfg.min_pixels, cfg.max_pixels)?;

    let resized_owned;
    let rgb_slice: &[u8] = if src_w == resized_w && src_h == resized_h {
        src_rgb
    } else {
        let view = ImageBuffer::<Rgb<u8>, &[u8]>::from_raw(src_w, src_h, src_rgb).ok_or_else(
            || {
                Sm75Error::Vision(format!(
                    "failed to construct RGB8 view for {src_w}x{src_h} image ({} bytes)",
                    src_rgb.len()
                ))
            },
        )?;
        resized_owned = image::imageops::resize(&view, resized_w, resized_h, FilterType::CatmullRom);
        resized_owned.as_raw().as_slice()
    };

    let p = cfg.patch_size as usize;
    let m = cfg.spatial_merge_size as usize;
    let t_patch = cfg.temporal_patch_size as usize;
    let grid_t = 1u32;
    let grid_h = resized_h / cfg.patch_size;
    let grid_w = resized_w / cfg.patch_size;
    let num_bh = (grid_h / cfg.spatial_merge_size) as usize;
    let num_bw = (grid_w / cfg.spatial_merge_size) as usize;
    let num_merged_tokens = grid_t * (num_bh as u32) * (num_bw as u32);
    let num_patches = (grid_t as usize) * (grid_h as usize) * (grid_w as usize);
    let patch_dim = cfg.patch_dim();

    // Precompute exact (pixel / 255.0 - mean[c]) / std[c] LUT for all 256 byte intensities.
    let mut norm_lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        let mean = cfg.mean[c];
        let inv_std = 1.0f32 / cfg.std[c];
        for v in 0..256 {
            norm_lut[c][v] = ((v as f32) / 255.0f32 - mean) * inv_std;
        }
    }

    let rw = resized_w as usize;
    let mut patches_f32 = Vec::with_capacity(num_patches * patch_dim);
    // Spatial-merge patch order: (t=0, bh, bw, mh, mw), inner layout: (C, T_patch, ph, pw).
    for bh in 0..num_bh {
        for bw in 0..num_bw {
            for mh in 0..m {
                for mw in 0..m {
                    let py_base = (bh * m + mh) * p;
                    let px_base = (bw * m + mw) * p;
                    for c in 0..3usize {
                        let lut = &norm_lut[c];
                        for _tp in 0..t_patch {
                            for ph in 0..p {
                                let row_base = (py_base + ph) * rw + px_base;
                                for pw in 0..p {
                                    let pix = rgb_slice[(row_base + pw) * 3 + c];
                                    patches_f32.push(lut[pix as usize]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        resized_height: resized_h,
        resized_width: resized_w,
        grid_thw: [grid_t, grid_h, grid_w],
        num_merged_tokens,
        patches_f32,
        patch_dim,
        content_hash,
    })
}

/// Validate and compute `(grid_thw, num_merged_tokens)` for Muse-Glimmer-1.5 without resizing
/// or patchifying pixels. Guarantees `H_patch` and `W_patch` are positive even integers and
/// `H_patch * W_patch / 4 <= max_image_tokens` (capped at `MUSE_MAX_IMAGE_TOKENS = 4096`).
pub fn estimate_muse_image_tokens(
    height: u32,
    width: u32,
    max_image_tokens: u32,
) -> Result<([u32; 3], u32)> {
    if max_image_tokens == 0 || max_image_tokens > MUSE_MAX_IMAGE_TOKENS {
        return Err(Sm75Error::Vision(format!(
            "Muse max_image_tokens ({max_image_tokens}) must be in [1, {MUSE_MAX_IMAGE_TOKENS}]"
        )));
    }
    let max_pixels = max_image_tokens
        .saturating_mul(MUSE_SMART_RESIZE_FACTOR)
        .saturating_mul(MUSE_SMART_RESIZE_FACTOR);
    let (resized_h, resized_w) = smart_resize(
        height,
        width,
        MUSE_SMART_RESIZE_FACTOR,
        MUSE_DEFAULT_MIN_PIXELS,
        max_pixels,
    )?;
    let grid_h = resized_h / MUSE_PATCH_SIZE;
    let grid_w = resized_w / MUSE_PATCH_SIZE;
    if grid_h == 0 || grid_w == 0 || (grid_h & 1) != 0 || (grid_w & 1) != 0 {
        return Err(Sm75Error::Vision(format!(
            "Muse patch grid ({grid_h}x{grid_w}) must be positive and even"
        )));
    }
    let num_merged_tokens = (grid_h / MUSE_MERGE_SIZE) * (grid_w / MUSE_MERGE_SIZE);
    if num_merged_tokens > max_image_tokens {
        return Err(Sm75Error::Vision(format!(
            "Muse merged token count ({num_merged_tokens}) exceeds max_image_tokens ({max_image_tokens})"
        )));
    }
    Ok(([1, grid_h, grid_w], num_merged_tokens))
}

/// Preprocess a single image for Muse-Glimmer-1.5 ViT-G/14:
/// - Resizes with `Lanczos3` (`resample: 1` in `processor_config.json`) to positive multiples of
///   `28 = patch_size(14) * merge_size(2)` so `H_patch`, `W_patch` are even and
///   `H_patch * W_patch / 4 <= max_image_tokens` (max `4096`).
/// - Normalizes RGB pixels with `pixel_u8 * (2.0 / 255.0) - 1.0` (`mean=0.5, std=0.5, rescale=1/255`),
///   exact match to `fastllm_muse_glimmer_vision.cpp`.
/// - Duplicates static images 2x along the temporal axis (`T_patch=2, C=3, P=14, P=14`),
///   matching `[R0, G0, B0, R1, G1, B1]` expected by `patch_embedding.weight`, producing
///   **raster-ordered** patches `[H_patch * W_patch, 1176]` for window packing in
///   `MuseVisionTransformer`.
pub fn preprocess_muse_image(
    img: &DecodedImage,
    max_image_tokens: u32,
) -> Result<PreprocessedImage> {
    let resolved = resolve_rgb(img)?;
    let src_w = resolved.width();
    let src_h = resolved.height();
    let src_rgb = resolved.rgb_bytes();
    let content_hash = resolved.content_hash();

    let (grid_thw, num_merged_tokens) =
        estimate_muse_image_tokens(src_h, src_w, max_image_tokens)?;
    let grid_h = grid_thw[1];
    let grid_w = grid_thw[2];
    let resized_h = grid_h * MUSE_PATCH_SIZE;
    let resized_w = grid_w * MUSE_PATCH_SIZE;

    let resized_owned;
    let rgb_slice: &[u8] = if src_w == resized_w && src_h == resized_h {
        src_rgb
    } else {
        let view = ImageBuffer::<Rgb<u8>, &[u8]>::from_raw(src_w, src_h, src_rgb).ok_or_else(
            || {
                Sm75Error::Vision(format!(
                    "failed to construct RGB8 view for {src_w}x{src_h} image ({} bytes)",
                    src_rgb.len()
                ))
            },
        )?;
        resized_owned = image::imageops::resize(&view, resized_w, resized_h, FilterType::Lanczos3);
        resized_owned.as_raw().as_slice()
    };

    // Exact match to fastllm_muse_glimmer_vision.cpp: val = pixel_u8 * (2.f / 255.f) - 1.f
    let mut norm_lut = [0.0f32; 256];
    for v in 0..256 {
        norm_lut[v] = (v as f32) * (2.0f32 / 255.0f32) - 1.0f32;
    }

    let p = MUSE_PATCH_SIZE as usize;
    let t_patch = MUSE_TEMPORAL_PATCH_SIZE as usize;
    let gh = grid_h as usize;
    let gw = grid_w as usize;
    let rw = resized_w as usize;
    let num_patches = gh * gw;

    let mut patches_f32 = Vec::with_capacity(num_patches * MUSE_PATCH_WIDTH);
    // Raster order (r, c), inner patch layout (T_patch=2, C=3, ph=14, pw=14): [R0, G0, B0, R1, G1, B1].
    for r in 0..gh {
        for c in 0..gw {
            let py_base = r * p;
            let px_base = c * p;
            for _tp in 0..t_patch {
                for ch in 0..3usize {
                    for ph in 0..p {
                        let row_base = (py_base + ph) * rw + px_base;
                        for pw in 0..p {
                            let pix = rgb_slice[(row_base + pw) * 3 + ch];
                            patches_f32.push(norm_lut[pix as usize]);
                        }
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        resized_height: resized_h,
        resized_width: resized_w,
        grid_thw,
        num_merged_tokens,
        patches_f32,
        patch_dim: MUSE_PATCH_WIDTH,
        content_hash,
    })
}

/// Preprocessing parameters for Qwen4 / Qwen3.8 3D temporal-pair video patchification
/// (aligned to official `video_preprocessor_config.json`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoPreprocessConfig {
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub merge_size: u32,
    pub min_pixels: u32,
    pub max_pixels: u32,
    pub max_tokens_per_frame: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl Default for VideoPreprocessConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: QWEN4_VIDEO_DEFAULT_MIN_PIXELS,
            max_pixels: QWEN4_VIDEO_DEFAULT_MAX_PIXELS,
            max_tokens_per_frame: QWEN4_VIDEO_DEFAULT_MAX_TOKENS_PER_FRAME,
            image_mean: QWEN3_IMAGE_MEAN,
            image_std: QWEN3_IMAGE_STD,
        }
    }
}

impl VideoPreprocessConfig {
    /// Construct video preprocessing parameters aligned to a `VisionGeometry`.
    pub fn from_geometry(geom: &VisionGeometry) -> Self {
        let (image_mean, image_std) = if geom.patch_size >= 16 {
            (QWEN3_IMAGE_MEAN, QWEN3_IMAGE_STD)
        } else {
            (QWEN_CLIP_IMAGE_MEAN, QWEN_CLIP_IMAGE_STD)
        };
        Self {
            patch_size: geom.patch_size,
            temporal_patch_size: geom.temporal_patch_size,
            merge_size: geom.spatial_merge_size,
            min_pixels: geom.video_min_pixels,
            max_pixels: geom.video_max_pixels,
            max_tokens_per_frame: QWEN4_VIDEO_DEFAULT_MAX_TOKENS_PER_FRAME,
            image_mean,
            image_std,
        }
    }

    /// Apply overrides parsed from an optional HuggingFace `video_preprocessor_config.json` string.
    pub fn with_video_preprocessor_json_str(mut self, json: &str) -> Self {
        if let Some(v) = extract_json_u32(json, "patch_size") {
            if v > 0 {
                self.patch_size = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "merge_size")
            .or_else(|| extract_json_u32(json, "spatial_merge_size"))
        {
            if v > 0 {
                self.merge_size = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "temporal_patch_size") {
            if v > 0 {
                self.temporal_patch_size = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "min_pixels")
            .or_else(|| extract_json_u32(json, "shortest_edge"))
        {
            if v > 0 {
                self.min_pixels = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "max_pixels")
            .or_else(|| extract_json_u32(json, "longest_edge"))
        {
            if v > 0 {
                self.max_pixels = v;
            }
        }
        if let Some(v) = extract_json_u32(json, "max_tokens_per_frame") {
            if v > 0 {
                self.max_tokens_per_frame = v;
            }
        }
        if let Some(arr) = extract_json_f32_array3(json, "image_mean") {
            self.image_mean = arr;
        }
        if let Some(arr) = extract_json_f32_array3(json, "image_std") {
            if arr.iter().all(|&s| s > 0.0 && s.is_finite()) {
                self.image_std = arr;
            }
        }
        self
    }

    /// Load and apply overrides from a `video_preprocessor_config.json` file on disk.
    pub fn with_video_preprocessor_json_file(self, path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Sm75Error::Vision(format!(
                "failed to read video preprocessor config '{}': {e}",
                path.as_ref().display()
            ))
        })?;
        Ok(self.with_video_preprocessor_json_str(&raw))
    }

    /// Spatial divisibility factor (`patch_size * merge_size`, `32` for Qwen4).
    #[inline]
    pub fn factor(&self) -> u32 {
        self.patch_size.saturating_mul(self.merge_size)
    }

    /// Flattened 3D patch width: `3 * temporal_patch_size * patch_size * patch_size`.
    #[inline]
    pub fn patch_dim(&self) -> usize {
        3 * (self.temporal_patch_size as usize)
            * (self.patch_size as usize)
            * (self.patch_size as usize)
    }
}

/// Single 3D temporal-pair video slice (`grid_thw = [1, out_h/patch, out_w/patch]`)
/// produced by `preprocess_video_frames` with midpoint timestamp and SHA-256 `pair_hash`.
#[derive(Debug, Clone)]
pub struct PreprocessedVideoSlice {
    pub slice: PreprocessedImage,
    pub midpoint_ts_sec: f32,
    pub num_merged_tokens: usize,
    pub pair_hash: [u8; 32],
}

pub(crate) struct VideoFramePlan {
    pub(crate) out_h: u32,
    pub(crate) out_w: u32,
    pub(crate) grid_thw: [u32; 3],
    pub(crate) num_merged_tokens: usize,
    pub(crate) pairs: Vec<(Vec<usize>, f32)>,
}

fn validate_video_preprocess_config(cfg: &VideoPreprocessConfig) -> Result<()> {
    if cfg.patch_size == 0
        || cfg.temporal_patch_size == 0
        || cfg.merge_size == 0
        || cfg.max_tokens_per_frame == 0
    {
        return Err(Sm75Error::Vision(
            "VideoPreprocessConfig patch_size, temporal_patch_size, merge_size, and max_tokens_per_frame must be > 0"
                .to_string(),
        ));
    }
    if cfg.min_pixels > cfg.max_pixels {
        return Err(Sm75Error::Vision(format!(
            "VideoPreprocessConfig min_pixels ({}) > max_pixels ({})",
            cfg.min_pixels, cfg.max_pixels
        )));
    }
    if cfg.image_std.iter().any(|&s| s <= 0.0 || !s.is_finite())
        || cfg.image_mean.iter().any(|&m| !m.is_finite())
    {
        return Err(Sm75Error::Vision(
            "VideoPreprocessConfig image_mean/image_std must be finite with image_std > 0"
                .to_string(),
        ));
    }
    Ok(())
}

/// Compute temporal-pair padding, uniform `(out_h, out_w)`, and midpoint timestamps for `video`
/// without resizing or allocating patch buffers.
pub(crate) fn plan_video_frames(
    video: &DecodedVideo,
    cfg: &VideoPreprocessConfig,
) -> Result<VideoFramePlan> {
    validate_video_preprocess_config(cfg)?;
    if video.frames.is_empty() {
        return Err(Sm75Error::Vision(
            "cannot preprocess empty DecodedVideo (0 frames)".to_string(),
        ));
    }

    let first = resolve_rgb(&video.frames[0])?;
    let src_h = first.height();
    let src_w = first.width();
    drop(first);

    let tp = cfg.temporal_patch_size as usize;
    let orig_len = video.frames.len();
    let fallback_fps = if video.fps.is_finite() && video.fps > 0.0 {
        video.fps.max(0.25)
    } else {
        2.0
    };

    let mut padded_indices: Vec<usize> = (0..orig_len).collect();
    let mut padded_ts: Vec<f32> = (0..orig_len)
        .map(|i| match video.timestamps_sec.get(i).copied() {
            Some(ts) if ts.is_finite() => ts,
            _ => (i as f32) / fallback_fps,
        })
        .collect();
    while padded_indices.len() % tp != 0 {
        padded_indices.push(orig_len - 1);
        let last_ts = *padded_ts.last().unwrap_or(&0.0);
        padded_ts.push(last_ts);
    }

    let padded_len = padded_indices.len();
    let factor = cfg.factor();
    let factor_sq = (factor as u64).saturating_mul(factor as u64);
    let per_frame_from_tokens = (cfg.max_tokens_per_frame as u64).saturating_mul(factor_sq);
    let per_frame_from_total = (cfg.max_pixels as u64) / (padded_len as u64);
    let eff_max_u64 = per_frame_from_tokens.min(per_frame_from_total);
    if eff_max_u64 < factor_sq {
        return Err(Sm75Error::Vision(format!(
            "video pixel budget too small for {padded_len} padded frames: max_pixels={}, factor={factor}",
            cfg.max_pixels
        )));
    }
    let eff_max = eff_max_u64.min(u32::MAX as u64) as u32;
    let eff_min = cfg.min_pixels.min(eff_max);

    let (out_h, out_w) = smart_resize(src_h, src_w, factor, eff_min, eff_max)?;
    let grid_h = out_h / cfg.patch_size;
    let grid_w = out_w / cfg.patch_size;
    let num_merged_tokens = ((grid_h / cfg.merge_size) * (grid_w / cfg.merge_size)) as usize;

    let num_pairs = padded_len / tp;
    let mut pairs = Vec::with_capacity(num_pairs);
    for k in 0..num_pairs {
        let base = k * tp;
        let idxs = padded_indices[base..base + tp].to_vec();
        let ts_sum: f32 = padded_ts[base..base + tp].iter().copied().sum();
        let midpoint_ts = ts_sum / (tp as f32);
        pairs.push((idxs, midpoint_ts));
    }

    Ok(VideoFramePlan {
        out_h,
        out_w,
        grid_thw: [1, grid_h, grid_w],
        num_merged_tokens,
        pairs,
    })
}

/// Deterministic SHA-256 digest over a temporal frame pair and target `(out_h, out_w)` for
/// collision-free `VisionEmbedCache` lookup/insert.
pub(crate) fn compute_video_pair_hash(
    video: &DecodedVideo,
    frame_indices: &[usize],
    out_h: u32,
    out_w: u32,
) -> Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-video-pair-v1:");
    hasher.update(out_h.to_le_bytes());
    hasher.update(out_w.to_le_bytes());
    hasher.update((frame_indices.len() as u32).to_le_bytes());
    for &idx in frame_indices {
        let frame = video.frames.get(idx).ok_or_else(|| {
            Sm75Error::Vision(format!(
                "video pair frame index {idx} out of bounds (frames={})",
                video.frames.len()
            ))
        })?;
        let resolved = resolve_rgb(frame)?;
        hasher.update(resolved.width().to_le_bytes());
        hasher.update(resolved.height().to_le_bytes());
        hasher.update(resolved.rgb_bytes());
    }
    Ok(hasher.finalize().into())
}

/// Resize (`CatmullRom` bicubic), normalize, and pack a single 3D temporal frame pair
/// (`frame_indices.len() == cfg.temporal_patch_size`) into a `PreprocessedVideoSlice` with
/// genuine temporal channels (`tp=0` from `frame[2k]`, `tp=1` from `frame[2k+1]`).
pub(crate) fn preprocess_video_pair(
    video: &DecodedVideo,
    frame_indices: &[usize],
    out_h: u32,
    out_w: u32,
    midpoint_ts_sec: f32,
    cfg: &VideoPreprocessConfig,
) -> Result<PreprocessedVideoSlice> {
    let t_patch = cfg.temporal_patch_size as usize;
    if frame_indices.len() != t_patch {
        return Err(Sm75Error::Vision(format!(
            "preprocess_video_pair expected {t_patch} frame indices, got {}",
            frame_indices.len()
        )));
    }
    let pair_hash = compute_video_pair_hash(video, frame_indices, out_h, out_w)?;

    // Resolve and resize each distinct frame index in this temporal bin at most once.
    let mut resized_rgb_bufs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(t_patch);
    let mut slot_buf_idx: Vec<usize> = Vec::with_capacity(t_patch);
    for &frame_idx in frame_indices {
        if let Some(pos) = resized_rgb_bufs.iter().position(|(i, _)| *i == frame_idx) {
            slot_buf_idx.push(pos);
            continue;
        }
        let frame = video.frames.get(frame_idx).ok_or_else(|| {
            Sm75Error::Vision(format!(
                "video frame index {frame_idx} out of bounds (frames={})",
                video.frames.len()
            ))
        })?;
        let resolved = resolve_rgb(frame)?;
        let src_w = resolved.width();
        let src_h = resolved.height();
        let src_rgb = resolved.rgb_bytes();
        let buf = if src_w == out_w && src_h == out_h {
            src_rgb.to_vec()
        } else {
            let view =
                ImageBuffer::<Rgb<u8>, &[u8]>::from_raw(src_w, src_h, src_rgb).ok_or_else(|| {
                    Sm75Error::Vision(format!(
                        "failed to construct RGB8 view for {src_w}x{src_h} video frame ({} bytes)",
                        src_rgb.len()
                    ))
                })?;
            image::imageops::resize(&view, out_w, out_h, FilterType::CatmullRom).into_raw()
        };
        slot_buf_idx.push(resized_rgb_bufs.len());
        resized_rgb_bufs.push((frame_idx, buf));
    }

    let p = cfg.patch_size as usize;
    let m = cfg.merge_size as usize;
    let grid_h = out_h / cfg.patch_size;
    let grid_w = out_w / cfg.patch_size;
    let num_bh = (grid_h / cfg.merge_size) as usize;
    let num_bw = (grid_w / cfg.merge_size) as usize;
    let num_merged = num_bh * num_bw;
    let num_patches = (grid_h as usize) * (grid_w as usize);
    let patch_dim = cfg.patch_dim();

    let mut norm_lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        let mean = cfg.image_mean[c];
        let inv_std = 1.0f32 / cfg.image_std[c];
        for v in 0..256 {
            norm_lut[c][v] = ((v as f32) / 255.0f32 - mean) * inv_std;
        }
    }

    let rw = out_w as usize;
    let mut patches_f32 = Vec::with_capacity(num_patches * patch_dim);
    // Genuine 3D temporal-pair layout: outer (bh, bw, mh, mw), inner (C=3, tp=0..t_patch, ph, pw).
    for bh in 0..num_bh {
        for bw in 0..num_bw {
            for mh in 0..m {
                for mw in 0..m {
                    let py_base = (bh * m + mh) * p;
                    let px_base = (bw * m + mw) * p;
                    for c in 0..3usize {
                        let lut = &norm_lut[c];
                        for &buf_idx in &slot_buf_idx {
                            let rgb_slice = resized_rgb_bufs[buf_idx].1.as_slice();
                            for ph in 0..p {
                                let row_base = (py_base + ph) * rw + px_base;
                                for pw in 0..p {
                                    let pix = rgb_slice[(row_base + pw) * 3 + c];
                                    patches_f32.push(lut[pix as usize]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let slice = PreprocessedImage {
        resized_height: out_h,
        resized_width: out_w,
        grid_thw: [1, grid_h, grid_w],
        num_merged_tokens: num_merged as u32,
        patches_f32,
        patch_dim,
        content_hash: pair_hash,
    };

    Ok(PreprocessedVideoSlice {
        slice,
        midpoint_ts_sec,
        num_merged_tokens: num_merged,
        pair_hash,
    })
}

/// Fast video token & midpoint timestamp estimator run before ViT execution so prompt builders
/// emit exact `<t.t seconds><|vision_start|><|video_pad|>*n<|vision_end|>` token spans.
pub fn estimate_video_frame_tokens(
    video: &DecodedVideo,
    cfg: &VideoPreprocessConfig,
) -> Result<Vec<(f32, usize)>> {
    let plan = plan_video_frames(video, cfg)?;
    Ok(plan
        .pairs
        .into_iter()
        .map(|(_, ts)| (ts, plan.num_merged_tokens))
        .collect())
}

/// Preprocess a `DecodedVideo` into official Qwen4 3D temporal-pair slices:
/// - Pads odd frame counts by repeating the final frame & timestamp.
/// - Computes uniform `(out_h, out_w)` (multiples of `patch_size * merge_size`) respecting both
///   per-frame `max_tokens_per_frame` and total video `max_pixels`.
/// - Packs each consecutive temporal pair `(frame[2k], frame[2k+1])` into genuine 3D patches
///   `(bh, bw, mh, mw) x (C=3, tp=0..2, ph, pw)` with `grid_thw = [1, out_h/p, out_w/p]`,
///   midpoint timestamp `0.5 * (ts[2k] + ts[2k+1])`, and deterministic SHA-256 `pair_hash`.
pub fn preprocess_video_frames(
    video: &DecodedVideo,
    cfg: &VideoPreprocessConfig,
) -> Result<Vec<PreprocessedVideoSlice>> {
    let plan = plan_video_frames(video, cfg)?;
    let mut out = Vec::with_capacity(plan.pairs.len());
    for (frame_indices, midpoint_ts) in &plan.pairs {
        out.push(preprocess_video_pair(
            video,
            frame_indices,
            plan.out_h,
            plan.out_w,
            *midpoint_ts,
            cfg,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod video_preprocess_tests {
    use super::*;
    use crate::decode::from_rgb_bytes;

    fn make_solid_frame(w: u32, h: u32, rgb: [u8; 3]) -> DecodedImage {
        let mut buf = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for _ in 0..(w as usize * h as usize) {
            buf.extend_from_slice(&rgb);
        }
        from_rgb_bytes(w, h, buf).unwrap()
    }

    #[test]
    fn video_preprocess_defaults_odd_padding_3d_temporal_layout_and_estimator() {
        let cfg = VideoPreprocessConfig::default();
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.temporal_patch_size, 2);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.min_pixels, 4096);
        assert_eq!(cfg.max_pixels, 25_165_824);
        assert_eq!(cfg.max_tokens_per_frame, 256);
        assert_eq!(cfg.image_mean, [0.5, 0.5, 0.5]);
        assert_eq!(cfg.image_std, [0.5, 0.5, 0.5]);

        // 3 frames (odd) -> padded to 4 frames ([0,1], [2,2]) => 2 temporal pairs!
        // Frame 0: R=255 (+1.0), G=0 (-1.0), B=0 (-1.0)
        // Frame 1: R=0 (-1.0), G=255 (+1.0), B=255 (+1.0)
        // Frame 2: R=128 (~0.004), G=128, B=0 (-1.0)
        let f0 = make_solid_frame(64, 64, [255, 0, 0]);
        let f1 = make_solid_frame(64, 64, [0, 255, 255]);
        let f2 = make_solid_frame(64, 64, [128, 128, 0]);
        let video = DecodedVideo {
            frames: vec![f0.clone(), f1.clone(), f2],
            timestamps_sec: vec![0.0, 0.5, 1.0],
            fps: 2.0,
            content_hash: [0x11; 32],
        };

        let est = estimate_video_frame_tokens(&video, &cfg).unwrap();
        let slices = preprocess_video_frames(&video, &cfg).unwrap();
        assert_eq!(est.len(), 2);
        assert_eq!(slices.len(), 2);
        assert!((est[0].0 - 0.25).abs() < 1e-6);
        assert!((est[1].0 - 1.0).abs() < 1e-6);
        assert_eq!(est[0].1, 4);
        assert_eq!(est[1].1, 4);

        for (i, s) in slices.iter().enumerate() {
            assert!((s.midpoint_ts_sec - est[i].0).abs() < 1e-6);
            assert_eq!(s.num_merged_tokens, est[i].1);
            assert_eq!(s.slice.grid_thw, [1, 4, 4]);
            assert_eq!(s.slice.num_merged_tokens, 4);
            assert_eq!(s.slice.patch_dim, 1536);
            assert_eq!(s.slice.patches_f32.len(), 16 * 1536);
            assert_eq!(s.slice.content_hash, s.pair_hash);
        }

        // Verify genuine 3D temporal channels in slice 0 patch 0:
        // Layout is (C=3, tp=0..2, ph=16, pw=16): each (c, tp) plane has 256 floats.
        let p0 = &slices[0].slice.patches_f32[..1536];
        // C=0 (R): tp=0 from f0 (+1.0), tp=1 from f1 (-1.0)
        assert!((p0[0] - 1.0).abs() < 1e-5);
        assert!((p0[255] - 1.0).abs() < 1e-5);
        assert!((p0[256] + 1.0).abs() < 1e-5);
        assert!((p0[511] + 1.0).abs() < 1e-5);
        // C=1 (G): tp=0 from f0 (-1.0), tp=1 from f1 (+1.0)
        assert!((p0[512] + 1.0).abs() < 1e-5);
        assert!((p0[768] - 1.0).abs() < 1e-5);
        // C=2 (B): tp=0 from f0 (-1.0), tp=1 from f1 (+1.0)
        assert!((p0[1024] + 1.0).abs() < 1e-5);
        assert!((p0[1280] - 1.0).abs() < 1e-5);

        // Swapping frame order changes pair_hash.
        let swapped = DecodedVideo {
            frames: vec![f1, f0],
            timestamps_sec: vec![0.0, 0.5],
            fps: 2.0,
            content_hash: [0x22; 32],
        };
        let swapped_slices = preprocess_video_frames(&swapped, &cfg).unwrap();
        assert_ne!(swapped_slices[0].pair_hash, slices[0].pair_hash);

        // Per-frame token budget & total video pixel budget clamping on high-res video.
        let hi_frame = make_solid_frame(1024, 576, [64, 128, 192]);
        let hi_video = DecodedVideo {
            frames: vec![hi_frame.clone(), hi_frame],
            timestamps_sec: vec![0.0, 0.5],
            fps: 2.0,
            content_hash: [0x33; 32],
        };
        let hi_est = estimate_video_frame_tokens(&hi_video, &cfg).unwrap();
        assert_eq!(hi_est.len(), 1);
        assert!(hi_est[0].1 <= cfg.max_tokens_per_frame as usize);

        // Parse video_preprocessor_config.json overrides.
        let vpp = VideoPreprocessConfig::default().with_video_preprocessor_json_str(
            r#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"size":{"shortest_edge":8192,"longest_edge":12582912},"max_tokens_per_frame":128}"#,
        );
        assert_eq!(vpp.min_pixels, 8192);
        assert_eq!(vpp.max_pixels, 12_582_912);
        assert_eq!(vpp.max_tokens_per_frame, 128);
    }
}
