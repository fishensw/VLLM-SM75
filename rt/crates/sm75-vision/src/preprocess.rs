//! PIL/torchvision-aligned Qwen-VL dynamic resolution `smart_resize`, bicubic (`CatmullRom`)
//! resizing, Qwen3/Qwen3.8/Qwen4 (`[0.5, 0.5, 0.5]`) & legacy CLIP normalization, temporal
//! duplication, and spatial-merge patchification.

use crate::decode::resolve_rgb;
use image::imageops::FilterType;
use image::{ImageBuffer, Rgb};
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
