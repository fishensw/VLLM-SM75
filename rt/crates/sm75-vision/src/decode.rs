//! Pure-Rust multimodal image decoder (JPEG / PNG / WebP, `data:image/<fmt>;base64,...`,
//! and local filesystem paths / `file://` URLs) enforcing the configurable per-prompt limit
//! (up to `MAX_VISION_IMAGES = 128`) and deterministic SHA-256 content hashing for multimodal
//! Radix prefix caching (`mm_block_hashes`).

use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use base64::Engine as _;
#[allow(deprecated)]
use image::io::Reader as IoImageReader;
use image::{DynamicImage, ImageDecoder as _, ImageError, ImageFormat, Limits};
use sha2::{Digest, Sha256};
use sm75_core::{DecodedImage, Result, Sm75Error};
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Hard maximum images supported per multimodal prompt (128-image SM75 runtime ceiling).
pub const MAX_VISION_IMAGES: u32 = 128;

/// Defensive maximum local image file size accepted by `decode_image_file` (64 MiB).
pub const MAX_IMAGE_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Hard maximum decoded image width (anti-decompression-bomb limit).
pub const MAX_IMAGE_WIDTH: u32 = 16_384;

/// Hard maximum decoded image height (anti-decompression-bomb limit).
pub const MAX_IMAGE_HEIGHT: u32 = 16_384;

/// Hard maximum total decoded pixel count (`width * height <= 64_000_000`).
pub const MAX_IMAGE_PIXELS: u64 = 64_000_000;

/// Hard maximum decoder memory allocation limit (256 MiB).
pub const MAX_IMAGE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

/// Build strict `image::Limits` guarding against decompression bombs and OOM.
pub fn default_image_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_WIDTH);
    limits.max_image_height = Some(MAX_IMAGE_HEIGHT);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC_BYTES);
    limits
}

/// Validate image header/buffer dimensions against SM75 hard bounds before pixel allocation.
pub fn validate_image_dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Sm75Error::Vision(format!(
            "invalid image dimensions {width}x{height}: width and height must be > 0"
        )));
    }
    if width > MAX_IMAGE_WIDTH || height > MAX_IMAGE_HEIGHT {
        return Err(Sm75Error::Vision(format!(
            "image dimensions {width}x{height} exceed maximum {MAX_IMAGE_WIDTH}x{MAX_IMAGE_HEIGHT}"
        )));
    }
    let pixels = (width as u64).checked_mul(height as u64).ok_or_else(|| {
        Sm75Error::Vision(format!("image dimensions {width}x{height} overflow u64"))
    })?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(Sm75Error::Vision(format!(
            "image pixel count {pixels} ({width}x{height}) exceeds maximum {MAX_IMAGE_PIXELS}"
        )));
    }
    Ok(())
}

/// Input image payload accepted by batch decoders.
#[derive(Debug, Clone, Copy)]
pub enum ImageInput<'a> {
    /// Raw encoded JPEG / PNG / WebP bytes.
    Bytes(&'a [u8]),
    /// Data URL in the form `data:image/<fmt>;base64,<payload>`.
    DataUrl(&'a str),
    /// Local filesystem path to a JPEG / PNG / WebP image.
    FilePath(&'a Path),
}

/// Canonical SHA-256 content digest over `(width, height, rgb_bytes)` for Radix prefix caching.
pub fn compute_image_content_hash(width: u32, height: u32, rgb_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-vision-rgb8-v1:");
    hasher.update(width.to_le_bytes());
    hasher.update(height.to_le_bytes());
    hasher.update(rgb_bytes);
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Format a 32-byte SHA-256 content digest as a lowercase 64-character hex string.
pub fn format_content_hash_hex(hash: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in hash {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute the canonical deterministic SHA-256 digest for a `DecodedImage`
/// (resolving raw encoded PNG/JPEG/WebP payloads transparently when needed).
pub fn compute_decoded_image_hash(img: &DecodedImage) -> Result<[u8; 32]> {
    Ok(resolve_rgb(img)?.content_hash())
}

/// Compute deterministic per-image SHA-256 digests (`mm_block_hashes`) for
/// `0..=MAX_VISION_IMAGES` (128) images, ready for direct injection into
/// `RadixPrefixCache` / `compute_block_hashes` keys.
pub fn compute_images_mm_block_hashes(images: &[DecodedImage]) -> Result<Vec<[u8; 32]>> {
    validate_image_count(images.len(), MAX_VISION_IMAGES)?;
    let mut hashes = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        let h = compute_decoded_image_hash(img)
            .map_err(|e| Sm75Error::Vision(format!("image[{idx}] hash: {e}")))?;
        hashes.push(h);
    }
    Ok(hashes)
}

/// Enforce the per-prompt image cap (`count <= max_images <= MAX_VISION_IMAGES`).
pub fn validate_image_count(count: usize, max_images: u32) -> Result<()> {
    let cap = max_images.min(MAX_VISION_IMAGES) as usize;
    if count > cap {
        return Err(Sm75Error::Vision(format!(
            "prompt contains {count} images, exceeding maximum {cap} images per prompt"
        )));
    }
    Ok(())
}

/// Construct a validated `DecodedImage` directly from row-major RGB8 pixel bytes.
pub fn from_rgb_bytes(width: u32, height: u32, rgb_bytes: Vec<u8>) -> Result<DecodedImage> {
    validate_image_dimensions(width, height)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            Sm75Error::Vision(format!("image dimensions {width}x{height} overflow usize"))
        })?;
    if rgb_bytes.len() != expected {
        return Err(Sm75Error::Vision(format!(
            "RGB8 buffer length {} does not match {}x{}x3 ({expected})",
            rgb_bytes.len(),
            width,
            height
        )));
    }
    let content_hash = compute_image_content_hash(width, height, &rgb_bytes);
    Ok(DecodedImage {
        width,
        height,
        rgb_bytes,
        content_hash,
    })
}

/// Decode raw JPEG, PNG, or WebP bytes into a canonical RGB8 `DecodedImage` with SHA-256 digest.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage> {
    decode_image_bytes_with_hint(bytes, None)
}

enum DecodeFailure {
    Limit(Sm75Error),
    Other(Sm75Error),
}

#[allow(deprecated)]
fn decode_with_format_and_limits(
    bytes: &[u8],
    fmt: ImageFormat,
) -> std::result::Result<DynamicImage, DecodeFailure> {
    let mut reader = IoImageReader::with_format(Cursor::new(bytes), fmt);
    reader.limits(default_image_limits());
    let decoder = reader.into_decoder().map_err(|e| match e {
        ImageError::Limits(_) => DecodeFailure::Limit(Sm75Error::Vision(format!(
            "image {fmt:?} rejected by decode limits: {e}"
        ))),
        other => DecodeFailure::Other(Sm75Error::Vision(format!(
            "failed to initialize {fmt:?} decoder: {other}"
        ))),
    })?;
    let (width, height) = decoder.dimensions();
    validate_image_dimensions(width, height).map_err(DecodeFailure::Limit)?;
    DynamicImage::from_decoder(decoder).map_err(|e| match e {
        ImageError::Limits(_) => DecodeFailure::Limit(Sm75Error::Vision(format!(
            "image {fmt:?} exceeded decode memory limits: {e}"
        ))),
        other => DecodeFailure::Other(Sm75Error::Vision(format!(
            "failed to decode {fmt:?} image bytes: {other}"
        ))),
    })
}

fn decode_image_bytes_with_hint(
    bytes: &[u8],
    format_hint: Option<ImageFormat>,
) -> Result<DecodedImage> {
    if bytes.is_empty() {
        return Err(Sm75Error::Vision("empty image byte payload".to_string()));
    }
    let guessed = image::guess_format(bytes).ok();
    let primary = match (guessed, format_hint) {
        (Some(g), _) => g,
        (None, Some(h)) => h,
        (None, None) => {
            return Err(Sm75Error::Vision(
                "failed to decode image bytes (expected JPEG/PNG/WebP): unrecognized image format"
                    .to_string(),
            ));
        }
    };
    let dyn_img = match decode_with_format_and_limits(bytes, primary) {
        Ok(img) => img,
        Err(DecodeFailure::Limit(e)) => return Err(e),
        Err(DecodeFailure::Other(first_err)) => match format_hint {
            Some(hint) if hint != primary => match decode_with_format_and_limits(bytes, hint) {
                Ok(img) => img,
                Err(DecodeFailure::Limit(e)) | Err(DecodeFailure::Other(e)) => return Err(e),
            },
            _ => return Err(first_err),
        },
    };

    let rgb = dyn_img.to_rgb8();
    let (width, height) = rgb.dimensions();
    from_rgb_bytes(width, height, rgb.into_raw())
}

fn decode_base64_payload(payload: &str) -> Result<Vec<u8>> {
    let cleaned: Vec<u8> = payload
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return Err(Sm75Error::Vision("empty base64 image payload".to_string()));
    }
    let decoded = STANDARD
        .decode(&cleaned)
        .or_else(|_| STANDARD_NO_PAD.decode(&cleaned))
        .or_else(|_| URL_SAFE.decode(&cleaned))
        .or_else(|_| URL_SAFE_NO_PAD.decode(&cleaned))
        .map_err(|e| Sm75Error::Vision(format!("invalid base64 image payload: {e}")))?;
    if decoded.len() > MAX_IMAGE_FILE_BYTES {
        return Err(Sm75Error::Vision(format!(
            "base64 image payload decoded size {} bytes exceeds maximum {MAX_IMAGE_FILE_BYTES} bytes",
            decoded.len()
        )));
    }
    Ok(decoded)
}

fn parse_data_url_mime_format(subtype: &str) -> Result<Option<ImageFormat>> {
    match subtype {
        "jpeg" | "jpg" => Ok(Some(ImageFormat::Jpeg)),
        "png" => Ok(Some(ImageFormat::Png)),
        "webp" => Ok(Some(ImageFormat::WebP)),
        "*" | "octet-stream" => Ok(None),
        other => Err(Sm75Error::Vision(format!(
            "unsupported image MIME subtype 'image/{other}'; expected jpeg, png, or webp"
        ))),
    }
}

/// Decode a `data:image/<fmt>;base64,...` data URL into a canonical RGB8 `DecodedImage`.
pub fn decode_image_data_url(data_url: &str) -> Result<DecodedImage> {
    let trimmed = data_url.trim();
    let Some((meta, payload)) = trimmed.split_once(',') else {
        return Err(Sm75Error::Vision(
            "image data URL missing ',' separator (expected data:image/<fmt>;base64,<payload>)"
                .to_string(),
        ));
    };
    let meta_lower = meta.to_ascii_lowercase();
    let Some(rest) = meta_lower.strip_prefix("data:image/") else {
        return Err(Sm75Error::Vision(format!(
            "unsupported image URL scheme '{meta}'; expected data:image/<fmt>;base64,..."
        )));
    };
    let mut parts = rest.split(';');
    let subtype = parts.next().unwrap_or("").trim();
    let has_base64 = parts.any(|p| p.trim() == "base64");
    if subtype.is_empty() || !has_base64 {
        return Err(Sm75Error::Vision(format!(
            "invalid image data URL header '{meta}'; expected data:image/<fmt>;base64,..."
        )));
    }
    let hint = parse_data_url_mime_format(subtype)?;
    let raw_bytes = decode_base64_payload(payload)?;
    decode_image_bytes_with_hint(&raw_bytes, hint)
}

fn infer_format_from_path(path: &Path) -> Option<ImageFormat> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => Some(ImageFormat::Jpeg),
        "png" => Some(ImageFormat::Png),
        "webp" => Some(ImageFormat::WebP),
        _ => None,
    }
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_utf8(input: &str) -> Result<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(Sm75Error::Vision(format!(
                    "truncated percent-escape in file URL '{input}'"
                )));
            }
            let Some(hi) = decode_hex_nibble(bytes[i + 1]) else {
                return Err(Sm75Error::Vision(format!(
                    "invalid percent-escape in file URL '{input}'"
                )));
            };
            let Some(lo) = decode_hex_nibble(bytes[i + 2]) else {
                return Err(Sm75Error::Vision(format!(
                    "invalid percent-escape in file URL '{input}'"
                )));
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|e| Sm75Error::Vision(format!("non-UTF-8 file URL path '{input}': {e}")))
}

pub(crate) fn parse_file_url_to_path(url: &str) -> Result<PathBuf> {
    let rest = url
        .get(7..)
        .ok_or_else(|| Sm75Error::Vision("invalid file:// image URL".to_string()))?;
    let path_part = if rest
        .get(..10)
        .is_some_and(|s| s.eq_ignore_ascii_case("localhost/"))
    {
        &rest[9..]
    } else {
        rest
    };
    let decoded = percent_decode_utf8(path_part)?;
    if decoded.is_empty() {
        return Err(Sm75Error::Vision("empty file:// image URL path".to_string()));
    }
    #[cfg(windows)]
    {
        let b = decoded.as_bytes();
        if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
            return Ok(PathBuf::from(&decoded[1..]));
        }
    }
    Ok(PathBuf::from(decoded))
}

/// Decode a local JPEG, PNG, or WebP image file into a canonical RGB8 `DecodedImage`
/// with deterministic SHA-256 content digest.
pub fn decode_image_file(path: impl AsRef<Path>) -> Result<DecodedImage> {
    let path = path.as_ref();
    let meta = std::fs::metadata(path).map_err(|e| {
        Sm75Error::Vision(format!(
            "failed to stat local image file '{}': {e}",
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(Sm75Error::Vision(format!(
            "local image path '{}' is not a regular file",
            path.display()
        )));
    }
    if meta.len() == 0 {
        return Err(Sm75Error::Vision(format!(
            "local image file '{}' is empty",
            path.display()
        )));
    }
    if meta.len() > MAX_IMAGE_FILE_BYTES as u64 {
        return Err(Sm75Error::Vision(format!(
            "local image file '{}' size {} bytes exceeds maximum {} bytes",
            path.display(),
            meta.len(),
            MAX_IMAGE_FILE_BYTES
        )));
    }
    let bytes = std::fs::read(path).map_err(|e| {
        Sm75Error::Vision(format!(
            "failed to read local image file '{}': {e}",
            path.display()
        ))
    })?;
    let hint = infer_format_from_path(path);
    decode_image_bytes_with_hint(&bytes, hint)
}

/// Unified decoder for OpenAI `image_url.url` values: accepts `data:image/<fmt>;base64,...`,
/// `file:///...` local file URLs, or local filesystem paths. Explicitly rejects unsupported
/// remote network schemes (`http://`, `https://`, etc.).
pub fn decode_image_url_or_path(source: &str) -> Result<DecodedImage> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(Sm75Error::Vision("empty image source".to_string()));
    }
    if trimmed
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        return decode_image_data_url(trimmed);
    }
    if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("file://"))
    {
        let path = parse_file_url_to_path(trimmed)?;
        return decode_image_file(&path);
    }
    if let Some(idx) = trimmed.find("://") {
        let scheme = &trimmed[..idx];
        if !scheme.is_empty()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
        {
            return Err(Sm75Error::Vision(format!(
                "unsupported remote image URL scheme '{scheme}://'; expected data:image/<fmt>;base64,... or local file path"
            )));
        }
    }
    decode_image_file(Path::new(trimmed))
}

/// Decode up to `min(max_images, MAX_VISION_IMAGES)` mixed raw-byte / data-URL / local-path inputs.
pub fn decode_images_with_limit(
    inputs: &[ImageInput<'_>],
    max_images: u32,
) -> Result<Vec<DecodedImage>> {
    validate_image_count(inputs.len(), max_images)?;
    let mut out = Vec::with_capacity(inputs.len());
    for (idx, input) in inputs.iter().enumerate() {
        let img = match *input {
            ImageInput::Bytes(b) => decode_image_bytes(b),
            ImageInput::DataUrl(u) => decode_image_data_url(u),
            ImageInput::FilePath(p) => decode_image_file(p),
        }
        .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))?;
        out.push(img);
    }
    Ok(out)
}

/// Decode up to `MAX_VISION_IMAGES` (128) mixed raw-byte / data-URL / local-path inputs.
pub fn decode_images(inputs: &[ImageInput<'_>]) -> Result<Vec<DecodedImage>> {
    decode_images_with_limit(inputs, MAX_VISION_IMAGES)
}

/// Decode up to `min(max_images, MAX_VISION_IMAGES)` raw JPEG / PNG / WebP byte slices.
pub fn decode_image_bytes_batch_with_limit(
    inputs: &[&[u8]],
    max_images: u32,
) -> Result<Vec<DecodedImage>> {
    validate_image_count(inputs.len(), max_images)?;
    let mut out = Vec::with_capacity(inputs.len());
    for (idx, bytes) in inputs.iter().enumerate() {
        let img = decode_image_bytes(bytes)
            .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))?;
        out.push(img);
    }
    Ok(out)
}

/// Decode up to `MAX_VISION_IMAGES` (128) raw JPEG / PNG / WebP byte slices.
pub fn decode_image_bytes_batch(inputs: &[&[u8]]) -> Result<Vec<DecodedImage>> {
    decode_image_bytes_batch_with_limit(inputs, MAX_VISION_IMAGES)
}

/// Decode up to `min(max_images, MAX_VISION_IMAGES)` `data:image/<fmt>;base64,...` data URLs.
pub fn decode_image_data_urls_with_limit(
    urls: &[&str],
    max_images: u32,
) -> Result<Vec<DecodedImage>> {
    validate_image_count(urls.len(), max_images)?;
    let mut out = Vec::with_capacity(urls.len());
    for (idx, url) in urls.iter().enumerate() {
        let img = decode_image_data_url(url)
            .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))?;
        out.push(img);
    }
    Ok(out)
}

/// Decode up to `MAX_VISION_IMAGES` (128) `data:image/<fmt>;base64,...` data URLs.
pub fn decode_image_data_urls(urls: &[&str]) -> Result<Vec<DecodedImage>> {
    decode_image_data_urls_with_limit(urls, MAX_VISION_IMAGES)
}

/// Decode up to `min(max_images, MAX_VISION_IMAGES)` mixed `data:image/...;base64,...` URLs,
/// `file://` URLs, or local image paths (primary batch entry point for OpenAI multimodal API ingestion).
pub fn decode_image_sources_with_limit(
    sources: &[&str],
    max_images: u32,
) -> Result<Vec<DecodedImage>> {
    validate_image_count(sources.len(), max_images)?;
    let mut out = Vec::with_capacity(sources.len());
    for (idx, src) in sources.iter().enumerate() {
        let img = decode_image_url_or_path(src)
            .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))?;
        out.push(img);
    }
    Ok(out)
}

/// Decode up to `MAX_VISION_IMAGES` (128) mixed `data:image/...;base64,...` URLs, `file://` URLs,
/// or local image paths (primary batch entry point for OpenAI multimodal API ingestion).
pub fn decode_image_sources(sources: &[&str]) -> Result<Vec<DecodedImage>> {
    decode_image_sources_with_limit(sources, MAX_VISION_IMAGES)
}

/// Zero-copy view or decoded fallback for a `DecodedImage` passed into preprocessing.
pub(crate) enum ResolvedRgb<'a> {
    Borrowed {
        width: u32,
        height: u32,
        rgb: &'a [u8],
        content_hash: [u8; 32],
    },
    Owned(DecodedImage),
}

impl<'a> ResolvedRgb<'a> {
    #[inline]
    pub(crate) fn width(&self) -> u32 {
        match self {
            Self::Borrowed { width, .. } => *width,
            Self::Owned(d) => d.width,
        }
    }

    #[inline]
    pub(crate) fn height(&self) -> u32 {
        match self {
            Self::Borrowed { height, .. } => *height,
            Self::Owned(d) => d.height,
        }
    }

    #[inline]
    pub(crate) fn rgb_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed { rgb, .. } => rgb,
            Self::Owned(d) => &d.rgb_bytes,
        }
    }

    #[inline]
    pub(crate) fn content_hash(&self) -> [u8; 32] {
        match self {
            Self::Borrowed { content_hash, .. } => *content_hash,
            Self::Owned(d) => d.content_hash,
        }
    }
}

/// Resolve a `DecodedImage` into validated RGB8 pixels + canonical SHA-256 digest.
///
/// If `img.rgb_bytes` already holds `width * height * 3` RGB8 bytes, borrows it with zero copy
/// and computes the canonical SHA-256 digest (ensuring pixel mutations always alter the hash).
/// If `img.rgb_bytes` holds raw encoded PNG/JPEG/WebP bytes (e.g. from lightweight HTTP ingest),
/// decodes it automatically.
pub(crate) fn resolve_rgb(img: &DecodedImage) -> Result<ResolvedRgb<'_>> {
    let expected = (img.width as usize)
        .checked_mul(img.height as usize)
        .and_then(|n| n.checked_mul(3));
    if img.width > 0 && img.height > 0 && expected == Some(img.rgb_bytes.len()) {
        let content_hash = compute_image_content_hash(img.width, img.height, &img.rgb_bytes);
        return Ok(ResolvedRgb::Borrowed {
            width: img.width,
            height: img.height,
            rgb: &img.rgb_bytes,
            content_hash,
        });
    }
    if !img.rgb_bytes.is_empty() {
        if let Ok(decoded) = decode_image_bytes(&img.rgb_bytes) {
            return Ok(ResolvedRgb::Owned(decoded));
        }
    }
    Err(Sm75Error::Vision(format!(
        "invalid DecodedImage ({}x{}, {} bytes): neither valid RGB8 nor decodable JPEG/PNG/WebP",
        img.width,
        img.height,
        img.rgb_bytes.len()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, Rgb, RgbImage};
    use std::io::Cursor;

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xffff_ffff;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        let crc = crc32_ieee(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    /// Build a minimal valid PNG header claiming arbitrary `(width, height)` with tiny IDAT.
    fn make_synthetic_png_bomb_header(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = 8; // bit depth
        ihdr[9] = 2; // RGB
        push_png_chunk(&mut out, b"IHDR", &ihdr);
        push_png_chunk(&mut out, b"IDAT", &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]);
        push_png_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn image_limits_reject_oversized_dimensions_and_pixel_bombs_before_alloc() {
        let limits = default_image_limits();
        assert_eq!(limits.max_image_width, Some(16_384));
        assert_eq!(limits.max_image_height, Some(16_384));
        assert_eq!(limits.max_alloc, Some(256 * 1024 * 1024));

        // Direct dimension validator checks
        assert!(validate_image_dimensions(1, 1).is_ok());
        assert!(validate_image_dimensions(8000, 8000).is_ok()); // 64,000,000 exact boundary
        assert!(validate_image_dimensions(0, 10).is_err());
        assert!(validate_image_dimensions(10, 0).is_err());
        assert!(validate_image_dimensions(16_385, 1).is_err());
        assert!(validate_image_dimensions(1, 16_385).is_err());
        assert!(validate_image_dimensions(10_000, 10_000).is_err()); // 100M px > 64M px
        assert!(validate_image_dimensions(8001, 8000).is_err()); // 64,008,000 px > 64M px

        // Header-only bomb rejection via image::Limits + validate_image_dimensions
        let wide_bomb = make_synthetic_png_bomb_header(16_385, 1);
        assert!(decode_image_bytes(&wide_bomb).is_err());
        let tall_bomb = make_synthetic_png_bomb_header(1, 16_385);
        assert!(decode_image_bytes(&tall_bomb).is_err());
        let px_bomb = make_synthetic_png_bomb_header(10_000, 10_000);
        let err = decode_image_bytes(&px_bomb).unwrap_err();
        assert!(
            err.to_string().contains("pixel count") || err.to_string().contains("limits"),
            "unexpected bomb error: {err}"
        );

        // Even with a wrong format hint, limit errors must fail immediately without bypassing limits.
        let err_hint = decode_image_bytes_with_hint(&px_bomb, Some(ImageFormat::Jpeg)).unwrap_err();
        assert!(
            err_hint.to_string().contains("pixel count")
                || err_hint.to_string().contains("limits"),
            "unexpected hinted bomb error: {err_hint}"
        );

        // from_rgb_bytes also enforces bounds without allocating beyond limits
        assert!(from_rgb_bytes(16_385, 1, vec![0; 16_385 * 3]).is_err());
    }

    #[test]
    fn decode_valid_png_jpeg_and_webp_with_limits() {
        let mut rgb = RgbImage::new(16, 12);
        for y in 0..12 {
            for x in 0..16 {
                rgb.put_pixel(x, y, Rgb([(x * 15) as u8, (y * 20) as u8, 64]));
            }
        }
        for fmt in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let mut cursor = Cursor::new(Vec::new());
            DynamicImage::ImageRgb8(rgb.clone())
                .write_to(&mut cursor, fmt)
                .expect("encode test image");
            let encoded = cursor.into_inner();
            let decoded = decode_image_bytes(&encoded).expect("decode with limits");
            assert_eq!((decoded.width, decoded.height), (16, 12));
            assert_eq!(decoded.rgb_bytes.len(), 16 * 12 * 3);
        }
    }

    #[test]
    fn decode_non_ascii_utf8_chinese_paths_never_panic() {
        // Byte offsets 5, 7, 10 fall mid-codepoint in UTF-8 Chinese strings ("测试.png")
        assert!(matches!(
            decode_image_url_or_path("测试.png"),
            Err(Sm75Error::Vision(_))
        ));
        assert!(matches!(
            decode_image_url_or_path("file://测试图片路径/测试.png"),
            Err(Sm75Error::Vision(_))
        ));

        // Round-trip actual PNG stored under a Chinese filename (both path and file:// URL)
        let mut rgb = RgbImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                rgb.put_pixel(x, y, Rgb([(x * 7) as u8, (y * 5) as u8, 128]));
            }
        }
        let mut cursor = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(rgb)
            .write_to(&mut cursor, ImageFormat::Png)
            .expect("encode test png");
        let png_bytes = cursor.into_inner();
        let expected = decode_image_bytes(&png_bytes).unwrap();

        let tmp_path = std::env::temp_dir().join(format!(
            "sm75_测试_{}.png",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &png_bytes).expect("write chinese temp png");
        let path_str = tmp_path.to_string_lossy().to_string();
        let dec_path = decode_image_url_or_path(&path_str).unwrap();
        assert_eq!(dec_path.content_hash, expected.content_hash);

        let file_url = if path_str.starts_with('/') {
            format!("file://{path_str}")
        } else {
            format!("file:///{}", path_str.replace('\\', "/"))
        };
        let dec_url = decode_image_url_or_path(&file_url).unwrap();
        assert_eq!(dec_url.content_hash, expected.content_hash);

        let _ = std::fs::remove_file(&tmp_path);
    }
}
