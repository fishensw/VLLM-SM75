//! Multimodal video decoding for `sm75-vision` supporting both pre-extracted frame lists and
//! local/base64 video containers decoded through external `ffprobe` / `ffmpeg` subprocesses with
//! bounded memory, strict wall-clock timeouts, SSRF rejection, and RAII temp-file cleanup.

use crate::decode::{decode_image_url_or_path, from_rgb_bytes, parse_file_url_to_path};
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use base64::Engine as _;
use sha2::{Digest, Sha256};
use sm75_core::config::{
    DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_MAX_FRAMES, MAX_CONFIG_VIDEOS_PER_PROMPT,
    MAX_CONFIG_VIDEO_FRAMES,
};
use sm75_core::step::DecodedVideo;
use sm75_core::{DecodedImage, Result, Sm75Error};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default maximum accepted encoded video payload size (128 MiB).
pub const DEFAULT_MAX_VIDEO_FILE_BYTES: usize = 128 * 1024 * 1024;

/// Default wall-clock timeout in seconds for `ffprobe` + `ffmpeg` subprocesses.
pub const DEFAULT_VIDEO_DECODE_TIMEOUT_SECS: u64 = 30;

/// Maximum scaled landscape width (`<= 1024x576`, `<= 720p`, even dimensions).
pub const MAX_VIDEO_SCALED_LONG_SIDE: u32 = 1024;

/// Maximum scaled landscape height (`<= 1024x576`, `<= 720p`, even dimensions).
pub const MAX_VIDEO_SCALED_SHORT_SIDE: u32 = 576;

const MAX_STDERR_BYTES: usize = 64 * 1024;
const MAX_FFPROBE_STDOUT_BYTES: usize = 1024 * 1024;
const READ_CHUNK_BYTES: usize = 64 * 1024;

static VIDEO_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Configuration governing video frame extraction, file size bounds, timeouts, and binaries.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoDecodeConfig {
    pub fps: f32,
    pub max_frames: u32,
    pub max_file_bytes: usize,
    pub timeout_secs: u64,
    pub ffmpeg_bin: Option<String>,
    pub ffprobe_bin: Option<String>,
}

impl Default for VideoDecodeConfig {
    fn default() -> Self {
        Self {
            fps: DEFAULT_VIDEO_FPS,
            max_frames: DEFAULT_VIDEO_MAX_FRAMES,
            max_file_bytes: DEFAULT_MAX_VIDEO_FILE_BYTES,
            timeout_secs: DEFAULT_VIDEO_DECODE_TIMEOUT_SECS,
            ffmpeg_bin: None,
            ffprobe_bin: None,
        }
    }
}

/// Video input representation accepted by `decode_video_source`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoInputSource {
    /// Ordered list of frame image sources (`data:image/...;base64,...`, `file://`, or local path).
    FrameList(Vec<String>),
    /// Single video container supplied as `data:video/<fmt>;base64,...`, `file://`, or local path.
    DataUrlOrPath(String),
}

/// Enforce the per-prompt video cap (`count <= min(max_videos, MAX_CONFIG_VIDEOS_PER_PROMPT)`).
pub fn validate_video_count(count: usize, max_videos: u32) -> Result<()> {
    let cap = max_videos.min(MAX_CONFIG_VIDEOS_PER_PROMPT) as usize;
    if count > cap {
        return Err(Sm75Error::Vision(format!(
            "prompt contains {count} videos, exceeding maximum {cap} videos per prompt"
        )));
    }
    Ok(())
}

/// Deterministic SHA-256 content digest over decoded video frames and their timestamps.
pub fn compute_video_content_hash(frames: &[DecodedImage], timestamps_sec: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-vision-video-v1:");
    hasher.update((frames.len() as u64).to_le_bytes());
    for (idx, frame) in frames.iter().enumerate() {
        hasher.update(frame.width.to_le_bytes());
        hasher.update(frame.height.to_le_bytes());
        hasher.update(frame.content_hash);
        let ts = timestamps_sec.get(idx).copied().unwrap_or(0.0);
        let canonical_ts = if ts == 0.0 {
            0.0f32.to_bits()
        } else {
            ts.to_bits()
        };
        hasher.update(canonical_ts.to_le_bytes());
    }
    hasher.finalize().into()
}

/// Compute effective sampling FPS so videos longer than `max_frames / target_fps` span the full
/// duration uniformly within `max_frames`.
pub fn compute_effective_fps(duration_sec: Option<f32>, target_fps: f32, max_frames: u32) -> f32 {
    let base = target_fps.max(1e-4);
    if let Some(dur) = duration_sec {
        if dur.is_finite() && dur > 0.0 && dur * base > (max_frames as f32) {
            return ((max_frames as f32) / dur).max(1e-4);
        }
    }
    base
}

/// Compute exact even output `(out_w, out_h)` bounded to `<= 1024x576` (landscape) or `<= 576x1024`
/// (portrait) preserving aspect ratio without upscaling small videos, so each raw RGB24 frame is
/// strictly `out_w * out_h * 3` bytes.
pub fn compute_scaled_video_dims(src_w: u32, src_h: u32) -> Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(Sm75Error::Vision(format!(
            "invalid video dimensions {src_w}x{src_h}: width and height must be > 0"
        )));
    }
    let (max_w, max_h) = if src_w >= src_h {
        (MAX_VIDEO_SCALED_LONG_SIDE, MAX_VIDEO_SCALED_SHORT_SIDE)
    } else {
        (MAX_VIDEO_SCALED_SHORT_SIDE, MAX_VIDEO_SCALED_LONG_SIDE)
    };
    let scale = ((max_w as f64) / (src_w as f64))
        .min((max_h as f64) / (src_h as f64))
        .min(1.0);
    let raw_w = ((src_w as f64) * scale).round() as u32;
    let raw_h = ((src_h as f64) * scale).round() as u32;
    let out_w = (raw_w.min(max_w) & !1).max(2);
    let out_h = (raw_h.min(max_h) & !1).max(2);
    Ok((out_w, out_h))
}

/// Decode a `VideoInputSource` (either `FrameList` or local/base64 `DataUrlOrPath`) into a
/// validated `DecodedVideo` with RGB8 frames, per-frame timestamps, effective FPS, and SHA-256.
pub fn decode_video_source(
    source: &VideoInputSource,
    cfg: &VideoDecodeConfig,
) -> Result<DecodedVideo> {
    validate_decode_config(cfg)?;
    match source {
        VideoInputSource::FrameList(items) => decode_frame_list(items, cfg),
        VideoInputSource::DataUrlOrPath(raw) => decode_container_source(raw, cfg),
    }
}

fn validate_decode_config(cfg: &VideoDecodeConfig) -> Result<()> {
    if !cfg.fps.is_finite() || cfg.fps <= 0.0 || cfg.fps > 60.0 {
        return Err(Sm75Error::Vision(format!(
            "invalid video decode fps {}: must be finite and in (0.0, 60.0]",
            cfg.fps
        )));
    }
    if cfg.max_frames == 0 || cfg.max_frames > MAX_CONFIG_VIDEO_FRAMES {
        return Err(Sm75Error::Vision(format!(
            "invalid video max_frames {}: must be in [1, {MAX_CONFIG_VIDEO_FRAMES}]",
            cfg.max_frames
        )));
    }
    if cfg.max_file_bytes == 0 {
        return Err(Sm75Error::Vision(
            "invalid video max_file_bytes: must be > 0".to_string(),
        ));
    }
    if cfg.timeout_secs == 0 {
        return Err(Sm75Error::Vision(
            "invalid video timeout_secs: must be > 0".to_string(),
        ));
    }
    Ok(())
}

/// Compute uniformly spaced indices in `0..total` of length `min(total, max_frames)`,
/// strictly preserving index `0` and index `total - 1` when subsampling.
fn uniform_subsample_indices(total: usize, max_frames: usize) -> Vec<usize> {
    if total <= max_frames {
        return (0..total).collect();
    }
    if max_frames == 1 {
        return vec![0];
    }
    let last = (total - 1) as f64;
    let denom = (max_frames - 1) as f64;
    (0..max_frames)
        .map(|i| ((i as f64) * last / denom).round() as usize)
        .collect()
}

fn decode_frame_list(items: &[String], cfg: &VideoDecodeConfig) -> Result<DecodedVideo> {
    if items.is_empty() {
        return Err(Sm75Error::Vision(
            "video frame list is empty; at least 1 frame is required".to_string(),
        ));
    }
    let selected = uniform_subsample_indices(items.len(), cfg.max_frames as usize);
    let eff_fps = cfg.fps.max(0.25);
    let mut frames = Vec::with_capacity(selected.len());
    let mut timestamps_sec = Vec::with_capacity(selected.len());
    for (out_idx, orig_idx) in selected.into_iter().enumerate() {
        let img = decode_image_url_or_path(&items[orig_idx]).map_err(|e| {
            Sm75Error::Vision(format!(
                "video frame[{out_idx}] (source index {orig_idx}): {e}"
            ))
        })?;
        frames.push(img);
        timestamps_sec.push((orig_idx as f32) / eff_fps);
    }
    let content_hash = compute_video_content_hash(&frames, &timestamps_sec);
    Ok(DecodedVideo {
        frames,
        timestamps_sec,
        fps: eff_fps,
        content_hash,
    })
}

/// RAII temporary file guard removing the backing file on exit, error, or panic unwind.
struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// RAII child process guard ensuring killed/reaped subprocess cleanup on unwind.
struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn as_mut(&mut self) -> Option<&mut Child> {
        self.child.as_mut()
    }

    fn mark_exited(&mut self) {
        self.child = None;
    }

    fn kill_and_wait(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

fn parse_video_data_url_ext(subtype: &str) -> Result<&'static str> {
    match subtype {
        "mp4" => Ok("mp4"),
        "webm" => Ok("webm"),
        "quicktime" | "mov" => Ok("mov"),
        "x-matroska" | "mkv" => Ok("mkv"),
        "x-msvideo" | "avi" => Ok("avi"),
        "mpeg" => Ok("mpeg"),
        "octet-stream" => Ok("bin"),
        other => Err(Sm75Error::Vision(format!(
            "unsupported video MIME subtype 'video/{other}'; expected mp4, webm, quicktime/mov, mkv, avi, mpeg, or octet-stream"
        ))),
    }
}

fn decode_video_data_url_bytes(data_url: &str, max_file_bytes: usize) -> Result<(&'static str, Vec<u8>)> {
    let Some((meta, payload)) = data_url.split_once(',') else {
        return Err(Sm75Error::Vision(
            "video data URL missing ',' separator (expected data:video/<fmt>;base64,<payload>)"
                .to_string(),
        ));
    };
    let meta_lower = meta.to_ascii_lowercase();
    let Some(rest) = meta_lower.strip_prefix("data:video/") else {
        return Err(Sm75Error::Vision(format!(
            "unsupported video URL scheme '{meta}'; expected data:video/<fmt>;base64,..."
        )));
    };
    let mut parts = rest.split(';');
    let subtype = parts.next().unwrap_or("").trim();
    let has_base64 = parts.any(|p| p.trim() == "base64");
    if subtype.is_empty() || !has_base64 {
        return Err(Sm75Error::Vision(format!(
            "invalid video data URL header '{meta}'; expected data:video/<fmt>;base64,..."
        )));
    }
    let ext = parse_video_data_url_ext(subtype)?;

    // Fast pre-check before allocating base64 buffers so huge payloads cannot OOM the process.
    let max_b64_chars = (max_file_bytes / 3).saturating_add(2).saturating_mul(4);
    let mut cleaned = Vec::with_capacity(payload.len().min(max_b64_chars));
    for b in payload.bytes() {
        if !b.is_ascii_whitespace() {
            if cleaned.len() >= max_b64_chars {
                return Err(Sm75Error::Vision(format!(
                    "base64 video payload exceeds maximum decoded size of {max_file_bytes} bytes"
                )));
            }
            cleaned.push(b);
        }
    }
    if cleaned.is_empty() {
        return Err(Sm75Error::Vision("empty base64 video payload".to_string()));
    }
    let decoded = STANDARD
        .decode(&cleaned)
        .or_else(|_| STANDARD_NO_PAD.decode(&cleaned))
        .or_else(|_| URL_SAFE.decode(&cleaned))
        .or_else(|_| URL_SAFE_NO_PAD.decode(&cleaned))
        .map_err(|e| Sm75Error::Vision(format!("invalid base64 video payload: {e}")))?;
    if decoded.is_empty() {
        return Err(Sm75Error::Vision("empty decoded video payload".to_string()));
    }
    if decoded.len() > max_file_bytes {
        return Err(Sm75Error::Vision(format!(
            "base64 video payload decoded size {} bytes exceeds maximum {max_file_bytes} bytes",
            decoded.len()
        )));
    }
    Ok((ext, decoded))
}

fn write_guarded_temp_video(bytes: &[u8], ext: &str) -> Result<TempFileGuard> {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..16u32 {
        let seq = VIDEO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("sm75_video_{pid}_{nanos}_{seq}_{attempt}.{ext}"));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                let guard = TempFileGuard { path };
                file.write_all(bytes).map_err(|e| {
                    Sm75Error::Vision(format!(
                        "failed writing temporary video file '{}': {e}",
                        guard.path.display()
                    ))
                })?;
                file.flush().map_err(|e| {
                    Sm75Error::Vision(format!(
                        "failed flushing temporary video file '{}': {e}",
                        guard.path.display()
                    ))
                })?;
                return Ok(guard);
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(Sm75Error::Vision(format!(
                    "failed creating temporary video file in '{}': {e}",
                    dir.display()
                )));
            }
        }
    }
    Err(Sm75Error::Vision(
        "failed to allocate unique temporary video file after retries".to_string(),
    ))
}

fn resolve_local_video_path(raw_path: &Path, max_file_bytes: usize) -> Result<PathBuf> {
    let canonical = fs::canonicalize(raw_path).map_err(|e| {
        Sm75Error::Vision(format!(
            "failed to resolve local video file '{}': {e}",
            raw_path.display()
        ))
    })?;
    let meta = fs::metadata(&canonical).map_err(|e| {
        Sm75Error::Vision(format!(
            "failed to stat local video file '{}': {e}",
            canonical.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(Sm75Error::Vision(format!(
            "local video path '{}' is not a regular file",
            canonical.display()
        )));
    }
    if meta.len() == 0 {
        return Err(Sm75Error::Vision(format!(
            "local video file '{}' is empty",
            canonical.display()
        )));
    }
    if meta.len() > max_file_bytes as u64 {
        return Err(Sm75Error::Vision(format!(
            "local video file '{}' size {} bytes exceeds maximum {max_file_bytes} bytes",
            canonical.display(),
            meta.len()
        )));
    }
    Ok(canonical)
}

fn resolve_binary(configured: Option<&str>, env_var: &str, default_bin: &str) -> String {
    if let Some(bin) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        return bin.to_string();
    }
    if let Ok(env_val) = std::env::var(env_var) {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    default_bin.to_string()
}

struct SubprocessOutput {
    status: ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn spawn_bounded_reader<R: Read + Send + 'static>(
    mut reader: R,
    max_bytes: usize,
) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; READ_CHUNK_BYTES];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() < max_bytes {
                        let take = n.min(max_bytes - out.len());
                        out.extend_from_slice(&buf[..take]);
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        out
    })
}

fn run_command_bounded(
    bin: &str,
    args: &[String],
    max_stdout_bytes: usize,
    deadline: Instant,
    tool_label: &str,
) -> Result<SubprocessOutput> {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            Sm75Error::Vision(format!(
                "video decoding requires '{tool_label}' binary ('{bin}') in PATH \
                 (or set SM75_FFMPEG_BIN / SM75_FFPROBE_BIN); install ffmpeg or pass pre-decoded frame URLs"
            ))
        } else {
            Sm75Error::Vision(format!("failed to spawn {tool_label} ('{bin}'): {e}"))
        }
    })?;

    let stdout_pipe = child.stdout.take().ok_or_else(|| {
        Sm75Error::Vision(format!("failed to capture stdout pipe from {tool_label}"))
    })?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| {
        Sm75Error::Vision(format!("failed to capture stderr pipe from {tool_label}"))
    })?;

    let stdout_handle = spawn_bounded_reader(stdout_pipe, max_stdout_bytes);
    let stderr_handle = spawn_bounded_reader(stderr_pipe, MAX_STDERR_BYTES);

    let mut guard = ChildGuard::new(child);
    let status = loop {
        let poll = guard
            .as_mut()
            .ok_or_else(|| Sm75Error::Internal("subprocess guard missing child".to_string()))?
            .try_wait();
        match poll {
            Ok(Some(st)) => {
                guard.mark_exited();
                break st;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    guard.kill_and_wait();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(Sm75Error::Vision(format!(
                        "{tool_label} timed out while decoding video"
                    )));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                guard.kill_and_wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(Sm75Error::Vision(format!(
                    "failed waiting on {tool_label}: {e}"
                )));
            }
        }
    };

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();
    Ok(SubprocessOutput {
        status,
        stdout,
        stderr,
    })
}

#[derive(Debug, Clone, PartialEq)]
struct VideoProbeInfo {
    src_w: u32,
    src_h: u32,
    duration_sec: Option<f32>,
    src_fps: Option<f32>,
}

fn parse_ffprobe_json(json: &str) -> Result<VideoProbeInfo> {
    let stream_obj = extract_first_array_object_for_key(json, "streams").ok_or_else(|| {
        Sm75Error::Vision("ffprobe output contains no video stream entry".to_string())
    })?;
    let src_w = extract_top_level_u32(stream_obj, "width").ok_or_else(|| {
        Sm75Error::Vision("ffprobe video stream missing valid 'width'".to_string())
    })?;
    let src_h = extract_top_level_u32(stream_obj, "height").ok_or_else(|| {
        Sm75Error::Vision("ffprobe video stream missing valid 'height'".to_string())
    })?;
    if src_w == 0 || src_h == 0 {
        return Err(Sm75Error::Vision(format!(
            "ffprobe reported invalid video dimensions {src_w}x{src_h}"
        )));
    }
    let src_fps = extract_top_level_scalar(stream_obj, "r_frame_rate")
        .and_then(|s| parse_rational_or_float(&s));
    let stream_dur = extract_top_level_scalar(stream_obj, "duration")
        .and_then(|s| parse_positive_f32(&s));
    let format_dur = extract_object_for_key(json, "format")
        .and_then(|fmt_obj| extract_top_level_scalar(fmt_obj, "duration"))
        .and_then(|s| parse_positive_f32(&s));
    let duration_sec = stream_dur.or(format_dur);

    Ok(VideoProbeInfo {
        src_w,
        src_h,
        duration_sec,
        src_fps,
    })
}

fn parse_positive_f32(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
        return None;
    }
    let v = trimmed.parse::<f32>().ok()?;
    if v.is_finite() && v > 0.0 {
        Some(v)
    } else {
        None
    }
}

fn parse_rational_or_float(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
        return None;
    }
    if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num = num_s.trim().parse::<f64>().ok()?;
        let den = den_s.trim().parse::<f64>().ok()?;
        if den.is_finite() && den > 0.0 && num.is_finite() && num > 0.0 {
            let v = (num / den) as f32;
            return v.is_finite().then_some(v);
        }
        return None;
    }
    parse_positive_f32(trimmed)
}

/// Skip a JSON string starting at `bytes[idx] == b'"'` and return the index just after closing `"`.
fn skip_json_string(bytes: &[u8], mut idx: usize) -> Option<usize> {
    if bytes.get(idx) != Some(&b'"') {
        return None;
    }
    idx += 1;
    let mut escaped = false;
    while idx < bytes.len() {
        let b = bytes[idx];
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            return Some(idx + 1);
        }
        idx += 1;
    }
    None
}

/// Skip any balanced `{ ... }` or `[ ... ]` container starting at `idx`.
fn skip_json_balanced(bytes: &[u8], mut idx: usize, open: u8, close: u8) -> Option<usize> {
    if bytes.get(idx) != Some(&open) {
        return None;
    }
    let mut depth = 0usize;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b == b'"' {
            idx = skip_json_string(bytes, idx)?;
            continue;
        }
        if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx + 1);
            }
        }
        idx += 1;
    }
    None
}

fn skip_ws(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    idx
}

/// Locate the value slice for a top-level key directly inside a JSON object `{ ... }`.
fn find_top_level_value<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let bytes = obj.as_bytes();
    let mut idx = skip_ws(bytes, 0);
    if bytes.get(idx) != Some(&b'{') {
        return None;
    }
    idx += 1;
    while idx < bytes.len() {
        idx = skip_ws(bytes, idx);
        match bytes.get(idx) {
            Some(&b'}') | None => return None,
            Some(&b',') => {
                idx += 1;
                continue;
            }
            Some(&b'"') => {
                let end_key = skip_json_string(bytes, idx)?;
                let key_str = &obj[idx + 1..end_key - 1];
                idx = skip_ws(bytes, end_key);
                if bytes.get(idx) != Some(&b':') {
                    return None;
                }
                idx = skip_ws(bytes, idx + 1);
                let val_start = idx;
                let val_end = match bytes.get(idx)? {
                    b'"' => skip_json_string(bytes, idx)?,
                    b'{' => skip_json_balanced(bytes, idx, b'{', b'}')?,
                    b'[' => skip_json_balanced(bytes, idx, b'[', b']')?,
                    _ => {
                        let mut j = idx;
                        while j < bytes.len()
                            && !matches!(bytes[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
                        {
                            j += 1;
                        }
                        j
                    }
                };
                if key_str == key {
                    return Some(&obj[val_start..val_end]);
                }
                idx = val_end;
            }
            _ => return None,
        }
    }
    None
}

fn extract_object_for_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let val = find_top_level_value(json, key)?;
    if val.starts_with('{') && val.ends_with('}') {
        Some(val)
    } else {
        None
    }
}

fn extract_first_array_object_for_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let arr = find_top_level_value(json, key)?;
    let bytes = arr.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let start = skip_ws(bytes, 1);
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let end = skip_json_balanced(bytes, start, b'{', b'}')?;
    Some(&arr[start..end])
}

fn extract_top_level_u32(obj: &str, key: &str) -> Option<u32> {
    let raw = find_top_level_value(obj, key)?.trim();
    let cleaned = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(raw);
    cleaned.parse::<u32>().ok()
}

fn extract_top_level_scalar(obj: &str, key: &str) -> Option<String> {
    let raw = find_top_level_value(obj, key)?.trim();
    if raw == "null" {
        return None;
    }
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Some(inner.replace("\\/", "/"));
    }
    Some(raw.to_string())
}

fn decode_container_source(raw: &str, cfg: &VideoDecodeConfig) -> Result<DecodedVideo> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Sm75Error::Vision("empty video source".to_string()));
    }

    let _temp_guard: Option<TempFileGuard>;
    let local_path: PathBuf;

    if trimmed
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        let (ext, bytes) = decode_video_data_url_bytes(trimmed, cfg.max_file_bytes)?;
        let guard = write_guarded_temp_video(&bytes, ext)?;
        local_path = guard.path.clone();
        _temp_guard = Some(guard);
    } else if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("file://"))
    {
        let parsed = parse_file_url_to_path(trimmed)?;
        local_path = resolve_local_video_path(&parsed, cfg.max_file_bytes)?;
        _temp_guard = None;
    } else if let Some(idx) = trimmed.find("://") {
        let scheme = &trimmed[..idx];
        if !scheme.is_empty()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
        {
            return Err(Sm75Error::Vision(format!(
                "unsupported remote video URL scheme '{scheme}://'; expected data:video/<fmt>;base64,... or local file path"
            )));
        }
        local_path = resolve_local_video_path(Path::new(trimmed), cfg.max_file_bytes)?;
        _temp_guard = None;
    } else {
        local_path = resolve_local_video_path(Path::new(trimmed), cfg.max_file_bytes)?;
        _temp_guard = None;
    }

    let ffprobe_bin = resolve_binary(cfg.ffprobe_bin.as_deref(), "SM75_FFPROBE_BIN", "ffprobe");
    let ffmpeg_bin = resolve_binary(cfg.ffmpeg_bin.as_deref(), "SM75_FFMPEG_BIN", "ffmpeg");
    let path_str = local_path.to_string_lossy().into_owned();
    let deadline = Instant::now() + Duration::from_secs(cfg.timeout_secs);

    let probe_args = vec![
        "-v".to_string(),
        "error".to_string(),
        "-select_streams".to_string(),
        "v:0".to_string(),
        "-show_entries".to_string(),
        "stream=width,height,r_frame_rate,duration".to_string(),
        "-show_entries".to_string(),
        "format=duration".to_string(),
        "-of".to_string(),
        "json".to_string(),
        path_str.clone(),
    ];
    let probe_out = run_command_bounded(
        &ffprobe_bin,
        &probe_args,
        MAX_FFPROBE_STDOUT_BYTES,
        deadline,
        "ffprobe",
    )?;
    if !probe_out.status.success() {
        let stderr_msg = String::from_utf8_lossy(&probe_out.stderr);
        return Err(Sm75Error::Vision(format!(
            "ffprobe failed (status {}): {}",
            probe_out.status,
            stderr_msg.trim()
        )));
    }
    let probe_json = String::from_utf8_lossy(&probe_out.stdout);
    let probe = parse_ffprobe_json(&probe_json)?;

    let eff_fps = compute_effective_fps(probe.duration_sec, cfg.fps, cfg.max_frames);
    let (out_w, out_h) = compute_scaled_video_dims(probe.src_w, probe.src_h)?;
    let frame_bytes = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            Sm75Error::Vision(format!(
                "scaled video frame dimensions {out_w}x{out_h} overflow usize"
            ))
        })?;
    let max_stdout_bytes = frame_bytes
        .checked_mul(cfg.max_frames as usize)
        .ok_or_else(|| {
            Sm75Error::Vision(format!(
                "video buffer size {frame_bytes} * {} overflows usize",
                cfg.max_frames
            ))
        })?;

    if Instant::now() >= deadline {
        return Err(Sm75Error::Vision(format!(
            "video decode timed out after {}s before ffmpeg frame extraction",
            cfg.timeout_secs
        )));
    }

    let vf_expr = format!("fps={eff_fps:.6},scale={out_w}:{out_h}");
    let ffmpeg_args = vec![
        "-nostdin".to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-threads".to_string(),
        "2".to_string(),
        "-i".to_string(),
        path_str,
        "-vf".to_string(),
        vf_expr,
        "-frames:v".to_string(),
        cfg.max_frames.to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "pipe:1".to_string(),
    ];
    let ffmpeg_out = run_command_bounded(
        &ffmpeg_bin,
        &ffmpeg_args,
        max_stdout_bytes,
        deadline,
        "ffmpeg",
    )?;
    if !ffmpeg_out.status.success() {
        let stderr_msg = String::from_utf8_lossy(&ffmpeg_out.stderr);
        return Err(Sm75Error::Vision(format!(
            "ffmpeg failed (status {}): {}",
            ffmpeg_out.status,
            stderr_msg.trim()
        )));
    }

    let num_frames = (ffmpeg_out.stdout.len() / frame_bytes).min(cfg.max_frames as usize);
    if num_frames == 0 {
        return Err(Sm75Error::Vision(format!(
            "ffmpeg extracted 0 complete RGB24 frames (got {} bytes, expected multiples of {frame_bytes})",
            ffmpeg_out.stdout.len()
        )));
    }

    let mut frames = Vec::with_capacity(num_frames);
    let mut timestamps_sec = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        let start = i * frame_bytes;
        let end = start + frame_bytes;
        let rgb = ffmpeg_out.stdout[start..end].to_vec();
        let img = from_rgb_bytes(out_w, out_h, rgb)?;
        frames.push(img);
        timestamps_sec.push((i as f32) / eff_fps);
    }

    tracing::debug!(
        src_w = probe.src_w,
        src_h = probe.src_h,
        out_w,
        out_h,
        src_fps = ?probe.src_fps,
        eff_fps,
        num_frames,
        "decoded video frames via ffmpeg"
    );

    let content_hash = compute_video_content_hash(&frames, &timestamps_sec);
    Ok(DecodedVideo {
        frames,
        timestamps_sec,
        fps: eff_fps,
        content_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    fn make_png_data_url(w: u32, h: u32, seed: u8) -> String {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(
                    x,
                    y,
                    Rgb([
                        seed.wrapping_add((x & 0xff) as u8),
                        seed.wrapping_mul(3).wrapping_add((y & 0xff) as u8),
                        seed ^ ((x ^ y) as u8),
                    ]),
                );
            }
        }
        let mut cursor = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img)
            .write_to(&mut cursor, ImageFormat::Png)
            .unwrap();
        format!("data:image/png;base64,{}", STANDARD.encode(cursor.into_inner()))
    }

    #[test]
    fn video_decode_config_defaults_and_count_validation() {
        let cfg = VideoDecodeConfig::default();
        assert_eq!(cfg.fps, 2.0);
        assert_eq!(cfg.max_frames, 32);
        assert_eq!(cfg.max_file_bytes, 128 * 1024 * 1024);
        assert_eq!(cfg.timeout_secs, 30);
        assert_eq!(cfg.ffmpeg_bin, None);
        assert_eq!(cfg.ffprobe_bin, None);

        assert!(validate_video_count(0, 0).is_ok());
        assert!(validate_video_count(1, 0).is_err());
        assert!(validate_video_count(2, 2).is_ok());
        assert!(validate_video_count(3, 2).is_err());
        assert!(validate_video_count(8, 16).is_ok());
        assert!(validate_video_count(9, 16).is_err());
    }

    #[test]
    fn frame_list_uniform_subsampling_timestamps_and_sha256() {
        let urls: Vec<String> = (0..10u8).map(|i| make_png_data_url(32, 32, i * 17)).collect();
        let cfg = VideoDecodeConfig {
            fps: 2.0,
            max_frames: 4,
            ..Default::default()
        };
        let vid = decode_video_source(&VideoInputSource::FrameList(urls.clone()), &cfg).unwrap();
        assert_eq!(vid.frames.len(), 4);
        assert_eq!(vid.timestamps_sec.len(), 4);
        assert_eq!(vid.fps, 2.0);
        // Preserves exact first (0 -> 0.0s) and last (9 -> 4.5s) frames.
        assert!((vid.timestamps_sec[0] - 0.0).abs() < 1e-6);
        assert!((vid.timestamps_sec[3] - 4.5).abs() < 1e-6);
        assert!(vid.timestamps_sec.windows(2).all(|w| w[0] < w[1]));

        let first_ref = decode_image_url_or_path(&urls[0]).unwrap();
        let last_ref = decode_image_url_or_path(&urls[9]).unwrap();
        assert_eq!(vid.frames[0].content_hash, first_ref.content_hash);
        assert_eq!(vid.frames[3].content_hash, last_ref.content_hash);

        // Deterministic content hash; mutating last frame alters hash.
        let vid2 = decode_video_source(&VideoInputSource::FrameList(urls.clone()), &cfg).unwrap();
        assert_eq!(vid.content_hash, vid2.content_hash);
        let mut alt_urls = urls;
        alt_urls[9] = make_png_data_url(32, 32, 250);
        let vid_alt = decode_video_source(&VideoInputSource::FrameList(alt_urls), &cfg).unwrap();
        assert_ne!(vid.content_hash, vid_alt.content_hash);
    }

    #[test]
    fn ffprobe_json_parsing_effective_fps_and_scaled_dims() {
        let sample = r#"{
            "streams": [
                {
                    "width": 1920,
                    "height": 1080,
                    "r_frame_rate": "30000/1001",
                    "tags": { "duration": "999.0" },
                    "duration": "20.000000"
                }
            ],
            "format": {
                "duration": "20.100000"
            }
        }"#;
        let info = parse_ffprobe_json(sample).unwrap();
        assert_eq!((info.src_w, info.src_h), (1920, 1080));
        assert!((info.duration_sec.unwrap() - 20.0).abs() < 1e-4);
        assert!((info.src_fps.unwrap() - 29.97003).abs() < 1e-3);

        // Format duration fallback when stream duration is N/A.
        let webm_sample = r#"{
            "streams": [{"width": 1280, "height": 720, "r_frame_rate": "25/1", "duration": "N/A"}],
            "format": {"duration": "64.0"}
        }"#;
        let webm = parse_ffprobe_json(webm_sample).unwrap();
        assert!((webm.duration_sec.unwrap() - 64.0).abs() < 1e-4);
        assert!((compute_effective_fps(webm.duration_sec, 2.0, 32) - 0.5).abs() < 1e-5);
        assert!((compute_effective_fps(Some(5.0), 2.0, 32) - 2.0).abs() < 1e-5);

        assert_eq!(compute_scaled_video_dims(1920, 1080).unwrap(), (1024, 576));
        assert_eq!(compute_scaled_video_dims(1280, 720).unwrap(), (1024, 576));
        assert_eq!(compute_scaled_video_dims(1080, 1920).unwrap(), (576, 1024));
        assert_eq!(compute_scaled_video_dims(640, 480).unwrap(), (640, 480));
        assert_eq!(compute_scaled_video_dims(321, 241).unwrap(), (320, 240));
        assert!(compute_scaled_video_dims(0, 480).is_err());
    }

    #[test]
    fn container_ssrf_rejection_size_limit_temp_cleanup_and_missing_binary() {
        let cfg = VideoDecodeConfig {
            ffprobe_bin: Some("sm75_nonexistent_ffprobe_binary_xyz".to_string()),
            ffmpeg_bin: Some("sm75_nonexistent_ffmpeg_binary_xyz".to_string()),
            max_file_bytes: 64,
            ..Default::default()
        };

        // SSRF remote URLs rejected before spawning anything.
        for remote in [
            "http://127.0.0.1/video.mp4",
            "https://example.com/clip.webm",
            "rtsp://10.0.0.1/live",
        ] {
            let err = decode_video_source(
                &VideoInputSource::DataUrlOrPath(remote.to_string()),
                &cfg,
            )
            .unwrap_err();
            assert!(err.to_string().contains("unsupported remote video URL scheme"));
        }

        // Oversized base64 data URL rejected before writing temp file.
        let big_url = format!("data:video/mp4;base64,{}", STANDARD.encode(vec![0u8; 128]));
        let err_big = decode_video_source(&VideoInputSource::DataUrlOrPath(big_url), &cfg)
            .unwrap_err();
        assert!(err_big.to_string().contains("exceeds maximum"));

        // Unsupported MIME subtype rejected.
        let bad_mime = format!("data:video/flv;base64,{}", STANDARD.encode(b"1234"));
        assert!(
            decode_video_source(&VideoInputSource::DataUrlOrPath(bad_mime), &cfg).is_err()
        );

        // Valid small data URL writes temp file, fails cleanly on missing ffprobe, and RAII cleans up.
        let small_url = format!("data:video/mp4;base64,{}", STANDARD.encode(b"fake_mp4_bytes"));
        let err_missing = decode_video_source(&VideoInputSource::DataUrlOrPath(small_url), &cfg)
            .unwrap_err();
        assert!(err_missing.to_string().contains("ffprobe"));

        // Explicit RAII TempFileGuard cleanup on unwind.
        let created_path: PathBuf;
        {
            let g = write_guarded_temp_video(b"hello", "mp4").unwrap();
            created_path = g.path.clone();
            assert!(created_path.is_file());
        }
        assert!(!created_path.exists());
    }
}
