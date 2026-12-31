//! Content-hashed bounded LRU visual embedding cache (`VisionEmbedCache`) with optional
//! atomic 4 KiB-friendly SSD backing (`<ssd_cache_dir>/v5/mm/`).
//!
//! Eliminates redundant ViT recomputation across multi-turn conversations and repeated image
//! prompts while isolating entries strictly by `(image_sha256, geom_digest, model_tag)` so
//! Qwen4, Qwen3.8, Muse-Glimmer, and distinct checkpoint/geometry configs never collide.
//!
//! Uses only workspace dependencies already present in `sm75-vision/Cargo.toml` (`sha2`,
//! `tracing`, and Rust `std::sync::{Mutex, atomic}`).

use crate::decode::format_content_hash_hex;
use crate::preprocess::{PreprocessConfig, VideoPreprocessConfig};
use sha2::{Digest, Sha256};
use sm75_core::VisionGeometry;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

/// Default in-memory visual embedding cache capacity (`2048 MiB`).
pub const DEFAULT_IMAGE_EMBED_CACHE_MB: usize = 2048;
/// Environment variable controlling RAM capacity in MiB (`0` disables the cache).
pub const ENV_IMAGE_EMBED_CACHE_MB: &str = "SM75_IMAGE_EMBED_CACHE_MB";
/// Subdirectory appended under `<ssd_cache_dir>` for cold visual embedding persistence.
pub const DISK_CACHE_SUBDIR: &str = "v5/mm";
/// Magic header identifying serialized `.vemb` disk cache entries.
pub const VISION_EMBED_DISK_MAGIC: &[u8; 8] = b"SM75VEM1";
/// Binary disk format version.
pub const VISION_EMBED_DISK_VERSION: u32 = 1;
/// Header padded to 4096 bytes so payload bytes start strictly on a 4 KiB boundary.
pub const VISION_EMBED_DISK_HEADER_BYTES: usize = 4096;
/// Hard safety cap on a single disk-cached payload to guard against corrupted headers (2 GiB).
const MAX_DISK_ENTRY_PAYLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// File extension used for disk-backed visual embedding entries.
const DISK_ENTRY_EXT: &str = "vemb";
/// Monotonic temp-file suffix counter for atomic `.tmp` + rename writes.
static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Pure parser for `SM75_IMAGE_EMBED_CACHE_MB` (`0` disables; invalid/missing defaults to 2048 MiB).
pub fn parse_image_embed_cache_mb(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") => DEFAULT_IMAGE_EMBED_CACHE_MB,
        Some(val) => val.parse::<usize>().unwrap_or(DEFAULT_IMAGE_EMBED_CACHE_MB),
    }
}

/// Read `SM75_IMAGE_EMBED_CACHE_MB` from the process environment and convert MiB to bytes.
pub fn parse_image_embed_cache_bytes_env() -> usize {
    let mb = parse_image_embed_cache_mb(std::env::var(ENV_IMAGE_EMBED_CACHE_MB).ok().as_deref());
    mb.saturating_mul(1024 * 1024)
}

/// Compute the canonical disk persistence directory `<ssd_cache_dir>/v5/mm`.
pub fn mm_disk_cache_dir(ssd_cache_dir: impl AsRef<Path>) -> PathBuf {
    ssd_cache_dir.as_ref().join("v5").join("mm")
}

/// Compute a generic domain-separated SHA-256 geometry digest from ordered byte slices.
pub fn compute_geom_digest_from_bytes(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-vision-geom-v1:");
    hasher.update((parts.len() as u64).to_le_bytes());
    for part in parts {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().into()
}

/// Canonicalize `-0.0` to `+0.0` before hashing IEEE floats.
#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Compute an exact SHA-256 spatial/preprocessing/architecture geometry digest for Qwen ViT.
pub fn compute_qwen_geom_digest(
    geom: &VisionGeometry,
    preprocess: &PreprocessConfig,
    pos_table_grid_h: u32,
    pos_table_grid_w: u32,
    rope_theta: f64,
    norm_eps: f32,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-qwen-vit-geom-v1:");
    for &u in &[
        geom.depth,
        geom.hidden_size,
        geom.intermediate_size,
        geom.num_heads,
        geom.out_hidden_size,
        geom.patch_size,
        geom.spatial_merge_size,
        geom.temporal_patch_size,
        preprocess.patch_size,
        preprocess.spatial_merge_size,
        preprocess.temporal_patch_size,
        preprocess.min_pixels,
        preprocess.max_pixels,
        pos_table_grid_h,
        pos_table_grid_w,
        geom.deepstack_visual_indexes.len() as u32,
    ] {
        hasher.update(u.to_le_bytes());
    }
    for &idx in &geom.deepstack_visual_indexes {
        hasher.update(idx.to_le_bytes());
    }
    for &m in &preprocess.mean {
        hasher.update(canonical_f32_bits(m).to_le_bytes());
    }
    for &s in &preprocess.std {
        hasher.update(canonical_f32_bits(s).to_le_bytes());
    }
    hasher.update(canonical_f64_bits(rope_theta).to_le_bytes());
    hasher.update(canonical_f32_bits(norm_eps).to_le_bytes());
    hasher.finalize().into()
}

/// Compute an exact SHA-256 spatial/temporal/preprocessing geometry digest for Qwen ViT
/// 3D temporal-pair video slices (domain-separated from still-image cache keys).
pub fn compute_qwen_video_geom_digest(
    geom: &VisionGeometry,
    video_cfg: &VideoPreprocessConfig,
    pos_table_grid_h: u32,
    pos_table_grid_w: u32,
    rope_theta: f64,
    norm_eps: f32,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-qwen-vit-video-geom-v1:");
    for &u in &[
        geom.depth,
        geom.hidden_size,
        geom.intermediate_size,
        geom.num_heads,
        geom.out_hidden_size,
        geom.patch_size,
        geom.spatial_merge_size,
        geom.temporal_patch_size,
        video_cfg.patch_size,
        video_cfg.merge_size,
        video_cfg.temporal_patch_size,
        video_cfg.min_pixels,
        video_cfg.max_pixels,
        video_cfg.max_tokens_per_frame,
        pos_table_grid_h,
        pos_table_grid_w,
        geom.deepstack_visual_indexes.len() as u32,
    ] {
        hasher.update(u.to_le_bytes());
    }
    for &idx in &geom.deepstack_visual_indexes {
        hasher.update(idx.to_le_bytes());
    }
    for &m in &video_cfg.image_mean {
        hasher.update(canonical_f32_bits(m).to_le_bytes());
    }
    for &s in &video_cfg.image_std {
        hasher.update(canonical_f32_bits(s).to_le_bytes());
    }
    hasher.update(canonical_f64_bits(rope_theta).to_le_bytes());
    hasher.update(canonical_f32_bits(norm_eps).to_le_bytes());
    hasher.finalize().into()
}

/// Content-addressed key uniquely identifying one encoded image output.
///
/// Includes image RGB content hash, spatial/grid/preprocessing geometry digest, and model/weight
/// identity tag so Qwen4, Qwen3.8, and Muse-Glimmer outputs never collide.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VisionEmbedKey {
    pub image_sha256: [u8; 32],
    pub geom_digest: [u8; 32],
    pub model_tag: String,
}

impl VisionEmbedKey {
    pub fn new(
        image_sha256: [u8; 32],
        geom_digest: [u8; 32],
        model_tag: impl Into<String>,
    ) -> Self {
        Self {
            image_sha256,
            geom_digest,
            model_tag: model_tag.into(),
        }
    }

    /// Canonical SHA-256 digest of the full tuple `(image_sha256, geom_digest, model_tag)`.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"sm75-vision-embed-key-v1:");
        hasher.update(self.image_sha256);
        hasher.update(self.geom_digest);
        hasher.update((self.model_tag.len() as u64).to_le_bytes());
        hasher.update(self.model_tag.as_bytes());
        hasher.finalize().into()
    }

    /// Lowercase 64-char hex representation of `self.digest()` used for disk entry filenames.
    pub fn hex_id(&self) -> String {
        format_content_hash_hex(&self.digest())
    }
}

/// Cached single-image ViT output storing merged FP16 visual embeddings, patch grid / token
/// count, and optional DeepStack intermediate feature taps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedVisionOutput {
    /// Merged FP16 visual embeddings (`[num_merged_tokens * out_hidden_size]`).
    pub patch_embeds_f16: Vec<u16>,
    /// Pre-merge patch grid `(T, H, W)` for this image.
    pub grid_thw: [u32; 3],
    /// Number of merged visual tokens produced for this image.
    pub num_merged_tokens: u32,
    /// Optional DeepStack intermediate feature taps (each `[num_merged_tokens * out_hidden_size]`).
    pub deepstack_embeds: Vec<Vec<u16>>,
    /// Layer indexes aligned with `deepstack_embeds` (empty when DeepStack is disabled).
    pub deepstack_layer_indexes: Vec<u32>,
}

impl CachedVisionOutput {
    /// Construct a new cached single-image visual output without DeepStack taps.
    pub fn new(patch_embeds_f16: Vec<u16>, grid_thw: [u32; 3], num_merged_tokens: u32) -> Self {
        Self {
            patch_embeds_f16,
            grid_thw,
            num_merged_tokens,
            deepstack_embeds: Vec::new(),
            deepstack_layer_indexes: Vec::new(),
        }
    }

    /// Attach DeepStack intermediate taps and their corresponding ViT layer indexes.
    pub fn with_deepstack(
        mut self,
        deepstack_embeds: Vec<Vec<u16>>,
        deepstack_layer_indexes: Vec<u32>,
    ) -> Self {
        self.deepstack_embeds = deepstack_embeds;
        self.deepstack_layer_indexes = deepstack_layer_indexes;
        self
    }

    /// Exact tensor payload byte count (`patch_embeds_f16` + all `deepstack_embeds`).
    pub fn payload_bytes(&self) -> usize {
        let main_bytes = self
            .patch_embeds_f16
            .len()
            .saturating_mul(std::mem::size_of::<u16>());
        let ds_bytes = self.deepstack_embeds.iter().fold(0usize, |acc, tap| {
            acc.saturating_add(tap.len().saturating_mul(std::mem::size_of::<u16>()))
        });
        main_bytes.saturating_add(ds_bytes)
    }

    /// Exact byte size accounted against `VisionEmbedCache::max_bytes`.
    pub fn byte_size(&self) -> usize {
        let idx_bytes = self
            .deepstack_layer_indexes
            .len()
            .saturating_mul(std::mem::size_of::<u32>());
        self.payload_bytes().saturating_add(idx_bytes)
    }
}

/// Snapshot of atomic RAM cache telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VisionCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub used_bytes: usize,
    pub max_bytes: usize,
}

/// Snapshot of optional SSD disk backing telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VisionDiskCacheStats {
    pub disk_hits: u64,
    pub disk_writes: u64,
    pub disk_errors: u64,
    pub disk_evictions: u64,
}

struct LruNode {
    key: VisionEmbedKey,
    value: Arc<CachedVisionOutput>,
    bytes: usize,
    prev: Option<u64>,
    next: Option<u64>,
}

struct LruState {
    map: HashMap<VisionEmbedKey, u64>,
    nodes: HashMap<u64, LruNode>,
    /// Most-recently used node ID.
    head: Option<u64>,
    /// Least-recently used node ID.
    tail: Option<u64>,
    next_id: u64,
    used_bytes: usize,
}

impl LruState {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            nodes: HashMap::new(),
            head: None,
            tail: None,
            next_id: 1,
            used_bytes: 0,
        }
    }

    fn detach(&mut self, id: u64) {
        let (prev, next) = match self.nodes.get(&id) {
            Some(node) => (node.prev, node.next),
            None => return,
        };
        if let Some(p) = prev {
            if let Some(p_node) = self.nodes.get_mut(&p) {
                p_node.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(n_node) = self.nodes.get_mut(&n) {
                n_node.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(node) = self.nodes.get_mut(&id) {
            node.prev = None;
            node.next = None;
        }
    }

    fn push_front(&mut self, id: u64) {
        let old_head = self.head;
        if let Some(node) = self.nodes.get_mut(&id) {
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            if let Some(h_node) = self.nodes.get_mut(&h) {
                h_node.prev = Some(id);
            }
        } else {
            self.tail = Some(id);
        }
        self.head = Some(id);
    }

    fn get(&mut self, key: &VisionEmbedKey) -> Option<Arc<CachedVisionOutput>> {
        let id = *self.map.get(key)?;
        if self.head != Some(id) {
            self.detach(id);
            self.push_front(id);
        }
        self.nodes.get(&id).map(|n| Arc::clone(&n.value))
    }

    fn remove_key(&mut self, key: &VisionEmbedKey) -> Option<usize> {
        let id = self.map.remove(key)?;
        self.detach(id);
        let node = self.nodes.remove(&id)?;
        self.used_bytes = self.used_bytes.saturating_sub(node.bytes);
        Some(node.bytes)
    }

    fn pop_lru(&mut self) -> Option<usize> {
        let id = self.tail?;
        self.detach(id);
        let node = self.nodes.remove(&id)?;
        self.map.remove(&node.key);
        self.used_bytes = self.used_bytes.saturating_sub(node.bytes);
        Some(node.bytes)
    }

    /// Insert or replace `key` in RAM LRU, enforcing `max_bytes`.
    /// Returns `(evicted_count, new_used_bytes)`.
    fn insert(
        &mut self,
        key: VisionEmbedKey,
        value: Arc<CachedVisionOutput>,
        max_bytes: usize,
    ) -> (u64, usize) {
        let entry_bytes = value.byte_size();
        // Replace existing entry first so overwriting a key never double-counts or spuriously evicts.
        let _ = self.remove_key(&key);
        if max_bytes == 0 || entry_bytes > max_bytes {
            return (0, self.used_bytes);
        }
        let mut evicted = 0u64;
        while self.used_bytes.saturating_add(entry_bytes) > max_bytes {
            if self.pop_lru().is_some() {
                evicted += 1;
            } else {
                break;
            }
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.nodes.insert(
            id,
            LruNode {
                key: key.clone(),
                value,
                bytes: entry_bytes,
                prev: None,
                next: None,
            },
        );
        self.map.insert(key, id);
        self.push_front(id);
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        (evicted, self.used_bytes)
    }

    fn clear(&mut self) {
        self.map.clear();
        self.nodes.clear();
        self.head = None;
        self.tail = None;
        self.used_bytes = 0;
    }
}

struct DiskBacking {
    dir: PathBuf,
    max_disk_bytes: Option<usize>,
    /// Serializes disk writes and pruning without blocking RAM LRU lookups.
    write_lock: Mutex<()>,
}

/// Thread-safe bounded LRU cache for visual embeddings with optional atomic SSD persistence.
pub struct VisionEmbedCache {
    max_bytes: usize,
    lru: Mutex<LruState>,
    disk: Option<DiskBacking>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    used_bytes: AtomicUsize,
    disk_hits: AtomicU64,
    disk_writes: AtomicU64,
    disk_errors: AtomicU64,
    disk_evictions: AtomicU64,
}

impl std::fmt::Debug for VisionEmbedCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("VisionEmbedCache")
            .field("max_bytes", &stats.max_bytes)
            .field("used_bytes", &stats.used_bytes)
            .field("hits", &stats.hits)
            .field("misses", &stats.misses)
            .field("evictions", &stats.evictions)
            .field("disk_dir", &self.disk.as_ref().map(|d| &d.dir))
            .finish()
    }
}

impl VisionEmbedCache {
    /// Create a new RAM-only `VisionEmbedCache` bounded by `max_bytes` (`0` cleanly disables).
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            lru: Mutex::new(LruState::new()),
            disk: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            used_bytes: AtomicUsize::new(0),
            disk_hits: AtomicU64::new(0),
            disk_writes: AtomicU64::new(0),
            disk_errors: AtomicU64::new(0),
            disk_evictions: AtomicU64::new(0),
        }
    }

    /// Create a RAM-only cache with the default `2048 MiB` (`2 GiB`) budget.
    pub fn default_2gb() -> Self {
        Self::new(DEFAULT_IMAGE_EMBED_CACHE_MB.saturating_mul(1024 * 1024))
    }

    /// Create a cache sized from `SM75_IMAGE_EMBED_CACHE_MB` (default `2048 MiB`, `0` disables).
    pub fn from_env() -> Self {
        Self::new(parse_image_embed_cache_bytes_env())
    }

    /// Create a cache sized from `SM75_IMAGE_EMBED_CACHE_MB` with optional `<ssd_cache_dir>/v5/mm`
    /// cold disk backing.
    pub fn from_env_with_ssd_dir(
        ssd_cache_dir: Option<&Path>,
        max_disk_bytes: Option<usize>,
    ) -> Self {
        Self::from_mb_with_ssd_dir(None, ssd_cache_dir, max_disk_bytes)
    }

    /// Create a cache sized from an explicit MiB override (falling back to
    /// `SM75_IMAGE_EMBED_CACHE_MB` env when `cache_mb` is `None`), with optional
    /// `<ssd_cache_dir>/v5/mm` cold disk backing.
    pub fn from_mb_with_ssd_dir(
        cache_mb: Option<usize>,
        ssd_cache_dir: Option<&Path>,
        max_disk_bytes: Option<usize>,
    ) -> Self {
        let max_bytes = match cache_mb {
            Some(mb) => mb.saturating_mul(1024 * 1024),
            None => parse_image_embed_cache_bytes_env(),
        };
        let cache = Self::new(max_bytes);
        match ssd_cache_dir {
            Some(dir) if cache.is_enabled() => {
                cache.with_disk_dir(mm_disk_cache_dir(dir), max_disk_bytes)
            }
            _ => cache,
        }
    }

    /// Create a cache sized directly from `Sm75Config` (preferring
    /// `config.effective_tuning.image_embed_cache_mb` before falling back to
    /// `config.image_embed_cache_mb` or `SM75_IMAGE_EMBED_CACHE_MB`), with optional
    /// `<ssd_cache_dir>/v5/mm` cold disk backing.
    pub fn from_config_with_ssd_dir(
        cfg: &sm75_core::Sm75Config,
        ssd_cache_dir: Option<&Path>,
        max_disk_bytes: Option<usize>,
    ) -> Self {
        let configured_mb = if let Some(eff) = cfg.effective_tuning.as_ref() {
            Some(eff.image_embed_cache_mb)
        } else if cfg.tuning.image_embed_cache_mb != DEFAULT_IMAGE_EMBED_CACHE_MB {
            Some(cfg.tuning.image_embed_cache_mb)
        } else if cfg.image_embed_cache_mb != DEFAULT_IMAGE_EMBED_CACHE_MB {
            Some(cfg.image_embed_cache_mb)
        } else {
            None
        };
        Self::from_mb_with_ssd_dir(configured_mb, ssd_cache_dir, max_disk_bytes)
    }

    /// Attach an optional cold disk backing directory (e.g. `<ssd_cache_dir>/v5/mm`).
    /// Disk I/O errors are always non-fatal.
    pub fn with_disk_dir(
        mut self,
        disk_dir: impl Into<PathBuf>,
        max_disk_bytes: Option<usize>,
    ) -> Self {
        self.disk = Some(DiskBacking {
            dir: disk_dir.into(),
            max_disk_bytes,
            write_lock: Mutex::new(()),
        });
        self
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub fn disk_dir(&self) -> Option<&Path> {
        self.disk.as_ref().map(|d| d.dir.as_path())
    }

    /// Return the current number of entries resident in RAM LRU.
    pub fn len(&self) -> usize {
        self.lru.lock().map(|g| g.map.len()).unwrap_or(0)
    }

    /// Return true when RAM LRU contains zero entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Lock-free atomic snapshot of RAM cache telemetry.
    pub fn stats(&self) -> VisionCacheStats {
        VisionCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            used_bytes: self.used_bytes.load(Ordering::Acquire),
            max_bytes: self.max_bytes,
        }
    }

    /// Lock-free atomic snapshot of disk cache telemetry.
    pub fn disk_stats(&self) -> VisionDiskCacheStats {
        VisionDiskCacheStats {
            disk_hits: self.disk_hits.load(Ordering::Relaxed),
            disk_writes: self.disk_writes.load(Ordering::Relaxed),
            disk_errors: self.disk_errors.load(Ordering::Relaxed),
            disk_evictions: self.disk_evictions.load(Ordering::Relaxed),
        }
    }

    /// Clear all entries from RAM LRU (does not delete persisted disk entries).
    pub fn clear(&self) {
        if let Ok(mut guard) = self.lru.lock() {
            guard.clear();
            self.used_bytes.store(0, Ordering::Release);
        }
    }

    /// Look up `key` in RAM LRU, falling back to optional disk backing on RAM miss.
    /// A valid disk hit is automatically promoted into RAM LRU.
    pub fn get(&self, key: &VisionEmbedKey) -> Option<Arc<CachedVisionOutput>> {
        if self.max_bytes == 0 {
            return None;
        }
        if let Ok(mut guard) = self.lru.lock() {
            if let Some(val) = guard.get(key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(val);
            }
        }
        if let Some(ref disk) = self.disk {
            match read_disk_entry(&disk.dir, key) {
                Ok(Some(val)) => {
                    let arc = Arc::new(val);
                    self.insert_ram_only(key.clone(), Arc::clone(&arc));
                    self.disk_hits.fetch_add(1, Ordering::Relaxed);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Some(arc);
                }
                Ok(None) => {}
                Err(err) => {
                    self.disk_errors.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        key_hex = %key.hex_id(),
                        disk_dir = %disk.dir.display(),
                        error = %err,
                        "vision embedding disk cache read failed (non-fatal)"
                    );
                }
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Insert `value` into RAM LRU (and persist atomically to disk if configured).
    /// Returns `true` if the entry was stored in RAM LRU.
    pub fn insert(&self, key: VisionEmbedKey, value: CachedVisionOutput) -> bool {
        self.insert_arc(key, Arc::new(value))
    }

    /// Insert an already-`Arc`-wrapped value into RAM LRU and optional disk backing.
    pub fn insert_arc(&self, key: VisionEmbedKey, value: Arc<CachedVisionOutput>) -> bool {
        if self.max_bytes == 0 {
            return false;
        }
        let stored_ram = self.insert_ram_only(key.clone(), Arc::clone(&value));
        if let Some(ref disk) = self.disk {
            if disk.max_disk_bytes != Some(0) {
                if let Err(err) = write_disk_entry(disk, &key, &value, &self.disk_evictions) {
                    self.disk_errors.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        key_hex = %key.hex_id(),
                        disk_dir = %disk.dir.display(),
                        error = %err,
                        "vision embedding disk cache write failed (non-fatal)"
                    );
                } else {
                    self.disk_writes.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        stored_ram
    }

    /// Remove a single entry from RAM LRU (does not delete persisted disk entries).
    pub fn remove(&self, key: &VisionEmbedKey) -> bool {
        if let Ok(mut guard) = self.lru.lock() {
            let removed = guard.remove_key(key).is_some();
            self.used_bytes.store(guard.used_bytes, Ordering::Release);
            removed
        } else {
            false
        }
    }

    fn insert_ram_only(&self, key: VisionEmbedKey, value: Arc<CachedVisionOutput>) -> bool {
        let entry_bytes = value.byte_size();
        if entry_bytes > self.max_bytes {
            return false;
        }
        if let Ok(mut guard) = self.lru.lock() {
            let (evicted, used) = guard.insert(key, value, self.max_bytes);
            if evicted > 0 {
                self.evictions.fetch_add(evicted, Ordering::Relaxed);
            }
            self.used_bytes.store(used, Ordering::Release);
            true
        } else {
            false
        }
    }
}

fn disk_entry_path(dir: &Path, key: &VisionEmbedKey) -> PathBuf {
    dir.join(format!("{}.{DISK_ENTRY_EXT}", key.hex_id()))
}

fn encode_disk_entry(key: &VisionEmbedKey, value: &CachedVisionOutput) -> io::Result<Vec<u8>> {
    let payload_len = compute_encoded_payload_bytes(value)?;
    if payload_len > MAX_DISK_ENTRY_PAYLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("vision embedding payload {payload_len} B exceeds disk entry safety cap"),
        ));
    }
    let total_len = VISION_EMBED_DISK_HEADER_BYTES
        .checked_add(payload_len as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "disk entry size overflow"))?;

    let mut payload = Vec::with_capacity(payload_len as usize);
    for &v in &value.patch_embeds_f16 {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &idx in &value.deepstack_layer_indexes {
        payload.extend_from_slice(&idx.to_le_bytes());
    }
    for tap in &value.deepstack_embeds {
        payload.extend_from_slice(&(tap.len() as u64).to_le_bytes());
        for &v in tap {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }
    let payload_sha: [u8; 32] = Sha256::digest(&payload).into();

    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(VISION_EMBED_DISK_MAGIC);
    buf.extend_from_slice(&VISION_EMBED_DISK_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // flags
    buf.extend_from_slice(&key.digest());
    for &g in &value.grid_thw {
        buf.extend_from_slice(&g.to_le_bytes());
    }
    buf.extend_from_slice(&value.num_merged_tokens.to_le_bytes());
    buf.extend_from_slice(&(value.patch_embeds_f16.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(value.deepstack_embeds.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(value.deepstack_layer_indexes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&payload_sha);
    buf.extend_from_slice(&payload_len.to_le_bytes());
    debug_assert!(buf.len() <= VISION_EMBED_DISK_HEADER_BYTES);
    buf.resize(VISION_EMBED_DISK_HEADER_BYTES, 0);
    buf.extend_from_slice(&payload);
    Ok(buf)
}

fn compute_encoded_payload_bytes(value: &CachedVisionOutput) -> io::Result<u64> {
    let mut total = (value.patch_embeds_f16.len() as u64)
        .checked_mul(2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "embed byte len overflow"))?;
    let idx_bytes = (value.deepstack_layer_indexes.len() as u64)
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "index byte len overflow"))?;
    total = total
        .checked_add(idx_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "payload len overflow"))?;
    for tap in &value.deepstack_embeds {
        let tap_bytes = (tap.len() as u64)
            .checked_mul(2)
            .and_then(|b| b.checked_add(8))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "tap len overflow"))?;
        total = total
            .checked_add(tap_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "payload len overflow"))?;
    }
    Ok(total)
}

fn read_u32_le(src: &[u8], off: &mut usize) -> io::Result<u32> {
    let end = off
        .checked_add(4)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated u32 field"))?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(&src[*off..end]);
    *off = end;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(src: &[u8], off: &mut usize) -> io::Result<u64> {
    let end = off
        .checked_add(8)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated u64 field"))?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&src[*off..end]);
    *off = end;
    Ok(u64::from_le_bytes(arr))
}

fn read_disk_entry(dir: &Path, key: &VisionEmbedKey) -> io::Result<Option<CachedVisionOutput>> {
    let path = disk_entry_path(dir, key);
    let mut file = match File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };

    let result = parse_disk_entry_file(&mut file, key);
    if result.is_err() {
        // Best-effort removal of corrupted cache file so future lookups do not re-fail on it.
        let _ = fs::remove_file(&path);
    }
    result.map(Some)
}

fn parse_disk_entry_file(file: &mut File, key: &VisionEmbedKey) -> io::Result<CachedVisionOutput> {
    let file_len = file.metadata()?.len();
    if file_len < VISION_EMBED_DISK_HEADER_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "vision cache file smaller than 4 KiB header",
        ));
    }
    let mut header = vec![0u8; VISION_EMBED_DISK_HEADER_BYTES];
    file.read_exact(&mut header)?;

    if &header[0..8] != VISION_EMBED_DISK_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid vision cache magic",
        ));
    }
    let mut off = 8usize;
    let version = read_u32_le(&header, &mut off)?;
    if version != VISION_EMBED_DISK_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported vision cache version {version}"),
        ));
    }
    let _flags = read_u32_le(&header, &mut off)?;
    let mut stored_key_digest = [0u8; 32];
    stored_key_digest.copy_from_slice(&header[off..off + 32]);
    off += 32;
    if stored_key_digest != key.digest() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "vision cache key digest mismatch",
        ));
    }
    let grid_thw = [
        read_u32_le(&header, &mut off)?,
        read_u32_le(&header, &mut off)?,
        read_u32_le(&header, &mut off)?,
    ];
    let num_merged_tokens = read_u32_le(&header, &mut off)?;
    let patch_embed_len = read_u64_le(&header, &mut off)?;
    let deepstack_count = read_u32_le(&header, &mut off)?;
    let deepstack_idx_count = read_u32_le(&header, &mut off)?;
    let mut expected_sha = [0u8; 32];
    expected_sha.copy_from_slice(&header[off..off + 32]);
    off += 32;
    let payload_bytes = read_u64_le(&header, &mut off)?;

    if payload_bytes > MAX_DISK_ENTRY_PAYLOAD_BYTES
        || file_len != (VISION_EMBED_DISK_HEADER_BYTES as u64).saturating_add(payload_bytes)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "vision cache payload length mismatch",
        ));
    }

    let mut payload = vec![0u8; payload_bytes as usize];
    file.read_exact(&mut payload)?;
    let actual_sha: [u8; 32] = Sha256::digest(&payload).into();
    if actual_sha != expected_sha {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "vision cache payload SHA-256 checksum mismatch",
        ));
    }

    let mut p_off = 0usize;
    let embed_bytes = (patch_embed_len as usize)
        .checked_mul(2)
        .filter(|&b| b <= payload.len().saturating_sub(p_off))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated patch_embeds_f16"))?;
    let mut patch_embeds_f16 = Vec::with_capacity(patch_embed_len as usize);
    for chunk in payload[p_off..p_off + embed_bytes].chunks_exact(2) {
        patch_embeds_f16.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    p_off += embed_bytes;

    let idx_bytes = (deepstack_idx_count as usize)
        .checked_mul(4)
        .filter(|&b| b <= payload.len().saturating_sub(p_off))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated deepstack indexes"))?;
    let mut deepstack_layer_indexes = Vec::with_capacity(deepstack_idx_count as usize);
    for chunk in payload[p_off..p_off + idx_bytes].chunks_exact(4) {
        deepstack_layer_indexes.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    p_off += idx_bytes;

    let mut deepstack_embeds = Vec::with_capacity(deepstack_count as usize);
    for _ in 0..deepstack_count {
        let tap_len = read_u64_le(&payload, &mut p_off)?;
        let tap_bytes = (tap_len as usize)
            .checked_mul(2)
            .filter(|&b| b <= payload.len().saturating_sub(p_off))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated deepstack tap"))?;
        let mut tap = Vec::with_capacity(tap_len as usize);
        for chunk in payload[p_off..p_off + tap_bytes].chunks_exact(2) {
            tap.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        p_off += tap_bytes;
        deepstack_embeds.push(tap);
    }

    if p_off != payload.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes in vision cache payload",
        ));
    }

    Ok(CachedVisionOutput {
        patch_embeds_f16,
        grid_thw,
        num_merged_tokens,
        deepstack_embeds,
        deepstack_layer_indexes,
    })
}

fn write_disk_entry(
    disk: &DiskBacking,
    key: &VisionEmbedKey,
    value: &CachedVisionOutput,
    evictions: &AtomicU64,
) -> io::Result<()> {
    let encoded = encode_disk_entry(key, value)?;
    if let Some(budget) = disk.max_disk_bytes {
        if encoded.len() > budget {
            return Ok(());
        }
    }

    let _guard = disk
        .write_lock
        .lock()
        .map_err(|_| io::Error::other("vision disk cache write mutex poisoned"))?;

    fs::create_dir_all(&disk.dir)?;
    let final_path = disk_entry_path(&disk.dir, key);
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = disk.dir.join(format!(
        "{}.{DISK_ENTRY_EXT}.tmp.{}.{}",
        key.hex_id(),
        std::process::id(),
        seq
    ));

    let write_res = (|| -> io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(&encoded)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return write_res;
    }

    if let Some(budget) = disk.max_disk_bytes {
        prune_disk_dir(&disk.dir, budget, &final_path, evictions);
    }
    Ok(())
}

fn prune_disk_dir(dir: &Path, max_disk_bytes: usize, keep_path: &Path, evictions: &AtomicU64) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut entries = Vec::new();
    let mut total_bytes = 0u64;
    for item in read_dir.flatten() {
        let path = item.path();
        if path.extension().and_then(|e| e.to_str()) != Some(DISK_ENTRY_EXT) {
            continue;
        }
        let Ok(meta) = item.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        total_bytes = total_bytes.saturating_add(len);
        let modified = meta.modified().unwrap_or(UNIX_EPOCH);
        entries.push((modified, path, len));
    }
    let budget = max_disk_bytes as u64;
    if total_bytes <= budget {
        return;
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, path, len) in entries {
        if total_bytes <= budget {
            break;
        }
        if path == keep_path {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
            evictions.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_key(seed: u8, geom_seed: u8, model_tag: &str) -> VisionEmbedKey {
        VisionEmbedKey::new([seed; 32], [geom_seed; 32], model_tag)
    }

    fn make_output(len_u16: usize, fill: u16, ds_taps: usize) -> CachedVisionOutput {
        let main = vec![fill; len_u16];
        let taps: Vec<Vec<u16>> = (0..ds_taps)
            .map(|i| vec![fill.wrapping_add((i + 1) as u16); len_u16])
            .collect();
        let idxs: Vec<u32> = (0..ds_taps).map(|i| (i * 8) as u32).collect();
        CachedVisionOutput::new(main, [1, 4, 4], 4).with_deepstack(taps, idxs)
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "sm75_embed_cache_{label}_{}_{}",
            std::process::id(),
            seq
        ))
    }

    #[test]
    fn parse_env_mb_defaults_and_zero_disable() {
        assert_eq!(parse_image_embed_cache_mb(None), 2048);
        assert_eq!(parse_image_embed_cache_mb(Some("")), 2048);
        assert_eq!(parse_image_embed_cache_mb(Some("invalid")), 2048);
        assert_eq!(parse_image_embed_cache_mb(Some("0")), 0);
        assert_eq!(parse_image_embed_cache_mb(Some("512")), 512);

        let disabled = VisionEmbedCache::new(0);
        assert!(!disabled.is_enabled());
        let k = make_key(1, 2, "qwen4");
        assert!(!disabled.insert(k.clone(), make_output(8, 7, 0)));
        assert!(disabled.get(&k).is_none());
        assert_eq!(
            disabled.stats(),
            VisionCacheStats {
                hits: 0,
                misses: 0,
                evictions: 0,
                used_bytes: 0,
                max_bytes: 0,
            }
        );
    }

    #[test]
    fn lru_eviction_exact_byte_accounting_and_overwrite() {
        // Each 16-u16 output = 32 bytes (no deepstack).
        let cache = VisionEmbedCache::new(72);
        let ka = make_key(1, 1, "qwen4");
        let kb = make_key(2, 1, "qwen4");
        let kc = make_key(3, 1, "qwen4");
        let kd = make_key(4, 1, "qwen4");

        assert!(cache.insert(ka.clone(), make_output(16, 10, 0))); // 32 B
        assert!(cache.insert(kb.clone(), make_output(16, 20, 0))); // 64 B
        assert_eq!(cache.stats().used_bytes, 64);
        assert_eq!(cache.stats().evictions, 0);

        // Touch A -> B becomes LRU.
        let hit_a = cache.get(&ka).expect("ka must hit");
        assert_eq!(hit_a.patch_embeds_f16[0], 10);
        assert_eq!(cache.stats().hits, 1);

        // Insert C (32 B): 64 + 32 > 72 -> evicts B, keeps A & C (64 B).
        assert!(cache.insert(kc.clone(), make_output(16, 30, 0)));
        assert_eq!(cache.stats().used_bytes, 64);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&kb).is_none());
        assert_eq!(cache.stats().misses, 1);
        assert!(cache.get(&ka).is_some());
        assert!(cache.get(&kc).is_some());

        // Overwrite A with 20-u16 (40 B): 32 (C) + 40 (A2) = 72 <= 72, no eviction!
        assert!(cache.insert(ka.clone(), make_output(20, 99, 0)));
        assert_eq!(cache.stats().used_bytes, 72);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.get(&ka).unwrap().patch_embeds_f16.len(), 20);

        // Oversized entry (40 u16 = 80 B > 72 B) is rejected without evicting existing entries.
        assert!(!cache.insert(kd.clone(), make_output(40, 5, 0)));
        assert_eq!(cache.stats().used_bytes, 72);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&kd).is_none());

        // DeepStack byte accounting: main (8*2=16) + 2 taps (2*8*2=32) + 2 u32 idx (8) = 56 B.
        let ds_out = make_output(8, 3, 2);
        assert_eq!(ds_out.payload_bytes(), 48);
        assert_eq!(ds_out.byte_size(), 56);
        let cache_ds = VisionEmbedCache::new(56);
        assert!(cache_ds.insert(ka.clone(), ds_out));
        assert_eq!(cache_ds.stats().used_bytes, 56);
        cache_ds.clear();
        assert_eq!(cache_ds.stats().used_bytes, 0);
        assert!(cache_ds.is_empty());
    }

    #[test]
    fn key_isolation_across_image_geom_and_model_tag() {
        let cache = VisionEmbedCache::new(4096);
        let base_geom = VisionGeometry::qwen_default(2048);
        let pre = PreprocessConfig::from_geometry(&base_geom);
        let g1 = compute_qwen_geom_digest(&base_geom, &pre, 48, 48, 10_000.0, 1e-6);

        let mut ds_geom = base_geom.clone();
        ds_geom.deepstack_visual_indexes = vec![8, 16, 24];
        let g2 = compute_qwen_geom_digest(&ds_geom, &pre, 48, 48, 10_000.0, 1e-6);
        let g3 = compute_qwen_geom_digest(&base_geom, &pre, 32, 32, 10_000.0, 1e-6);
        assert_ne!(g1, g2);
        assert_ne!(g1, g3);

        let k_qwen4 = VisionEmbedKey::new([0xaa; 32], g1, "qwen4:v1");
        let k_muse = VisionEmbedKey::new([0xaa; 32], g1, "muse_glimmer:v1");
        let k_geom2 = VisionEmbedKey::new([0xaa; 32], g2, "qwen4:v1");
        let k_img2 = VisionEmbedKey::new([0xab; 32], g1, "qwen4:v1");

        assert_ne!(k_qwen4.digest(), k_muse.digest());
        assert_ne!(k_qwen4.digest(), k_geom2.digest());
        assert_ne!(k_qwen4.digest(), k_img2.digest());

        cache.insert(k_qwen4.clone(), make_output(8, 111, 0));
        cache.insert(k_muse.clone(), make_output(8, 222, 0));
        cache.insert(k_geom2.clone(), make_output(8, 333, 2));

        assert_eq!(cache.get(&k_qwen4).unwrap().patch_embeds_f16[0], 111);
        assert_eq!(cache.get(&k_muse).unwrap().patch_embeds_f16[0], 222);
        assert_eq!(cache.get(&k_geom2).unwrap().patch_embeds_f16[0], 333);
        assert_eq!(cache.get(&k_geom2).unwrap().deepstack_embeds.len(), 2);
        assert!(cache.get(&k_img2).is_none());
    }

    #[test]
    fn disk_roundtrip_corrupt_recovery_and_budget_pruning() {
        let base = unique_temp_dir("disk");
        let mm_dir = mm_disk_cache_dir(&base);
        let k1 = make_key(10, 20, "qwen4:fp");
        let k2 = make_key(11, 20, "qwen4:fp");
        let out1 = make_output(12, 0x1234, 2);
        let out2 = make_output(12, 0x5678, 0);

        // Writer cache persists entries to <base>/v5/mm/.
        let writer = VisionEmbedCache::new(4096).with_disk_dir(&mm_dir, None);
        assert!(writer.insert(k1.clone(), out1.clone()));
        assert!(writer.insert(k2.clone(), out2.clone()));
        assert_eq!(writer.disk_stats().disk_writes, 2);
        assert_eq!(writer.disk_stats().disk_errors, 0);

        let entry_path = disk_entry_path(&mm_dir, &k1);
        let file_len = fs::metadata(&entry_path).unwrap().len();
        assert!(file_len > VISION_EMBED_DISK_HEADER_BYTES as u64);

        // Cold reader cache with empty RAM hits disk and promotes into RAM.
        let reader = VisionEmbedCache::new(4096).with_disk_dir(&mm_dir, None);
        let got1 = reader.get(&k1).expect("disk hit must succeed");
        assert_eq!(*got1, out1);
        assert_eq!(reader.disk_stats().disk_hits, 1);
        assert_eq!(reader.stats().hits, 1);
        assert_eq!(reader.stats().used_bytes, out1.byte_size());
        // Second read hits RAM directly (disk_hits unchanged).
        assert!(reader.get(&k1).is_some());
        assert_eq!(reader.disk_stats().disk_hits, 1);
        assert_eq!(reader.stats().hits, 2);

        // Corrupt a byte in k2's payload and confirm non-fatal recovery.
        let k2_path = disk_entry_path(&mm_dir, &k2);
        let mut raw = fs::read(&k2_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&k2_path, &raw).unwrap();
        assert!(reader.get(&k2).is_none());
        assert_eq!(reader.disk_stats().disk_errors, 1);
        assert!(!k2_path.exists());

        // Disk budget pruning: allow only one ~4 KiB entry, sleep slightly so mtime orders cleanly.
        let prune_dir = mm_disk_cache_dir(&base.join("prune"));
        let budget = (VISION_EMBED_DISK_HEADER_BYTES + 256) as usize;
        let pruned = VisionEmbedCache::new(4096).with_disk_dir(&prune_dir, Some(budget));
        let pa = make_key(31, 1, "qwen4");
        let pb = make_key(32, 1, "qwen4");
        assert!(pruned.insert(pa.clone(), make_output(8, 1, 0)));
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert!(pruned.insert(pb.clone(), make_output(8, 2, 0)));
        assert!(pruned.disk_stats().disk_evictions >= 1);
        let cold_pruned = VisionEmbedCache::new(4096).with_disk_dir(&prune_dir, None);
        assert!(cold_pruned.get(&pb).is_some());
        assert!(cold_pruned.get(&pa).is_none());

        // Invalid disk path (existing regular file) is non-fatal on insert.
        let bad_file = base.join("not_a_dir");
        fs::write(&bad_file, b"x").unwrap();
        let resilient = VisionEmbedCache::new(4096).with_disk_dir(&bad_file, None);
        assert!(resilient.insert(k1.clone(), out1));
        assert_eq!(resilient.disk_stats().disk_errors, 1);
        assert!(resilient.get(&k1).is_some());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn concurrent_cache_access_maintains_bounds_and_telemetry() {
        let cache = Arc::new(VisionEmbedCache::new(256));
        let mut handles = Vec::new();
        for tid in 0..4u8 {
            let c = Arc::clone(&cache);
            handles.push(std::thread::spawn(move || {
                for i in 0..50u8 {
                    let k = make_key((tid * 3 + i) % 12, 7, "qwen4");
                    if c.get(&k).is_none() {
                        c.insert(k, make_output(16, (tid as u16) * 100 + (i as u16), 0));
                    }
                    assert!(c.stats().used_bytes <= 256);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let s = cache.stats();
        assert!(s.used_bytes <= s.max_bytes);
        assert_eq!(s.hits + s.misses, 200);
    }

    #[test]
    fn video_pair_geom_digest_isolates_from_still_image_keys() {
        let geom = VisionGeometry::qwen_default(2048);
        let img_pre = PreprocessConfig::from_geometry(&geom);
        let vid_pre = VideoPreprocessConfig::from_geometry(&geom);
        let g_img = compute_qwen_geom_digest(&geom, &img_pre, 48, 48, 10_000.0, 1e-6);
        let g_vid = compute_qwen_video_geom_digest(&geom, &vid_pre, 48, 48, 10_000.0, 1e-6);
        assert_ne!(g_img, g_vid);

        let mut vid_pre_alt = vid_pre;
        vid_pre_alt.max_tokens_per_frame = 128;
        let g_vid_alt =
            compute_qwen_video_geom_digest(&geom, &vid_pre_alt, 48, 48, 10_000.0, 1e-6);
        assert_ne!(g_vid, g_vid_alt);
    }
}
