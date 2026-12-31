//! Deterministic `.sm75pack` cache key hashing (`PackCacheKey`), exclusive `.lock`
//! file locking, disk free-space preflight, and atomic temp-file commit (`AtomicPackTarget`).

use crate::pack::{StreamingSm75PackWriter, Sm75PackHeader, SM75PACK_FORMAT_VERSION};
use crate::sha256::{sha256_hex, Sha256};
use serde::{Deserialize, Serialize};
use sm75_core::{ParallelTopology, Result, Sm75Error};
use std::collections::{BTreeMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Safety headroom required beyond estimated `.sm75pack` output size (`2 GiB`).
pub const PACK_DISK_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Explicit serialized repacked-weight byte layout version folded into V3 cache keys.
/// Increment ONLY when on-disk `.sm75pack` tensor byte layouts actually change (never on kernel/UI upgrades).
pub const PACK_WEIGHT_LAYOUT_VERSION: u32 = 2;
/// Directory-level GC lock file serializing `.sm75pack` quota eviction, prune, and orphan `.lock` unlinks.
pub const PACK_GC_LOCK_FILENAME: &str = ".pack-gc.lock";
/// Canonical V3 cache key domain tag (content-only, `dcp`-excluded, `.so`-independent).
pub const PACK_CACHE_KEY_DOMAIN_V3: &[u8] = b"SM75PACK_CACHE_KEY_V3\0";
/// Canonical V3 extended cache key domain tag when explicit `PackLayoutFlags` are attached.
pub const PACK_CACHE_KEY_DOMAIN_V3_EXT: &[u8] = b"SM75PACK_CACHE_KEY_V3_EXT\0";
/// Head/tail sample size (`64 KiB`) used for fast content fingerprinting of non-safetensors files.
pub const SHARD_HEAD_TAIL_SAMPLE_BYTES: usize = 64 * 1024;
/// Maximum safetensors JSON header length (`64 MiB`) hashed directly by `fingerprint_shard_content_sha256`.
pub const MAX_SAFETENSORS_HEADER_FINGERPRINT_BYTES: u64 = 64 * 1024 * 1024;
/// Leading byte count (`4 KiB`) hashed by `fingerprint_binary_file_fast`.
pub const BINARY_FAST_HEAD_BYTES: usize = 4096;
/// Streaming buffer size (`64 KiB`) used by `fingerprint_binary_file`.
const BINARY_STREAM_CHUNK_BYTES: usize = 64 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SELF_TMP_PATHS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();

fn active_self_tmp_registry() -> &'static Mutex<HashSet<PathBuf>> {
    ACTIVE_SELF_TMP_PATHS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn register_active_self_tmp_path(path: &Path) {
    if let Ok(mut set) = active_self_tmp_registry().lock() {
        set.insert(path.to_path_buf());
    }
}

fn unregister_active_self_tmp_path(path: &Path) {
    if let Ok(mut set) = active_self_tmp_registry().lock() {
        set.remove(path);
    }
}

fn is_active_self_tmp_path(path: &Path) -> bool {
    active_self_tmp_registry()
        .lock()
        .map(|set| set.contains(path))
        .unwrap_or(false)
}

/// Returns `true` when both `dense_quant` and `lm_head_quant` select pure FP16 weights
/// (making INT8-only knobs inapplicable to serialized weight bytes).
#[inline]
pub fn is_pure_fp16_quant(dense_quant: &str, lm_head_quant: &str) -> bool {
    dense_quant.trim().eq_ignore_ascii_case("fp16")
        && lm_head_quant.trim().eq_ignore_ascii_case("fp16")
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else if v.is_nan() {
        0x7fc0_0000u32
    } else {
        v.to_bits()
    }
}

#[inline]
fn hash_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

#[inline]
fn hash_str(hasher: &mut Sha256, s: &str) {
    hash_bytes(hasher, s.as_bytes());
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Extract UNIX modification timestamp in whole seconds from file metadata.
pub fn file_mtime_secs(meta: &std::fs::Metadata) -> i64 {
    match meta.modified() {
        Ok(mtime) => match mtime.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_secs().min(i64::MAX as u64) as i64,
            Err(e) => -(e.duration().as_secs().min(i64::MAX as u64) as i64),
        },
        Err(_) => 0,
    }
}

/// Source safetensors shard metadata included in `.sm75pack` cache fingerprints.
///
/// NOTE: `collect_source_shards()` populates `mtime_secs` with a deterministic 64-bit
/// content-addressed shard header digest (`shard_content_tag_i64`) instead of filesystem
/// mtime so copying/rsyncing model weights across hosts or mounts NEVER invalidates warm
/// `.sm75pack` caches, while preserving exact struct-literal compatibility for legacy callers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShardFingerprint {
    pub name: String,
    pub size: u64,
    pub mtime_secs: i64,
}

/// Full 256-bit content-addressed shard fingerprint (`name`, `size`, `header_sha256`),
/// completely independent of filesystem timestamps (`mtime`/`ctime`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ContentShardFingerprint {
    pub name: String,
    pub size: u64,
    pub header_sha256: [u8; 32],
}

/// Extract a deterministic 64-bit little-endian tag from a 256-bit content digest.
#[inline]
pub fn shard_content_tag_i64(content_sha256: &[u8; 32]) -> i64 {
    i64::from_le_bytes([
        content_sha256[0],
        content_sha256[1],
        content_sha256[2],
        content_sha256[3],
        content_sha256[4],
        content_sha256[5],
        content_sha256[6],
        content_sha256[7],
    ])
}

/// Fast, mtime-independent content fingerprint for a checkpoint shard file:
/// - For valid `.safetensors` files, reads ONLY the 8-byte little-endian header length plus
///   the JSON header bytes (zero tensor payload scan!) and hashes `(file_len, header_len, header_json)`.
/// - For non-safetensors or oversized/malformed files, reads at most `64 KiB` from head and
///   `64 KiB` from tail and hashes `(file_len, head, tail)`.
pub fn fingerprint_shard_content_sha256(path: &Path) -> Result<[u8; 32]> {
    let mut file = File::open(path).map_err(|e| {
        Sm75Error::Loader(format!(
            "failed to open shard {} for content fingerprinting: {e}",
            path.display()
        ))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| {
            Sm75Error::Loader(format!("failed to stat shard {}: {e}", path.display()))
        })?
        .len();

    if file_len >= 8 {
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to read safetensors header length from {}: {e}",
                path.display()
            ))
        })?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > 0
            && header_len <= MAX_SAFETENSORS_HEADER_FINGERPRINT_BYTES
            && 8u64.saturating_add(header_len) <= file_len
        {
            let mut hdr = vec![0u8; header_len as usize];
            file.read_exact(&mut hdr).map_err(|e| {
                Sm75Error::Loader(format!(
                    "failed to read safetensors header JSON from {}: {e}",
                    path.display()
                ))
            })?;
            let first_non_ws = hdr.iter().copied().find(|b| !b.is_ascii_whitespace());
            if first_non_ws == Some(b'{') {
                let mut h = Sha256::new();
                h.update(b"SM75_SHARD_ST_HDR_V1\0");
                h.update(&file_len.to_le_bytes());
                h.update(&header_len.to_le_bytes());
                h.update(&hdr);
                return Ok(h.finalize());
            }
        }
        file.seek(SeekFrom::Start(0)).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to rewind shard {} for head/tail fingerprinting: {e}",
                path.display()
            ))
        })?;
    }

    let head_len = (file_len as usize).min(SHARD_HEAD_TAIL_SAMPLE_BYTES);
    let mut head = vec![0u8; head_len];
    if head_len > 0 {
        file.read_exact(&mut head).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to read head bytes of {}: {e}",
                path.display()
            ))
        })?;
    }
    let tail = if file_len > SHARD_HEAD_TAIL_SAMPLE_BYTES as u64 {
        let tail_start = file_len - (SHARD_HEAD_TAIL_SAMPLE_BYTES as u64);
        file.seek(SeekFrom::Start(tail_start)).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to seek tail of {}: {e}",
                path.display()
            ))
        })?;
        let mut t = vec![0u8; SHARD_HEAD_TAIL_SAMPLE_BYTES];
        file.read_exact(&mut t).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to read tail bytes of {}: {e}",
                path.display()
            ))
        })?;
        t
    } else {
        Vec::new()
    };

    let mut h = Sha256::new();
    h.update(b"SM75_SHARD_RAW_HT64K_V1\0");
    h.update(&file_len.to_le_bytes());
    hash_bytes(&mut h, &head);
    hash_bytes(&mut h, &tail);
    Ok(h.finalize())
}

/// Compute a content-addressed fingerprint (`"<file_len>:<sha256_hex>"`) for a compiled native
/// library/binary (e.g. `libsm75_aot.so` or `libhumming_sm75.so`) by streaming in `64 KiB` chunks.
pub fn fingerprint_binary_file(path: impl AsRef<Path>) -> Result<String> {
    let path_ref = path.as_ref();
    let mut file = File::open(path_ref).map_err(|e| {
        Sm75Error::Loader(format!(
            "failed to open binary {} for fingerprinting: {e}",
            path_ref.display()
        ))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to stat binary {}: {e}",
                path_ref.display()
            ))
        })?
        .len();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; BINARY_STREAM_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to read binary {} for fingerprinting: {e}",
                path_ref.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{file_len}:{}", sha256_hex(&hasher.finalize())))
}

/// Fast sub-millisecond binary fingerprint (`"<file_len>:head4k:<sha256_hex>"`) hashing file
/// byte length plus the leading `4 KiB` of `path` (mtime-independent).
pub fn fingerprint_binary_file_fast(path: impl AsRef<Path>) -> Result<String> {
    let path_ref = path.as_ref();
    let mut file = File::open(path_ref).map_err(|e| {
        Sm75Error::Loader(format!(
            "failed to open binary {} for fast fingerprinting: {e}",
            path_ref.display()
        ))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to stat binary {}: {e}",
                path_ref.display()
            ))
        })?
        .len();
    let take = (file_len as usize).min(BINARY_FAST_HEAD_BYTES);
    let mut head = vec![0u8; take];
    if take > 0 {
        file.read_exact(&mut head).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to read leading bytes of binary {}: {e}",
                path_ref.display()
            ))
        })?;
    }
    let mut hasher = Sha256::new();
    hasher.update(&file_len.to_le_bytes());
    hasher.update(&head);
    Ok(format!(
        "{file_len}:head4k:{}",
        sha256_hex(&hasher.finalize())
    ))
}

/// Unified, strongly-typed ABI and repacked weight-layout flags shared across Qwen4, Qwen3.8,
/// and Muse-Glimmer so model loaders compute consistent ABI/layout fingerprints without manual
/// ad-hoc bit-shift bitmasks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PackLayoutFlags {
    /// Base AOT / Humming kernel ABI version (`0..=255` occupies low byte of legacy `u32`).
    pub base_abi_version: u32,
    /// VEC4-repacked Skinny NVFP4 MoE weights included (`M <= 8` fast path).
    pub skinny_vec4: bool,
    /// INT4 QPN4 `lm_head` certification shadow included.
    pub lm_head_qpn4: bool,
    /// cuBLASLt per-channel INT8 shadow weights included.
    pub int8_cublaslt_shadow: bool,
    /// Persistent Dual-FP16 dense/shared cache entries included.
    pub dual_fp16_cache: bool,
    /// Speculative drafter weights/metadata packed alongside base model.
    pub include_spec_drafter: bool,
    /// Architecture-specific extra layout bits (default `0`).
    pub arch_extra_bits: u16,
}

impl PackLayoutFlags {
    pub const BIT_SKINNY_VEC4: u32 = 1 << 8;
    pub const BIT_LM_HEAD_QPN4: u32 = 1 << 9;
    pub const BIT_INT8_CUBLASLT_SHADOW: u32 = 1 << 10;
    pub const BIT_DUAL_FP16_CACHE: u32 = 1 << 11;
    pub const BIT_INCLUDE_SPEC_DRAFTER: u32 = 1 << 12;

    pub const fn new(base_abi_version: u32) -> Self {
        Self {
            base_abi_version,
            skinny_vec4: false,
            lm_head_qpn4: false,
            int8_cublaslt_shadow: false,
            dual_fp16_cache: false,
            include_spec_drafter: false,
            arch_extra_bits: 0,
        }
    }

    pub const fn with_skinny_vec4(mut self, enabled: bool) -> Self {
        self.skinny_vec4 = enabled;
        self
    }

    pub const fn with_lm_head_qpn4(mut self, enabled: bool) -> Self {
        self.lm_head_qpn4 = enabled;
        self
    }

    pub const fn with_int8_cublaslt_shadow(mut self, enabled: bool) -> Self {
        self.int8_cublaslt_shadow = enabled;
        self
    }

    pub const fn with_dual_fp16_cache(mut self, enabled: bool) -> Self {
        self.dual_fp16_cache = enabled;
        self
    }

    pub const fn with_spec_drafter(mut self, enabled: bool) -> Self {
        self.include_spec_drafter = enabled;
        self
    }

    pub const fn with_arch_extra_bits(mut self, bits: u16) -> Self {
        self.arch_extra_bits = bits;
        self
    }

    /// Encode into the canonical `u32` ABI word preserving Qwen4 bit positions (`bits 0..=7`:
    /// `base_abi_version & 0xFF`, `bit 8`: `skinny_vec4`, `bit 9`: `lm_head_qpn4`,
    /// `bit 10`: `int8_cublaslt_shadow`, `bit 11`: `dual_fp16_cache`,
    /// `bit 12`: `include_spec_drafter`, `bits 16..=31`: `arch_extra_bits`).
    #[inline]
    pub const fn to_abi_u32(self) -> u32 {
        (self.base_abi_version & 0xFF)
            | if self.skinny_vec4 {
                Self::BIT_SKINNY_VEC4
            } else {
                0
            }
            | if self.lm_head_qpn4 {
                Self::BIT_LM_HEAD_QPN4
            } else {
                0
            }
            | if self.int8_cublaslt_shadow {
                Self::BIT_INT8_CUBLASLT_SHADOW
            } else {
                0
            }
            | if self.dual_fp16_cache {
                Self::BIT_DUAL_FP16_CACHE
            } else {
                0
            }
            | if self.include_spec_drafter {
                Self::BIT_INCLUDE_SPEC_DRAFTER
            } else {
                0
            }
            | ((self.arch_extra_bits as u32) << 16)
    }

    /// Decode a canonical `u32` ABI word back into `PackLayoutFlags`.
    #[inline]
    pub const fn from_abi_u32(bits: u32) -> Self {
        Self {
            base_abi_version: bits & 0xFF,
            skinny_vec4: (bits & Self::BIT_SKINNY_VEC4) != 0,
            lm_head_qpn4: (bits & Self::BIT_LM_HEAD_QPN4) != 0,
            int8_cublaslt_shadow: (bits & Self::BIT_INT8_CUBLASLT_SHADOW) != 0,
            dual_fp16_cache: (bits & Self::BIT_DUAL_FP16_CACHE) != 0,
            include_spec_drafter: (bits & Self::BIT_INCLUDE_SPEC_DRAFTER) != 0,
            arch_extra_bits: (bits >> 16) as u16,
        }
    }

    /// Hash all fields (including full un-truncated `base_abi_version`) into `hasher`.
    pub fn hash_into(&self, hasher: &mut Sha256) {
        hasher.update(b"SM75_PACK_LAYOUT_FLAGS_V1\0");
        hasher.update(&self.base_abi_version.to_le_bytes());
        hasher.update(&[
            u8::from(self.skinny_vec4),
            u8::from(self.lm_head_qpn4),
            u8::from(self.int8_cublaslt_shadow),
            u8::from(self.dual_fp16_cache),
            u8::from(self.include_spec_drafter),
        ]);
        hasher.update(&self.arch_extra_bits.to_le_bytes());
    }
}

/// Optional draft model directory fingerprint (DFlash2 / DSpark / external draft).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftModelFingerprint {
    pub dir_name: String,
    pub config_json_sha256: Option<[u8; 32]>,
    pub config_json_len: u64,
    pub shards: Vec<ShardFingerprint>,
}

impl DraftModelFingerprint {
    /// Collect a deterministic fingerprint from a draft checkpoint directory.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir_ref = dir.as_ref();
        if !dir_ref.is_dir() {
            return Err(Sm75Error::Loader(format!(
                "draft model directory does not exist: {}",
                dir_ref.display()
            )));
        }
        let dir_name = dir_ref
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let cfg_path = dir_ref.join("config.json");
        let (config_json_sha256, config_json_len) = if cfg_path.is_file() {
            let raw = std::fs::read(&cfg_path).map_err(|e| {
                Sm75Error::Loader(format!(
                    "failed to read draft config {}: {e}",
                    cfg_path.display()
                ))
            })?;
            (Some(Sha256::digest(&raw)), raw.len() as u64)
        } else {
            (None, 0)
        };
        let shards = collect_source_shards(dir_ref)?;
        Ok(Self {
            dir_name,
            config_json_sha256,
            config_json_len,
            shards,
        })
    }
}

/// Collect sorted full 256-bit content-addressed fingerprints (`name`, `size`, `header_sha256`)
/// for all `*.safetensors` files directly inside `dir` (following symlinks for HF snapshot layouts).
/// Completely independent of filesystem `mtime`.
pub fn collect_content_shards(dir: impl AsRef<Path>) -> Result<Vec<ContentShardFingerprint>> {
    let dir_ref = dir.as_ref();
    let entries = std::fs::read_dir(dir_ref).map_err(|e| {
        Sm75Error::Loader(format!(
            "failed to read checkpoint directory {}: {e}",
            dir_ref.display()
        ))
    })?;
    let mut shards = Vec::new();
    for entry_res in entries {
        let entry = entry_res?;
        let path = entry.path();
        let is_safetensors = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false);
        if !is_safetensors {
            continue;
        }
        let meta = std::fs::metadata(&path).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to stat shard {}: {e}",
                path.display()
            ))
        })?;
        if !meta.is_file() {
            continue;
        }
        let header_sha256 = fingerprint_shard_content_sha256(&path)?;
        shards.push(ContentShardFingerprint {
            name: entry.file_name().to_string_lossy().into_owned(),
            size: meta.len(),
            header_sha256,
        });
    }
    shards.sort();
    Ok(shards)
}

/// Collect sorted content-addressed `(name, size, header_content_tag)` fingerprints for all
/// `*.safetensors` files directly inside `dir` (following symlinks for HF snapshot layouts).
///
/// Independent of filesystem `mtime`: copying/rsyncing model weights across hosts or mounts
/// produces identical fingerprints without invalidating warm `.sm75pack` caches.
pub fn collect_source_shards(dir: impl AsRef<Path>) -> Result<Vec<ShardFingerprint>> {
    let content = collect_content_shards(dir)?;
    Ok(content
        .into_iter()
        .map(|s| ShardFingerprint {
            name: s.name,
            size: s.size,
            mtime_secs: shard_content_tag_i64(&s.header_sha256),
        })
        .collect())
}

/// Complete SHA-256 fingerprint input covering architecture, topology, format/ABI versions,
/// quantization knobs, raw `config.json` bytes, sorted source shards, and optional draft model.
#[derive(Clone, PartialEq)]
pub struct PackCacheKey {
    pub model_arch: String,
    pub tp: u32,
    pub ep: u32,
    pub dcp: u32,
    pub format_version: u32,
    pub humming_abi_version: u32,
    pub dense_quant: String,
    pub lm_head_quant: String,
    pub int8_sqnr_min_db: f32,
    pub has_humming_int8: bool,
    pub decode_w8a8: bool,
    pub config_json_raw: Vec<u8>,
    pub source_shards: Vec<ShardFingerprint>,
    pub draft_model: Option<DraftModelFingerprint>,
}

impl std::fmt::Debug for PackCacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackCacheKey")
            .field("model_arch", &self.model_arch)
            .field("tp", &self.tp)
            .field("ep", &self.ep)
            .field("dcp", &self.dcp)
            .field("format_version", &self.format_version)
            .field("humming_abi_version", &self.humming_abi_version)
            .field("dense_quant", &self.dense_quant)
            .field("lm_head_quant", &self.lm_head_quant)
            .field("int8_sqnr_min_db", &self.int8_sqnr_min_db)
            .field("has_humming_int8", &self.has_humming_int8)
            .field("decode_w8a8", &self.decode_w8a8)
            .field("config_json_len", &self.config_json_raw.len())
            .field("source_shard_count", &self.source_shards.len())
            .field("has_draft_model", &self.draft_model.is_some())
            .finish()
    }
}

impl PackCacheKey {
    #[allow(clippy::too_many_arguments)]
    pub fn from_model_dir(
        model_dir: impl AsRef<Path>,
        model_arch: impl Into<String>,
        topology: ParallelTopology,
        humming_abi_version: u32,
        dense_quant: impl Into<String>,
        lm_head_quant: impl Into<String>,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        decode_w8a8: bool,
        draft_model_dir: Option<&Path>,
    ) -> Result<Self> {
        let model_ref = model_dir.as_ref();
        let cfg_path = model_ref.join("config.json");
        let config_json_raw = if cfg_path.is_file() {
            std::fs::read(&cfg_path).map_err(|e| {
                Sm75Error::Loader(format!(
                    "failed to read config.json {}: {e}",
                    cfg_path.display()
                ))
            })?
        } else {
            Vec::new()
        };
        let source_shards = collect_source_shards(model_ref)?;
        let draft_model = match draft_model_dir {
            Some(dir) => Some(DraftModelFingerprint::from_dir(dir)?),
            None => None,
        };
        Ok(Self {
            model_arch: model_arch.into(),
            tp: topology.tp,
            ep: topology.ep,
            dcp: topology.dcp,
            format_version: SM75PACK_FORMAT_VERSION,
            humming_abi_version,
            dense_quant: dense_quant.into(),
            lm_head_quant: lm_head_quant.into(),
            int8_sqnr_min_db,
            has_humming_int8,
            decode_w8a8,
            config_json_raw,
            source_shards,
            draft_model,
        })
    }

    /// Normalize inapplicable dense-INT8 knobs (`decode_w8a8`, `BIT_INT8_CUBLASLT_SHADOW`) when
    /// both `dense_quant` and `lm_head_quant` are `"fp16"`. Preserves `int8_sqnr_min_db` and
    /// `has_humming_int8` because Qwen4-FP8 still quantizes routed MoE experts as INT8 Group128;
    /// callers without INT8 MoE (e.g. `ModelPackSpec::from_config` on NVFP4/Qwen3.8/Muse) zero
    /// those fields explicitly.
    pub fn canonicalize_fp16_quant_knobs(&mut self) {
        if is_pure_fp16_quant(&self.dense_quant, &self.lm_head_quant) {
            self.dense_quant = "fp16".to_string();
            self.lm_head_quant = "fp16".to_string();
            self.decode_w8a8 = false;
            self.humming_abi_version &= !PackLayoutFlags::BIT_INT8_CUBLASLT_SHADOW;
        }
    }

    /// Compute the canonical FIPS 180-4 SHA-256 V3 cache fingerprint (`SM75PACK_CACHE_KEY_V3`):
    /// - Content-only weight identity keyed by `(model_arch, tp, ep, format_version,
    ///   PACK_WEIGHT_LAYOUT_VERSION, normalized quant/ABI knobs, config.json, sorted content shards)`.
    /// - Explicitly EXCLUDES `dcp` (KV-only topology axis) and `.so` binary bytes so runtime/kernel
    ///   upgrades and `dcp=1 <-> dcp=2` switches achieve 100% cache hit.
    /// - For pure-FP16 dense/lm_head, zeros ONLY `decode_w8a8` and `BIT_INT8_CUBLASLT_SHADOW`
    ///   while preserving `int8_sqnr_min_db` & `has_humming_int8` so Qwen4-FP8 routed MoE INT8
    ///   packs remain sensitive to MoE SQNR threshold & Humming INT8 availability.
    pub fn digest_sha256(&self) -> [u8; 32] {
        let pure_fp16 = is_pure_fp16_quant(&self.dense_quant, &self.lm_head_quant);
        let eff_abi = if pure_fp16 {
            self.humming_abi_version & !PackLayoutFlags::BIT_INT8_CUBLASLT_SHADOW
        } else {
            self.humming_abi_version
        };
        let eff_dense = if pure_fp16 { "fp16" } else { self.dense_quant.as_str() };
        let eff_lm_head = if pure_fp16 { "fp16" } else { self.lm_head_quant.as_str() };
        let eff_sqnr = self.int8_sqnr_min_db;
        let eff_has_humming_int8 = self.has_humming_int8;
        let eff_decode_w8a8 = if pure_fp16 { false } else { self.decode_w8a8 };

        let mut h = Sha256::new();
        h.update(PACK_CACHE_KEY_DOMAIN_V3);
        h.update(&PACK_WEIGHT_LAYOUT_VERSION.to_le_bytes());
        hash_str(&mut h, &self.model_arch);
        h.update(&self.tp.to_le_bytes());
        h.update(&self.ep.to_le_bytes());
        h.update(&self.format_version.to_le_bytes());
        h.update(&eff_abi.to_le_bytes());
        hash_str(&mut h, eff_dense);
        hash_str(&mut h, eff_lm_head);
        h.update(&canonical_f32_bits(eff_sqnr).to_le_bytes());
        h.update(&[u8::from(eff_has_humming_int8)]);
        h.update(&[u8::from(eff_decode_w8a8)]);
        hash_bytes(&mut h, &self.config_json_raw);

        let mut sorted_shards: Vec<&ShardFingerprint> = self.source_shards.iter().collect();
        sorted_shards.sort();
        h.update(&(sorted_shards.len() as u64).to_le_bytes());
        for shard in sorted_shards {
            hash_str(&mut h, &shard.name);
            h.update(&shard.size.to_le_bytes());
            h.update(&shard.mtime_secs.to_le_bytes());
        }

        match &self.draft_model {
            None => h.update(&[0u8]),
            Some(draft) => {
                h.update(&[1u8]);
                hash_str(&mut h, &draft.dir_name);
                h.update(&draft.config_json_len.to_le_bytes());
                match &draft.config_json_sha256 {
                    None => h.update(&[0u8]),
                    Some(d) => {
                        h.update(&[1u8]);
                        h.update(d);
                    }
                }
                let mut draft_shards: Vec<&ShardFingerprint> = draft.shards.iter().collect();
                draft_shards.sort();
                h.update(&(draft_shards.len() as u64).to_le_bytes());
                for shard in draft_shards {
                    hash_str(&mut h, &shard.name);
                    h.update(&shard.size.to_le_bytes());
                    h.update(&shard.mtime_secs.to_le_bytes());
                }
            }
        }
        h.finalize()
    }

    pub fn digest_hex(&self) -> String {
        sha256_hex(&self.digest_sha256())
    }

    /// Compute the V3 SHA-256 fingerprint folding optional structured [`PackLayoutFlags`].
    ///
    /// Native `.so` binary fingerprints (`_aot_binary_fingerprint`, `_humming_binary_fingerprint`)
    /// are intentionally ignored in V3 so kernel/image upgrades with unchanged `PACK_WEIGHT_LAYOUT_VERSION`
    /// never invalidate warm `.sm75pack` weight caches!
    pub fn digest_sha256_with_extras(
        &self,
        _aot_binary_fingerprint: Option<&str>,
        _humming_binary_fingerprint: Option<&str>,
        layout_flags: Option<PackLayoutFlags>,
    ) -> [u8; 32] {
        let base = self.digest_sha256();
        let Some(mut flags) = layout_flags else {
            return base;
        };
        if is_pure_fp16_quant(&self.dense_quant, &self.lm_head_quant) {
            flags.int8_cublaslt_shadow = false;
        }
        let mut h = Sha256::new();
        h.update(PACK_CACHE_KEY_DOMAIN_V3_EXT);
        h.update(&base);
        flags.hash_into(&mut h);
        h.finalize()
    }

    /// 16-hex-char prefix suitable for filenames and `PackCacheStatus.fingerprint_short`.
    pub fn short_hex(&self) -> String {
        let hex = self.digest_hex();
        hex[..16].to_string()
    }

    pub fn pack_filename(&self, tp_rank: u32) -> String {
        format!("rank{tp_rank}-{}.sm75pack", self.short_hex())
    }

    /// Filename for the decoupled per-rank MTP speculative drafter sidecar sharing the same
    /// base model fingerprint (`rank<N>-<fp16>.mtp.sm75pack`).
    pub fn mtp_sidecar_filename(&self, tp_rank: u32) -> String {
        format!("rank{tp_rank}-{}.mtp.sm75pack", self.short_hex())
    }
}

/// RAII guard that removes a temporary `.sm75pack` file on drop unless disarmed after commit,
/// and tracks active in-process temp paths to protect against container PID reuse.
pub struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    pub fn new(path: PathBuf) -> Self {
        register_active_self_tmp_path(&path);
        Self { path: Some(path) }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn disarm(&mut self) -> Option<PathBuf> {
        let p = self.path.take();
        if let Some(ref path) = p {
            unregister_active_self_tmp_path(path);
        }
        p
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(&p);
            unregister_active_self_tmp_path(&p);
        }
    }
}

#[cfg(unix)]
extern "C" {
    fn flock(fd: std::ffi::c_int, operation: std::ffi::c_int) -> std::ffi::c_int;
    fn kill(pid: std::ffi::c_int, sig: std::ffi::c_int) -> std::ffi::c_int;
}

#[cfg(unix)]
const LOCK_EX: std::ffi::c_int = 2;
#[cfg(unix)]
const LOCK_NB: std::ffi::c_int = 4;
#[cfg(unix)]
const LOCK_UN: std::ffi::c_int = 8;
#[cfg(unix)]
const ESRCH_ERRNO: i32 = 3;

/// Exclusive OS-managed advisory file lock (`.lock` sidecar, `flock` on Unix,
/// `share_mode(0)` on Windows). Never unlinked on drop to avoid inode race conditions.
pub struct PackFileLock {
    file: File,
    lock_path: PathBuf,
}

impl PackFileLock {
    pub fn lock_path_for(target_path: &Path) -> PathBuf {
        append_suffix(target_path, ".lock")
    }

    /// Acquire an exclusive lock on `<target_path>.lock` (blocking on Unix).
    pub fn acquire(target_path: impl AsRef<Path>) -> Result<Self> {
        Self::acquire_exact(Self::lock_path_for(target_path.as_ref()))
    }

    /// Acquire an exclusive lock directly on `lock_path` (without appending `.lock`).
    pub fn acquire_exact(lock_path: impl AsRef<Path>) -> Result<Self> {
        let lock_path = lock_path.as_ref().to_path_buf();
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .open(&lock_path)
                .map_err(|e| {
                    Sm75Error::Loader(format!(
                        "failed to open pack lock {}: {e}",
                        lock_path.display()
                    ))
                })?;
            loop {
                let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
                if rc == 0 {
                    break;
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(Sm75Error::Loader(format!(
                    "flock(LOCK_EX) failed on {}: {err}",
                    lock_path.display()
                )));
            }
            Ok(Self { file, lock_path })
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&lock_path)
                .map_err(|e| {
                    Sm75Error::Loader(format!(
                        "failed to acquire exclusive pack lock {}: {e}",
                        lock_path.display()
                    ))
                })?;
            Ok(Self { file, lock_path })
        }
        #[cfg(not(any(unix, windows)))]
        {
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .open(&lock_path)?;
            Ok(Self { file, lock_path })
        }
    }

    /// Try to acquire an exclusive lock without blocking; returns `Ok(None)` if busy.
    pub fn try_acquire(target_path: impl AsRef<Path>) -> Result<Option<Self>> {
        Self::try_acquire_exact(Self::lock_path_for(target_path.as_ref()))
    }

    /// Try to acquire an exclusive lock directly on `lock_path` without appending `.lock`.
    pub fn try_acquire_exact(lock_path: impl AsRef<Path>) -> Result<Option<Self>> {
        let lock_path = lock_path.as_ref().to_path_buf();
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .open(&lock_path)
                .map_err(|e| {
                    Sm75Error::Loader(format!(
                        "failed to open pack lock {}: {e}",
                        lock_path.display()
                    ))
                })?;
            loop {
                let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
                if rc == 0 {
                    return Ok(Some(Self { file, lock_path }));
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                if err.kind() == std::io::ErrorKind::WouldBlock {
                    return Ok(None);
                }
                return Err(Sm75Error::Loader(format!(
                    "flock(LOCK_EX|LOCK_NB) failed on {}: {err}",
                    lock_path.display()
                )));
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            match OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&lock_path)
            {
                Ok(file) => Ok(Some(Self { file, lock_path })),
                Err(e) if e.raw_os_error() == Some(32) || e.kind() == std::io::ErrorKind::WouldBlock => {
                    Ok(None)
                }
                Err(e) => Err(Sm75Error::Loader(format!(
                    "failed to try-lock {}: {e}",
                    lock_path.display()
                ))),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .open(&lock_path)?;
            Ok(Some(Self { file, lock_path }))
        }
    }

    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }
}

/// Acquire the directory-level `.pack-gc.lock` serializing quota eviction, manual group deletion,
/// and orphan `.lock` unlinking across all ranks and processes.
pub fn acquire_pack_gc_lock(cache_dir: &Path) -> Result<PackFileLock> {
    PackFileLock::acquire_exact(cache_dir.join(PACK_GC_LOCK_FILENAME))
}

/// Unlink a held per-file `.lock` sidecar safely while the caller holds [`acquire_pack_gc_lock`].
fn unlink_pack_lock_holding_gc(lock: PackFileLock) -> bool {
    let path = lock.lock_path().to_path_buf();
    #[cfg(unix)]
    {
        let removed = std::fs::remove_file(&path).is_ok();
        drop(lock);
        removed
    }
    #[cfg(not(unix))]
    {
        drop(lock);
        std::fs::remove_file(&path).is_ok()
    }
}

#[cfg(unix)]
impl Drop for PackFileLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

fn find_existing_ancestor(path: &Path) -> PathBuf {
    let mut cur = if path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        path.to_path_buf()
    };
    while !cur.exists() {
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p.to_path_buf(),
            Some(_) => return PathBuf::from("."),
            None => return PathBuf::from("."),
        }
    }
    cur
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[repr(C)]
struct RawStatvfs {
    f_bsize: std::ffi::c_ulong,
    f_frsize: std::ffi::c_ulong,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_favail: u64,
    f_fsid: std::ffi::c_ulong,
    f_flag: std::ffi::c_ulong,
    f_namemax: std::ffi::c_ulong,
    f_spare: [std::ffi::c_int; 6],
    _guard: [u64; 8],
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
extern "C" {
    fn statvfs(path: *const std::ffi::c_char, buf: *mut RawStatvfs) -> std::ffi::c_int;
}

/// Query unprivileged available filesystem bytes for `dir` via `statvfs` on Linux64.
/// Returns `Ok(None)` on non-Linux platforms (safe skip).
pub fn available_disk_bytes(dir: &Path) -> Result<Option<u64>> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let existing = find_existing_ancestor(dir);
        let c_path = CString::new(existing.as_os_str().as_bytes()).map_err(|_| {
            Sm75Error::InvalidConfig(format!(
                "path contains interior NUL byte: {}",
                existing.display()
            ))
        })?;
        let mut st = RawStatvfs {
            f_bsize: 0,
            f_frsize: 0,
            f_blocks: 0,
            f_bfree: 0,
            f_bavail: 0,
            f_files: 0,
            f_ffree: 0,
            f_favail: 0,
            f_fsid: 0,
            f_flag: 0,
            f_namemax: 0,
            f_spare: [0; 6],
            _guard: [0; 8],
        };
        let rc = unsafe { statvfs(c_path.as_ptr(), &mut st) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            return Err(Sm75Error::Loader(format!(
                "statvfs failed for {}: {err}",
                existing.display()
            )));
        }
        let unit = if st.f_frsize > 0 {
            st.f_frsize as u64
        } else {
            st.f_bsize as u64
        };
        Ok(Some(st.f_bavail.saturating_mul(unit)))
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = find_existing_ancestor(dir);
        Ok(None)
    }
}

/// Scale a per-rank estimated pack byte budget across `tp` ranks for cold-write preflight (P1-04).
#[inline]
pub fn scaled_pack_required_bytes(est_rank_bytes: u64, tp: u32) -> u64 {
    est_rank_bytes.saturating_mul(tp.max(1) as u64)
}

/// Preflight disk space check verifying at least `est_rank_bytes * tp + 2 GiB` are available
/// when writing all `tp` rank packs onto a shared cache volume (P1-04).
pub fn check_disk_space_for_tp(dir: &Path, est_rank_bytes: u64, tp: u32) -> Result<Option<u64>> {
    check_disk_space(dir, scaled_pack_required_bytes(est_rank_bytes, tp))
}

/// Preflight disk space check verifying at least `required_bytes + 2 GiB` are available.
/// Returns `Ok(Some(avail_bytes))` on Linux64 or `Ok(None)` where `statvfs` is skipped.
pub fn check_disk_space(dir: &Path, required_bytes: u64) -> Result<Option<u64>> {
    let needed = required_bytes
        .checked_add(PACK_DISK_HEADROOM_BYTES)
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "disk space requirement overflow ({required_bytes} + {PACK_DISK_HEADROOM_BYTES})"
            ))
        })?;
    let Some(avail) = available_disk_bytes(dir)? else {
        return Ok(None);
    };
    if avail < needed {
        return Err(Sm75Error::Loader(format!(
            "insufficient disk space in {}: available {avail} B < needed {needed} B (required {required_bytes} B + headroom {PACK_DISK_HEADROOM_BYTES} B)",
            dir.display()
        )));
    }
    Ok(Some(avail))
}

fn sync_parent_dir(final_path: &Path) {
    #[cfg(unix)]
    {
        let parent = match final_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    #[cfg(not(unix))]
    let _ = final_path;
}

/// Atomic `.sm75pack` commit handle holding an exclusive `.lock`, preflighted disk space,
/// and a `TempFileGuard` over `.tmp-<pid>-<ts>` in the target directory.
pub struct AtomicPackTarget {
    final_path: PathBuf,
    tmp_path: PathBuf,
    temp_file: Option<File>,
    guard: TempFileGuard,
    _lock: PackFileLock,
}

impl AtomicPackTarget {
    /// Prepare an exclusive atomic pack write for `final_path` with `required_bytes + 2 GiB`
    /// free-space preflight. Blocks if another writer holds `<final_path>.lock`.
    pub fn begin(final_path: impl AsRef<Path>, required_bytes: u64) -> Result<Self> {
        let final_buf = final_path.as_ref().to_path_buf();
        let lock = PackFileLock::acquire(&final_buf)?;
        Self::prepare_with_lock(final_buf, required_bytes, lock)
    }

    /// Prepare an exclusive atomic pack write for `final_path` with `est_rank_bytes * tp + 2 GiB`
    /// free-space preflight (P1-04). Blocks if another writer holds `<final_path>.lock`.
    pub fn begin_for_tp(
        final_path: impl AsRef<Path>,
        est_rank_bytes: u64,
        tp: u32,
    ) -> Result<Self> {
        Self::begin(final_path, scaled_pack_required_bytes(est_rank_bytes, tp))
    }

    /// Non-blocking TP-scaled variant returning `Ok(None)` when another writer holds `<final_path>.lock`.
    pub fn try_begin_for_tp(
        final_path: impl AsRef<Path>,
        est_rank_bytes: u64,
        tp: u32,
    ) -> Result<Option<Self>> {
        Self::try_begin(final_path, scaled_pack_required_bytes(est_rank_bytes, tp))
    }

    /// Non-blocking variant returning `Ok(None)` when another writer holds `<final_path>.lock`.
    pub fn try_begin(final_path: impl AsRef<Path>, required_bytes: u64) -> Result<Option<Self>> {
        let final_buf = final_path.as_ref().to_path_buf();
        let Some(lock) = PackFileLock::try_acquire(&final_buf)? else {
            return Ok(None);
        };
        Ok(Some(Self::prepare_with_lock(final_buf, required_bytes, lock)?))
    }

    fn prepare_with_lock(
        final_path: PathBuf,
        required_bytes: u64,
        lock: PackFileLock,
    ) -> Result<Self> {
        let file_name = final_path
            .file_name()
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!(
                    "pack target path has no filename: {}",
                    final_path.display()
                ))
            })?
            .to_string_lossy()
            .into_owned();
        let parent_dir = match final_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => {
                std::fs::create_dir_all(p)?;
                p.to_path_buf()
            }
            _ => PathBuf::from("."),
        };
        check_disk_space(&parent_dir, required_bytes)?;

        let pid = std::process::id();
        let mut created: Option<(PathBuf, File)> = None;
        for attempt in 0..16u32 {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = if attempt == 0 && seq == 0 {
                format!("{file_name}.tmp-{pid}-{ts}")
            } else {
                format!("{file_name}.tmp-{pid}-{ts}-{seq}")
            };
            let candidate = parent_dir.join(tmp_name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    created = Some((candidate, file));
                    break;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(Sm75Error::Loader(format!(
                        "failed to create temp pack file {}: {e}",
                        candidate.display()
                    )));
                }
            }
        }
        let (tmp_path, file) = created.ok_or_else(|| {
            Sm75Error::Loader(format!(
                "exhausted unique temp filenames for {}",
                final_path.display()
            ))
        })?;
        let guard = TempFileGuard::new(tmp_path.clone());
        Ok(Self {
            final_path,
            tmp_path,
            temp_file: Some(file),
            guard,
            _lock: lock,
        })
    }

    pub fn final_path(&self) -> &Path {
        &self.final_path
    }

    pub fn temp_path(&self) -> &Path {
        &self.tmp_path
    }

    /// Extract the exclusive temp `File` handle once (for custom writers).
    pub fn take_temp_file(&mut self) -> Result<File> {
        self.temp_file.take().ok_or_else(|| {
            Sm75Error::InvalidConfig("AtomicPackTarget temp file was already taken".to_string())
        })
    }

    /// Open a `StreamingSm75PackWriter` backed by the guarded temp file.
    pub fn open_writer(
        &mut self,
        tp_rank: u32,
        topology: ParallelTopology,
        fingerprint_sha256: [u8; 32],
        repacked: bool,
    ) -> Result<StreamingSm75PackWriter> {
        let file = self.take_temp_file()?;
        StreamingSm75PackWriter::create_from_file(
            file,
            tp_rank,
            topology,
            fingerprint_sha256,
            repacked,
        )
    }

    /// Finish the streaming writer (`flush` + header backfill + `sync_data()`) and
    /// atomically rename the temp file onto `final_path`.
    pub fn commit_with_writer(
        self,
        writer: StreamingSm75PackWriter,
    ) -> Result<(PathBuf, Sm75PackHeader)> {
        let header = writer.finish()?;
        let committed_path = self.commit()?;
        Ok((committed_path, header))
    }

    /// Sync (if still holding the handle), close, and atomically rename the temp file
    /// onto `final_path`, disarming `TempFileGuard`.
    pub fn commit(mut self) -> Result<PathBuf> {
        if let Some(f) = self.temp_file.take() {
            f.sync_data()?;
            drop(f);
        }
        std::fs::rename(&self.tmp_path, &self.final_path).map_err(|e| {
            Sm75Error::Loader(format!(
                "atomic rename failed {} -> {}: {e}",
                self.tmp_path.display(),
                self.final_path.display()
            ))
        })?;
        let _ = self.guard.disarm();
        sync_parent_dir(&self.final_path);
        Ok(self.final_path)
    }
}

/// Summary returned by [`cleanup_stale_pack_temps`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleTempCleanupReport {
    pub removed_files: usize,
    pub freed_bytes: u64,
    pub skipped_locked: usize,
}

/// Parse `<base>.sm75pack.tmp-<pid>-<ts>` or `<base>.sm75pack.tmp-<pid>-<ts>-<seq>`,
/// returning `(<base>.sm75pack, pid)`.
fn parse_pack_tmp_filename(file_name: &str) -> Option<(&str, u32)> {
    const MARKER: &str = ".sm75pack.tmp-";
    let (base, suffix) = file_name.split_once(MARKER)?;
    if base.is_empty() {
        return None;
    }
    let mut parts = suffix.split('-');
    let pid_str = parts.next()?;
    let ts_str = parts.next()?;
    let seq_opt = parts.next();
    if parts.next().is_some() {
        return None;
    }
    let pid = pid_str.parse::<u32>().ok()?;
    let _ts = ts_str.parse::<u128>().ok()?;
    if let Some(seq_str) = seq_opt {
        let _seq = seq_str.parse::<u64>().ok()?;
    }
    let final_len = base.len() + ".sm75pack".len();
    Some((&file_name[..final_len], pid))
}

#[cfg(unix)]
fn is_pid_dead(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let Ok(raw_pid) = std::ffi::c_int::try_from(pid) else {
        return true;
    };
    let rc = unsafe { kill(raw_pid, 0) };
    rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(ESRCH_ERRNO)
}

#[cfg(not(unix))]
fn is_pid_dead(_pid: u32) -> bool {
    false
}

/// Non-recursively scan `cache_dir` for leftover `<base>.sm75pack.tmp-<pid>-<ts>[-<seq>]`
/// (including `.mtp.sm75pack.tmp-*`) files from crashed/killed builds and remove any unlocked file
/// that is NOT in `ACTIVE_SELF_TMP_PATHS` and whose owner PID is dead, reused by this container
/// process (`pid == self_pid`), or older than `max_age`.
pub fn cleanup_stale_pack_temps(cache_dir: &Path, max_age: Duration) -> StaleTempCleanupReport {
    let mut report = StaleTempCleanupReport::default();
    if !cache_dir.is_dir() {
        return report;
    }
    let _gc_lock = match acquire_pack_gc_lock(cache_dir) {
        Ok(l) => Some(l),
        Err(_) => None,
    };
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return report;
    };
    let mut candidates: Vec<(PathBuf, String, u32)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let file_name_os = entry.file_name();
        let Some(file_name) = file_name_os.to_str() else {
            continue;
        };
        if let Some((final_name, pid)) = parse_pack_tmp_filename(file_name) {
            candidates.push((entry.path(), final_name.to_string(), pid));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0));

    let self_pid = std::process::id();
    let now = SystemTime::now();
    for (tmp_path, final_name, pid) in candidates {
        if is_active_self_tmp_path(&tmp_path) {
            continue;
        }
        let final_path = cache_dir.join(&final_name);
        let lock = match PackFileLock::try_acquire(&final_path) {
            Ok(Some(lock)) => lock,
            Ok(None) => {
                report.skipped_locked += 1;
                continue;
            }
            Err(_) => continue,
        };
        let Ok(meta) = std::fs::metadata(&tmp_path) else {
            drop(lock);
            continue;
        };
        if !meta.is_file() {
            drop(lock);
            continue;
        }
        let stale_by_age = meta
            .modified()
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age > max_age);
        // If `pid == self_pid` yet `tmp_path` is NOT registered in `ACTIVE_SELF_TMP_PATHS`,
        // it is an orphan left by a prior container process that had the same PID!
        let stale_by_pid = is_pid_dead(pid) || pid == self_pid;
        if stale_by_pid || stale_by_age {
            let file_len = meta.len();
            if std::fs::remove_file(&tmp_path).is_ok() {
                report.removed_files += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(file_len);
                if _gc_lock.is_some() && !final_path.exists() {
                    let _ = unlink_pack_lock_holding_gc(lock);
                    continue;
                }
            }
        }
        drop(lock);
    }
    report
}

/// Summary returned by [`cleanup_orphan_pack_locks`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrphanLockSweepStats {
    pub removed_locks: usize,
    pub skipped_locked: usize,
    pub remaining_orphan_locks: usize,
}

fn parse_pack_lock_target_name(file_name: &str) -> Option<&str> {
    if file_name == PACK_GC_LOCK_FILENAME {
        return None;
    }
    let target = file_name.strip_suffix(".lock")?;
    if target.ends_with(".sm75pack") {
        Some(target)
    } else {
        None
    }
}

/// Count unlocked or locked orphaned `*.sm75pack.lock` (including `.mtp.sm75pack.lock`) files in
/// `cache_dir` that have NO backing `.sm75pack` / `.mtp.sm75pack` file and NO `.tmp-*` file.
pub fn count_orphan_pack_locks(cache_dir: &Path) -> usize {
    if !cache_dir.is_dir() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut backing_targets: HashSet<String> = HashSet::new();
    let mut lock_targets: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let file_name_os = entry.file_name();
        let Some(name) = file_name_os.to_str() else {
            continue;
        };
        if let Some(target) = parse_pack_lock_target_name(name) {
            lock_targets.push(target.to_string());
        } else if let Some((final_name, _)) = parse_pack_tmp_filename(name) {
            backing_targets.insert(final_name.to_string());
        } else if name.ends_with(".sm75pack") {
            backing_targets.insert(name.to_string());
        }
    }
    lock_targets
        .into_iter()
        .filter(|t| !backing_targets.contains(t))
        .count()
}

/// Sweep all unlocked orphaned `*.sm75pack.lock` (and `*.mtp.sm75pack.lock`) files lacking a
/// backing `.sm75pack` / `.mtp.sm75pack` or `.tmp-*` file, serialized under `.pack-gc.lock`.
pub fn cleanup_orphan_pack_locks(cache_dir: &Path) -> OrphanLockSweepStats {
    let mut stats = OrphanLockSweepStats::default();
    if !cache_dir.is_dir() {
        return stats;
    }
    let Ok(_gc_lock) = acquire_pack_gc_lock(cache_dir) else {
        return stats;
    };
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return stats;
    };
    let mut backing_targets: HashSet<String> = HashSet::new();
    let mut lock_candidates: Vec<(PathBuf, String)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let file_name_os = entry.file_name();
        let Some(name) = file_name_os.to_str() else {
            continue;
        };
        if let Some(target) = parse_pack_lock_target_name(name) {
            lock_candidates.push((entry.path(), target.to_string()));
        } else if let Some((final_name, _)) = parse_pack_tmp_filename(name) {
            backing_targets.insert(final_name.to_string());
        } else if name.ends_with(".sm75pack") {
            backing_targets.insert(name.to_string());
        }
    }
    lock_candidates.sort_by(|a, b| a.0.cmp(&b.0));

    for (_lock_path, target_name) in lock_candidates {
        if backing_targets.contains(&target_name) {
            continue;
        }
        let target_path = cache_dir.join(&target_name);
        match PackFileLock::try_acquire(&target_path) {
            Ok(Some(lock)) => {
                if !target_path.exists() && unlink_pack_lock_holding_gc(lock) {
                    stats.removed_locks += 1;
                } else {
                    stats.remaining_orphan_locks += 1;
                }
            }
            Ok(None) => {
                stats.skipped_locked += 1;
                stats.remaining_orphan_locks += 1;
            }
            Err(_) => {
                stats.remaining_orphan_locks += 1;
            }
        }
    }
    stats
}

/// Best-effort LRU touch updating `path`'s `mtime` to `SystemTime::now()` so LRU eviction
/// stays accurate under `noatime`/`relatime` mounts. Gracefully ignores read-only errors.
pub fn touch_pack_lru(path: &Path) {
    let _ = OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|f| f.set_modified(SystemTime::now()));
}

/// Summary returned by [`enforce_pack_cache_quota`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackQuotaPruneReport {
    pub removed_groups: usize,
    pub removed_files: usize,
    #[serde(default)]
    pub removed_locks: usize,
    pub freed_bytes: u64,
    pub remaining_bytes: u64,
    pub skipped_protected: Vec<String>,
}

/// Parse `rank<N>-<fp16>.sm75pack` OR decoupled `rank<N>-<fp16>.mtp.sm75pack` returning lowercase
/// 16-hex `<fp16>` so base packs and MTP sidecars always belong to the exact same GC group.
pub fn parse_pack_group_fingerprint(file_name: &str) -> Option<String> {
    let inner = file_name.strip_prefix("rank")?;
    let stem = inner
        .strip_suffix(".mtp.sm75pack")
        .or_else(|| inner.strip_suffix(".sm75pack"))?;
    let (rank_str, fp_str) = stem.split_once('-')?;
    if rank_str.is_empty() || rank_str.parse::<u32>().is_err() {
        return None;
    }
    if fp_str.len() != 16 || !fp_str.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(fp_str.to_ascii_lowercase())
}

fn parse_rank_pack_fingerprint(file_name: &str) -> Option<String> {
    parse_pack_group_fingerprint(file_name)
}

/// Per-fingerprint group metadata returned by [`inspect_pack_cache_directory`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackDirGroupInfo {
    pub fingerprint: String,
    pub total_bytes: u64,
    pub mtime_ms: i64,
    pub files: Vec<String>,
    pub has_mtp_sidecar: bool,
}

/// Stale temporary file entry returned by [`inspect_pack_cache_directory`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackDirTempInfo {
    pub name: String,
    pub final_name: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub pid: u32,
}

/// Full directory inspection summary including groups (base + `.mtp.sm75pack`), stale `.tmp-*`,
/// and `orphan_lock_count`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackCacheDirInspection {
    pub total_pack_bytes: u64,
    pub stale_tmp_bytes: u64,
    pub orphan_lock_count: usize,
    pub groups: Vec<PackDirGroupInfo>,
    pub stale_temps: Vec<PackDirTempInfo>,
}

/// Inspect a `.sm75pack` cache directory read-only, grouping `.sm75pack` and `.mtp.sm75pack`
/// sidecars under each 16-hex fingerprint and counting orphaned `*.sm75pack.lock` files.
pub fn inspect_pack_cache_directory(cache_dir: &Path) -> PackCacheDirInspection {
    let mut out = PackCacheDirInspection::default();
    if !cache_dir.is_dir() {
        return out;
    }
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return out;
    };
    let mut groups_map: BTreeMap<String, PackDirGroupInfo> = BTreeMap::new();
    let mut backing_targets: HashSet<String> = HashSet::new();
    let mut lock_targets: Vec<String> = Vec::new();

    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let file_name_os = entry.file_name();
        let Some(name) = file_name_os.to_str() else {
            continue;
        };
        if let Some(target) = parse_pack_lock_target_name(name) {
            lock_targets.push(target.to_string());
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        let size_bytes = meta.len();
        let mtime_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);

        if let Some((final_name, pid)) = parse_pack_tmp_filename(name) {
            backing_targets.insert(final_name.to_string());
            out.stale_tmp_bytes = out.stale_tmp_bytes.saturating_add(size_bytes);
            out.stale_temps.push(PackDirTempInfo {
                name: name.to_string(),
                final_name: final_name.to_string(),
                size_bytes,
                mtime_ms,
                pid,
            });
            continue;
        }

        if let Some(fp) = parse_pack_group_fingerprint(name) {
            backing_targets.insert(name.to_string());
            out.total_pack_bytes = out.total_pack_bytes.saturating_add(size_bytes);
            let is_mtp = name.ends_with(".mtp.sm75pack");
            let g = groups_map
                .entry(fp.clone())
                .or_insert_with(|| PackDirGroupInfo {
                    fingerprint: fp,
                    total_bytes: 0,
                    mtime_ms,
                    files: Vec::new(),
                    has_mtp_sidecar: false,
                });
            g.total_bytes = g.total_bytes.saturating_add(size_bytes);
            g.mtime_ms = g.mtime_ms.max(mtime_ms);
            g.has_mtp_sidecar |= is_mtp;
            g.files.push(name.to_string());
        }
    }

    out.orphan_lock_count = lock_targets
        .into_iter()
        .filter(|t| !backing_targets.contains(t))
        .count();
    for g in groups_map.values_mut() {
        g.files.sort();
    }
    out.groups = groups_map.into_values().collect();
    out.stale_temps.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Atomically delete ALL rank packs (`rankN-<fp>.sm75pack`), MTP sidecars
/// (`rankN-<fp>.mtp.sm75pack`), and their `.lock` sidecars for one fingerprint group under
/// `.pack-gc.lock`. Returns `Ok(None)` if any file in the group is currently locked.
pub fn delete_pack_group_atomic(
    cache_dir: &Path,
    fingerprint_short: &str,
) -> Result<Option<(usize, u64, usize)>> {
    if !cache_dir.is_dir() {
        return Ok(Some((0, 0, 0)));
    }
    let fp_norm = fingerprint_short.trim().to_ascii_lowercase();
    let _gc_lock = acquire_pack_gc_lock(cache_dir)?;
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return Ok(Some((0, 0, 0)));
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let file_name_os = entry.file_name();
        let Some(name) = file_name_os.to_str() else {
            continue;
        };
        if parse_pack_group_fingerprint(name).as_deref() == Some(fp_norm.as_str()) {
            paths.push(entry.path());
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Ok(Some((0, 0, 0)));
    }

    let mut locks = Vec::with_capacity(paths.len());
    for p in &paths {
        match PackFileLock::try_acquire(p)? {
            Some(lock) => locks.push(lock),
            None => return Ok(None),
        }
    }

    let mut removed_files = 0usize;
    let mut freed_bytes = 0u64;
    let mut removed_locks = 0usize;
    for (p, lock) in paths.into_iter().zip(locks.into_iter()) {
        let len = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        if std::fs::remove_file(&p).is_ok() {
            removed_files += 1;
            freed_bytes = freed_bytes.saturating_add(len);
            if unlink_pack_lock_holding_gc(lock) {
                removed_locks += 1;
            }
        }
    }
    Ok(Some((removed_files, freed_bytes, removed_locks)))
}

struct PackFingerprintGroup {
    fingerprint: String,
    total_bytes: u64,
    last_used_mtime: SystemTime,
    files: Vec<(PathBuf, u64)>,
}

/// Optional LRU disk quota enforcement for `.sm75pack` (and `.mtp.sm75pack`) rank groups in
/// `cache_dir`, serialized by `.pack-gc.lock` with zero-orphan `.lock` unlinking.
///
/// - `max_bytes == 0` disables eviction (`0` = unlimited) and returns an empty report.
/// - Groups all `rank<N>-<fp16>.sm75pack` and `rank<N>-<fp16>.mtp.sm75pack` files by 16-hex
///   `<fp16>` fingerprint and evicts the oldest groups first (by max rank `mtime`) atomically
///   across all ranks while holding `.pack-gc.lock` + per-rank `PackFileLock` locks, unlinking
///   `.sm75pack.lock` sidecars alongside deleted packs and strictly skipping protected/locked groups.
pub fn enforce_pack_cache_quota(
    cache_dir: &Path,
    max_bytes: u64,
    protect_fingerprints: &[&str],
) -> PackQuotaPruneReport {
    let mut report = PackQuotaPruneReport::default();
    if max_bytes == 0 || !cache_dir.is_dir() {
        return report;
    }
    let Ok(_gc_lock) = acquire_pack_gc_lock(cache_dir) else {
        return report;
    };
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return report;
    };

    let mut groups_map: BTreeMap<String, PackFingerprintGroup> = BTreeMap::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let file_name_os = entry.file_name();
        let Some(file_name) = file_name_os.to_str() else {
            continue;
        };
        let Some(fp) = parse_rank_pack_fingerprint(file_name) else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
        let group = groups_map
            .entry(fp.clone())
            .or_insert_with(|| PackFingerprintGroup {
                fingerprint: fp,
                total_bytes: 0,
                last_used_mtime: mtime,
                files: Vec::new(),
            });
        group.total_bytes = group.total_bytes.saturating_add(len);
        if mtime > group.last_used_mtime {
            group.last_used_mtime = mtime;
        }
        group.files.push((path, len));
    }

    let mut current_total = groups_map
        .values()
        .fold(0u64, |acc, g| acc.saturating_add(g.total_bytes));
    if current_total <= max_bytes {
        report.remaining_bytes = current_total;
        return report;
    }

    let mut groups: Vec<PackFingerprintGroup> = groups_map.into_values().collect();
    for g in &mut groups {
        g.files.sort_by(|a, b| a.0.cmp(&b.0));
    }
    groups.sort_by(|a, b| {
        a.last_used_mtime
            .cmp(&b.last_used_mtime)
            .then_with(|| a.fingerprint.cmp(&b.fingerprint))
    });

    for group in groups {
        if current_total <= max_bytes {
            break;
        }
        if protect_fingerprints
            .iter()
            .any(|p| p.trim().eq_ignore_ascii_case(&group.fingerprint))
        {
            report.skipped_protected.push(group.fingerprint);
            continue;
        }
        let mut locks = Vec::with_capacity(group.files.len());
        let mut all_locked = true;
        for (path, _) in &group.files {
            match PackFileLock::try_acquire(path) {
                Ok(Some(lock)) => locks.push(lock),
                Ok(None) | Err(_) => {
                    all_locked = false;
                    break;
                }
            }
        }
        if !all_locked {
            drop(locks);
            continue;
        }

        let mut removed_in_group = 0usize;
        let mut removed_locks_in_group = 0usize;
        let mut freed_in_group = 0u64;
        for ((path, recorded_len), lock) in group.files.into_iter().zip(locks.into_iter()) {
            let actual_len = std::fs::metadata(&path)
                .map(|m| m.len())
                .unwrap_or(recorded_len);
            if std::fs::remove_file(&path).is_ok() {
                removed_in_group += 1;
                freed_in_group = freed_in_group.saturating_add(actual_len);
                if unlink_pack_lock_holding_gc(lock) {
                    removed_locks_in_group += 1;
                }
            }
        }

        if removed_in_group > 0 {
            report.removed_groups += 1;
            report.removed_files += removed_in_group;
            report.removed_locks += removed_locks_in_group;
            report.freed_bytes = report.freed_bytes.saturating_add(freed_in_group);
            current_total = current_total.saturating_sub(freed_in_group.min(group.total_bytes));
        }
    }

    report.remaining_bytes = current_total;
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_cache_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sm75_cache_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_file_with_age(path: &Path, size: usize, age_secs: u64) {
        std::fs::write(path, vec![0x5Au8; size]).unwrap();
        let target = SystemTime::now()
            .checked_sub(Duration::from_secs(age_secs))
            .unwrap_or(UNIX_EPOCH);
        OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(target)
            .unwrap();
    }

    #[test]
    fn tp_scaled_pack_disk_preflight_scales_cleanly() {
        assert_eq!(scaled_pack_required_bytes(5_000_000_000, 1), 5_000_000_000);
        assert_eq!(scaled_pack_required_bytes(5_000_000_000, 0), 5_000_000_000);
        assert_eq!(scaled_pack_required_bytes(5_000_000_000, 4), 20_000_000_000);
        assert_eq!(scaled_pack_required_bytes(u64::MAX, 4), u64::MAX);
    }

    #[test]
    fn cleanup_stale_pack_temps_handles_dead_pid_live_pid_and_locked_pack() {
        let dir = unique_cache_test_dir("stale_temps");

        // Missing dir returns empty report cleanly.
        let empty = cleanup_stale_pack_temps(&dir.join("missing"), Duration::from_secs(60));
        assert_eq!(empty, StaleTempCleanupReport::default());

        // 1. Locked pack temp MUST be skipped and counted in `skipped_locked`.
        let locked_final = dir.join("rank0-aaaaaaaaaaaaaaaa.sm75pack");
        let locked_tmp = dir.join("rank0-aaaaaaaaaaaaaaaa.sm75pack.tmp-99999999-1700000000");
        write_file_with_age(&locked_tmp, 128, 36_000);
        let _lock = PackFileLock::acquire(&locked_final).unwrap();

        // 2. Active in-process temp (tracked by TempFileGuard) MUST be skipped even if old.
        let live_pid = std::process::id();
        let live_tmp = dir.join(format!(
            "rank1-bbbbbbbbbbbbbbbb.sm75pack.tmp-{live_pid}-1700000000-1"
        ));
        write_file_with_age(&live_tmp, 256, 36_000);
        let mut live_guard = TempFileGuard::new(live_tmp.clone());

        // 2b. Unregistered temp with the EXACT same PID (container PID reuse after SIGKILL) MUST be removed!
        let reused_pid_tmp = dir.join(format!(
            "rank1-abababababababab.sm75pack.tmp-{live_pid}-1700000000-9"
        ));
        std::fs::write(&reused_pid_tmp, vec![0x44u8; 320]).unwrap();

        // 3. Dead PID temp with fresh mtime (removed on Unix via kill(pid, 0) == ESRCH).
        let dead_fresh_tmp = dir.join("rank2-cccccccccccccccc.sm75pack.tmp-99999999-1700000000");
        std::fs::write(&dead_fresh_tmp, vec![0x11u8; 512]).unwrap();

        // 4. Dead PID temp with expired mtime (removed on both Unix and non-Unix).
        let dead_old_tmp = dir.join("rank3-dddddddddddddddd.sm75pack.tmp-88888888-1700000000-2");
        write_file_with_age(&dead_old_tmp, 64, 36_000);

        // 5. Unrelated real pack and non-matching temp files MUST stay untouched.
        let good_pack = dir.join("rank0-eeeeeeeeeeeeeeee.sm75pack");
        std::fs::write(&good_pack, vec![0x22u8; 32]).unwrap();
        let unrelated = dir.join("notes.tmp-99999999-1700000000");
        std::fs::write(&unrelated, vec![0x33u8; 16]).unwrap();

        let report = cleanup_stale_pack_temps(&dir, Duration::from_secs(6 * 3600));
        assert_eq!(report.skipped_locked, 1);
        assert!(locked_tmp.exists(), "locked pack temp must not be removed");
        assert!(live_tmp.exists(), "active in-process temp must not be removed");
        assert!(!reused_pid_tmp.exists(), "reused container PID orphan temp must be removed");
        assert!(good_pack.exists());
        assert!(unrelated.exists());
        assert!(!dead_old_tmp.exists(), "aged temp must be removed");

        #[cfg(unix)]
        {
            assert!(!dead_fresh_tmp.exists(), "dead PID temp must be removed on Unix");
            assert_eq!(report.removed_files, 3);
            assert_eq!(report.freed_bytes, 320 + 512 + 64);
        }
        #[cfg(not(unix))]
        {
            assert_eq!(report.removed_files, 2);
            assert_eq!(report.freed_bytes, 320 + 64);
        }

        let _ = live_guard.disarm();
        drop(_lock);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn touch_pack_lru_updates_mtime_and_ignores_missing_files() {
        let dir = unique_cache_test_dir("touch_lru");
        let pack = dir.join("rank0-1234567890abcdef.sm75pack");
        write_file_with_age(&pack, 64, 7200);
        let before = file_mtime_secs(&std::fs::metadata(&pack).unwrap());

        touch_pack_lru(&pack);
        let after = file_mtime_secs(&std::fs::metadata(&pack).unwrap());
        assert!(
            after > before + 3600,
            "expected touch_pack_lru to advance mtime: before={before}, after={after}"
        );

        // Missing path must be ignored gracefully without panicking.
        touch_pack_lru(&dir.join("nonexistent.sm75pack"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn enforce_pack_cache_quota_unlimited_protected_locked_and_lru_atomic() {
        let dir = unique_cache_test_dir("quota");
        let fp_a = "1111111111111111";
        let fp_b = "2222222222222222";
        let fp_c = "3333333333333333";

        let a0 = dir.join(format!("rank0-{fp_a}.sm75pack"));
        let a1 = dir.join(format!("rank1-{fp_a}.sm75pack"));
        let b0 = dir.join(format!("rank0-{fp_b}.sm75pack"));
        let b1 = dir.join(format!("rank1-{fp_b}.sm75pack"));
        let c0 = dir.join(format!("rank0-{fp_c}.sm75pack"));
        let c1 = dir.join(format!("rank1-{fp_c}.sm75pack"));

        // Group A = 2000 B (oldest, 3000s ago), Group B = 3000 B (2000s ago), Group C = 4000 B (1000s ago).
        write_file_with_age(&a0, 1000, 3000);
        write_file_with_age(&a1, 1000, 3000);
        write_file_with_age(&b0, 1500, 2000);
        write_file_with_age(&b1, 1500, 2000);
        write_file_with_age(&c0, 2000, 1000);
        write_file_with_age(&c1, 2000, 1000);

        // 1. max_bytes == 0 is unlimited noop.
        let r0 = enforce_pack_cache_quota(&dir, 0, &[]);
        assert_eq!(r0, PackQuotaPruneReport::default());
        assert!(a0.exists() && b0.exists() && c0.exists());

        // 2. Under quota does not evict and reports remaining_bytes.
        let r_under = enforce_pack_cache_quota(&dir, 9000, &[]);
        assert_eq!(r_under.removed_groups, 0);
        assert_eq!(r_under.removed_files, 0);
        assert_eq!(r_under.freed_bytes, 0);
        assert_eq!(r_under.remaining_bytes, 9000);

        // 3. Protected oldest Group A is skipped; next-oldest Group B is evicted atomically across ranks.
        let r_prot = enforce_pack_cache_quota(&dir, 6500, &[fp_a]);
        assert_eq!(r_prot.skipped_protected, vec![fp_a.to_string()]);
        assert_eq!(r_prot.removed_groups, 1);
        assert_eq!(r_prot.removed_files, 2);
        assert_eq!(r_prot.freed_bytes, 3000);
        assert_eq!(r_prot.remaining_bytes, 6000);
        assert!(a0.exists() && a1.exists());
        assert!(!b0.exists() && !b1.exists());
        assert!(c0.exists() && c1.exists());

        // 4. If ANY rank in a group is locked, the ENTIRE group is skipped atomically.
        let lock_a1 = PackFileLock::acquire(&a1).unwrap();
        let r_locked = enforce_pack_cache_quota(&dir, 1000, &[fp_c]);
        assert_eq!(r_locked.removed_groups, 0);
        assert_eq!(r_locked.removed_files, 0);
        assert_eq!(r_locked.remaining_bytes, 6000);
        assert_eq!(r_locked.skipped_protected, vec![fp_c.to_string()]);
        assert!(a0.exists() && a1.exists());
        drop(lock_a1);

        // 5. Touching Group A makes it newer than Group C -> Group C is evicted atomically across ranks.
        touch_pack_lru(&a0);
        let r_lru = enforce_pack_cache_quota(&dir, 3000, &[]);
        assert_eq!(r_lru.removed_groups, 1);
        assert_eq!(r_lru.removed_files, 2);
        assert_eq!(r_lru.freed_bytes, 4000);
        assert_eq!(r_lru.remaining_bytes, 2000);
        assert!(a0.exists() && a1.exists());
        assert!(!c0.exists() && !c1.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn content_addressed_pack_cache_key_is_mtime_independent_and_header_sensitive() {
        use crate::safetensors::{encode_safetensors_bytes, SafeDType};

        let dir_a = unique_cache_test_dir("mtime_a");
        let dir_b = unique_cache_test_dir("mtime_b");
        let draft_dir = unique_cache_test_dir("mtime_draft");

        let cfg_bytes = br#"{"hidden_size":2048,"num_hidden_layers":40}"#;
        let shard_v1 = encode_safetensors_bytes(
            &[("model.norm.weight", SafeDType::F16, &[4], &[0u8; 8])],
            None,
        );
        // Same byte length as `shard_v1`, but 1-char change in tensor name inside safetensors header.
        let shard_v2 = encode_safetensors_bytes(
            &[("model.norm.weighX", SafeDType::F16, &[4], &[0u8; 8])],
            None,
        );
        assert_eq!(shard_v1.len(), shard_v2.len());

        std::fs::write(dir_a.join("config.json"), cfg_bytes).unwrap();
        std::fs::write(dir_a.join("model.safetensors"), &shard_v1).unwrap();
        std::fs::write(dir_b.join("config.json"), cfg_bytes).unwrap();
        std::fs::write(dir_b.join("model.safetensors"), &shard_v1).unwrap();
        std::fs::write(draft_dir.join("config.json"), br#"{"num_hidden_layers":5}"#).unwrap();
        std::fs::write(draft_dir.join("model.safetensors"), &shard_v1).unwrap();

        let topo = ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        };
        let topo_dcp1 = ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 1,
            dp: 1,
        };
        let key_a1 = PackCacheKey::from_model_dir(
            &dir_a,
            "qwen4_moe_35b_a3b",
            topo,
            2,
            "fp16",
            "fp16",
            35.0,
            true,
            false,
            Some(&draft_dir),
        )
        .unwrap();
        // V3: changing `dcp` (1 <-> 2) or dense-only INT8 flags (`decode_w8a8`,
        // `BIT_INT8_CUBLASLT_SHADOW`) in pure FP16 mode MUST keep identical V3 hash, while
        // `int8_sqnr_min_db` & `has_humming_int8` remain sensitive for Qwen4-FP8 routed MoE INT8!
        let key_dcp1 = PackCacheKey::from_model_dir(
            &dir_a,
            "qwen4_moe_35b_a3b",
            topo_dcp1,
            2 | PackLayoutFlags::BIT_INT8_CUBLASLT_SHADOW,
            "fp16",
            "fp16",
            35.0,
            true,
            true,
            Some(&draft_dir),
        )
        .unwrap();
        assert_eq!(
            key_a1.digest_sha256(),
            key_dcp1.digest_sha256(),
            "V3 PackCacheKey MUST ignore dcp, decode_w8a8, and BIT_INT8_CUBLASLT_SHADOW in FP16 mode"
        );
        let key_sqnr_diff = PackCacheKey::from_model_dir(
            &dir_a,
            "qwen4_moe_35b_a3b",
            topo_dcp1,
            2,
            "fp16",
            "fp16",
            42.0,
            true,
            false,
            Some(&draft_dir),
        )
        .unwrap();
        assert_ne!(
            key_a1.digest_sha256(),
            key_sqnr_diff.digest_sha256(),
            "PackCacheKey MUST preserve int8_sqnr_min_db sensitivity for Qwen4-FP8 routed MoE"
        );

        // Shift mtimes on both model and draft shards (simulating rsync / cross-host copy).
        let old_time = SystemTime::now()
            .checked_sub(Duration::from_secs(86_400))
            .unwrap_or(UNIX_EPOCH);
        OpenOptions::new()
            .write(true)
            .open(dir_a.join("model.safetensors"))
            .unwrap()
            .set_modified(old_time)
            .unwrap();
        OpenOptions::new()
            .write(true)
            .open(draft_dir.join("model.safetensors"))
            .unwrap()
            .set_modified(old_time)
            .unwrap();

        let key_a2 = PackCacheKey::from_model_dir(
            &dir_a,
            "qwen4_moe_35b_a3b",
            topo,
            2,
            "fp16",
            "fp16",
            35.0,
            true,
            false,
            Some(&draft_dir),
        )
        .unwrap();
        let key_b = PackCacheKey::from_model_dir(
            &dir_b,
            "qwen4_moe_35b_a3b",
            topo,
            2,
            "fp16",
            "fp16",
            35.0,
            true,
            false,
            Some(&draft_dir),
        )
        .unwrap();
        assert_eq!(
            key_a1.digest_sha256(),
            key_a2.digest_sha256(),
            "touching/shifting shard mtime MUST NOT invalidate PackCacheKey"
        );
        assert_eq!(
            key_a1.digest_sha256(),
            key_b.digest_sha256(),
            "copying model weights to a new directory MUST preserve PackCacheKey"
        );

        // Mutating 1 byte in safetensors header JSON (even at identical file size!) MUST invalidate.
        std::fs::write(dir_b.join("model.safetensors"), &shard_v2).unwrap();
        let key_b_mut = PackCacheKey::from_model_dir(
            &dir_b,
            "qwen4_moe_35b_a3b",
            topo,
            2,
            "fp16",
            "fp16",
            35.0,
            true,
            false,
            Some(&draft_dir),
        )
        .unwrap();
        assert_ne!(
            key_a1.digest_sha256(),
            key_b_mut.digest_sha256(),
            "changing safetensors header bytes must invalidate PackCacheKey"
        );

        // Non-safetensors fallback hashes 64 KiB head + 64 KiB tail cleanly (mtime-independent).
        let raw_path = dir_a.join("blob.bin");
        let mut raw_data = vec![0x33u8; 192 * 1024];
        std::fs::write(&raw_path, &raw_data).unwrap();
        let raw_d1 = fingerprint_shard_content_sha256(&raw_path).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&raw_path)
            .unwrap()
            .set_modified(old_time)
            .unwrap();
        assert_eq!(raw_d1, fingerprint_shard_content_sha256(&raw_path).unwrap());

        raw_data[128] ^= 0xFF;
        std::fs::write(&raw_path, &raw_data).unwrap();
        let raw_d2 = fingerprint_shard_content_sha256(&raw_path).unwrap();
        assert_ne!(raw_d1, raw_d2);

        raw_data[128] ^= 0xFF;
        let last = raw_data.len() - 17;
        raw_data[last] ^= 0xFF;
        std::fs::write(&raw_path, &raw_data).unwrap();
        let raw_d3 = fingerprint_shard_content_sha256(&raw_path).unwrap();
        assert_ne!(raw_d1, raw_d3);

        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
        let _ = std::fs::remove_dir_all(&draft_dir);
    }

    #[test]
    fn binary_fingerprint_and_pack_layout_flags_roundtrip() {
        let dir = unique_cache_test_dir("bin_fp");
        let aot_so = dir.join("libsm75_aot.so");
        let mut bytes = vec![0x7Fu8; 8192];
        bytes[1..4].copy_from_slice(b"ELF");
        std::fs::write(&aot_so, &bytes).unwrap();

        let fp1 = fingerprint_binary_file(&aot_so).unwrap();
        let fast1 = fingerprint_binary_file_fast(&aot_so).unwrap();
        assert!(fp1.starts_with("8192:"));
        assert!(fast1.starts_with("8192:head4k:"));

        // Changing a byte past 4 KiB changes full binary fingerprint.
        bytes[6000] ^= 0x5A;
        std::fs::write(&aot_so, &bytes).unwrap();
        let fp2 = fingerprint_binary_file(&aot_so).unwrap();
        assert_ne!(fp1, fp2);

        // Changing a byte in first 4 KiB changes fast fingerprint too.
        bytes[100] ^= 0xA5;
        std::fs::write(&aot_so, &bytes).unwrap();
        let fast2 = fingerprint_binary_file_fast(&aot_so).unwrap();
        assert_ne!(fast1, fast2);

        // PackLayoutFlags matches legacy Qwen4 bit positions and roundtrips cleanly.
        let flags = PackLayoutFlags::new(5)
            .with_skinny_vec4(true)
            .with_lm_head_qpn4(true)
            .with_int8_cublaslt_shadow(true)
            .with_dual_fp16_cache(true)
            .with_spec_drafter(true)
            .with_arch_extra_bits(0x1234);
        let word = flags.to_abi_u32();
        assert_eq!(word & 0xFF, 5);
        assert_ne!(word & (1 << 8), 0);
        assert_ne!(word & (1 << 9), 0);
        assert_ne!(word & (1 << 10), 0);
        assert_ne!(word & (1 << 11), 0);
        assert_ne!(word & (1 << 12), 0);
        assert_eq!((word >> 16) as u16, 0x1234);
        assert_eq!(PackLayoutFlags::from_abi_u32(word), flags);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_lock_sweep_mtp_sidecar_group_gc_and_small_mount_quota() {
        let dir = unique_cache_test_dir("orphan_locks_mtp");
        let fp_old = "aaaaaaaaaaaaaaaa";
        let fp_cur = "bbbbbbbbbbbbbbbb";

        // Base pack + decoupled MTP sidecar share the exact same group fingerprint.
        let old_base = dir.join(format!("rank0-{fp_old}.sm75pack"));
        let old_mtp = dir.join(format!("rank0-{fp_old}.mtp.sm75pack"));
        let cur_base = dir.join(format!("rank0-{fp_cur}.sm75pack"));
        write_file_with_age(&old_base, 2000, 3600);
        write_file_with_age(&old_mtp, 500, 3600);
        write_file_with_age(&cur_base, 2000, 60);
        assert_eq!(
            parse_pack_group_fingerprint(&format!("rank0-{fp_old}.mtp.sm75pack")).as_deref(),
            Some(fp_old)
        );

        // Create 3 orphaned .sm75pack.lock files with no backing pack/tmp + 1 live lock on cur_base.
        let orph1 = dir.join("rank0-1111111111111111.sm75pack.lock");
        let orph2 = dir.join("rank1-1111111111111111.sm75pack.lock");
        let orph3 = dir.join("rank0-2222222222222222.mtp.sm75pack.lock");
        std::fs::write(&orph1, b"").unwrap();
        std::fs::write(&orph2, b"").unwrap();
        std::fs::write(&orph3, b"").unwrap();
        let cur_lock = PackFileLock::acquire(&cur_base).unwrap();

        let insp = inspect_pack_cache_directory(&dir);
        assert_eq!(insp.orphan_lock_count, 3);
        assert_eq!(insp.groups.len(), 2);
        let old_grp = insp.groups.iter().find(|g| g.fingerprint == fp_old).unwrap();
        assert!(old_grp.has_mtp_sidecar);
        assert_eq!(old_grp.files.len(), 2);

        // Sweep orphan locks: all 3 orphans removed, cur_base lock untouched.
        let sweep = cleanup_orphan_pack_locks(&dir);
        assert_eq!(sweep.removed_locks, 3);
        assert_eq!(sweep.remaining_orphan_locks, 0);
        assert!(!orph1.exists() && !orph2.exists() && !orph3.exists());
        assert!(PackFileLock::lock_path_for(&cur_base).exists());
        drop(cur_lock);

        // Quota eviction removes BOTH base pack and MTP sidecar AND unlinks their .lock files.
        let rep = enforce_pack_cache_quota(&dir, 2200, &[fp_cur]);
        assert_eq!(rep.removed_groups, 1);
        assert_eq!(rep.removed_files, 2);
        assert_eq!(rep.removed_locks, 2);
        assert!(!old_base.exists() && !old_mtp.exists());
        assert!(!PackFileLock::lock_path_for(&old_base).exists());
        assert!(!PackFileLock::lock_path_for(&old_mtp).exists());
        assert!(cur_base.exists());

        // Small 60 GiB mount (40 GiB free + 0 existing) quota resolves cleanly to 22 GiB (zero ENOSPC).
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(
            sm75_core::resolve_pack_cache_quota_bytes(
                sm75_core::PackCacheQuotaMode::Auto,
                0,
                40 * GIB,
                0,
            ),
            22 * GIB
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
