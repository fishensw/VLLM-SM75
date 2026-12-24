//! Deterministic `.sm75pack` cache key hashing (`PackCacheKey`), exclusive `.lock`
//! file locking, disk free-space preflight, and atomic temp-file commit (`AtomicPackTarget`).

use crate::pack::{StreamingSm75PackWriter, Sm75PackHeader, SM75PACK_FORMAT_VERSION};
use crate::sha256::{sha256_hex, Sha256};
use serde::{Deserialize, Serialize};
use sm75_core::{ParallelTopology, Result, Sm75Error};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Safety headroom required beyond estimated `.sm75pack` output size (`2 GiB`).
pub const PACK_DISK_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShardFingerprint {
    pub name: String,
    pub size: u64,
    pub mtime_secs: i64,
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

/// Collect sorted `(name, size, mtime_secs)` fingerprints for all `*.safetensors`
/// files directly inside `dir` (following symlinks for HF snapshot layouts).
pub fn collect_source_shards(dir: impl AsRef<Path>) -> Result<Vec<ShardFingerprint>> {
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
        shards.push(ShardFingerprint {
            name: entry.file_name().to_string_lossy().into_owned(),
            size: meta.len(),
            mtime_secs: file_mtime_secs(&meta),
        });
    }
    shards.sort();
    Ok(shards)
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

    /// Compute the canonical FIPS 180-4 SHA-256 cache fingerprint.
    /// Length-prefixes all variable fields and canonically sorts source & draft shards.
    pub fn digest_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"SM75PACK_CACHE_KEY_V2\0");
        hash_str(&mut h, &self.model_arch);
        h.update(&self.tp.to_le_bytes());
        h.update(&self.ep.to_le_bytes());
        h.update(&self.dcp.to_le_bytes());
        h.update(&self.format_version.to_le_bytes());
        h.update(&self.humming_abi_version.to_le_bytes());
        hash_str(&mut h, &self.dense_quant);
        hash_str(&mut h, &self.lm_head_quant);
        h.update(&canonical_f32_bits(self.int8_sqnr_min_db).to_le_bytes());
        h.update(&[u8::from(self.has_humming_int8)]);
        h.update(&[u8::from(self.decode_w8a8)]);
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

    /// 16-hex-char prefix suitable for filenames and `PackCacheStatus.fingerprint_short`.
    pub fn short_hex(&self) -> String {
        let hex = self.digest_hex();
        hex[..16].to_string()
    }

    pub fn pack_filename(&self, tp_rank: u32) -> String {
        format!("rank{tp_rank}-{}.sm75pack", self.short_hex())
    }
}

/// RAII guard that removes a temporary `.sm75pack` file on drop unless disarmed after commit.
pub struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    pub fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn disarm(&mut self) -> Option<PathBuf> {
        self.path.take()
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(&p);
        }
    }
}

#[cfg(unix)]
extern "C" {
    fn flock(fd: std::ffi::c_int, operation: std::ffi::c_int) -> std::ffi::c_int;
}

#[cfg(unix)]
const LOCK_EX: std::ffi::c_int = 2;
#[cfg(unix)]
const LOCK_NB: std::ffi::c_int = 4;
#[cfg(unix)]
const LOCK_UN: std::ffi::c_int = 8;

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
        let lock_path = Self::lock_path_for(target_path.as_ref());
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
        let lock_path = Self::lock_path_for(target_path.as_ref());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp_scaled_pack_disk_preflight_scales_cleanly() {
        assert_eq!(scaled_pack_required_bytes(5_000_000_000, 1), 5_000_000_000);
        assert_eq!(scaled_pack_required_bytes(5_000_000_000, 0), 5_000_000_000);
        assert_eq!(scaled_pack_required_bytes(5_000_000_000, 4), 20_000_000_000);
        assert_eq!(scaled_pack_required_bytes(u64::MAX, 4), u64::MAX);
    }
}
