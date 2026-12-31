//! Per-Layer Embeddings (`RealPleDiskTable`, host RAM/mmap PLE table, Rank-0 broadcast,
//! Layer-1 PLE/Engram execution, and P0-5 async `copy_stream` PLE prefetch).

use super::config::{
    prof_begin_opt, prof_end_opt, EagerHostMeta, RawMutPtr, StepView, PROF_COMM_AR,
    PROF_EMBED_PLE, QWEN4_HC_COUNT, QWEN4_HC_HIDDEN, QWEN4_HIDDEN_SIZE, QWEN4_PLE_CONV_DILATION,
    QWEN4_PLE_CONV_KERNEL, QWEN4_PLE_LAYER_IDX, QWEN4_PLE_STATE_LEN, QWEN4_RMS_EPS,
};
use super::forward::Qwen4FullGpuRunner;
use crate::common::comm::tp_allgather_fp16_serialized;
use crate::common::gemm::launch_fp16_gemm as linear_f16_nt;
use crate::common::weights::{build_scaled_fp8_f16_lut, read_i64_vec, read_scalar_f32};
use sm75_core::{PleRamMode, Result, Sm75Error, StepPlan, DEFAULT_PLE_PAD_TOKEN_ID};
use sm75_cuda::{CublasHandle, CudaRuntime, CudaStream};
use sm75_loader::{
    bf16_bits_to_f32, f32_to_f16_bits_clamped, RealCheckpointInspector, SafeDType,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Default bounded thread count for PLE shard loading (prevents unbounded Rayon mmap page-fault
/// storms across 32-64 core hosts while saturating NVMe/page-cache throughput cleanly).
const DEFAULT_PLE_READ_THREADS: usize = 4;

fn ple_read_threads_from_env() -> usize {
    std::env::var("SM75_PLE_READ_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_PLE_READ_THREADS)
        .clamp(1, 8)
}

#[cfg(unix)]
fn pread_exact_chunked(
    file: &std::fs::File,
    mut offset: u64,
    dst: &mut [u8],
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    const CHUNK: usize = 4 * 1024 * 1024;
    let mut pos = 0usize;
    while pos < dst.len() {
        let end = (pos + CHUNK).min(dst.len());
        let mut sub = pos;
        while sub < end {
            let n = file.read_at(&mut dst[sub..end], offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during PLE shard pread",
                ));
            }
            sub += n;
            offset += n as u64;
        }
        pos = end;
    }
    Ok(())
}

/// Backing store for Layer-1 Qwen4 PLE/Engram N-gram shards:
/// - `ResidentRam`: 1× single-process contiguous per-shard `Vec<u8>` (~19.1 GiB total across all TP ranks),
///   eliminating 16 random NVMe page faults per decode token (~3 us vs ~5.5 ms!).
/// - `MmapFallback`: zero-extra-RAM lazy `memmap2` (`MADV_RANDOM`) for low-RAM hosts (< 24 GiB available).
enum PleShardBacking {
    ResidentRam {
        shards: Vec<Vec<u8>>,
        dtypes: Vec<SafeDType>,
    },
    MmapFallback {
        inspector: RealCheckpointInspector,
        views: Vec<(usize, usize, usize, SafeDType)>,
    },
}

struct PleTableInner {
    backing: PleShardBacking,
    shard_names: Vec<String>,
    shard_row_starts: Vec<u64>,
    shard_luts: Vec<[u16; 256]>,
    total_rows: u64,
    total_bytes: u64,
    head_dim: usize,
    num_heads: usize,
    layer_multipliers: [i64; 3],
    ngram_heads_offsets: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    eos_token_id: i64,
}

/// Shared single-copy host table for Layer-1 Qwen4 PLE/Engram N-gram embeddings
/// (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`, shared across all GPU ranks via `Arc`).
///
/// Supports both synchronous [`Self::open_with_ram_mode`] and non-blocking deferred loading
/// ([`Self::open_deferred_with_ram_mode`]) so 19.1 GiB PLE loading overlaps 100% with parallel
/// multi-GPU weight hydration and KV allocation, with a single-instruction lock-free `OnceLock`
/// fast path on steady-state decode.
pub struct RealPleDiskTable {
    inner: OnceLock<std::result::Result<PleTableInner, String>>,
    ready_mu: Mutex<bool>,
    ready_cv: Condvar,
    elapsed_ms_bits: AtomicU64,
}

impl std::fmt::Debug for RealPleDiskTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.inner.get() {
            Some(Ok(inner)) => f
                .debug_struct("RealPleDiskTable")
                .field(
                    "resident_ram",
                    &matches!(inner.backing, PleShardBacking::ResidentRam { .. }),
                )
                .field("shard_count", &inner.shard_names.len())
                .field("total_rows", &inner.total_rows)
                .field("total_mib", &(inner.total_bytes / (1024 * 1024)))
                .field("num_heads", &inner.num_heads)
                .field("head_dim", &inner.head_dim)
                .field("eos_token_id", &inner.eos_token_id)
                .finish(),
            Some(Err(err)) => f
                .debug_struct("RealPleDiskTable")
                .field("status", &"failed")
                .field("error", err)
                .finish(),
            None => f
                .debug_struct("RealPleDiskTable")
                .field("status", &"loading")
                .finish(),
        }
    }
}

fn host_available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        for line in txt.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            match key {
                "MemAvailable:" => avail_kb = Some(val),
                "MemFree:" => free_kb = val,
                "Cached:" => cached_kb = val,
                _ => {}
            }
        }
        return Some(avail_kb.unwrap_or(free_kb + cached_kb) * 1024);
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}


fn parse_ple_shard_index(name: &str) -> Option<usize> {
    let after = name.split("ngram_embedding.shard_").nth(1)?;
    let num_str = after.strip_suffix(".weight")?;
    num_str.parse::<usize>().ok()
}

fn parse_eos_token_id_value(v: &serde_json::Value) -> Option<i64> {
    if let Some(id) = v.as_i64() {
        return Some(id);
    }
    if let Some(arr) = v.as_array() {
        for item in arr {
            if let Some(id) = item.as_i64() {
                return Some(id);
            }
        }
    }
    None
}

/// Read `eos_token_id` from checkpoint `config.json` (checking `text_config.eos_token_id` first
/// for multimodal checkpoints, then top-level `eos_token_id`; supports both integer and array
/// `[248046, ...]`), falling back to `DEFAULT_PLE_PAD_TOKEN_ID` (`248_046` = `<|im_end|>`).
pub(super) fn read_ple_eos_token_id(model_dir: &Path) -> i64 {
    let fallback = DEFAULT_PLE_PAD_TOKEN_ID as i64;
    let dir = if model_dir.is_file() {
        model_dir.parent().unwrap_or(model_dir)
    } else {
        model_dir
    };
    let cfg_path = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return fallback;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return fallback;
    };
    if let Some(tc) = val.get("text_config") {
        if let Some(id) = tc.get("eos_token_id").and_then(parse_eos_token_id_value) {
            return id;
        }
    }
    if let Some(id) = val.get("eos_token_id").and_then(parse_eos_token_id_value) {
        return id;
    }
    fallback
}

impl RealPleDiskTable {
    fn resolve_ple_shards(
        model_dir: impl AsRef<Path>,
    ) -> Result<(RealCheckpointInspector, usize, String, Vec<(usize, String)>)> {
        let inspector = RealCheckpointInspector::open(model_dir)?;
        let det = inspector.detect_model_arch();
        let ple_layer = det.ple_layer_index.unwrap_or(QWEN4_PLE_LAYER_IDX);
        let lp = det.lm_prefix;
        let ple_prefix = format!("{lp}layers.{ple_layer}.ple.");

        // Collect and NUMERICALLY sort `ngram_embedding.shard_0..N.weight` (never lexicographic!).
        let mut indexed_shards: Vec<(usize, String)> = inspector
            .tensor_names()
            .filter(|n| {
                n.starts_with(&ple_prefix)
                    && n.contains("ngram_embedding.shard_")
                    && n.ends_with(".weight")
            })
            .filter_map(|n| parse_ple_shard_index(n).map(|idx| (idx, n.to_string())))
            .collect();
        if indexed_shards.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "no PLE ngram_embedding shards found under prefix '{ple_prefix}'"
            )));
        }
        indexed_shards.sort_by_key(|(idx, _)| *idx);
        Ok((inspector, ple_layer, ple_prefix, indexed_shards))
    }

    fn load_inner_from_inspector(
        inspector: RealCheckpointInspector,
        ple_layer: usize,
        ple_prefix: String,
        indexed_shards: Vec<(usize, String)>,
        ram_mode_override: Option<sm75_core::PleRamMode>,
    ) -> Result<(PleTableInner, f64)> {
        let eos_token_id = read_ple_eos_token_id(inspector.model_dir());

        // Resolve metadata tensors (supporting both `ple_embedding.*` and `ple_embedding.ngram_embedding.*`).
        let mult_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.layer_multipliers"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.layer_multipliers"),
                &format!("{ple_prefix}layer_multipliers"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!("missing PLE layer_multipliers under '{ple_prefix}'"))
            })?;
        let off_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.ngram_heads_offsets"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.ngram_heads_offsets"),
                &format!("{ple_prefix}ngram_heads_offsets"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing PLE ngram_heads_offsets under '{ple_prefix}'"
                ))
            })?;
        let size_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.ngram_heads_vocab_sizes"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.ngram_heads_vocab_sizes"),
                &format!("{ple_prefix}ngram_heads_vocab_sizes"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing PLE ngram_heads_vocab_sizes under '{ple_prefix}'"
                ))
            })?;

        let mult_vec = read_i64_vec(&inspector, &mult_name)?;
        if mult_vec.len() < 3 {
            return Err(Sm75Error::Loader(format!(
                "PLE '{mult_name}' expected >= 3 multipliers, got {}",
                mult_vec.len()
            )));
        }
        let layer_multipliers = [mult_vec[0], mult_vec[1], mult_vec[2]];
        let ngram_heads_offsets = read_i64_vec(&inspector, &off_name)?;
        let ngram_heads_vocab_sizes = read_i64_vec(&inspector, &size_name)?;
        if ngram_heads_offsets.is_empty()
            || ngram_heads_offsets.len() != ngram_heads_vocab_sizes.len()
        {
            return Err(Sm75Error::Loader(format!(
                "PLE offsets ({}) and vocab_sizes ({}) mismatch",
                ngram_heads_offsets.len(),
                ngram_heads_vocab_sizes.len()
            )));
        }
        let num_heads = ngram_heads_offsets.len();

        let global_scale_name = inspector.resolve_first_present(&[
            &format!("{ple_prefix}ple_embedding.ngram_embedding.weight_scale"),
            &format!("{ple_prefix}ple_embedding.weight_scale"),
            &format!("{ple_prefix}ple_embedding.ngram_embedding.weight_scale_inv"),
        ]);
        let global_scale = match global_scale_name {
            Some(ref sname) => Some(read_scalar_f32(&inspector, sname)?),
            None => None,
        };

        let t_open = Instant::now();
        let mut shard_names = Vec::with_capacity(indexed_shards.len());
        let mut shard_views = Vec::with_capacity(indexed_shards.len());
        let mut shard_row_starts = Vec::with_capacity(indexed_shards.len());
        let mut shard_luts = Vec::with_capacity(indexed_shards.len());
        let mut total_rows = 0u64;
        let mut total_bytes = 0u64;
        let mut head_dim = 0usize;

        for (_sidx, name) in indexed_shards {
            let meta = inspector.tensor_meta(&name).ok_or_else(|| {
                Sm75Error::Loader(format!("missing metadata for PLE shard '{name}'"))
            })?;
            if meta.shape.len() != 2 || meta.shape[0] == 0 || meta.shape[1] == 0 {
                return Err(Sm75Error::Loader(format!(
                    "unexpected PLE shard '{name}' shape {:?}",
                    meta.shape
                )));
            }
            if head_dim == 0 {
                head_dim = meta.shape[1];
            } else if meta.shape[1] != head_dim {
                return Err(Sm75Error::Loader(format!(
                    "PLE shard '{name}' dim {} != expected {head_dim}",
                    meta.shape[1]
                )));
            }
            let per_shard_scale_name = name.replace(".weight", ".weight_scale");
            let scale = if inspector.has_tensor(&per_shard_scale_name) {
                read_scalar_f32(&inspector, &per_shard_scale_name)?
            } else {
                global_scale.unwrap_or(1.0f32)
            };

            let view = inspector.resolve_shard_view(&name)?;
            total_bytes = total_bytes.saturating_add(view.2 as u64);
            shard_row_starts.push(total_rows);
            total_rows = total_rows.saturating_add(meta.shape[0] as u64);
            shard_names.push(name);
            shard_views.push(view);
            shard_luts.push(build_scaled_fp8_f16_lut(scale));
        }

        // Choose ResidentRam vs MmapFallback honoring typed `ram_mode_override` (from
        // `EffectiveRuntimeConfig.ple_ram_mode`) before falling back to `SM75_PLE_RAM_MODE`.
        // Loading 1× copy (~19.1 GiB) into resident RAM eliminates 16 random NVMe page faults/token
        // (dropping C=1 decode gap from +5.5ms, C=4 from +17ms, and DFlash2 from +40ms down to ~3us!).
        let ram_mode = match ram_mode_override {
            Some(sm75_core::PleRamMode::Ram) => "ram".to_string(),
            Some(sm75_core::PleRamMode::Mmap) => "mmap".to_string(),
            Some(sm75_core::PleRamMode::Auto) | None => std::env::var("SM75_PLE_RAM_MODE")
                .unwrap_or_else(|_| "auto".to_string())
                .to_ascii_lowercase(),
        };
        let avail_ram = host_available_ram_bytes();
        let ram_headroom: u64 = 4 * 1024 * 1024 * 1024;
        let load_into_ram = match ram_mode.as_str() {
            "ram" | "1" | "true" | "on" => true,
            "mmap" | "0" | "false" | "off" => false,
            _ => {
                total_bytes <= 128 * 1024 * 1024
                    || avail_ram.is_some_and(|avail| avail >= total_bytes.saturating_add(ram_headroom))
            }
        };

        let backing = if load_into_ram {
            let unique_files: HashSet<usize> = shard_views.iter().map(|v| v.0).collect();
            for &fidx in &unique_files {
                inspector.advise_sequential_shard(fidx);
            }
            let dtypes: Vec<SafeDType> = shard_views.iter().map(|v| v.3).collect();
            let ple_threads = ple_read_threads_from_env();

            // Sort shard read tasks by `(file_idx, base_off)` so bounded worker threads stream
            // sequentially through underlying files without NVMe queue thrashing or mmap_lock storms.
            let mut read_order: Vec<(usize, usize, usize, usize)> = shard_views
                .iter()
                .enumerate()
                .map(|(orig_idx, &(file_idx, base_off, byte_len, _))| {
                    (file_idx, base_off, byte_len, orig_idx)
                })
                .collect();
            read_order.sort_unstable_by_key(|&(fidx, off, _, _)| (fidx, off));

            #[cfg(unix)]
            let open_files: HashMap<usize, std::fs::File> = {
                let mut map = HashMap::with_capacity(unique_files.len());
                for &fidx in &unique_files {
                    if let Some(p) = inspector.shard_file_path(fidx) {
                        if let Ok(f) = std::fs::File::open(p) {
                            sm75_loader::pack::advise_file_sequential(&f);
                            map.insert(fidx, f);
                        }
                    }
                }
                map
            };

            let read_one = |&(file_idx, base_off, byte_len, orig_idx): &(usize, usize, usize, usize)|
             -> Result<(usize, Vec<u8>)> {
                #[cfg(unix)]
                if let Some(file) = open_files.get(&file_idx) {
                    let mut buf = vec![0u8; byte_len];
                    pread_exact_chunked(file, base_off as u64, &mut buf).map_err(|e| {
                        Sm75Error::Loader(format!(
                            "PLE shard '{}' pread failed ({byte_len} B @ {base_off}): {e}",
                            shard_names[orig_idx]
                        ))
                    })?;
                    return Ok((orig_idx, buf));
                }
                let src = inspector.shard_bytes_at(file_idx, base_off, byte_len);
                if src.len() < byte_len {
                    return Err(Sm75Error::Loader(format!(
                        "PLE shard '{}' short mmap slice {} < {byte_len} B during RAM load",
                        shard_names[orig_idx],
                        src.len()
                    )));
                }
                Ok((orig_idx, src.to_vec()))
            };

            let loaded_pairs: Result<Vec<(usize, Vec<u8>)>> = if ple_threads <= 1 || read_order.len() <= 1 {
                read_order.iter().map(read_one).collect()
            } else {
                match rayon::ThreadPoolBuilder::new()
                    .num_threads(ple_threads)
                    .thread_name(|i| format!("sm75-ple-rd-{i}"))
                    .build()
                {
                    Ok(pool) => pool.install(|| read_order.par_iter().map(read_one).collect()),
                    Err(_) => read_order.iter().map(read_one).collect(),
                }
            };
            let loaded_pairs = loaded_pairs?;
            let mut shards: Vec<Vec<u8>> = vec![Vec::new(); shard_views.len()];
            for (orig_idx, buf) in loaded_pairs {
                shards[orig_idx] = buf;
            }

            // RAM-pressure-gated page-cache drop: ONLY advise `POSIX_FADV_DONTNEED` when
            // `MemAvailable < 16 GiB` (or an explicit env override forces drop). On 64-256 GiB
            // hosts, keeping PLE files warm in OS page cache slashes warm restart time dramatically.
            let drop_pagecache = sm75_loader::plan::is_pagecache_drop_recommended(
                total_bytes,
                sm75_loader::plan::should_keep_pagecache_from_env(),
            );
            if drop_pagecache {
                inspector.advise_dontneed_loaded_shards();
                #[cfg(unix)]
                for f in open_files.values() {
                    sm75_loader::pack::advise_file_dontneed(f);
                }
            }
            #[cfg(unix)]
            drop(open_files);
            drop(inspector);
            tracing::info!(
                ple_layer,
                mode = "resident_ram",
                shards = shard_names.len(),
                read_threads = ple_threads,
                dropped_pagecache = drop_pagecache,
                total_rows,
                total_mib = total_bytes / (1024 * 1024),
                avail_ram_mib = avail_ram.map(|b| b / (1024 * 1024)).unwrap_or(0),
                num_heads,
                head_dim,
                eos_token_id,
                elapsed_s = format_args!("{:.2}", t_open.elapsed().as_secs_f64()),
                global_scale = ?global_scale,
                "loaded single-copy resident-RAM RealPleDiskTable (zero page faults!)"
            );
            PleShardBacking::ResidentRam { shards, dtypes }
        } else {
            let unique_files: HashSet<usize> = shard_views.iter().map(|v| v.0).collect();
            for fidx in unique_files {
                inspector.advise_random_shard(fidx);
            }
            tracing::info!(
                ple_layer,
                mode = "mmap_fallback",
                shards = shard_names.len(),
                total_rows,
                total_mib = total_bytes / (1024 * 1024),
                avail_ram_mib = avail_ram.map(|b| b / (1024 * 1024)).unwrap_or(0),
                num_heads,
                head_dim,
                eos_token_id,
                global_scale = ?global_scale,
                "opened zero-alloc shared RealPleDiskTable via mmap (set SM75_PLE_RAM_MODE=ram to force RAM)"
            );
            PleShardBacking::MmapFallback {
                inspector,
                views: shard_views,
            }
        };

        let ple_elapsed_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        let ple_mode_str = if load_into_ram {
            "resident_ram"
        } else {
            "mmap_fallback"
        };
        crate::record_ple_ram_ms(ple_elapsed_ms);
        sm75_core::metrics::emit_startup_stage(
            "stage_done",
            "ple_ram",
            Some(ple_mode_str),
            Some(ple_elapsed_ms),
            None,
        );

        Ok((
            PleTableInner {
                backing,
                shard_names,
                shard_row_starts,
                shard_luts,
                total_rows,
                total_bytes,
                head_dim,
                num_heads,
                layer_multipliers,
                ngram_heads_offsets,
                ngram_heads_vocab_sizes,
                eos_token_id,
            },
            ple_elapsed_ms,
        ))
    }

    fn resolve_inner(&self, res: std::result::Result<PleTableInner, String>, elapsed_ms: f64) {
        self.elapsed_ms_bits
            .store(elapsed_ms.to_bits(), Ordering::Release);
        let _ = self.inner.set(res);
        let mut ready = match self.ready_mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *ready = true;
        self.ready_cv.notify_all();
    }

    /// Open the Layer-1 PLE/Engram N-gram table synchronously from a Qwen4 Safetensors directory.
    /// Pre-resolves direct O(1) shard byte offsets for zero-allocation steady-state lookups.
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Arc<Self>> {
        Self::open_with_ram_mode(model_dir, None)
    }

    /// Open the Layer-1 PLE/Engram N-gram table synchronously honoring a typed `PleRamMode`
    /// override (`Auto | Ram | Mmap`) before falling back to `SM75_PLE_RAM_MODE`.
    pub fn open_with_ram_mode(
        model_dir: impl AsRef<Path>,
        ram_mode_override: Option<sm75_core::PleRamMode>,
    ) -> Result<Arc<Self>> {
        let (inspector, ple_layer, ple_prefix, indexed_shards) =
            Self::resolve_ple_shards(model_dir)?;
        let (inner, elapsed_ms) = Self::load_inner_from_inspector(
            inspector,
            ple_layer,
            ple_prefix,
            indexed_shards,
            ram_mode_override,
        )?;
        let cell = OnceLock::new();
        let _ = cell.set(Ok(inner));
        Ok(Arc::new(Self {
            inner: cell,
            ready_mu: Mutex::new(true),
            ready_cv: Condvar::new(),
            elapsed_ms_bits: AtomicU64::new(elapsed_ms.to_bits()),
        }))
    }

    /// Validate PLE shard existence synchronously (< 3 ms, zero shard mmap!) and immediately spawn
    /// a background `sm75-ple-loader` thread to read the 19.1 GiB PLE table concurrently with
    /// multi-GPU weight hydration and KV allocation. Call [`Self::wait_ready`] before warmup.
    pub fn open_deferred_with_ram_mode(
        model_dir: impl AsRef<Path>,
        ram_mode_override: Option<sm75_core::PleRamMode>,
    ) -> Result<Arc<Self>> {
        let model_dir_buf = model_dir.as_ref().to_path_buf();
        let (inspector, ple_layer, ple_prefix, indexed_shards) =
            Self::resolve_ple_shards(&model_dir_buf)?;
        let table = Arc::new(Self {
            inner: OnceLock::new(),
            ready_mu: Mutex::new(false),
            ready_cv: Condvar::new(),
            elapsed_ms_bits: AtomicU64::new(0.0f64.to_bits()),
        });
        let table_bg = Arc::clone(&table);
        match std::thread::Builder::new()
            .name("sm75-ple-loader".to_string())
            .spawn(move || {
                struct PanicResolveGuard {
                    table: Arc<RealPleDiskTable>,
                    t0: Instant,
                    resolved: bool,
                }
                impl Drop for PanicResolveGuard {
                    fn drop(&mut self) {
                        if !self.resolved {
                            let ms = self.t0.elapsed().as_secs_f64() * 1000.0;
                            self.table.resolve_inner(
                                Err("sm75-ple-loader thread panicked".to_string()),
                                ms,
                            );
                        }
                    }
                }
                let mut guard = PanicResolveGuard {
                    table: table_bg,
                    t0: Instant::now(),
                    resolved: false,
                };
                match Self::load_inner_from_inspector(
                    inspector,
                    ple_layer,
                    ple_prefix,
                    indexed_shards,
                    ram_mode_override,
                ) {
                    Ok((inner, ms)) => {
                        guard.table.resolve_inner(Ok(inner), ms);
                        guard.resolved = true;
                    }
                    Err(err) => {
                        let ms = guard.t0.elapsed().as_secs_f64() * 1000.0;
                        guard.table.resolve_inner(Err(err.to_string()), ms);
                        guard.resolved = true;
                    }
                }
            }) {
            Ok(_) => Ok(table),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed to spawn sm75-ple-loader thread; falling back to inline PLE load"
                );
                let (fb_inspector, fb_layer, fb_prefix, fb_shards) =
                    Self::resolve_ple_shards(&model_dir_buf)?;
                let (inner, ms) = Self::load_inner_from_inspector(
                    fb_inspector,
                    fb_layer,
                    fb_prefix,
                    fb_shards,
                    ram_mode_override,
                )?;
                table.resolve_inner(Ok(inner), ms);
                Ok(table)
            }
        }
    }

    /// Block until background deferred PLE loading finishes, returning its elapsed load duration
    /// in milliseconds (returns immediately with zero lock contention once already loaded).
    pub fn wait_ready(&self) -> Result<f64> {
        if let Some(res) = self.inner.get() {
            res.as_ref()
                .map_err(|msg| Sm75Error::Loader(msg.clone()))?;
            return Ok(f64::from_bits(self.elapsed_ms_bits.load(Ordering::Acquire)));
        }
        let mut ready = match self.ready_mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        while !*ready && self.inner.get().is_none() {
            ready = match self.ready_cv.wait(ready) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
        drop(ready);
        match self.inner.get() {
            Some(Ok(_)) => Ok(f64::from_bits(self.elapsed_ms_bits.load(Ordering::Acquire))),
            Some(Err(msg)) => Err(Sm75Error::Loader(msg.clone())),
            None => Err(Sm75Error::Loader(
                "RealPleDiskTable failed to resolve".to_string(),
            )),
        }
    }

    #[inline]
    fn get_inner(&self) -> Result<&PleTableInner> {
        if let Some(res) = self.inner.get() {
            return res.as_ref().map_err(|msg| Sm75Error::Loader(msg.clone()));
        }
        self.wait_ready()?;
        self.inner
            .get()
            .ok_or_else(|| Sm75Error::Loader("RealPleDiskTable missing after wait_ready".to_string()))?
            .as_ref()
            .map_err(|msg| Sm75Error::Loader(msg.clone()))
    }

    pub fn eos_token_id(&self) -> i64 {
        self.get_inner()
            .map(|i| i.eos_token_id)
            .unwrap_or(DEFAULT_PLE_PAD_TOKEN_ID as i64)
    }

    pub fn is_resident_ram(&self) -> bool {
        self.get_inner()
            .is_ok_and(|i| matches!(i.backing, PleShardBacking::ResidentRam { .. }))
    }

    pub fn embed_dim(&self) -> usize {
        self.get_inner()
            .map(|i| i.num_heads * i.head_dim)
            .unwrap_or(0)
    }

    pub fn shard_count(&self) -> usize {
        self.get_inner().map(|i| i.shard_names.len()).unwrap_or(0)
    }

    pub fn total_rows(&self) -> u64 {
        self.get_inner().map(|i| i.total_rows).unwrap_or(0)
    }

    #[inline]
    fn gather_one_token_into_slice_inner(
        inner: &PleTableInner,
        cands: &[i64; 3],
        dst_row: &mut [u16],
    ) -> Result<()> {
        let hd = inner.head_dim;
        for g in 0..inner.num_heads {
            let order = (g / 8) + 2; // 2 for g=0..7, 3 for g=8..15
            let mut mixed = cands[0].wrapping_mul(inner.layer_multipliers[0]);
            for shift in 1..order {
                mixed ^= cands[shift].wrapping_mul(inner.layer_multipliers[shift]);
            }
            let vocab_sz = inner.ngram_heads_vocab_sizes[g];
            let rem = if vocab_sz > 0 {
                mixed.rem_euclid(vocab_sz)
            } else {
                0
            };
            let row_id = (inner.ngram_heads_offsets[g] + rem) as u64;
            if row_id >= inner.total_rows {
                return Err(Sm75Error::Loader(format!(
                    "PLE row_id={row_id} out of bounds (total_rows={})",
                    inner.total_rows
                )));
            }
            let shard_idx = inner
                .shard_row_starts
                .partition_point(|&start| start <= row_id)
                .saturating_sub(1);
            let local_row = (row_id - inner.shard_row_starts[shard_idx]) as usize;
            let (bytes, dtype): (&[u8], SafeDType) = match &inner.backing {
                PleShardBacking::ResidentRam { shards, dtypes } => {
                    let dtype = dtypes[shard_idx];
                    let row_bytes = hd * dtype.element_bytes();
                    let off = local_row * row_bytes;
                    let end = off + row_bytes;
                    let buf = &shards[shard_idx];
                    if end > buf.len() {
                        return Err(Sm75Error::Loader(format!(
                            "PLE RAM shard '{}' slice [{off}..{end}] exceeds {} B",
                            inner.shard_names[shard_idx],
                            buf.len()
                        )));
                    }
                    (&buf[off..end], dtype)
                }
                PleShardBacking::MmapFallback { inspector, views } => {
                    let (file_idx, base_off, byte_len, dtype) = views[shard_idx];
                    let row_bytes = hd * dtype.element_bytes();
                    let off = local_row * row_bytes;
                    let end = off + row_bytes;
                    if end > byte_len {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' slice [{off}..{end}] exceeds {byte_len} B",
                            inner.shard_names[shard_idx],
                        )));
                    }
                    let slice = inspector.shard_bytes_at(file_idx, base_off + off, row_bytes);
                    if slice.len() < row_bytes {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' short mmap slice {} < {row_bytes} B",
                            inner.shard_names[shard_idx],
                            slice.len()
                        )));
                    }
                    (slice, dtype)
                }
            };
            let dst_head = &mut dst_row[g * hd..(g + 1) * hd];
            match dtype {
                SafeDType::F8E4M3 | SafeDType::U8 => {
                    let lut = &inner.shard_luts[shard_idx];
                    for (dst, &b) in dst_head.iter_mut().zip(bytes.iter()) {
                        *dst = lut[b as usize];
                    }
                }
                SafeDType::BF16 => {
                    for (dst, chunk) in dst_head.iter_mut().zip(bytes.chunks_exact(2)) {
                        let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                        *dst = f32_to_f16_bits_clamped(v);
                    }
                }
                SafeDType::F16 => {
                    for (dst, chunk) in dst_head.iter_mut().zip(bytes.chunks_exact(2)) {
                        *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
                    }
                }
                other => {
                    return Err(Sm75Error::Loader(format!(
                        "unsupported PLE shard dtype {:?}",
                        other
                    )));
                }
            }
        }
        Ok(())
    }

    /// Compute exact Qwen4 N-gram hash indices and gather `[tokens.len(), num_heads * head_dim]`
    /// FP16 embeddings into `out_f16`, updating `history = [prev1, prev2]` in place.
    /// Zero HashMap lookups; uses `rayon` parallelism automatically for prefill (`>= 256` tokens).
    pub fn gather_tokens_into(
        &self,
        tokens: &[u32],
        history: &mut [i64; 2],
        out_f16: &mut Vec<u16>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let inner = self.get_inner()?;
        let eos = inner.eos_token_id;
        let embed_dim = inner.num_heads * inner.head_dim;
        let base_len = out_f16.len();
        out_f16.resize(base_len + tokens.len() * embed_dim, 0u16);
        let dst_all = &mut out_f16[base_len..];

        if tokens.len() < 256 {
            for (t_idx, &tok) in tokens.iter().enumerate() {
                let c0 = tok as i64;
                let mut crossed_eos = false;
                let mut cands = [eos; 3];
                cands[0] = c0;
                for shift in 1..=2 {
                    if crossed_eos {
                        cands[shift] = eos;
                    } else {
                        let h = history[shift - 1];
                        if h == eos {
                            crossed_eos = true;
                            cands[shift] = eos;
                        } else {
                            cands[shift] = h;
                        }
                    }
                }
                Self::gather_one_token_into_slice_inner(
                    inner,
                    &cands,
                    &mut dst_all[t_idx * embed_dim..(t_idx + 1) * embed_dim],
                )?;
                history[1] = history[0];
                history[0] = c0;
            }
            return Ok(());
        }

        // Prefill fast path (>= 256 tokens): precompute shift triples in O(T) (~0.01ms),
        // then gather all rows in parallel across CPU cores via rayon!
        let mut all_cands: Vec<[i64; 3]> = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let c0 = tok as i64;
            let mut crossed_eos = false;
            let mut cands = [eos; 3];
            cands[0] = c0;
            for shift in 1..=2 {
                if crossed_eos {
                    cands[shift] = eos;
                } else {
                    let h = history[shift - 1];
                    if h == eos {
                        crossed_eos = true;
                        cands[shift] = eos;
                    } else {
                        cands[shift] = h;
                    }
                }
            }
            all_cands.push(cands);
            history[1] = history[0];
            history[0] = c0;
        }
        dst_all
            .par_chunks_exact_mut(embed_dim)
            .zip(all_cands.par_iter())
            .try_for_each(|(row_out, cands)| {
                Self::gather_one_token_into_slice_inner(inner, cands, row_out)
            })
    }

    /// Stateless rollback-safe PLE gather seeded directly from `SequenceStep::ple_prev2_tokens`
    /// (`[tok[pos-2], tok[pos-1]]` padded with `self.eos_token_id` when `pos < 2`).
    pub fn gather_tokens_from_prev2(
        &self,
        tokens: &[u32],
        start_pos: u32,
        prev2: [u32; 2],
        out_f16: &mut Vec<u16>,
    ) -> Result<()> {
        let eos = self.eos_token_id();
        let mut history = match start_pos {
            0 => [eos, eos],
            1 => [prev2[1] as i64, eos],
            _ => [prev2[1] as i64, prev2[0] as i64],
        };
        self.gather_tokens_into(tokens, &mut history, out_f16)
    }

    /// Zero-copy direct-into-slice PLE gather (P0-5 async Prefill overlap): writes
    /// `[tokens.len() * embed_dim]` FP16 values directly into caller's pinned staging buffer
    /// without intermediate `Vec<u16>` allocation or memcpy.
    pub fn gather_tokens_from_prev2_into_slice(
        &self,
        tokens: &[u32],
        start_pos: u32,
        prev2: [u32; 2],
        dst_all: &mut [u16],
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let inner = self.get_inner()?;
        let embed_dim = inner.num_heads * inner.head_dim;
        let need = tokens.len() * embed_dim;
        if dst_all.len() < need {
            return Err(Sm75Error::InvalidConfig(format!(
                "PLE gather_tokens_from_prev2_into_slice dst len {} < needed {need}",
                dst_all.len()
            )));
        }
        let eos = inner.eos_token_id;
        let mut history = match start_pos {
            0 => [eos, eos],
            1 => [prev2[1] as i64, eos],
            _ => [prev2[1] as i64, prev2[0] as i64],
        };
        let dst = &mut dst_all[..need];
        if tokens.len() < 256 {
            for (t_idx, &tok) in tokens.iter().enumerate() {
                let c0 = tok as i64;
                let mut crossed_eos = false;
                let mut cands = [eos; 3];
                cands[0] = c0;
                for shift in 1..=2 {
                    if crossed_eos {
                        cands[shift] = eos;
                    } else {
                        let h = history[shift - 1];
                        if h == eos {
                            crossed_eos = true;
                            cands[shift] = eos;
                        } else {
                            cands[shift] = h;
                        }
                    }
                }
                Self::gather_one_token_into_slice_inner(
                    inner,
                    &cands,
                    &mut dst[t_idx * embed_dim..(t_idx + 1) * embed_dim],
                )?;
                history[1] = history[0];
                history[0] = c0;
            }
            return Ok(());
        }
        let mut all_cands: Vec<[i64; 3]> = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let c0 = tok as i64;
            let mut crossed_eos = false;
            let mut cands = [eos; 3];
            cands[0] = c0;
            for shift in 1..=2 {
                if crossed_eos {
                    cands[shift] = eos;
                } else {
                    let h = history[shift - 1];
                    if h == eos {
                        crossed_eos = true;
                        cands[shift] = eos;
                    } else {
                        cands[shift] = h;
                    }
                }
            }
            all_cands.push(cands);
            history[1] = history[0];
            history[0] = c0;
        }
        dst.par_chunks_exact_mut(embed_dim)
            .zip(all_cands.par_iter())
            .try_for_each(|(row_out, cands)| {
                Self::gather_one_token_into_slice_inner(inner, cands, row_out)
            })
    }
}



/// One rank's contiguous owned global-token span inside an SP4 microbatch shard.
/// Padding rows `[valid_len()..local_cap)` are NEVER packed into halos or processed by PLE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Sp4ShardSpan {
    pub(super) mb_idx: usize,
    pub(super) rank: usize,
    pub(super) global_start: usize,
    pub(super) global_end: usize,
    pub(super) local_cap: usize,
}

impl Sp4ShardSpan {
    #[inline]
    pub(super) const fn valid_len(&self) -> usize {
        self.global_end.saturating_sub(self.global_start)
    }
}

/// Unified Layer-1 SP4 token-sharding descriptor covering BOTH Single-Batch SP4 (`1` shard per
/// rank) and 3-Microbatch Compact SP4-HC (`3` disjoint shards per rank), guaranteeing exact
/// global token ownership (`valid_local_end = min(shard_end, mb_end)`) with zero padding leakage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sp4ShardLayout {
    SingleBatch {
        total_tokens: usize,
        t_local: usize,
    },
    ThreeMb {
        total_tokens: usize,
        mb_starts: [usize; 3],
        mb_lens: [usize; 3],
        mb_t_locs: [usize; 3],
    },
}

impl Sp4ShardLayout {
    #[inline]
    pub(super) const fn num_mbs(&self) -> usize {
        match self {
            Self::SingleBatch { .. } => 1,
            Self::ThreeMb { .. } => 3,
        }
    }

    #[inline]
    pub(super) const fn total_tokens(&self) -> usize {
        match *self {
            Self::SingleBatch { total_tokens, .. } | Self::ThreeMb { total_tokens, .. } => {
                total_tokens
            }
        }
    }

    #[inline]
    pub(super) fn span_for(&self, mb_idx: usize, rank: usize) -> Sp4ShardSpan {
        match *self {
            Self::SingleBatch {
                total_tokens,
                t_local,
            } => {
                debug_assert_eq!(mb_idx, 0);
                let shard_start = rank.saturating_mul(t_local);
                let shard_end = (rank + 1).saturating_mul(t_local);
                let global_start = shard_start.min(total_tokens);
                let global_end = shard_end.min(total_tokens);
                Sp4ShardSpan {
                    mb_idx: 0,
                    rank,
                    global_start,
                    global_end,
                    local_cap: t_local,
                }
            }
            Self::ThreeMb {
                total_tokens,
                mb_starts,
                mb_lens,
                mb_t_locs,
            } => {
                debug_assert!(mb_idx < 3);
                let mb_start = mb_starts[mb_idx];
                let mb_end = mb_start.saturating_add(mb_lens[mb_idx]).min(total_tokens);
                let t_loc = mb_t_locs[mb_idx];
                let shard_start = mb_start.saturating_add(rank.saturating_mul(t_loc));
                let shard_end = mb_start.saturating_add((rank + 1).saturating_mul(t_loc));
                let global_start = shard_start.min(mb_end);
                let global_end = shard_end.min(mb_end);
                Sp4ShardSpan {
                    mb_idx,
                    rank,
                    global_start,
                    global_end,
                    local_cap: t_loc,
                }
            }
        }
    }

    pub(super) fn owned_spans(&self, rank: usize) -> Vec<Sp4ShardSpan> {
        (0..self.num_mbs())
            .map(|m| self.span_for(m, rank))
            .collect()
    }

    pub(super) fn owned_valid_tokens(&self, rank: usize) -> usize {
        (0..self.num_mbs())
            .map(|m| self.span_for(m, rank).valid_len())
            .sum()
    }

    pub(super) fn mb_ple_row_offsets(&self, rank: usize) -> [usize; 3] {
        let mut offs = [0usize; 3];
        let mut acc = 0usize;
        for m in 0..self.num_mbs() {
            offs[m] = acc;
            acc += self.span_for(m, rank).valid_len();
        }
        offs
    }

    /// Map any global token `0 <= global_tok < total_tokens` to its unique `(mb_idx, rank, local_row)`.
    pub(super) fn owner_of_token(
        &self,
        global_tok: usize,
        tp: usize,
    ) -> Option<(usize, usize, usize)> {
        match *self {
            Self::SingleBatch {
                total_tokens,
                t_local,
            } => {
                if global_tok >= total_tokens || t_local == 0 {
                    return None;
                }
                let r = global_tok / t_local;
                if r >= tp {
                    return None;
                }
                Some((0, r, global_tok % t_local))
            }
            Self::ThreeMb {
                total_tokens,
                mb_starts,
                mb_lens,
                mb_t_locs,
            } => {
                if global_tok >= total_tokens {
                    return None;
                }
                for m in 0..3 {
                    let mb_s = mb_starts[m];
                    let mb_e = mb_s.saturating_add(mb_lens[m]).min(total_tokens);
                    if global_tok >= mb_s && global_tok < mb_e {
                        let tl = mb_t_locs[m];
                        if tl == 0 {
                            return None;
                        }
                        let rel = global_tok - mb_s;
                        let r = rel / tl;
                        if r >= tp {
                            return None;
                        }
                        return Some((m, r, rel % tl));
                    }
                }
                None
            }
        }
    }
}

/// One contiguous local run `(mb_idx, local_row_start..local_row_start+len)` to export into
/// `d_halo_send[dst_slot..dst_slot+len]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PleHaloRun {
    mb_idx: usize,
    local_row_start: usize,
    len: usize,
    dst_slot: usize,
}

/// Deterministic all-ranks-identical halo packing plan for [`Qwen4FullGpuRunner::run_layer1_ple_sp4`].
/// Packs:
/// - `num_mbs * 9` shard-tail rows per rank (`144 KiB` SingleBatch / `432 KiB` ThreeMb) covering
///   every cross-rank and cross-microbatch boundary (including `T_local < 9` multi-rank spans), AND
/// - any interior sequence-end or Pool3 mid-chunk checkpoint rows (`num_seqs > 1` or active
///   mid-chunk checkpoints) so EVERY rank commits bit-identical `ple_conv_state` & `pool3_bank`
///   from ONE single `tp_allgather_fp16_serialized` collective!
struct PleHaloSchedule {
    rows_per_rank: usize,
    global_to_rank_slot: HashMap<usize, (usize, usize)>,
    extra_per_rank: Vec<Vec<(usize, usize, usize, usize)>>, // (mb_idx, local_row, global_tok, slot_in_rank)
}

impl PleHaloSchedule {
    fn build(
        layout: &Sp4ShardLayout,
        tp: usize,
        num_seqs: usize,
        h_cu_seqlens: &[i32],
        h_mid_ckpt_rel_offsets: &[i32],
        h_mid_ckpt_slots: &[i32],
        pool3_cap: usize,
    ) -> Self {
        let num_mbs = layout.num_mbs();
        let tail_rows_per_rank = num_mbs * QWEN4_PLE_STATE_LEN;
        let mut global_to_rank_slot: HashMap<usize, (usize, usize)> =
            HashMap::with_capacity(tp * tail_rows_per_rank + num_seqs * QWEN4_PLE_STATE_LEN * 2);
        let mut extra_per_rank: Vec<Vec<(usize, usize, usize, usize)>> = vec![Vec::new(); tp];

        // 1. Register every rank's trailing `min(9, valid_len)` rows for each microbatch shard.
        for r in 0..tp {
            for m in 0..num_mbs {
                let sp = layout.span_for(m, r);
                let vlen = sp.valid_len();
                let tail_n = vlen.min(QWEN4_PLE_STATE_LEN);
                let tail_start_local = vlen - tail_n;
                for k in 0..tail_n {
                    let g = sp.global_start + tail_start_local + k;
                    let slot = m * QWEN4_PLE_STATE_LEN + k;
                    global_to_rank_slot.insert(g, (r, slot));
                }
            }
        }

        // 2. Register any interior sequence-end or Pool3 mid-chunk checkpoint rows not already
        //    present in shard tails so all TP ranks update `ple_conv_state` & `pool3_bank` identically.
        let mut register_window = |seq_base: usize, target_g: usize| {
            let need = target_g.saturating_sub(seq_base).min(QWEN4_PLE_STATE_LEN);
            let win_start = target_g.saturating_sub(need);
            for g in win_start..target_g {
                if !global_to_rank_slot.contains_key(&g) {
                    if let Some((m, owner_r, local_row)) = layout.owner_of_token(g, tp) {
                        let slot = tail_rows_per_rank + extra_per_rank[owner_r].len();
                        extra_per_rank[owner_r].push((m, local_row, g, slot));
                        global_to_rank_slot.insert(g, (owner_r, slot));
                    }
                }
            }
        };

        for s in 0..num_seqs {
            let seq_base = h_cu_seqlens[s] as usize;
            let seq_end = h_cu_seqlens[s + 1] as usize;
            if seq_end > seq_base {
                register_window(seq_base, seq_end);
            }
            let rel = h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
            let cslot = h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
            if rel > 0 && cslot >= 0 && (cslot as usize) < pool3_cap {
                let target_g = (seq_base + (rel as usize)).min(seq_end);
                register_window(seq_base, target_g);
            }
        }

        let max_extra = extra_per_rank.iter().map(Vec::len).max().unwrap_or(0);
        let rows_per_rank = tail_rows_per_rank + max_extra;
        Self {
            rows_per_rank,
            global_to_rank_slot,
            extra_per_rank,
        }
    }

    #[inline]
    fn global_to_all_row(&self, global_tok: usize) -> Option<usize> {
        self.global_to_rank_slot
            .get(&global_tok)
            .map(|&(r, slot)| r * self.rows_per_rank + slot)
    }

    /// Build contiguous outgoing halo runs for `rank` (shard tails + merged extra runs).
    fn outgoing_runs_for_rank(&self, layout: &Sp4ShardLayout, rank: usize) -> Vec<PleHaloRun> {
        let mut runs = Vec::with_capacity(layout.num_mbs() + self.extra_per_rank[rank].len());
        for m in 0..layout.num_mbs() {
            let sp = layout.span_for(m, rank);
            let vlen = sp.valid_len();
            let tail_n = vlen.min(QWEN4_PLE_STATE_LEN);
            if tail_n > 0 {
                runs.push(PleHaloRun {
                    mb_idx: m,
                    local_row_start: vlen - tail_n,
                    len: tail_n,
                    dst_slot: m * QWEN4_PLE_STATE_LEN,
                });
            }
        }
        for &(m, local_row, _g, slot) in &self.extra_per_rank[rank] {
            if let Some(last) = runs.last_mut() {
                if last.mb_idx == m
                    && last.local_row_start + last.len == local_row
                    && last.dst_slot + last.len == slot
                {
                    last.len += 1;
                    continue;
                }
            }
            runs.push(PleHaloRun {
                mb_idx: m,
                local_row_start: local_row,
                len: 1,
                dst_slot: slot,
            });
        }
        runs
    }
}

/// Gather ONLY this rank's owned SP4 token spans (`tp`x less CPU gather, pinned RAM, and H2D!)
/// directly into `dst_u16` via [`RealPleDiskTable::gather_tokens_from_prev2_into_slice`],
/// preserving bit-exact 2-token N-gram history (`sub_start_pos`, `sub_prev2`) across arbitrary
/// intra-sequence shard splits.
pub(super) fn gather_ple_for_sp4_spans(
    ple_tbl: &RealPleDiskTable,
    plan: &StepPlan,
    h_cu_seqlens: &[i32],
    layout: &Sp4ShardLayout,
    rank: usize,
    dst_u16: &mut [u16],
) -> Result<usize> {
    let owned_valid = layout.owned_valid_tokens(rank);
    if owned_valid == 0 {
        return Ok(0);
    }
    let need_u16 = owned_valid * QWEN4_HIDDEN_SIZE;
    if dst_u16.len() < need_u16 {
        return Err(Sm75Error::InvalidConfig(format!(
            "gather_ple_for_sp4_spans dst len {} < needed {need_u16}",
            dst_u16.len()
        )));
    }
    let num_seqs = plan.sequences.len();
    let mut out_tok = 0usize;
    for sp in layout.owned_spans(rank) {
        if sp.valid_len() == 0 {
            continue;
        }
        for s_idx in 0..num_seqs {
            let seq_base = h_cu_seqlens[s_idx] as usize;
            let seq_end = h_cu_seqlens[s_idx + 1] as usize;
            let ov_s = seq_base.max(sp.global_start);
            let ov_e = seq_end.min(sp.global_end);
            if ov_e <= ov_s {
                continue;
            }
            let seq = &plan.sequences[s_idx];
            let slen = seq.token_ids.len();
            let seq_start_pos = seq.context_len.saturating_sub(slen as u32);
            let rel_s = ov_s - seq_base;
            let rel_e = ov_e - seq_base;
            let sub_start_pos = seq_start_pos + (rel_s as u32);
            let sub_prev2 = match rel_s {
                0 => seq.ple_prev2_tokens,
                1 => [seq.ple_prev2_tokens[1], seq.token_ids[0]],
                _ => [seq.token_ids[rel_s - 2], seq.token_ids[rel_s - 1]],
            };
            let cnt = rel_e - rel_s;
            let dst_lo = out_tok * QWEN4_HIDDEN_SIZE;
            let dst_hi = (out_tok + cnt) * QWEN4_HIDDEN_SIZE;
            ple_tbl.gather_tokens_from_prev2_into_slice(
                &seq.token_ids[rel_s..rel_e],
                sub_start_pos,
                sub_prev2,
                &mut dst_u16[dst_lo..dst_hi],
            )?;
            out_tok += cnt;
        }
    }
    debug_assert_eq!(out_tok, owned_valid);
    Ok(out_tok)
}

impl Qwen4FullGpuRunner {
    /// Rank 0 gathers PLE embeddings via zero-alloc `RealPleDiskTable::gather_tokens_from_prev2`
    /// and broadcasts across all TP ranks via `TpSyncState::broadcast_ple_buffer` (1 barrier pair).
    pub(super) fn gather_and_broadcast_ple(&mut self, plan: &StepPlan) -> Result<()> {
        let Some(ref ple_tbl) = self.ple_table else {
            self.host_ple_f16.clear();
            return Ok(());
        };
        if self.rank == 0 {
            self.ple_gather_buf.clear();
            for seq in &plan.sequences {
                let start_pos = seq.context_len.saturating_sub(seq.token_ids.len() as u32);
                ple_tbl.gather_tokens_from_prev2(
                    &seq.token_ids,
                    start_pos,
                    seq.ple_prev2_tokens,
                    &mut self.ple_gather_buf,
                )?;
            }
            self.tp_sync.broadcast_ple_buffer(
                0,
                Some(&self.ple_gather_buf),
                &mut self.host_ple_f16,
            );
        } else {
            self.tp_sync
                .broadcast_ple_buffer(self.rank as u32, None, &mut self.host_ple_f16);
        }
        Ok(())
    }


    /// Execute Layer-1 PLE/Engram projection, gating, Pool3 mid-ckpt capture, and dilated conv1d
    /// on `d_hc_streams_ptr` (`[total_tokens, 8192]` FP16). Shared verbatim between single-batch
    /// (Decode / CUDA Graph / Eager) and 2-microbatch Ping-Pong Prefill.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer1_ple_stage(
        &mut self,
        cublas: &CublasHandle,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
        d_hc_streams_ptr: *mut c_void,
        d_ple_prefetch_ptr: *const c_void,
        ple_prefetched_ok: bool,
        dump_on: bool,
        dump_last_tok: usize,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let conv_is_prefill = if view.is_all_single_token { 0i32 } else { 1i32 };
        let conv_cu_ptr = if view.is_all_single_token {
            std::ptr::null()
        } else {
            view.d_cu_seqlens
        };
        let use_spec_state_kernels = self.max_spec_slots > 1
            && !view.has_prefill
            && view.max_seq_tokens <= self.max_spec_slots;
        let d_hc_streams = RawMutPtr(d_hc_streams_ptr);
            // P0-5: Consume asynchronously prefetched Layer-1 PLE via GPU-side event wait
            // (ZERO host sync, overlapped with Layer 0 GPU compute + Layer 0 AR/HC!), or
            // fall back cleanly on Decode / non-prefetched paths.
            let ple_mark = self.arena.checkpoint();
            let d_ple_emb_ptr: *const c_void = if !view.d_ple_emb.is_null() {
                view.d_ple_emb
            } else if ple_prefetched_ok {
                self.stream.wait_event(&self.ple_ready_ev)?;
                d_ple_prefetch_ptr
            } else if let Some(em) = eager {
                self.gather_and_broadcast_ple(em.plan)?;
                if self.host_ple_f16.len() < total_tokens * QWEN4_HIDDEN_SIZE {
                    std::ptr::null()
                } else {
                    let bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
                    let pslot = self.eager_pins.acquire_ple_slot(&self.runtime, bytes)?;
                    let src_bytes: &[u8] = bytemuck::cast_slice(
                        &self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE],
                    );
                    self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes]
                        .copy_from_slice(src_bytes);
                    let d_ple_tmp = self.arena.alloc(bytes)?;
                    self.runtime.memcpy_h2d_async(
                        d_ple_tmp.as_mut_ptr(),
                        &self.eager_pins.ple_bufs[pslot].as_slice()[..bytes],
                        &self.stream,
                    )?;
                    self.eager_pins.mark_ple_slot_in_flight(pslot, &self.stream)?;
                    d_ple_tmp.as_ptr()
                }
            } else {
                std::ptr::null()
            };

            if !d_ple_emb_ptr.is_null() {
                let t_ple = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let ple_w = self.ple_weights.as_ref().unwrap();
                let ple_st = self.ple_conv_state.as_ref().unwrap();
                let kv_proj_ptr = ple_w.key_val_proj.as_ptr();
                let norm_key_ptr = ple_w.norm_key.as_ptr();
                let norm_query_ptr = ple_w.norm_query.as_ptr();
                let norm_conv_ptr = ple_w.norm_conv.as_ptr();
                let conv1d_ptr = ple_w.conv1d.as_ptr();
                let ple_st_ptr = ple_st.raw_mut_ptr();

                let val_w_ptr = (kv_proj_ptr as *const u8)
                    .add(QWEN4_HC_HIDDEN * QWEN4_HIDDEN_SIZE * 2)
                    as *const c_void;

                // F1: Sub-chunk `apply_layer1_ple` in `<= 2048`-token slices per sequence on long
                // Prefill (`!in_cuda_graph && total_tokens > 2048 && !use_spec_state_kernels`),
                // cutting transient arena peak from `624 MiB -> 104 MiB` (`-520 MiB` @ T=12288!)
                // while preserving 100% bit-exact dilated conv1d state & Pool3 checkpoint capture!
                if !view.in_cuda_graph
                    && total_tokens > 2048
                    && !use_spec_state_kernels
                    && eager.is_some()
                {
                    let em = eager.unwrap();
                    let chunk_cap = 2048usize;
                    let row_bytes = QWEN4_HC_HIDDEN * 2;
                    let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                    let wide_bytes = self.ple_state_buf_len * row_bytes;

                    let d_ple_key = self.arena.alloc(chunk_cap * QWEN4_HC_HIDDEN * 2)?;
                    let d_ple_val = self.arena.alloc(chunk_cap * QWEN4_HIDDEN_SIZE * 2)?;
                    let d_ple_gated = self.arena.alloc(chunk_cap * QWEN4_HC_HIDDEN * 2)?;
                    let d_ple_conv_in = self.arena.alloc(chunk_cap * QWEN4_HC_HIDDEN * 2)?;
                    let d_seq_st_opt = if self.max_spec_slots > 1 {
                        Some(self.arena.alloc(st9_bytes)?)
                    } else {
                        None
                    };

                    for s in 0..num_seqs {
                        let seq_base = em.h_cu_seqlens[s] as usize;
                        let seq_end = em.h_cu_seqlens[s + 1] as usize;
                        let seq_len = seq_end.saturating_sub(seq_base);
                        if seq_len == 0 {
                            continue;
                        }
                        let live_slot = em.h_state_indices[s] as usize;
                        let prev = em.h_prev_accepted_slots[s] as usize;
                        let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                        let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);

                        let seq_st_ptr: *mut c_void = if let Some(ref d_seq_st) = d_seq_st_opt {
                            let src = (ple_st_ptr as *const u8)
                                .add(live_slot * wide_bytes + prev * row_bytes)
                                as *const c_void;
                            self.runtime.memcpy_d2d_async(
                                d_seq_st.as_mut_ptr(),
                                src,
                                st9_bytes,
                                &self.stream,
                            )?;
                            d_seq_st.as_mut_ptr()
                        } else {
                            (ple_st_ptr as *mut u8).add(live_slot * st9_bytes) as *mut c_void
                        };

                        let mut sub_off = 0usize;
                        while sub_off < seq_len {
                            let sub_len = (seq_len - sub_off).min(chunk_cap);
                            let abs_off = seq_base + sub_off;
                            let sub_emb = (d_ple_emb_ptr as *const u8)
                                .add(abs_off * QWEN4_HIDDEN_SIZE * 2)
                                as *const c_void;
                            let sub_hc = (d_hc_streams.as_mut_ptr() as *mut u8)
                                .add(abs_off * row_bytes)
                                as *mut c_void;

                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                sub_len,
                                QWEN4_HC_HIDDEN,
                                QWEN4_HIDDEN_SIZE,
                                sub_emb,
                                kv_proj_ptr,
                                d_ple_key.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                sub_len,
                                QWEN4_HIDDEN_SIZE,
                                QWEN4_HIDDEN_SIZE,
                                sub_emb,
                                val_w_ptr,
                                d_ple_val.as_mut_ptr(),
                            )?;
                            self.aot.ple_gate_fp16(
                                d_ple_key.as_ptr(),
                                d_ple_val.as_ptr(),
                                sub_hc as *const c_void,
                                norm_key_ptr,
                                norm_query_ptr,
                                norm_conv_ptr,
                                d_ple_gated.as_mut_ptr(),
                                d_ple_conv_in.as_mut_ptr(),
                                sub_len as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                QWEN4_RMS_EPS,
                                self.stream.raw(),
                            )?;

                            // Bit-exact Pool3 mid-chunk PLE Conv checkpoint capture BEFORE conv
                            // overwrites `seq_st_ptr` (`seq_st_ptr` holds exact 9 tokens `[sub_off-9..sub_off)`).
                            if rel > 0
                                && cslot >= 0
                                && (cslot as usize) < self.pool3_bank.capacity_slots()
                            {
                                let rel_u = rel as usize;
                                if rel_u > sub_off && rel_u <= sub_off + sub_len {
                                    if let Some(ple_ckpt) = self.pool3_bank.ple_conv() {
                                        let local_rel = rel_u - sub_off;
                                        let dst_base = (ple_ckpt.raw_mut_ptr() as *mut u8)
                                            .add((cslot as usize) * st9_bytes);
                                        if local_rel >= QWEN4_PLE_STATE_LEN {
                                            let src = (d_ple_conv_in.as_ptr() as *const u8)
                                                .add((local_rel - QWEN4_PLE_STATE_LEN) * row_bytes)
                                                as *const c_void;
                                            self.runtime.memcpy_d2d_async(
                                                dst_base as *mut c_void,
                                                src,
                                                st9_bytes,
                                                &self.stream,
                                            )?;
                                        } else {
                                            let keep_old = QWEN4_PLE_STATE_LEN - local_rel;
                                            let old_src = (seq_st_ptr as *const u8)
                                                .add(local_rel * row_bytes)
                                                as *const c_void;
                                            self.runtime.memcpy_d2d_async(
                                                dst_base as *mut c_void,
                                                old_src,
                                                keep_old * row_bytes,
                                                &self.stream,
                                            )?;
                                            self.runtime.memcpy_d2d_async(
                                                dst_base.add(keep_old * row_bytes) as *mut c_void,
                                                d_ple_conv_in.as_ptr(),
                                                local_rel * row_bytes,
                                                &self.stream,
                                            )?;
                                        }
                                    }
                                }
                            }

                            self.aot.ple_dilated_conv_add_fp16(
                                d_ple_conv_in.as_ptr(),
                                conv1d_ptr,
                                seq_st_ptr,
                                d_ple_gated.as_ptr(),
                                sub_hc,
                                std::ptr::null(),
                                std::ptr::null(),
                                sub_len as i32,
                                1,
                                QWEN4_HC_HIDDEN as i32,
                                QWEN4_PLE_CONV_KERNEL as i32,
                                QWEN4_PLE_CONV_DILATION as i32,
                                1,
                                self.stream.raw(),
                            )?;
                            sub_off += sub_len;
                        }

                        if let Some(ref d_seq_st) = d_seq_st_opt {
                            let dst = (ple_st_ptr as *mut u8).add(live_slot * wide_bytes)
                                as *mut c_void;
                            self.runtime.memcpy_d2d_async(
                                dst,
                                d_seq_st.as_ptr(),
                                st9_bytes,
                                &self.stream,
                            )?;
                        }
                    }
                } else {
                let (d_ple_key_ptr, d_ple_val_ptr) = if total_tokens == 1 {
                    let d_kv = self
                        .arena
                        .alloc((QWEN4_HC_HIDDEN + QWEN4_HIDDEN_SIZE) * 2)?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        1,
                        QWEN4_HC_HIDDEN + QWEN4_HIDDEN_SIZE,
                        QWEN4_HIDDEN_SIZE,
                        d_ple_emb_ptr,
                        kv_proj_ptr,
                        d_kv.as_mut_ptr(),
                    )?;
                    let kp = d_kv.as_ptr();
                    let vp = (kp as *const u8).add(QWEN4_HC_HIDDEN * 2) as *const c_void;
                    (kp, vp)
                } else {
                    let d_ple_key = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;
                    let d_ple_val = self.arena.alloc(total_tokens * QWEN4_HIDDEN_SIZE * 2)?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        total_tokens,
                        QWEN4_HC_HIDDEN,
                        QWEN4_HIDDEN_SIZE,
                        d_ple_emb_ptr,
                        kv_proj_ptr,
                        d_ple_key.as_mut_ptr(),
                    )?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        total_tokens,
                        QWEN4_HIDDEN_SIZE,
                        QWEN4_HIDDEN_SIZE,
                        d_ple_emb_ptr,
                        val_w_ptr,
                        d_ple_val.as_mut_ptr(),
                    )?;
                    (d_ple_key.as_ptr(), d_ple_val.as_ptr())
                };

                let d_ple_gated = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;
                let d_ple_conv_in = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;

                self.aot.ple_gate_fp16(
                    d_ple_key_ptr,
                    d_ple_val_ptr,
                    d_hc_streams.as_ptr(),
                    norm_key_ptr,
                    norm_query_ptr,
                    norm_conv_ptr,
                    d_ple_gated.as_mut_ptr(),
                    d_ple_conv_in.as_mut_ptr(),
                    total_tokens as i64,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;

                // Pool3 mid-chunk PLE Conv checkpoint capture BEFORE conv overwrites `ple_st`.
                if let (Some(em), Some(ple_ckpt)) = (eager, self.pool3_bank.ple_conv()) {
                    let row_bytes = QWEN4_HC_HIDDEN * 2;
                    let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                    let wide_bytes = self.ple_state_buf_len * row_bytes;
                    for s in 0..num_seqs {
                        let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                        let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                        if rel > 0 && cslot >= 0 && (cslot as usize) < self.pool3_bank.capacity_slots() {
                            let rel_u = rel as usize;
                            let seq_base = em.h_cu_seqlens[s] as usize;
                            let live_slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            let dst_base = (ple_ckpt.raw_mut_ptr() as *mut u8)
                                .add((cslot as usize) * st9_bytes);
                            if rel_u >= QWEN4_PLE_STATE_LEN {
                                let src = (d_ple_conv_in.as_ptr() as *const u8)
                                    .add((seq_base + rel_u - QWEN4_PLE_STATE_LEN) * row_bytes)
                                    as *const c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst_base as *mut c_void,
                                    src,
                                    st9_bytes,
                                    &self.stream,
                                )?;
                            } else {
                                let keep_old = QWEN4_PLE_STATE_LEN - rel_u;
                                let old_src = (ple_st_ptr as *const u8)
                                    .add(live_slot * wide_bytes + (prev + rel_u) * row_bytes)
                                    as *const c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst_base as *mut c_void,
                                    old_src,
                                    keep_old * row_bytes,
                                    &self.stream,
                                )?;
                                let new_src = (d_ple_conv_in.as_ptr() as *const u8)
                                    .add(seq_base * row_bytes)
                                    as *const c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst_base.add(keep_old * row_bytes) as *mut c_void,
                                    new_src,
                                    rel_u * row_bytes,
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                }

                if use_spec_state_kernels {
                    // Zero-copy speculative PLE dilated conv (handles both seq_len=1 and K+1!).
                    self.aot.ple_dilated_conv_spec_fp16(
                        d_ple_conv_in.as_ptr(),
                        conv1d_ptr,
                        ple_st_ptr,
                        d_ple_gated.as_ptr(),
                        d_hc_streams.as_mut_ptr(),
                        view.d_state_indices,
                        view.d_prev_accepted_slots,
                        view.d_cu_seqlens,
                        num_seqs as i32,
                        0,
                        QWEN4_HC_HIDDEN as i32,
                        QWEN4_PLE_CONV_KERNEL as i32,
                        QWEN4_PLE_CONV_DILATION as i32,
                        self.ple_state_buf_len as i32,
                        self.stream.raw(),
                    )?;
                } else if self.max_spec_slots > 1 {
                    // Prefill while spec mode is active: stage [num_seqs, 9, 8192] so stride=9 matches!
                    let row_bytes = QWEN4_HC_HIDDEN * 2;
                    let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                    let wide_bytes = self.ple_state_buf_len * row_bytes;
                    let d_tmp_st = self.arena.alloc(num_seqs * st9_bytes)?;
                    let em = eager.expect("eager host meta required for long prefill PLE");
                    for s in 0..num_seqs {
                        let slot = em.h_state_indices[s] as usize;
                        let prev = em.h_prev_accepted_slots[s] as usize;
                        let src = (ple_st_ptr as *const u8)
                            .add(slot * wide_bytes + prev * row_bytes)
                            as *const c_void;
                        let dst = (d_tmp_st.as_mut_ptr() as *mut u8).add(s * st9_bytes)
                            as *mut c_void;
                        self.runtime.memcpy_d2d_async(dst, src, st9_bytes, &self.stream)?;
                    }
                    self.aot.ple_dilated_conv_add_fp16(
                        d_ple_conv_in.as_ptr(),
                        conv1d_ptr,
                        d_tmp_st.as_mut_ptr(),
                        d_ple_gated.as_ptr(),
                        d_hc_streams.as_mut_ptr(),
                        std::ptr::null(),
                        view.d_cu_seqlens,
                        total_tokens as i32,
                        num_seqs as i32,
                        QWEN4_HC_HIDDEN as i32,
                        QWEN4_PLE_CONV_KERNEL as i32,
                        QWEN4_PLE_CONV_DILATION as i32,
                        1,
                        self.stream.raw(),
                    )?;
                    for s in 0..num_seqs {
                        let slot = em.h_state_indices[s] as usize;
                        let src = (d_tmp_st.as_ptr() as *const u8).add(s * st9_bytes)
                            as *const c_void;
                        let dst = (ple_st_ptr as *mut u8).add(slot * wide_bytes) as *mut c_void;
                        self.runtime.memcpy_d2d_async(dst, src, st9_bytes, &self.stream)?;
                    }
                } else {
                    self.aot.ple_dilated_conv_add_fp16(
                        d_ple_conv_in.as_ptr(),
                        conv1d_ptr,
                        ple_st_ptr,
                        d_ple_gated.as_ptr(),
                        d_hc_streams.as_mut_ptr(),
                        view.d_state_indices,
                        conv_cu_ptr,
                        total_tokens as i32,
                        num_seqs as i32,
                        QWEN4_HC_HIDDEN as i32,
                        QWEN4_PLE_CONV_KERNEL as i32,
                        QWEN4_PLE_CONV_DILATION as i32,
                        conv_is_prefill,
                        self.stream.raw(),
                    )?;
                }
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ple, PROF_EMBED_PLE)?;
            }
            if dump_on {
                self.dump_hidden_stats(
                    "layer1_post_ple",
                    d_hc_streams.as_ptr(),
                    dump_last_tok,
                    QWEN4_HC_HIDDEN,
                    total_tokens,
                )?;
            }
            self.arena.restore(ple_mark);
        Ok(())
    }

    /// Asynchronously gather Layer-1 PLE into double-buffered pinned host memory and launch H2D on
    /// `self.copy_stream` -> `self.ple_ready_ev` (Contract C-002 P0-5, Prefill-only).
    pub(super) unsafe fn prefetch_layer1_ple_async(
        &mut self,
        eager: Option<&EagerHostMeta<'_>>,
        total_tokens: usize,
        d_ple_dst: *mut c_void,
    ) -> Result<bool> {
        if let (Some(em), Some(ple_tbl_arc)) = (eager, self.ple_table.as_ref().map(Arc::clone)) {
            let bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
            let pslot = self.eager_pins.acquire_ple_slot(&self.runtime, bytes)?;
            let gathered_ok = if ple_tbl_arc.is_resident_ram() {
                let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(
                    &mut self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes],
                );
                let mut tok_off = 0usize;
                for seq in &em.plan.sequences {
                    let slen = seq.token_ids.len();
                    let start_pos = seq.context_len.saturating_sub(slen as u32);
                    let slice_end = (tok_off + slen) * QWEN4_HIDDEN_SIZE;
                    ple_tbl_arc.gather_tokens_from_prev2_into_slice(
                        &seq.token_ids,
                        start_pos,
                        seq.ple_prev2_tokens,
                        &mut dst_u16[tok_off * QWEN4_HIDDEN_SIZE..slice_end],
                    )?;
                    tok_off += slen;
                }
                tok_off == total_tokens
            } else {
                self.gather_and_broadcast_ple(em.plan)?;
                if self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE {
                    let src_bytes: &[u8] = bytemuck::cast_slice(
                        &self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE],
                    );
                    self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes]
                        .copy_from_slice(src_bytes);
                    true
                } else {
                    false
                }
            };
            if gathered_ok {
                self.runtime.memcpy_h2d_async(
                    d_ple_dst,
                    &self.eager_pins.ple_bufs[pslot].as_slice()[..bytes],
                    &self.copy_stream,
                )?;
                self.ple_ready_ev.record(&self.copy_stream)?;
                self.eager_pins
                    .mark_ple_slot_in_flight(pslot, &self.copy_stream)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Asynchronously gather ONLY this rank's owned SP4 token spans into double-buffered pinned
    /// host RAM and launch `tp`x-smaller H2D on `self.copy_stream` -> `self.ple_ready_ev`.
    pub(super) unsafe fn prefetch_layer1_ple_sp4_async(
        &mut self,
        layout: &Sp4ShardLayout,
        eager: Option<&EagerHostMeta<'_>>,
        d_ple_dst: *mut c_void,
    ) -> Result<bool> {
        let Some(em) = eager else {
            return Ok(false);
        };
        let Some(ple_tbl_arc) = self.ple_table.as_ref().map(Arc::clone) else {
            return Ok(false);
        };
        let owned_valid = layout.owned_valid_tokens(self.rank);
        if owned_valid == 0 {
            self.ple_ready_ev.record(&self.copy_stream)?;
            return Ok(true);
        }
        let bytes = owned_valid * QWEN4_HIDDEN_SIZE * 2;
        let pslot = self.eager_pins.acquire_ple_slot(&self.runtime, bytes)?;
        let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(
            &mut self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes],
        );
        let gathered = gather_ple_for_sp4_spans(
            &ple_tbl_arc,
            em.plan,
            em.h_cu_seqlens,
            layout,
            self.rank,
            dst_u16,
        )?;
        if gathered != owned_valid {
            return Ok(false);
        }
        self.runtime.memcpy_h2d_async(
            d_ple_dst,
            &self.eager_pins.ple_bufs[pslot].as_slice()[..bytes],
            &self.copy_stream,
        )?;
        self.ple_ready_ev.record(&self.copy_stream)?;
        self.eager_pins
            .mark_ple_slot_in_flight(pslot, &self.copy_stream)?;
        Ok(true)
    }

    /// Execute Layer-1 PLE/Engram directly on SP4-sharded local HC streams (`SingleBatch` or
    /// `ThreeMb`) with a single `144 KiB`/`432 KiB` 9-row halo `tp_allgather_fp16_serialized`
    /// exchange and ZERO new CUDA kernels (reusing `ple_gate_fp16` + `ple_dilated_conv_add_fp16`).
    ///
    /// Forensic guardrails enforced:
    /// 1. Only valid rows `[0..valid_len)` are computed and packed (never padding rows).
    /// 2. `t_local > 2048` / `ThreeMb` pre-computes outgoing halo rows first and streams `<= 2048`-row
    ///    chunks so transient arena stays `<= 104 MiB`.
    /// 3. Distinct `d_halo_send` and `d_halo_all` buffers (`d_halo_all != ar_buf`, PR #21 Hunk 2).
    /// 4. `T_local < 9` and short boundary-crossing sequences stitch backward across multiple ranks
    ///    and `initial_ple_conv_state[live_slot]` bit-identically.
    /// 5. `num_seqs > 1` interior sequence ends and active Pool3 mid-chunk checkpoints are included
    ///    in the single halo exchange so EVERY rank commits bit-identical `ple_conv_state` & `pool3_bank`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer1_ple_sp4(
        &mut self,
        cublas: &CublasHandle,
        layout: &Sp4ShardLayout,
        view: &StepView,
        eager: &EagerHostMeta<'_>,
        hc_loc_ptrs: &[*mut c_void],
        d_ple_prefetch_ptr: *const c_void,
        ple_prefetched_ok: bool,
        dump_on: bool,
    ) -> Result<()> {
        debug_assert_eq!(hc_loc_ptrs.len(), layout.num_mbs());
        if self.ple_weights.is_none() || self.ple_conv_state.is_none() || self.ple_table.is_none() {
            return Ok(());
        }
        let num_seqs = view.num_seqs;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let owned_spans = layout.owned_spans(self.rank);
        let owned_valid = layout.owned_valid_tokens(self.rank);
        let mb_ple_offs = layout.mb_ple_row_offsets(self.rank);

        let ple_mark = self.arena.checkpoint();
        let res = (|| -> Result<()> {
            // 1. Obtain local owned PLE embeddings (async prefetched on `copy_stream` or sync fallback).
            let d_ple_emb_loc_ptr: *const c_void = if owned_valid == 0 {
                if ple_prefetched_ok {
                    self.stream.wait_event(&self.ple_ready_ev)?;
                }
                std::ptr::null()
            } else if ple_prefetched_ok && !d_ple_prefetch_ptr.is_null() {
                self.stream.wait_event(&self.ple_ready_ev)?;
                d_ple_prefetch_ptr
            } else if let Some(ple_tbl_arc) = self.ple_table.as_ref().map(Arc::clone) {
                let bytes = owned_valid * QWEN4_HIDDEN_SIZE * 2;
                let pslot = self.eager_pins.acquire_ple_slot(&self.runtime, bytes)?;
                let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(
                    &mut self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes],
                );
                let gathered = gather_ple_for_sp4_spans(
                    &ple_tbl_arc,
                    eager.plan,
                    eager.h_cu_seqlens,
                    layout,
                    self.rank,
                    dst_u16,
                )?;
                if gathered != owned_valid {
                    return Err(Sm75Error::Internal(format!(
                        "SP4 PLE gather count mismatch: gathered={gathered} expected={owned_valid}"
                    )));
                }
                let d_ple_tmp = self.arena.alloc(bytes)?;
                self.runtime.memcpy_h2d_async(
                    d_ple_tmp.as_mut_ptr(),
                    &self.eager_pins.ple_bufs[pslot].as_slice()[..bytes],
                    &self.stream,
                )?;
                self.eager_pins
                    .mark_ple_slot_in_flight(pslot, &self.stream)?;
                d_ple_tmp.as_ptr()
            } else {
                return Ok(());
            };

            let t_ple = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let (kv_proj_ptr, val_w_ptr, norm_key_ptr, norm_query_ptr, norm_conv_ptr, conv1d_ptr) = {
                let ple_w = self.ple_weights.as_ref().unwrap();
                let kv = ple_w.key_val_proj.as_ptr();
                let vw = (kv as *const u8).add(QWEN4_HC_HIDDEN * QWEN4_HIDDEN_SIZE * 2)
                    as *const c_void;
                (
                    kv,
                    vw,
                    ple_w.norm_key.as_ptr(),
                    ple_w.norm_query.as_ptr(),
                    ple_w.norm_conv.as_ptr(),
                    ple_w.conv1d.as_ptr(),
                )
            };
            let ple_st_ptr = self.ple_conv_state.as_ref().unwrap().raw_mut_ptr();
            let pool3_cap = self.pool3_bank.capacity_slots();
            let ple_ckpt_ptr_opt = self.pool3_bank.ple_conv().map(|b| b.raw_mut_ptr());

            let row_bytes = QWEN4_HC_HIDDEN * 2;
            let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
            let wide_bytes = self.ple_state_buf_len * row_bytes;

            // 2. Deterministic all-ranks-identical halo schedule + distinct send/recv arena buffers.
            let schedule = PleHaloSchedule::build(
                layout,
                self.tp,
                num_seqs,
                eager.h_cu_seqlens,
                eager.h_mid_ckpt_rel_offsets,
                eager.h_mid_ckpt_slots,
                pool3_cap,
            );
            let halo_runs = schedule.outgoing_runs_for_rank(layout, self.rank);
            let halo_send_bytes = schedule.rows_per_rank * row_bytes;
            let halo_all_bytes = self.tp * halo_send_bytes;
            let d_halo_send = self.arena.alloc(halo_send_bytes)?;
            let d_halo_all = self.arena.alloc(halo_all_bytes)?;
            self.runtime
                .memset_zero_async(d_halo_send.as_mut_ptr(), halo_send_bytes, &self.stream)?;

            // Single-pass cache when `SingleBatch` fits comfortably in `<= 2048` local rows
            // (zero recomputation of tail rows; `d_ple_key`/`d_ple_val` freed before AllGather).
            let use_single_pass_cache =
                layout.num_mbs() == 1 && owned_valid > 0 && owned_valid <= 2048;
            let mut cached_gated_ptr: *const c_void = std::ptr::null();
            let mut cached_conv_in_ptr: *const c_void = std::ptr::null();

            if use_single_pass_cache {
                let d_ple_gated = self.arena.alloc(owned_valid * row_bytes)?;
                let d_ple_conv_in = self.arena.alloc(owned_valid * row_bytes)?;
                cached_gated_ptr = d_ple_gated.as_ptr();
                cached_conv_in_ptr = d_ple_conv_in.as_ptr();

                let kv_mark = self.arena.checkpoint();
                let d_ple_key = self.arena.alloc(owned_valid * row_bytes)?;
                let d_ple_val = self.arena.alloc(owned_valid * QWEN4_HIDDEN_SIZE * 2)?;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    owned_valid,
                    QWEN4_HC_HIDDEN,
                    QWEN4_HIDDEN_SIZE,
                    d_ple_emb_loc_ptr,
                    kv_proj_ptr,
                    d_ple_key.as_mut_ptr(),
                )?;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    owned_valid,
                    QWEN4_HIDDEN_SIZE,
                    QWEN4_HIDDEN_SIZE,
                    d_ple_emb_loc_ptr,
                    val_w_ptr,
                    d_ple_val.as_mut_ptr(),
                )?;
                self.aot.ple_gate_fp16(
                    d_ple_key.as_ptr(),
                    d_ple_val.as_ptr(),
                    hc_loc_ptrs[0] as *const c_void,
                    norm_key_ptr,
                    norm_query_ptr,
                    norm_conv_ptr,
                    d_ple_gated.as_mut_ptr(),
                    d_ple_conv_in.as_mut_ptr(),
                    owned_valid as i64,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;
                self.arena.restore(kv_mark);

                for run in &halo_runs {
                    let src = (cached_conv_in_ptr as *const u8)
                        .add(run.local_row_start * row_bytes)
                        as *const c_void;
                    let dst = (d_halo_send.as_mut_ptr() as *mut u8)
                        .add(run.dst_slot * row_bytes) as *mut c_void;
                    self.runtime.memcpy_d2d_async(
                        dst,
                        src,
                        run.len * row_bytes,
                        &self.stream,
                    )?;
                }
            } else if !halo_runs.is_empty() && !d_ple_emb_loc_ptr.is_null() {
                // Pre-compute ONLY our outgoing halo rows (<= 9 rows/MB + interior seq ends)
                // directly into `d_halo_send` using tiny `< 4 MiB` scratch so streaming chunks
                // stay strictly `<= 104 MiB` peak transient arena!
                let max_run = halo_runs.iter().map(|r| r.len).max().unwrap_or(1);
                let pre_mark = self.arena.checkpoint();
                let d_k = self.arena.alloc(max_run * row_bytes)?;
                let d_v = self.arena.alloc(max_run * QWEN4_HIDDEN_SIZE * 2)?;
                let d_g = self.arena.alloc(max_run * row_bytes)?;
                for run in &halo_runs {
                    let sub_emb = (d_ple_emb_loc_ptr as *const u8)
                        .add((mb_ple_offs[run.mb_idx] + run.local_row_start) * QWEN4_HIDDEN_SIZE * 2)
                        as *const c_void;
                    let sub_hc = (hc_loc_ptrs[run.mb_idx] as *const u8)
                        .add(run.local_row_start * row_bytes)
                        as *const c_void;
                    let dst_ci = (d_halo_send.as_mut_ptr() as *mut u8)
                        .add(run.dst_slot * row_bytes) as *mut c_void;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        run.len,
                        QWEN4_HC_HIDDEN,
                        QWEN4_HIDDEN_SIZE,
                        sub_emb,
                        kv_proj_ptr,
                        d_k.as_mut_ptr(),
                    )?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        run.len,
                        QWEN4_HIDDEN_SIZE,
                        QWEN4_HIDDEN_SIZE,
                        sub_emb,
                        val_w_ptr,
                        d_v.as_mut_ptr(),
                    )?;
                    self.aot.ple_gate_fp16(
                        d_k.as_ptr(),
                        d_v.as_ptr(),
                        sub_hc,
                        norm_key_ptr,
                        norm_query_ptr,
                        norm_conv_ptr,
                        d_g.as_mut_ptr(),
                        dst_ci,
                        run.len as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                }
                self.arena.restore(pre_mark);
            }

            // 3. Single FIFO-serialized FP16 AllGather exchanging all 9-row halos across TP ranks.
            let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            tp_allgather_fp16_serialized(
                &self.runtime,
                &self.aot,
                &self.stream,
                self.rank,
                self.tp,
                d_halo_send.as_ptr(),
                d_halo_all.as_mut_ptr(),
                schedule.rows_per_rank * QWEN4_HC_HIDDEN,
                self.p2p_dma_mode.is_enabled_or_auto(),
                self.prefill_p2p.as_ref(),
                self.host_pinned_ar.as_ref(),
                self.p2p_buffers.as_ref(),
                self.nccl_comm.as_ref(),
            )?;
            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_ag,
                PROF_COMM_AR,
            )?;

            let d_local_st = self.arena.alloc(st9_bytes)?;
            let d_halo_all_ptr = d_halo_all.as_ptr();

            // Helper: reconstruct exact 9-row dilated conv history immediately preceding `target_g`
            // inside sequence `[seq_base..seq_end)`, stitching backward across `d_halo_all` (even
            // spanning multiple ranks when `T_local < 9`) and `initial_ple_conv_state[live_slot]`.
            let fill_window_into = |runtime: &CudaRuntime,
                                    stream: &CudaStream,
                                    dst_st9: *mut c_void,
                                    seq_base: usize,
                                    target_g: usize,
                                    live_slot: usize,
                                    prev: usize|
             -> Result<()> {
                let hist_in_step = target_g
                    .saturating_sub(seq_base)
                    .min(QWEN4_PLE_STATE_LEN);
                let hist_from_init = QWEN4_PLE_STATE_LEN - hist_in_step;
                if hist_from_init > 0 {
                    let old_src = (ple_st_ptr as *const u8)
                        .add(live_slot * wide_bytes + (prev + hist_in_step) * row_bytes)
                        as *const c_void;
                    runtime.memcpy_d2d_async(
                        dst_st9,
                        old_src,
                        hist_from_init * row_bytes,
                        stream,
                    )?;
                }
                if hist_in_step > 0 {
                    let win_start = target_g - hist_in_step;
                    let mut i = 0usize;
                    while i < hist_in_step {
                        let g0 = win_start + i;
                        let h_row0 = schedule.global_to_all_row(g0).ok_or_else(|| {
                            Sm75Error::Internal(format!(
                                "run_layer1_ple_sp4 missing halo row for global token {g0}"
                            ))
                        })?;
                        let mut run_len = 1usize;
                        while i + run_len < hist_in_step {
                            if schedule.global_to_all_row(g0 + run_len) == Some(h_row0 + run_len) {
                                run_len += 1;
                            } else {
                                break;
                            }
                        }
                        let src = (d_halo_all_ptr as *const u8).add(h_row0 * row_bytes)
                            as *const c_void;
                        let dst = (dst_st9 as *mut u8)
                            .add((hist_from_init + i) * row_bytes)
                            as *mut c_void;
                        runtime.memcpy_d2d_async(dst, src, run_len * row_bytes, stream)?;
                        i += run_len;
                    }
                }
                Ok(())
            };

            // 4. Execute `sm75_ple_dilated_conv_add_fp16` on local owned rows (never mutating
            //    `self.ple_conv_state` until step 6 so initial states stay clean for all seqs).
            if use_single_pass_cache {
                let sp = owned_spans[0];
                for s in 0..num_seqs {
                    let seq_base = eager.h_cu_seqlens[s] as usize;
                    let seq_end = eager.h_cu_seqlens[s + 1] as usize;
                    let ov_s = seq_base.max(sp.global_start);
                    let ov_e = seq_end.min(sp.global_end);
                    if ov_e <= ov_s {
                        continue;
                    }
                    let ov_len = ov_e - ov_s;
                    let local_off = ov_s - sp.global_start;
                    let live_slot = eager.h_state_indices[s] as usize;
                    let prev = eager.h_prev_accepted_slots[s] as usize;
                    fill_window_into(
                        &self.runtime,
                        &self.stream,
                        d_local_st.as_mut_ptr(),
                        seq_base,
                        ov_s,
                        live_slot,
                        prev,
                    )?;
                    let sub_ci = (cached_conv_in_ptr as *const u8).add(local_off * row_bytes)
                        as *const c_void;
                    let sub_g = (cached_gated_ptr as *const u8).add(local_off * row_bytes)
                        as *const c_void;
                    let sub_hc = (hc_loc_ptrs[0] as *mut u8).add(local_off * row_bytes)
                        as *mut c_void;
                    self.aot.ple_dilated_conv_add_fp16(
                        sub_ci,
                        conv1d_ptr,
                        d_local_st.as_mut_ptr(),
                        sub_g,
                        sub_hc,
                        std::ptr::null(),
                        std::ptr::null(),
                        ov_len as i32,
                        1,
                        QWEN4_HC_HIDDEN as i32,
                        QWEN4_PLE_CONV_KERNEL as i32,
                        QWEN4_PLE_CONV_DILATION as i32,
                        1,
                        self.stream.raw(),
                    )?;
                }
            } else if owned_valid > 0 && !d_ple_emb_loc_ptr.is_null() {
                let chunk_cap = owned_spans
                    .iter()
                    .map(|sp| sp.valid_len())
                    .max()
                    .unwrap_or(0)
                    .min(2048);
                if chunk_cap > 0 {
                    let st_mark = self.arena.checkpoint();
                    let d_ple_key = self.arena.alloc(chunk_cap * row_bytes)?;
                    let d_ple_val = self.arena.alloc(chunk_cap * QWEN4_HIDDEN_SIZE * 2)?;
                    let d_ple_gated = self.arena.alloc(chunk_cap * row_bytes)?;
                    let d_ple_conv_in = self.arena.alloc(chunk_cap * row_bytes)?;

                    for m in 0..layout.num_mbs() {
                        let sp = owned_spans[m];
                        if sp.valid_len() == 0 {
                            continue;
                        }
                        for s in 0..num_seqs {
                            let seq_base = eager.h_cu_seqlens[s] as usize;
                            let seq_end = eager.h_cu_seqlens[s + 1] as usize;
                            let ov_s = seq_base.max(sp.global_start);
                            let ov_e = seq_end.min(sp.global_end);
                            if ov_e <= ov_s {
                                continue;
                            }
                            let live_slot = eager.h_state_indices[s] as usize;
                            let prev = eager.h_prev_accepted_slots[s] as usize;
                            fill_window_into(
                                &self.runtime,
                                &self.stream,
                                d_local_st.as_mut_ptr(),
                                seq_base,
                                ov_s,
                                live_slot,
                                prev,
                            )?;
                            let mut cur = ov_s;
                            while cur < ov_e {
                                let sub_len = (ov_e - cur).min(chunk_cap);
                                let local_off = cur - sp.global_start;
                                let sub_emb = (d_ple_emb_loc_ptr as *const u8)
                                    .add((mb_ple_offs[m] + local_off) * QWEN4_HIDDEN_SIZE * 2)
                                    as *const c_void;
                                let sub_hc = (hc_loc_ptrs[m] as *mut u8)
                                    .add(local_off * row_bytes)
                                    as *mut c_void;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    sub_len,
                                    QWEN4_HC_HIDDEN,
                                    QWEN4_HIDDEN_SIZE,
                                    sub_emb,
                                    kv_proj_ptr,
                                    d_ple_key.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    sub_len,
                                    QWEN4_HIDDEN_SIZE,
                                    QWEN4_HIDDEN_SIZE,
                                    sub_emb,
                                    val_w_ptr,
                                    d_ple_val.as_mut_ptr(),
                                )?;
                                self.aot.ple_gate_fp16(
                                    d_ple_key.as_ptr(),
                                    d_ple_val.as_ptr(),
                                    sub_hc as *const c_void,
                                    norm_key_ptr,
                                    norm_query_ptr,
                                    norm_conv_ptr,
                                    d_ple_gated.as_mut_ptr(),
                                    d_ple_conv_in.as_mut_ptr(),
                                    sub_len as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    QWEN4_HC_COUNT as i32,
                                    QWEN4_RMS_EPS,
                                    self.stream.raw(),
                                )?;
                                self.aot.ple_dilated_conv_add_fp16(
                                    d_ple_conv_in.as_ptr(),
                                    conv1d_ptr,
                                    d_local_st.as_mut_ptr(),
                                    d_ple_gated.as_ptr(),
                                    sub_hc,
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    sub_len as i32,
                                    1,
                                    QWEN4_HC_HIDDEN as i32,
                                    QWEN4_PLE_CONV_KERNEL as i32,
                                    QWEN4_PLE_CONV_DILATION as i32,
                                    1,
                                    self.stream.raw(),
                                )?;
                                cur += sub_len;
                            }
                        }
                    }
                    self.arena.restore(st_mark);
                }
            }

            // 5. Commit bit-identical Pool3 mid-chunk PLE checkpoints on EVERY TP rank BEFORE
            //    updating `self.ple_conv_state` (so `rel < 9` reads untouched initial state).
            if let Some(ple_ckpt_ptr) = ple_ckpt_ptr_opt {
                for s in 0..num_seqs {
                    let rel = eager.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                    let cslot = eager.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                    if rel > 0 && cslot >= 0 && (cslot as usize) < pool3_cap {
                        let seq_base = eager.h_cu_seqlens[s] as usize;
                        let seq_end = eager.h_cu_seqlens[s + 1] as usize;
                        let target_g = (seq_base + (rel as usize)).min(seq_end);
                        let live_slot = eager.h_state_indices[s] as usize;
                        let prev = eager.h_prev_accepted_slots[s] as usize;
                        let dst_ckpt = (ple_ckpt_ptr as *mut u8)
                            .add((cslot as usize) * st9_bytes)
                            as *mut c_void;
                        fill_window_into(
                            &self.runtime,
                            &self.stream,
                            dst_ckpt,
                            seq_base,
                            target_g,
                            live_slot,
                            prev,
                        )?;
                    }
                }
            }

            // 6. Commit bit-identical final `ple_conv_state[live_slot]` on EVERY TP rank
            //    (staging through `d_local_st` avoids overlapping D2D memcpy when `seq_len < 9`).
            for s in 0..num_seqs {
                let seq_base = eager.h_cu_seqlens[s] as usize;
                let seq_end = eager.h_cu_seqlens[s + 1] as usize;
                if seq_end <= seq_base {
                    continue;
                }
                let live_slot = eager.h_state_indices[s] as usize;
                let prev = eager.h_prev_accepted_slots[s] as usize;
                fill_window_into(
                    &self.runtime,
                    &self.stream,
                    d_local_st.as_mut_ptr(),
                    seq_base,
                    seq_end,
                    live_slot,
                    prev,
                )?;
                let dst = (ple_st_ptr as *mut u8).add(live_slot * wide_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(dst, d_local_st.as_ptr(), st9_bytes, &self.stream)?;
            }

            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_ple,
                PROF_EMBED_PLE,
            )?;

            if dump_on && self.rank == 0 {
                for m in (0..layout.num_mbs()).rev() {
                    let vlen = owned_spans[m].valid_len();
                    if vlen > 0 {
                        self.dump_hidden_stats(
                            "layer1_post_ple",
                            hc_loc_ptrs[m] as *const c_void,
                            vlen - 1,
                            QWEN4_HC_HIDDEN,
                            layout.total_tokens(),
                        )?;
                        break;
                    }
                }
            }
            Ok(())
        })();
        self.arena.restore(ple_mark);
        res
    }
}

#[cfg(test)]
mod sp4_ple_tests {
    use super::*;

    #[test]
    fn sp4_shard_layout_single_and_three_mb_exact_partition() {
        // SingleBatch with T_local < 9 and empty tail rank (5 tokens on TP4 -> t_local = 2)
        let sb = Sp4ShardLayout::SingleBatch {
            total_tokens: 5,
            t_local: 2,
        };
        assert_eq!(sb.span_for(0, 0).valid_len(), 2);
        assert_eq!(sb.span_for(0, 1).valid_len(), 2);
        assert_eq!(sb.span_for(0, 2).valid_len(), 1);
        assert_eq!(sb.span_for(0, 3).valid_len(), 0);
        for g in 0..5 {
            let (m, r, loc) = sb.owner_of_token(g, 4).unwrap();
            let sp = sb.span_for(m, r);
            assert_eq!(sp.global_start + loc, g);
            assert!(loc < sp.valid_len());
        }
        assert!(sb.owner_of_token(5, 4).is_none());

        // ThreeMb with unaligned MB2 tail (4096 + 4096 + 4095 = 12287 on TP4)
        let tm = Sp4ShardLayout::ThreeMb {
            total_tokens: 12_287,
            mb_starts: [0, 4096, 8192],
            mb_lens: [4096, 4096, 4095],
            mb_t_locs: [1024, 1024, 1024],
        };
        assert_eq!(tm.span_for(2, 3).valid_len(), 1023);
        let total_owned: usize = (0..4).map(|r| tm.owned_valid_tokens(r)).sum();
        assert_eq!(total_owned, 12_287);
        assert_eq!(tm.owner_of_token(4095, 4), Some((0, 3, 1023)));
        assert_eq!(tm.owner_of_token(4096, 4), Some((1, 0, 0)));
        assert_eq!(tm.owner_of_token(12_286, 4), Some((2, 3, 1022)));
        assert_eq!(tm.owner_of_token(12_287, 4), None);
    }

    #[test]
    fn ple_halo_schedule_covers_short_shards_multi_seq_and_mid_ckpt() {
        // 1. Short T_local < 9 single-seq: every token is in shard tails, zero extra rows!
        let sb_short = Sp4ShardLayout::SingleBatch {
            total_tokens: 12,
            t_local: 3,
        };
        let sch1 = PleHaloSchedule::build(&sb_short, 4, 1, &[0, 12], &[-1], &[-1], 16);
        assert_eq!(sch1.rows_per_rank, QWEN4_PLE_STATE_LEN);
        for g in 0..12 {
            assert!(sch1.global_to_all_row(g).is_some());
        }

        // 2. ThreeMb multi-seq with interior sequence end (seq0 ends at 500 inside rank 0 MB0)
        //    + active Pool3 mid-chunk checkpoint at global 2048 inside rank 2 MB0.
        let tm = Sp4ShardLayout::ThreeMb {
            total_tokens: 12_288,
            mb_starts: [0, 4096, 8192],
            mb_lens: [4096, 4096, 4096],
            mb_t_locs: [1024, 1024, 1024],
        };
        let sch2 = PleHaloSchedule::build(
            &tm,
            4,
            2,
            &[0, 500, 12_288],
            &[-1, 1548], // seq1 base 500 + 1548 = 2048 (tail of rank 1 MB0 -> already in tail!)
            &[-1, 3],
            16,
        );
        // Only seq0 interior end [491..500) needed extra packing (9 rows on rank 0).
        assert_eq!(sch2.rows_per_rank, 3 * QWEN4_PLE_STATE_LEN + QWEN4_PLE_STATE_LEN);
        for g in 491..500 {
            assert!(sch2.global_to_all_row(g).is_some());
        }
        for g in 2039..2048 {
            assert!(sch2.global_to_all_row(g).is_some());
        }
        // Rank 0 MB1 boundary needs [4087..4096) from Rank 3 MB0 tail.
        for g in 4087..4096 {
            assert!(sch2.global_to_all_row(g).is_some());
        }
        let runs_r0 = sch2.outgoing_runs_for_rank(&tm, 0);
        // 3 MB tails + 1 merged 9-row extra run for [491..500)
        assert_eq!(runs_r0.len(), 4);
        assert_eq!(runs_r0[3].len, QWEN4_PLE_STATE_LEN);
    }
}
