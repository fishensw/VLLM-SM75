//! Weight load planning (`WeightLoadPlan`) and pinned double-buffered H2D streaming loader
//! with parallel positional `pread` and Cgroup-aware trailing `POSIX_FADV_DONTNEED`.

use crate::pack::Sm75PackReader;
use crate::quant_int8::{
    quantize_raw_with_sqnr_gate, Int8ConversionAudit, QuantConversionOutcome,
};
use crate::real_weights::RealCheckpointInspector;
use crate::recipe::{LayerPrecision, ModeloptMixedRecipe};
use crate::safetensors::{SafeDType, SafetensorsRepo};
use crate::sha256::Sha256;
use rayon::prelude::*;
use sm75_core::{ParallelTopology, Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, PinnedRing};
use std::collections::HashMap;
use std::sync::Arc;

/// Minimum buffer size before splitting a single `pread` across multiple Rayon workers.
const PARALLEL_PREAD_THRESHOLD_BYTES: usize = 256 * 1024;
/// Minimum per-worker chunk size for parallel positional reads (`1 MiB`).
const PARALLEL_PREAD_MIN_CHUNK_BYTES: usize = 1024 * 1024;
/// Maximum inter-entry padding gap tolerated when coalescing consecutive `.sm75pack` entries
/// into one contiguous `pread_parallel` + `PinnedRing` slot batch (`64 KiB`).
const COALESCE_MAX_GAP_BYTES: u64 = 64 * 1024;
/// Default number of pinned host staging ring slots for `.sm75pack` warm hydration (`4`).
pub const DEFAULT_PACK_RING_SLOTS: usize = 4;
/// Default size of each pinned host staging ring slot (`16 MiB`; total `64 MiB` across 4 slots).
pub const DEFAULT_PACK_RING_SLOT_BYTES: usize = 16 * 1024 * 1024;
/// Drop trailing page-cache pages in `>= 16 MiB` increments during sequential streaming.
const DONTNEED_TRAIL_BATCH_BYTES: u64 = 16 * 1024 * 1024;

/// Allocate the default 4-slot (`4 × 16 MiB`) `PinnedRing` for warm `.sm75pack` hydration
/// (gracefully falling back to 2 slots on constrained hosts).
pub fn default_pack_pinned_ring(runtime: &Arc<CudaRuntime>) -> Result<PinnedRing> {
    match PinnedRing::new(runtime, DEFAULT_PACK_RING_SLOTS, DEFAULT_PACK_RING_SLOT_BYTES) {
        Ok(ring) => Ok(ring),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "4-slot 16 MiB PinnedRing allocation failed; falling back to 2-slot 16 MiB PinnedRing"
            );
            PinnedRing::double_buffered(runtime, DEFAULT_PACK_RING_SLOT_BYTES)
        }
    }
}
/// Fallback threshold (`1 GiB`) to drop page cache when cgroup limit is unlimited/unreadable,
/// protecting the `19.1 GiB` resident PLE table in host RAM.
const DONTNEED_UNLIMITED_THRESHOLD_BYTES: u64 = 1024 * 1024 * 1024;
/// Minimum host `MemAvailable` floor (`16 GiB`) below which `POSIX_FADV_DONTNEED` is advised
/// to protect resident PLE/model RAM; above `16 GiB`, keeping OS page cache warm slashes warm restarts.
pub const DONTNEED_MEM_AVAILABLE_FLOOR_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const PAGE_BYTES_U64: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorPlacement {
    GpuReplicated,
    GpuColumnParallel,
    GpuRowParallel,
    GpuExpertShard { expert_id: u32 },
    HostSharedPinned,
    SkipOtherRank,
}

#[derive(Debug, Clone)]
pub struct WeightLoadItem {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub byte_len: usize,
    pub precision: LayerPrecision,
    pub placement: TensorPlacement,
    pub needs_humming_repack: bool,
}

#[derive(Debug, Clone)]
pub struct WeightLoadPlan {
    pub rank: u32,
    pub topology: ParallelTopology,
    pub items: Vec<WeightLoadItem>,
    pub total_gpu_bytes: u64,
    pub total_host_pinned_bytes: u64,
    pub skipped_tensor_count: usize,
    pub fingerprint_sha256: [u8; 32],
}

impl WeightLoadPlan {
    /// Build a deterministic per-rank `WeightLoadPlan` from `SafetensorsRepo`,
    /// `ModeloptMixedRecipe`, and `ParallelTopology`.
    pub fn build(
        repo: &SafetensorsRepo,
        recipe: &ModeloptMixedRecipe,
        topology: ParallelTopology,
        rank: u32,
    ) -> Self {
        let ep_size = topology.ep.max(1);
        let ep_rank = rank % ep_size;
        let names = repo.tensor_names_sorted();
        let num_local_experts = compute_num_local_experts(
            names.iter().map(String::as_str),
            ep_size,
        );
        let mut items = Vec::with_capacity(names.len());
        let mut total_gpu_bytes = 0u64;
        let mut total_host_pinned_bytes = 0u64;
        let mut skipped_tensor_count = 0usize;

        for name in names {
            let Some(meta) = repo.tensor_meta(&name) else {
                continue;
            };
            let precision = recipe.precision_for_tensor(&name);
            let needs_humming_repack = recipe.needs_humming_repack(&name, meta.dtype);
            let placement = classify_placement(&name, ep_rank, ep_size, num_local_experts);
            let byte_len = meta.byte_len();

            match placement {
                TensorPlacement::HostSharedPinned => {
                    total_host_pinned_bytes += byte_len as u64;
                }
                TensorPlacement::SkipOtherRank => {
                    skipped_tensor_count += 1;
                }
                TensorPlacement::GpuReplicated
                | TensorPlacement::GpuColumnParallel
                | TensorPlacement::GpuRowParallel
                | TensorPlacement::GpuExpertShard { .. } => {
                    total_gpu_bytes += byte_len as u64;
                }
            }

            items.push(WeightLoadItem {
                name,
                dtype: meta.dtype,
                shape: meta.shape.clone(),
                byte_len,
                precision,
                placement,
                needs_humming_repack,
            });
        }

        let mut fp = Sha256::new();
        fp.update(b"SM75_WEIGHT_PLAN_V1");
        fp.update(&repo.header_fingerprint_sha256());
        fp.update(&recipe.canonical_bytes());
        fp.update(&topology.tp.to_le_bytes());
        fp.update(&topology.ep.to_le_bytes());
        let fingerprint_sha256 = fp.finalize();

        Self {
            rank,
            topology,
            items,
            total_gpu_bytes,
            total_host_pinned_bytes,
            skipped_tensor_count,
            fingerprint_sha256,
        }
    }

    pub fn gpu_items(&self) -> impl Iterator<Item = &WeightLoadItem> {
        self.items.iter().filter(|i| {
            !matches!(
                i.placement,
                TensorPlacement::HostSharedPinned | TensorPlacement::SkipOtherRank
            )
        })
    }

    pub fn host_pinned_items(&self) -> impl Iterator<Item = &WeightLoadItem> {
        self.items
            .iter()
            .filter(|i| i.placement == TensorPlacement::HostSharedPinned)
    }

    /// Build a deterministic per-rank `WeightLoadPlan` lazily from a `RealCheckpointInspector`
    /// without eagerly mmapping unused shards.
    pub fn build_from_inspector(
        inspector: &RealCheckpointInspector,
        recipe: &ModeloptMixedRecipe,
        topology: ParallelTopology,
        rank: u32,
    ) -> Result<Self> {
        let ep_size = topology.ep.max(1);
        let ep_rank = rank % ep_size;
        let mut names: Vec<String> = inspector.tensor_names().map(str::to_string).collect();
        names.sort();
        let num_local_experts = compute_num_local_experts(
            names.iter().map(String::as_str),
            ep_size,
        );
        let _ = inspector.prefetch_shards_for_tensors(&names)?;

        let mut items = Vec::with_capacity(names.len());
        let mut total_gpu_bytes = 0u64;
        let mut total_host_pinned_bytes = 0u64;
        let mut skipped_tensor_count = 0usize;
        let mut fp = Sha256::new();
        fp.update(b"SM75_WEIGHT_PLAN_INSPECTOR_V1");

        for name in names {
            let Some(meta) = inspector.tensor_meta(&name) else {
                continue;
            };
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            let has_scale_inv = inspector.has_tensor(&format!("{stem}.weight_scale_inv"));
            let has_scale_2 = inspector.has_tensor(&format!("{stem}.weight_scale_2"));
            let precision =
                recipe.precision_for_tensor_with_meta(&name, meta.dtype, has_scale_inv, has_scale_2);
            let needs_humming_repack = name.ends_with(".weight")
                && matches!(
                    (precision, meta.dtype),
                    (LayerPrecision::Nvfp4, SafeDType::U8 | SafeDType::I32 | SafeDType::U32)
                        | (LayerPrecision::Fp8, SafeDType::F8E4M3 | SafeDType::U8)
                );
            let placement = classify_placement(&name, ep_rank, ep_size, num_local_experts);
            let byte_len = meta.byte_len();

            fp.update(&(name.len() as u64).to_le_bytes());
            fp.update(name.as_bytes());
            fp.update(meta.dtype.as_tag().as_bytes());
            fp.update(&(byte_len as u64).to_le_bytes());

            match placement {
                TensorPlacement::HostSharedPinned => {
                    total_host_pinned_bytes += byte_len as u64;
                }
                TensorPlacement::SkipOtherRank => {
                    skipped_tensor_count += 1;
                }
                TensorPlacement::GpuReplicated
                | TensorPlacement::GpuColumnParallel
                | TensorPlacement::GpuRowParallel
                | TensorPlacement::GpuExpertShard { .. } => {
                    total_gpu_bytes += byte_len as u64;
                }
            }

            items.push(WeightLoadItem {
                name,
                dtype: meta.dtype,
                shape: meta.shape,
                byte_len,
                precision,
                placement,
                needs_humming_repack,
            });
        }

        fp.update(&recipe.canonical_bytes());
        fp.update(&topology.tp.to_le_bytes());
        fp.update(&topology.ep.to_le_bytes());

        Ok(Self {
            rank,
            topology,
            items,
            total_gpu_bytes,
            total_host_pinned_bytes,
            skipped_tensor_count,
            fingerprint_sha256: fp.finalize(),
        })
    }

    pub fn expert_items(&self) -> impl Iterator<Item = &WeightLoadItem> {
        self.items
            .iter()
            .filter(|i| matches!(i.placement, TensorPlacement::GpuExpertShard { .. }))
    }

    pub fn fp8_items(&self) -> impl Iterator<Item = &WeightLoadItem> {
        self.items.iter().filter(|i| {
            i.precision == LayerPrecision::Fp8
                && !matches!(
                    i.placement,
                    TensorPlacement::HostSharedPinned | TensorPlacement::SkipOtherRank
                )
        })
    }

    pub fn nvfp4_items(&self) -> impl Iterator<Item = &WeightLoadItem> {
        self.items.iter().filter(|i| {
            i.precision == LayerPrecision::Nvfp4
                && !matches!(
                    i.placement,
                    TensorPlacement::HostSharedPinned | TensorPlacement::SkipOtherRank
                )
        })
    }

    pub fn summary(&self) -> WeightPlanSummary {
        let mut s = WeightPlanSummary {
            total_gpu_bytes: self.total_gpu_bytes,
            total_host_pinned_bytes: self.total_host_pinned_bytes,
            skipped_tensor_count: self.skipped_tensor_count,
            ..Default::default()
        };
        for item in &self.items {
            match item.placement {
                TensorPlacement::HostSharedPinned => {
                    s.host_pinned_count += 1;
                    continue;
                }
                TensorPlacement::SkipOtherRank => continue,
                TensorPlacement::GpuExpertShard { .. } => {
                    s.gpu_tensor_count += 1;
                    s.expert_shard_count += 1;
                }
                TensorPlacement::GpuReplicated
                | TensorPlacement::GpuColumnParallel
                | TensorPlacement::GpuRowParallel => {
                    s.gpu_tensor_count += 1;
                }
            }
            match item.precision {
                LayerPrecision::Fp8 => s.fp8_tensor_count += 1,
                LayerPrecision::Nvfp4 => s.nvfp4_tensor_count += 1,
                LayerPrecision::Fp16 | LayerPrecision::Bf16 => s.fp16_or_bf16_count += 1,
                LayerPrecision::Fp32 => s.fp32_count += 1,
            }
        }
        s
    }
}

/// Compact per-rank summary of tensor counts and precision buckets in a `WeightLoadPlan`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct WeightPlanSummary {
    pub gpu_tensor_count: usize,
    pub host_pinned_count: usize,
    pub expert_shard_count: usize,
    pub fp8_tensor_count: usize,
    pub nvfp4_tensor_count: usize,
    pub fp16_or_bf16_count: usize,
    pub fp32_count: usize,
    pub total_gpu_bytes: u64,
    pub total_host_pinned_bytes: u64,
    pub skipped_tensor_count: usize,
}

fn compute_num_local_experts<'a>(
    names: impl IntoIterator<Item = &'a str>,
    ep_size: u32,
) -> u32 {
    let ep = ep_size.max(1);
    let total_experts = names
        .into_iter()
        .filter_map(parse_expert_id)
        .max()
        .map_or(0u32, |m| m.saturating_add(1));
    total_experts.div_ceil(ep).max(1)
}

fn classify_placement(
    name: &str,
    ep_rank: u32,
    ep_size: u32,
    num_local_experts: u32,
) -> TensorPlacement {
    let lower = name.to_ascii_lowercase();
    if lower.contains("engram")
        || lower.contains("ple_embed")
        || lower.contains("per_layer_embed")
        || lower.contains("ngram_embedding")
    {
        return TensorPlacement::HostSharedPinned;
    }

    if let Some(expert_id) = parse_expert_id(name) {
        if ep_size > 1 {
            // P1-04: contiguous EP assignment `[ep_rank * num_local_experts .. (ep_rank + 1) * num_local_experts)`
            // matching `qwen4_full.rs` and `spec_mtp.rs`.
            let local_n = num_local_experts.max(1);
            let start = ep_rank.saturating_mul(local_n);
            let end = start.saturating_add(local_n);
            if expert_id < start || expert_id >= end {
                return TensorPlacement::SkipOtherRank;
            }
        }
        return TensorPlacement::GpuExpertShard { expert_id };
    }

    if lower.contains("q_proj")
        || lower.contains("k_proj")
        || lower.contains("v_proj")
        || lower.contains("qkv_proj")
        || lower.contains("gate_proj")
        || lower.contains("up_proj")
        || lower.contains("gate_up_proj")
        || lower.contains("in_proj")
    {
        return TensorPlacement::GpuColumnParallel;
    }

    if lower.contains("o_proj") || lower.contains("down_proj") || lower.contains("out_proj") {
        return TensorPlacement::GpuRowParallel;
    }

    TensorPlacement::GpuReplicated
}

fn parse_expert_id(name: &str) -> Option<u32> {
    let idx = name.find(".experts.")?;
    let rest = &name[idx + ".experts.".len()..];
    let digits_end = rest.find('.').unwrap_or(rest.len());
    rest[..digits_end].parse::<u32>().ok()
}

/// Cgroup memory usage/limit snapshot used for tail `POSIX_FADV_DONTNEED` decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CgroupMemorySnapshot {
    pub current_bytes: u64,
    pub max_bytes: Option<u64>,
    pub source: &'static str,
}

/// Parse `SM75_PACK_KEEP_PAGECACHE` (`1|true|yes|on` disables trailing `DONTNEED`).
pub fn should_keep_pagecache_from_env() -> bool {
    std::env::var("SM75_PACK_KEEP_PAGECACHE")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Parse explicit force-drop override (`SM75_FORCE_DROP_PAGECACHE` or `SM75_PACK_DROP_PAGECACHE`).
pub fn should_force_drop_pagecache_from_env() -> bool {
    for key in ["SM75_FORCE_DROP_PAGECACHE", "SM75_PACK_DROP_PAGECACHE"] {
        if let Ok(v) = std::env::var(key) {
            if matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ) {
                return true;
            }
        }
    }
    false
}

/// Read Linux `/proc/meminfo` `MemAvailable` (falling back to `MemFree + Cached` when absent).
/// Returns `None` on non-Linux hosts or if `/proc/meminfo` is unavailable.
pub fn read_host_mem_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        let mut saw_any = false;
        for line in txt.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            match key {
                "MemAvailable:" => {
                    avail_kb = Some(val);
                    saw_any = true;
                }
                "MemFree:" => {
                    free_kb = val;
                    saw_any = true;
                }
                "Cached:" => {
                    cached_kb = val;
                    saw_any = true;
                }
                _ => {}
            }
        }
        if !saw_any {
            return None;
        }
        Some(avail_kb.unwrap_or_else(|| free_kb.saturating_add(cached_kb)).saturating_mul(1024))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Pure RAM-pressure-gated page-cache eviction policy:
/// - Never drops when `bytes_to_stream == 0` or `keep_pagecache == true`.
/// - Always drops when `force_drop == true` (explicit env override).
/// - Otherwise computes effective available RAM (`min(host_mem_available, cgroup_headroom)`)
///   and ONLY advises `POSIX_FADV_DONTNEED` when effective available RAM is `< 16 GiB`.
/// - Safely returns `false` if available memory cannot be determined.
pub fn mem_pressure_should_drop_pagecache(
    bytes_to_stream: u64,
    host_mem_available: Option<u64>,
    cgroup_snap: Option<&CgroupMemorySnapshot>,
    force_drop: bool,
    keep_pagecache: bool,
) -> bool {
    if bytes_to_stream == 0 || keep_pagecache {
        return false;
    }
    if force_drop {
        return true;
    }
    let cgroup_headroom = cgroup_snap
        .and_then(|s| s.max_bytes.filter(|&m| m > 0).map(|m| m.saturating_sub(s.current_bytes)));
    let effective_avail = match (host_mem_available, cgroup_headroom) {
        (Some(h), Some(c)) => Some(h.min(c)),
        (Some(h), None) => Some(h),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    match effective_avail {
        Some(avail) => avail < DONTNEED_MEM_AVAILABLE_FLOOR_BYTES,
        None => false,
    }
}

/// Read container memory usage and limit from cgroup v2 or cgroup v1 (Linux).
pub fn read_cgroup_memory_snapshot() -> Option<CgroupMemorySnapshot> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(cur_raw) = std::fs::read_to_string("/sys/fs/cgroup/memory.current") {
            if let Ok(current_bytes) = cur_raw.trim().parse::<u64>() {
                let max_bytes = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
                    .ok()
                    .and_then(|s| {
                        let t = s.trim();
                        if t == "max" {
                            None
                        } else {
                            t.parse::<u64>().ok()
                        }
                    });
                return Some(CgroupMemorySnapshot {
                    current_bytes,
                    max_bytes,
                    source: "cgroup_v2",
                });
            }
        }
        if let Ok(cur_raw) =
            std::fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        {
            if let Ok(current_bytes) = cur_raw.trim().parse::<u64>() {
                let max_bytes =
                    std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                        .ok()
                        .and_then(|s| {
                            let v = s.trim().parse::<u64>().ok()?;
                            // Linux cgroup v1 reports ~2^63 when unlimited.
                            if v >= (1u64 << 60) {
                                None
                            } else {
                                Some(v)
                            }
                        });
                return Some(CgroupMemorySnapshot {
                    current_bytes,
                    max_bytes,
                    source: "cgroup_v1",
                });
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Decide whether trailing `POSIX_FADV_DONTNEED` should run to protect resident PLE RAM.
pub fn cgroup_should_drop_pagecache(
    snapshot: Option<&CgroupMemorySnapshot>,
    bytes_to_stream: u64,
) -> bool {
    if bytes_to_stream == 0 {
        return false;
    }
    if let Some(snap) = snapshot {
        if let Some(max) = snap.max_bytes {
            if max > 0 {
                let current_high = snap.current_bytes >= max.saturating_mul(65) / 100;
                let stream_large = bytes_to_stream >= max / 4;
                let projected_high = snap.current_bytes.saturating_add(bytes_to_stream)
                    >= max.saturating_mul(75) / 100;
                return current_high || stream_large || projected_high;
            }
        }
    }
    bytes_to_stream >= DONTNEED_UNLIMITED_THRESHOLD_BYTES
}

/// Evaluate the full RAM-pressure-gated page-cache drop policy combining
/// `SM75_PACK_KEEP_PAGECACHE`, explicit force-drop env overrides, Linux `/proc/meminfo`
/// `MemAvailable`, and cgroup memory headroom (`< 16 GiB` floor).
pub fn is_pagecache_drop_recommended(bytes_to_stream: u64, keep_pagecache: bool) -> bool {
    if bytes_to_stream == 0 || keep_pagecache {
        return false;
    }
    let force_drop = should_force_drop_pagecache_from_env();
    let host_avail = read_host_mem_available_bytes();
    let snapshot = read_cgroup_memory_snapshot();
    mem_pressure_should_drop_pagecache(
        bytes_to_stream,
        host_avail,
        snapshot.as_ref(),
        force_drop,
        keep_pagecache,
    )
}

/// Default worker count for parallel positional `pread` (honors `SM75_PACK_READ_THREADS`).
pub fn default_pread_threads() -> usize {
    if let Ok(raw) = std::env::var("SM75_PACK_READ_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(32);
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
}

/// Fill `dst` from `pack` starting at `file_offset` using parallel positional `pread`
/// (`FileExt::read_at` on Unix, lock-guarded `seek_read` on Windows) for large buffers.
pub fn pread_parallel(
    pack: &Sm75PackReader,
    file_offset: u64,
    dst: &mut [u8],
    num_threads: usize,
) -> Result<()> {
    let threads = num_threads.max(1);
    if dst.is_empty() {
        return Ok(());
    }
    if threads == 1 || dst.len() <= PARALLEL_PREAD_THRESHOLD_BYTES {
        return pack.read_range_at(file_offset, dst);
    }
    let chunk_size = dst
        .len()
        .div_ceil(threads)
        .max(PARALLEL_PREAD_MIN_CHUNK_BYTES);
    if chunk_size >= dst.len() {
        return pack.read_range_at(file_offset, dst);
    }
    dst.par_chunks_mut(chunk_size)
        .enumerate()
        .try_for_each(|(chunk_idx, chunk)| {
            let rel = (chunk_idx as u64)
                .checked_mul(chunk_size as u64)
                .ok_or_else(|| Sm75Error::Loader("parallel pread chunk offset overflow".to_string()))?;
            let off = file_offset
                .checked_add(rel)
                .ok_or_else(|| Sm75Error::Loader("parallel pread file offset overflow".to_string()))?;
            pack.read_range_at(off, chunk)
        })
}

#[derive(Debug)]
pub struct LoadedGpuTensor {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub precision: LayerPrecision,
    pub repacked_for_sm75: bool,
    pub buffer: DeviceBuffer,
}

#[derive(Debug, Default, Clone)]
pub struct StreamLoadStats {
    pub tensors_loaded: usize,
    pub bytes_transferred: u64,
    pub dma_chunks: u64,
    pub used_pack_cache: bool,
    pub pagecache_dropped_bytes: u64,
    pub pread_threads: usize,
}

/// Pinned double-buffered DMA streaming weight loader (supports both raw Safetensors and `.sm75pack`).
pub struct StreamingWeightLoader;

impl StreamingWeightLoader {
    /// Stream all GPU-resident weights in `plan` from `repo` into GPU `DeviceBuffer`s
    /// using double-buffered `PinnedRing` async H2D transfers.
    pub fn stream_from_repo(
        repo: &SafetensorsRepo,
        plan: &WeightLoadPlan,
        runtime: &Arc<CudaRuntime>,
        pinned_ring: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<(HashMap<String, LoadedGpuTensor>, StreamLoadStats)> {
        let mut loaded = HashMap::new();
        let mut stats = StreamLoadStats {
            used_pack_cache: false,
            pread_threads: 1,
            ..Default::default()
        };

        for item in plan.gpu_items() {
            let view = repo.tensor_view(&item.name)?;
            let mut dst = runtime.alloc_device(view.as_bytes().len())?;
            let chunks = stream_bytes_via_ring(
                runtime,
                pinned_ring,
                stream,
                dst.as_mut_ptr(),
                view.as_bytes(),
            )?;
            stats.tensors_loaded += 1;
            stats.bytes_transferred += view.as_bytes().len() as u64;
            stats.dma_chunks += chunks;
            loaded.insert(
                item.name.clone(),
                LoadedGpuTensor {
                    name: item.name.clone(),
                    dtype: item.dtype,
                    shape: item.shape.clone(),
                    precision: item.precision,
                    repacked_for_sm75: false,
                    buffer: dst,
                },
            );
        }
        pinned_ring.wait_all()?;
        stream.synchronize()?;
        Ok((loaded, stats))
    }

    /// Fast-path `<10 s` warm-restart stream directly from a validated `.sm75pack` v2 cache
    /// using `POSIX_FADV_SEQUENTIAL`, parallel positional `pread` directly into `PinnedRing`
    /// slots, and Cgroup-aware trailing `POSIX_FADV_DONTNEED`.
    pub fn stream_from_pack(
        pack: &Sm75PackReader,
        runtime: &Arc<CudaRuntime>,
        pinned_ring: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<(HashMap<String, LoadedGpuTensor>, StreamLoadStats)> {
        Self::stream_from_pack_with_options(
            pack,
            runtime,
            pinned_ring,
            stream,
            default_pread_threads(),
            should_keep_pagecache_from_env(),
        )
    }

    /// Explicit-options variant of `stream_from_pack` (avoids process-global env mutation).
    pub fn stream_from_pack_with_options(
        pack: &Sm75PackReader,
        runtime: &Arc<CudaRuntime>,
        pinned_ring: &mut PinnedRing,
        stream: &CudaStream,
        pread_threads: usize,
        keep_pagecache: bool,
    ) -> Result<(HashMap<String, LoadedGpuTensor>, StreamLoadStats)> {
        let threads = pread_threads.max(1);
        let drop_pagecache =
            is_pagecache_drop_recommended(pack.header().payload_len, keep_pagecache);
        pack.advise_sequential();

        let mut loaded = HashMap::with_capacity(pack.entries().len());
        let mut stats = StreamLoadStats {
            used_pack_cache: true,
            pread_threads: threads,
            ..Default::default()
        };

        let mut tail_cursor = pack.header().payload_offset;
        let payload_end = pack
            .header()
            .payload_offset
            .saturating_add(pack.header().payload_len);

        let slot_cap = pinned_ring.slot_bytes();
        let entries = pack.entries();
        let mut idx = 0usize;

        let stream_res: Result<()> = (|| {
            while idx < entries.len() {
                let first = &entries[idx];
                let first_start = pack.entry_file_offset(first)?;
                let first_len = first.payload_len as usize;

                // Zero-length entry: allocate without disk I/O.
                if first_len == 0 {
                    let dst = runtime.alloc_device(0)?;
                    stats.tensors_loaded += 1;
                    loaded.insert(
                        first.name.clone(),
                        LoadedGpuTensor {
                            name: first.name.clone(),
                            dtype: first.dtype,
                            shape: first.shape.clone(),
                            precision: first.precision,
                            repacked_for_sm75: first.repacked_for_sm75,
                            buffer: dst,
                        },
                    );
                    idx += 1;
                    continue;
                }

                // Large entry exceeding one PinnedRing slot: stream directly across the 4-slot ring.
                if first_len > slot_cap {
                    let mut dst = runtime.alloc_device(first_len)?;
                    let chunks = stream_pack_entry_via_ring(
                        pack,
                        first_start,
                        first_len,
                        threads,
                        runtime,
                        pinned_ring,
                        stream,
                        dst.as_mut_ptr(),
                    )?;
                    stats.tensors_loaded += 1;
                    stats.bytes_transferred =
                        stats.bytes_transferred.saturating_add(first.payload_len);
                    stats.dma_chunks = stats.dma_chunks.saturating_add(chunks);
                    loaded.insert(
                        first.name.clone(),
                        LoadedGpuTensor {
                            name: first.name.clone(),
                            dtype: first.dtype,
                            shape: first.shape.clone(),
                            precision: first.precision,
                            repacked_for_sm75: first.repacked_for_sm75,
                            buffer: dst,
                        },
                    );
                    if drop_pagecache {
                        let entry_end = first_start.saturating_add(first.payload_len);
                        let safe_end = entry_end & !(PAGE_BYTES_U64 - 1);
                        if safe_end.saturating_sub(tail_cursor) >= DONTNEED_TRAIL_BATCH_BYTES {
                            let drop_len = safe_end - tail_cursor;
                            pack.advise_dontneed_range(tail_cursor, drop_len);
                            stats.pagecache_dropped_bytes =
                                stats.pagecache_dropped_bytes.saturating_add(drop_len);
                            tail_cursor = safe_end;
                        }
                    }
                    idx += 1;
                    continue;
                }

                // Coalesce consecutive small/medium entries into a single contiguous `pread_parallel`
                // and a single `PinnedRing` slot submission (cuts syscalls & CUDA events by 4-10x!).
                let batch_start = first_start;
                let mut batch_end = first_start.saturating_add(first.payload_len);
                let mut batch_end_idx = idx + 1;
                while batch_end_idx < entries.len() {
                    let cand = &entries[batch_end_idx];
                    if cand.payload_len == 0 {
                        break;
                    }
                    let cand_start = pack.entry_file_offset(cand)?;
                    if cand_start < batch_end {
                        break;
                    }
                    let gap = cand_start - batch_end;
                    if gap > COALESCE_MAX_GAP_BYTES {
                        break;
                    }
                    let cand_end = cand_start.saturating_add(cand.payload_len);
                    let next_span = cand_end.saturating_sub(batch_start);
                    if next_span > slot_cap as u64 {
                        break;
                    }
                    batch_end = cand_end;
                    batch_end_idx += 1;
                }

                let batch_span = (batch_end - batch_start) as usize;
                let slot_idx = pinned_ring.acquire_next_slot()?;
                {
                    let slot_mut = pinned_ring.slot_mut_slice(slot_idx)?;
                    pread_parallel(pack, batch_start, &mut slot_mut[..batch_span], threads)?;
                }
                {
                    let slot_ro = pinned_ring.slot_slice(slot_idx)?;
                    for entry in &entries[idx..batch_end_idx] {
                        let e_start = pack.entry_file_offset(entry)?;
                        let rel = (e_start - batch_start) as usize;
                        let len = entry.payload_len as usize;
                        let mut dst = runtime.alloc_device(len)?;
                        unsafe {
                            runtime.memcpy_h2d_async(
                                dst.as_mut_ptr(),
                                &slot_ro[rel..rel + len],
                                stream,
                            )?;
                        }
                        stats.tensors_loaded += 1;
                        stats.bytes_transferred =
                            stats.bytes_transferred.saturating_add(entry.payload_len);
                        loaded.insert(
                            entry.name.clone(),
                            LoadedGpuTensor {
                                name: entry.name.clone(),
                                dtype: entry.dtype,
                                shape: entry.shape.clone(),
                                precision: entry.precision,
                                repacked_for_sm75: entry.repacked_for_sm75,
                                buffer: dst,
                            },
                        );
                    }
                }
                pinned_ring.mark_submitted(slot_idx, stream)?;
                stats.dma_chunks = stats.dma_chunks.saturating_add(1);

                if drop_pagecache {
                    let safe_end = batch_end & !(PAGE_BYTES_U64 - 1);
                    if safe_end.saturating_sub(tail_cursor) >= DONTNEED_TRAIL_BATCH_BYTES {
                        let drop_len = safe_end - tail_cursor;
                        pack.advise_dontneed_range(tail_cursor, drop_len);
                        stats.pagecache_dropped_bytes =
                            stats.pagecache_dropped_bytes.saturating_add(drop_len);
                        tail_cursor = safe_end;
                    }
                }
                idx = batch_end_idx;
            }
            Ok(())
        })();

        // Always drain in-flight pinned DMA transfers before returning (even on error,
        // so GPU never writes into a dropped DeviceBuffer).
        let wait_res = pinned_ring.wait_all();
        let sync_res = stream.synchronize();
        stream_res?;
        wait_res?;
        sync_res?;

        if drop_pagecache && payload_end > tail_cursor {
            let rem = payload_end - tail_cursor;
            pack.advise_dontneed_range(tail_cursor, rem);
            stats.pagecache_dropped_bytes = stats.pagecache_dropped_bytes.saturating_add(rem);
        }

        Ok((loaded, stats))
    }

    /// Parallel CPU conversion of planned `F8_E4M3` GPU weights (`weight` + `weight_scale_inv`/
    /// `weight_scale`) into Humming flat INT8 Group128 with `SQNR >= sqnr_min_db` gating and
    /// structured fallback audits.
    pub fn convert_repo_fp8_to_int8_parallel(
        repo: &SafetensorsRepo,
        plan: &WeightLoadPlan,
        default_fp8_block: (usize, usize),
        bs_humming_layout: bool,
        sqnr_min_db: f32,
        allow_fp8_experts: bool,
    ) -> Result<Vec<(String, QuantConversionOutcome, Int8ConversionAudit)>> {
        let candidates: Vec<&WeightLoadItem> = plan
            .gpu_items()
            .filter(|item| {
                item.dtype == SafeDType::F8E4M3
                    && item.name.ends_with(".weight")
                    && item.shape.len() == 2
            })
            .collect();

        candidates
            .par_iter()
            .map(|item| {
                let w_view = repo.tensor_view(&item.name)?;
                let (n, k) = (item.shape[0], item.shape[1]);
                let stem = item.name.strip_suffix(".weight").unwrap_or(&item.name);
                let s_name_opt = [
                    format!("{stem}.weight_scale_inv"),
                    format!("{stem}.weight_scale"),
                    format!("{stem}.scale_inv"),
                ]
                .into_iter()
                .find(|c| repo.contains(c));
                let s_view = match s_name_opt {
                    Some(ref sn) => Some(repo.tensor_view(sn)?),
                    None => None,
                };
                let scale_opt = s_view
                    .as_ref()
                    .map(|sv| (sv.as_bytes(), sv.dtype(), sv.shape()));
                let (outcome, audit) = quantize_raw_with_sqnr_gate(
                    &item.name,
                    w_view.as_bytes(),
                    w_view.dtype(),
                    scale_opt,
                    n,
                    k,
                    default_fp8_block,
                    bs_humming_layout,
                    sqnr_min_db,
                    allow_fp8_experts,
                )?;
                Ok((item.name.clone(), outcome, audit))
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_pack_entry_via_ring(
    pack: &Sm75PackReader,
    entry_file_offset: u64,
    entry_len: usize,
    pread_threads: usize,
    runtime: &CudaRuntime,
    ring: &mut PinnedRing,
    stream: &CudaStream,
    dst_base: *mut std::ffi::c_void,
) -> Result<u64> {
    if entry_len == 0 {
        return Ok(0);
    }
    let chunk_cap = ring.slot_bytes();
    let mut offset = 0usize;
    let mut chunks = 0u64;
    while offset < entry_len {
        let take = (entry_len - offset).min(chunk_cap);
        let slot_idx = ring.acquire_next_slot()?;
        let chunk_file_offset = entry_file_offset
            .checked_add(offset as u64)
            .ok_or_else(|| Sm75Error::Loader(".sm75pack stream offset overflow".to_string()))?;
        {
            let slot_mut = ring.slot_mut_slice(slot_idx)?;
            pread_parallel(pack, chunk_file_offset, &mut slot_mut[..take], pread_threads)?;
        }
        {
            let slot_ro = ring.slot_slice(slot_idx)?;
            let dst_ptr = unsafe { (dst_base as *mut u8).add(offset) as *mut std::ffi::c_void };
            unsafe {
                runtime.memcpy_h2d_async(dst_ptr, &slot_ro[..take], stream)?;
            }
        }
        ring.mark_submitted(slot_idx, stream)?;
        offset += take;
        chunks += 1;
    }
    Ok(chunks)
}

fn stream_bytes_via_ring(
    runtime: &CudaRuntime,
    ring: &mut PinnedRing,
    stream: &CudaStream,
    dst_base: *mut std::ffi::c_void,
    src: &[u8],
) -> Result<u64> {
    if src.is_empty() {
        return Ok(0);
    }
    let chunk_cap = ring.slot_bytes();
    let mut offset = 0usize;
    let mut chunks = 0u64;
    while offset < src.len() {
        let take = (src.len() - offset).min(chunk_cap);
        let dst_ptr = unsafe { (dst_base as *mut u8).add(offset) as *mut std::ffi::c_void };
        unsafe {
            ring.stage_and_copy_h2d_async(runtime, dst_ptr, &src[offset..offset + take], stream)?;
        }
        offset += take;
        chunks += 1;
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_ep_expert_assignment_matches_runners() {
        let names: Vec<String> = (0..256)
            .map(|e| format!("model.layers.0.mlp.experts.{e}.down_proj.weight"))
            .collect();
        let num_local = compute_num_local_experts(names.iter().map(String::as_str), 4);
        assert_eq!(num_local, 64);

        for ep_rank in 0..4u32 {
            let start = ep_rank * 64;
            let end = start + 64;
            for e in 0..256u32 {
                let got = classify_placement(&names[e as usize], ep_rank, 4, num_local);
                if e >= start && e < end {
                    assert_eq!(got, TensorPlacement::GpuExpertShard { expert_id: e });
                } else {
                    assert_eq!(got, TensorPlacement::SkipOtherRank);
                }
            }
        }
    }

    #[test]
    fn ram_pressure_gates_pagecache_drop_at_16gib_floor() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // Plenty of host RAM (>= 16 GiB) -> keep page cache warm!
        assert!(!mem_pressure_should_drop_pagecache(
            20 * GIB,
            Some(64 * GIB),
            None,
            false,
            false
        ));
        assert!(!mem_pressure_should_drop_pagecache(
            20 * GIB,
            Some(16 * GIB),
            None,
            false,
            false
        ));
        // Tight host RAM (< 16 GiB) -> drop page cache to protect resident memory.
        assert!(mem_pressure_should_drop_pagecache(
            20 * GIB,
            Some(15 * GIB),
            None,
            false,
            false
        ));
        // Tight cgroup headroom (< 16 GiB) overrides abundant host RAM.
        let tight_cg = CgroupMemorySnapshot {
            current_bytes: 52 * GIB,
            max_bytes: Some(64 * GIB),
            source: "cgroup_v2",
        };
        assert!(mem_pressure_should_drop_pagecache(
            20 * GIB,
            Some(128 * GIB),
            Some(&tight_cg),
            false,
            false
        ));
        // Explicit force_drop override drops even with abundant RAM, unless keep_pagecache wins.
        assert!(mem_pressure_should_drop_pagecache(
            20 * GIB,
            Some(128 * GIB),
            None,
            true,
            false
        ));
        assert!(!mem_pressure_should_drop_pagecache(
            20 * GIB,
            Some(4 * GIB),
            None,
            true,
            true
        ));
        // Unavailable memory info falls back safely to keeping page cache.
        assert!(!mem_pressure_should_drop_pagecache(
            20 * GIB,
            None,
            None,
            false,
            false
        ));
        // Zero bytes never drops.
        assert!(!mem_pressure_should_drop_pagecache(
            0,
            Some(1 * GIB),
            None,
            true,
            false
        ));
    }
}
