//! Top-level multi-GPU runtime (`Sm75Engine`) managing `1..=dp` `EngineIsland`s:
//! - `TP8+DCP4` (`world_size=8, tp=8, ep=8, dcp=4, dp=1`, dual-RC `pix_group_size=4`,
//!   `dcp * qsa_q_heads = 4 * 2 = 8` filling `QSA_BLOCK_M=8` on `Qwen4-35B-A3B`)
//! - `DP=2 × (TP4+EP4+DCP2)` (disjoint islands `[0..3]` and `[4..7]` routed via `DpIslandRouter`
//!   shared-prefix affinity + load/KV overload circuit breaker + health failover)
//! - Full backward compatibility with 4×T10 (`TP4+EP4+DCP2` / `TP4`) and zero-GPU `--check-config`
//!   planning (`EngineTopologyPlan`).
//!
//! Implements `sm75_core::EngineHandle` and exposes async streaming execution methods
//! (`submit_request`, `submit_generation`, `submit_generation_unbounded`, `abort_request`,
//! `set_spec_enabled`, `shutdown`) directly compatible with `sm75-server`'s `RequestExecutor`.

use crate::island::{EngineIsland, IslandRouterHooks};
use crate::worker::P2pDomainTopology;
use parking_lot::Mutex;
use sm75_core::config::DEFAULT_IMAGE_EMBED_CACHE_MB;
use sm75_core::metrics::SsdKvMetricsSnapshot as CoreSsdKvMetricsSnapshot;
use sm75_core::{
    DecodedImage, EngineHandle, EngineMetrics, KvPoolStats, ModelArch, RequestId, Result,
    SamplingParams, Sm75Config, Sm75Error, SpecMode, TokenDelta, VisionBatch,
};
use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
use sm75_kvcache::disk_v5_coord::default_ssd_staging_budget_bytes;
use sm75_kvcache::{
    compute_auto_capacity, estimate_available_kv_bytes_per_rank, SsdKvMetricsSnapshot,
    V5DiskPrefixStore, V5WriteCoordinator, DEFAULT_PAGE_SIZE,
};
use sm75_loader::PinnedEngramTable;
use sm75_models::{
    is_real_safetensors_dir, try_load_aot_library, RealPleDiskTable, Sm75AotLibrary,
};
use sm75_scheduler::dp_router::DpRouterSnapshot;
use sm75_scheduler::{DpIslandRouter, IncomingRequest, PrefillCoalesceConfig, RouteDecision};
use sm75_vision::{
    mm_disk_cache_dir, parse_vision_residency_mode_env, spawn_preencode_vision,
    Qwen3VisionTransformer, VisionEmbedCache, VisionPreencodeHandle, VisionResidencyMode,
    ENV_IMAGE_EMBED_CACHE_MB,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Request-scoped token-level grammar constraint controller bridging constrained decoding
/// (e.g. `llguidance` grammars in `sm75-server`) into `sm75-engine` without introducing a
/// circular crate dependency (`sm75-engine` never depends on `sm75-server`).
pub trait TokenGrammarController: Send {
    /// Vocabulary size covered by bitmasks emitted from this controller.
    fn vocab_size(&self) -> usize;

    /// Compute the compact `ceil(vocab_size / 32)` `u32` allow-bitmask for the next sampling step.
    /// Returning `Ok(None)` leaves the step unconstrained (e.g. while inside `<think>...</think>`).
    fn next_token_mask(&mut self) -> Result<Option<Arc<[u32]>>>;

    /// Advance internal grammar state with one accepted token ID.
    /// Returns `Ok(true)` when the grammar reached a terminal stop state.
    fn accept_token(&mut self, token_id: u32) -> Result<bool>;

    /// Fast-path query indicating the grammar has already terminated.
    fn is_finished(&self) -> bool {
        false
    }
}

/// Owned trait-object handle attached to a single request submitted to `Sm75Engine`.
pub type BoxedTokenGrammar = Box<dyn TokenGrammarController>;

/// Per-island static GPU placement plan (supports zero-GPU `--check-config` validation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IslandTopologyPlan {
    pub island_id: usize,
    pub device_ids: Vec<i32>,
    /// Unique physical PCIe root-complex indices (`device_id / 4`) spanned by this island.
    pub root_complex_ids: Vec<u32>,
    pub tp: u32,
    pub ep: u32,
    pub dcp: u32,
}

/// Complete multi-GPU topology, head-sharding, and VRAM ledger plan computable without physical GPUs.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineTopologyPlan {
    pub arch: ModelArch,
    pub tp: u32,
    pub ep: u32,
    pub effective_ep: u32,
    pub dcp: u32,
    pub dp: u32,
    pub world_size: u32,
    pub num_islands: usize,
    pub island_plans: Vec<IslandTopologyPlan>,
    pub q_heads_per_rank: u32,
    pub kv_heads_per_rank: u32,
    pub kv_replication_factor: u32,
    pub dcp_qsa_packed_m: u32,
    pub qsa_block_m_full: bool,
    pub local_experts_per_rank: u32,
    pub total_gpu_mem_bytes_per_rank: u64,
    pub estimated_weights_and_overhead_bytes_per_rank: u64,
    pub estimated_kv_bytes_per_rank: u64,
    pub total_blocks_per_island: u64,
    pub total_gpu_kv_tokens_per_island: u64,
    pub aggregate_gpu_kv_tokens: u64,
    pub effective_max_model_len: u32,
    pub max_concurrency_ratio: f64,
    pub expected_pix_group_size: u32,
    pub dual_root_complex: bool,
}

impl EngineTopologyPlan {
    /// Validate `cfg` and compute its 16 GiB/GPU T10 topology & VRAM ledger without physical GPUs.
    pub fn from_config(cfg: &Sm75Config) -> Result<Self> {
        Self::from_config_with_gpu_mem(cfg, DEFAULT_MOCK_T10_MEM_BYTES as u64)
    }

    /// Validate `cfg` and compute topology, disjoint island device bindings, head/expert
    /// sharding, and per-rank KV capacity ledger for `mem_per_gpu_bytes`.
    pub fn from_config_with_gpu_mem(cfg: &Sm75Config, mem_per_gpu_bytes: u64) -> Result<Self> {
        let mut normalized = cfg.clone();
        normalized.normalize_and_validate()?;
        let g = normalized.geometry();

        let tp = normalized.topology.tp;
        let dcp = normalized.topology.dcp;
        let dp = normalized.topology.dp;
        if dp == 0 {
            return Err(Sm75Error::InvalidConfig(
                "topology.dp must be >= 1".to_string(),
            ));
        }
        let world_size = tp.checked_mul(dp).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!("topology tp={tp} * dp={dp} overflows u32"))
        })?;

        let raw_ep = normalized.topology.ep.max(1);
        let effective_ep = if g.num_experts > 0 {
            if !raw_ep.is_power_of_two() || raw_ep > tp || tp % raw_ep != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "topology.ep={raw_ep} must be a power of two dividing tp={tp} for MoE arch {:?}",
                    normalized.arch
                )));
            }
            if g.num_experts % raw_ep != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "topology.ep={raw_ep} must divide num_experts={}",
                    g.num_experts
                )));
            }
            raw_ep
        } else {
            1
        };

        if g.num_attention_heads % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "num_attention_heads={} must be divisible by tp={tp}",
                g.num_attention_heads
            )));
        }
        let q_heads_per_rank = g.num_attention_heads / tp;
        let head_tp = (tp / dcp).max(1);
        let (kv_heads_per_rank, kv_replication_factor) =
            if normalized.arch == ModelArch::Qwen4Moe35BA3B {
                let kv_local = (2 / tp).max(1);
                let rep = if head_tp > g.num_key_value_heads {
                    head_tp / g.num_key_value_heads.max(1)
                } else {
                    1
                };
                (kv_local, rep)
            } else if g.num_key_value_heads >= head_tp {
                if g.num_key_value_heads % head_tp != 0 {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "num_key_value_heads={} must be divisible by tp/dcp={head_tp}",
                        g.num_key_value_heads
                    )));
                }
                (g.num_key_value_heads / head_tp, 1)
            } else {
                if head_tp % g.num_key_value_heads != 0 {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "tp/dcp={head_tp} must be divisible by num_key_value_heads={} for safe KV replication",
                        g.num_key_value_heads
                    )));
                }
                (1, head_tp / g.num_key_value_heads)
            };

        let dcp_qsa_packed_m = dcp.saturating_mul(q_heads_per_rank);
        let qsa_block_m_full = g.qsa_indexer_heads > 0 && dcp_qsa_packed_m == 8;
        let local_experts_per_rank = if g.num_experts > 0 {
            g.num_experts / effective_ep
        } else {
            0
        };

        let mut island_plans = Vec::with_capacity(dp as usize);
        for island_id in 0..(dp as usize) {
            let start_dev = (island_id * (tp as usize)) as i32;
            let device_ids: Vec<i32> = (start_dev..start_dev + (tp as i32)).collect();
            let mut root_complex_ids: Vec<u32> = device_ids
                .iter()
                .map(|&d| if d >= 0 { (d as u32) / 4 } else { 0 })
                .collect();
            root_complex_ids.sort_unstable();
            root_complex_ids.dedup();
            island_plans.push(IslandTopologyPlan {
                island_id,
                device_ids,
                root_complex_ids,
                tp,
                ep: effective_ep,
                dcp,
            });
        }

        let usable_bytes = ((mem_per_gpu_bytes as f64) * (normalized.gpu_memory_utilization as f64))
            as u64;
        let estimated_kv_bytes_per_rank =
            estimate_available_kv_bytes_per_rank(&normalized, mem_per_gpu_bytes);
        let estimated_weights_and_overhead_bytes_per_rank =
            usable_bytes.saturating_sub(estimated_kv_bytes_per_rank);
        let kv_plan =
            compute_auto_capacity(&normalized, estimated_kv_bytes_per_rank, DEFAULT_PAGE_SIZE)?;

        let total_gpu_kv_tokens_per_island = kv_plan.stats.total_gpu_kv_tokens;
        let aggregate_gpu_kv_tokens = total_gpu_kv_tokens_per_island.saturating_mul(dp as u64);
        let effective_max_model_len = kv_plan.stats.effective_max_model_len;
        let max_concurrency_ratio = if effective_max_model_len > 0 {
            (aggregate_gpu_kv_tokens as f64) / (effective_max_model_len as f64)
        } else {
            0.0
        };

        let expected_pix_group_size = if tp == 8 {
            4
        } else if tp == 4 {
            2
        } else {
            tp
        };
        let dual_root_complex = world_size > 4;

        Ok(Self {
            arch: normalized.arch,
            tp,
            ep: raw_ep,
            effective_ep,
            dcp,
            dp,
            world_size,
            num_islands: island_plans.len(),
            island_plans,
            q_heads_per_rank,
            kv_heads_per_rank,
            kv_replication_factor,
            dcp_qsa_packed_m,
            qsa_block_m_full,
            local_experts_per_rank,
            total_gpu_mem_bytes_per_rank: mem_per_gpu_bytes,
            estimated_weights_and_overhead_bytes_per_rank,
            estimated_kv_bytes_per_rank,
            total_blocks_per_island: kv_plan.stats.total_blocks,
            total_gpu_kv_tokens_per_island,
            aggregate_gpu_kv_tokens,
            effective_max_model_len,
            max_concurrency_ratio,
            expected_pix_group_size,
            dual_root_complex,
        })
    }

    /// True when every DP island owns a strictly disjoint set of physical GPU IDs.
    pub fn all_islands_disjoint(&self) -> bool {
        let mut seen = HashSet::new();
        for isl in &self.island_plans {
            for &dev in &isl.device_ids {
                if !seen.insert(dev) {
                    return false;
                }
            }
        }
        seen.len() == (self.world_size as usize)
    }
}

/// Live per-island topology, health, load, KV watermark, and routing status (`R2-06`).
#[derive(Debug, Clone, PartialEq)]
pub struct IslandStatus {
    pub island_id: usize,
    pub device_ids: Vec<i32>,
    pub root_complex_ids: Vec<u32>,
    pub pix_group_size: u32,
    pub node_group_size: u32,
    pub node_group_count: u32,
    pub dual_root_complex: bool,
    pub dcp_intra_pix: bool,
    pub healthy: bool,
    pub is_idle: bool,
    pub uses_real_weights: bool,
    pub active_requests: u32,
    pub queued_tokens: u64,
    pub kv_usage_ratio: f64,
    pub kv_used_blocks: u64,
    pub kv_total_blocks: u64,
    pub prefix_hit_tokens: u64,
    pub prefix_query_tokens: u64,
    pub tracked_prefix_blocks: usize,
    pub routed_requests_total: u64,
    pub prefix_hit_requests_total: u64,
    pub overload_redirects_total: u64,
    pub unhealthy_failovers_total: u64,
    pub cuda_graph_captures: u64,
    pub cuda_graph_replays: u64,
}

/// Top-level VLLM-SM75-RT multi-GPU inference engine.
pub struct Sm75Engine {
    config: Sm75Config,
    topology_plan: EngineTopologyPlan,
    island_topologies: Vec<P2pDomainTopology>,
    runtime: Arc<CudaRuntime>,
    metrics: Arc<EngineMetrics>,
    spec_enabled: Arc<AtomicBool>,
    ssd_coord: Option<Arc<V5WriteCoordinator>>,
    ssd_drained_ok: AtomicBool,
    vision_embed_cache: Arc<VisionEmbedCache>,
    islands: Vec<EngineIsland>,
    router: Arc<Mutex<DpIslandRouter>>,
    active_prefix: Option<(String, Arc<sm75_models::peer_kv::ActiveTier>)>,
    request_routing: Arc<Mutex<HashMap<RequestId, (usize, u64)>>>,
    last_route_decision: Mutex<Option<RouteDecision>>,
    ready: AtomicBool,
    shut_down: AtomicBool,
}

fn convert_ssd_kv_snapshot(snap: SsdKvMetricsSnapshot) -> CoreSsdKvMetricsSnapshot {
    CoreSsdKvMetricsSnapshot {
        used_bytes: snap.used_bytes,
        quota_bytes: snap.quota_bytes,
        restore_bytes_total: snap.restore_bytes_total,
        last_restore_mib_per_s: snap.last_restore_mib_per_s,
        hit_tokens_total: snap.hit_tokens_total,
        skipped_quota_total: snap.skipped_quota_total,
        d2_defer_timeouts_total: snap.d2_defer_timeouts_total,
    }
}

fn build_vision_embed_cache(
    cfg: &Sm75Config,
    ssd_dir: Option<&std::path::Path>,
) -> VisionEmbedCache {
    if std::env::var_os(ENV_IMAGE_EMBED_CACHE_MB).is_some()
        || cfg.image_embed_cache_mb == DEFAULT_IMAGE_EMBED_CACHE_MB
    {
        return VisionEmbedCache::from_env_with_ssd_dir(ssd_dir, None);
    }
    let cache = VisionEmbedCache::new(cfg.image_embed_cache_mb.saturating_mul(1024 * 1024));
    match ssd_dir {
        Some(dir) if cache.is_enabled() => cache.with_disk_dir(mm_disk_cache_dir(dir), None),
        _ => cache,
    }
}

impl std::fmt::Debug for Sm75Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sm75Engine")
            .field("model", &self.config.served_model_name)
            .field("arch", &self.config.arch)
            .field("topology", &self.config.topology)
            .field("num_islands", &self.islands.len())
            .field("dual_root_complex", &self.topology_plan.dual_root_complex)
            .field("ready", &self.is_ready())
            .finish()
    }
}

impl Sm75Engine {
    /// Start `Sm75Engine` with default resource discovery (optional `libvllm_sm75_aot.so`
    /// on RealCuda, clean `MockCpu` execution when running on `CudaBackend::MockCpu`).
    pub fn start(cfg: Sm75Config, runtime: Arc<CudaRuntime>) -> Result<Self> {
        let aot = if !runtime.is_mock() {
            match try_load_aot_library() {
                Ok(lib) => Some(Arc::new(lib)),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "libvllm_sm75_aot.so not loaded; continuing without AOT library handle"
                    );
                    None
                }
            }
        } else {
            None
        };
        Self::start_with_resources(cfg, runtime, aot, None)
    }

    /// Start `Sm75Engine` with explicitly supplied `Sm75AotLibrary` and/or single-copy
    /// host-shared `Arc<PinnedEngramTable>` (shared across ALL DP islands and ALL GPU workers!).
    pub fn start_with_resources(
        mut cfg: Sm75Config,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
    ) -> Result<Self> {
        cfg.normalize_and_validate()?;

        let tp = cfg.topology.tp.max(1) as usize;
        let dp = cfg.topology.dp.max(1) as usize;
        let required_gpus = tp * dp;
        if runtime.device_count() < required_gpus {
            return Err(Sm75Error::InvalidConfig(format!(
                "topology tp={tp} * dp={dp} requires {required_gpus} GPUs, but runtime only has {}",
                runtime.device_count()
            )));
        }

        let gpu_mem_hint = (0..required_gpus)
            .filter_map(|dev| runtime.device_info(dev as i32).ok())
            .map(|d| d.total_global_mem_bytes as u64)
            .min()
            .unwrap_or(DEFAULT_MOCK_T10_MEM_BYTES as u64);
        let topology_plan = EngineTopologyPlan::from_config_with_gpu_mem(&cfg, gpu_mem_hint)?;
        if !topology_plan.all_islands_disjoint() {
            return Err(Sm75Error::InvalidConfig(
                "DP island physical GPU assignments must be pairwise disjoint".to_string(),
            ));
        }

        let metrics = Arc::new(EngineMetrics::default());
        metrics
            .active_spec_k
            .store(cfg.spec_mode.num_draft_tokens() as u64, Ordering::Relaxed);
        let spec_active = !matches!(cfg.spec_mode, SpecMode::Off);
        let spec_enabled = Arc::new(AtomicBool::new(spec_active));

        let logical_page_size = DEFAULT_PAGE_SIZE.saturating_mul(cfg.topology.dcp.max(1));
        let router = Arc::new(Mutex::new(DpIslandRouter::new(dp, logical_page_size)));
        let request_routing = Arc::new(Mutex::new(HashMap::new()));
        let router_hooks = IslandRouterHooks {
            router: Arc::clone(&router),
            request_routing: Arc::clone(&request_routing),
        };

        // Open ONE shared zero-copy `Arc<RealPleDiskTable>` across ALL DP islands & GPU workers
        // when booting real Qwen4-35B-A3B-NVFP4 Safetensors weights (< 50 ms, 0 GiB extra RAM).
        let real_ple_table = if !runtime.is_mock()
            && aot.is_some()
            && cfg.arch == ModelArch::Qwen4Moe35BA3B
            && is_real_safetensors_dir(&cfg.model_path)
        {
            match RealPleDiskTable::open(&cfg.model_path) {
                Ok(tbl) => Some(tbl),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        model_path = %cfg.model_path,
                        "RealPleDiskTable not loaded (checkpoint may omit PLE); continuing without PLE"
                    );
                    None
                }
            }
        } else {
            None
        };

        // Open shared L3 V5 O_DIRECT SSD prefix store & write coordinator when configured.
        // Shared across ALL DP islands to preserve a single pinned staging pool, host ledger,
        // durable writer thread, and coherent Prometheus telemetry.
        let ssd_dir_opt = cfg
            .ssd_cache
            .ssd_cache_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let shared_ssd: Option<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)> =
            if let Some(ref dir) = ssd_dir_opt {
                let staging_budget_bytes = default_ssd_staging_budget_bytes(&cfg.ssd_cache);
                match V5DiskPrefixStore::open_shared(dir, &cfg.ssd_cache).and_then(|store| {
                    let coord = Arc::new(V5WriteCoordinator::new(
                        Some(Arc::clone(&store)),
                        &cfg.ssd_cache,
                        staging_budget_bytes,
                    )?);
                    Ok((store, coord))
                }) {
                    Ok((store, coord)) => {
                        tracing::info!(
                            dir = %dir,
                            max_gb = cfg.ssd_cache.ssd_cache_max_gb,
                            staging_budget_bytes,
                            direct_io = cfg.ssd_cache.ssd_cache_direct_io,
                            read_threads = cfg.ssd_cache.ssd_cache_read_threads,
                            pinned_slots = cfg.ssd_cache.ssd_cache_pinned_slots,
                            interval_tokens = cfg.ssd_cache.ssd_cache_interval_tokens,
                            drain_timeout_ms = cfg.ssd_cache.ssd_cache_drain_timeout_ms,
                            "enabled L3 V5 SSD prefix cache"
                        );
                        metrics.record_ssd_kv_metrics(&convert_ssd_kv_snapshot(
                            coord.metrics_snapshot(),
                        ));
                        Some((store, coord))
                    }
                    Err(Sm75Error::CapacityUnavailable(msg)) => {
                        tracing::warn!(
                            dir = %dir,
                            error = %msg,
                            "L3 V5 SSD prefix cache unavailable (CapacityUnavailable); continuing without SSD cache"
                        );
                        None
                    }
                    Err(err) => {
                        tracing::warn!(
                            dir = %dir,
                            error = %err,
                            "failed to open L3 V5 SSD prefix cache; continuing without SSD cache"
                        );
                        None
                    }
                }
            } else {
                None
            };
        let ssd_coord = shared_ssd.as_ref().map(|(_, coord)| Arc::clone(coord));

        // Initialize shared multimodal VisionEmbedCache (RAM LRU + optional `<ssd_dir>/v5/mm`).
        let vision_embed_cache = Arc::new(build_vision_embed_cache(
            &cfg,
            ssd_dir_opt.as_deref().map(std::path::Path::new),
        ));
        let prefill_coalesce = PrefillCoalesceConfig::from_env();
        let vision_residency_mode = if cfg.vision_enabled {
            parse_vision_residency_mode_env()
        } else {
            VisionResidencyMode::Disabled
        };

        let shared_caches = (dp > 1
            && std::env::var("SM75_DP_SHARED_CPU_KV").as_deref() == Ok("1"))
        .then(|| {
            let mut caches = crate::island::IslandCaches::new(cfg.topology.tp as usize);
            let active_mib = std::env::var("SM75_DP_ACTIVE_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            if (1..=1024).contains(&active_mib) && !runtime.is_mock() {
                let tiers = (0..caches.ranks.len())
                    .map(|rank| {
                        let devices: Vec<_> = topology_plan
                            .island_plans
                            .iter()
                            .map(|p| p.device_ids[rank])
                            .collect();
                        sm75_models::peer_kv::ActiveTier::allocate(
                            &runtime,
                            &devices,
                            active_mib << 20,
                        )
                    })
                    .collect::<Result<Vec<_>>>();
                match tiers {
                    Ok(tiers) => {
                        for (rank, tier) in caches.ranks.iter_mut().zip(tiers) {
                            rank.active = Some(tier);
                        }
                        tracing::info!(active_mib, "enabled active GPU prefix snapshots");
                    }
                    Err(err) => tracing::warn!(%err, "active GPU prefix snapshots unavailable"),
                }
            }
            let mib = std::env::var("SM75_DP_PEER_KV_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            if (1..=1024).contains(&mib) && cfg.cpu_kv_offload_gib > 0.0 && !runtime.is_mock() {
                for (rank, cache) in caches.ranks.iter_mut().enumerate() {
                    let devices: Vec<_> = topology_plan
                        .island_plans
                        .iter()
                        .map(|p| p.device_ids[rank])
                        .collect();
                    match sm75_models::peer_kv::PeerKv::allocate(&runtime, &devices, mib << 20) {
                        Ok(tier) => {
                            tracing::info!(rank, ?devices, mib, "enabled peer KV backing");
                            cache.peer = Some(tier);
                        }
                        Err(err) => tracing::warn!(rank, %err, "using pinned CPU KV backing"),
                    }
                }
            }
            Arc::new(caches)
        });
        let mut islands = Vec::with_capacity(dp);
        for island_plan in &topology_plan.island_plans {
            let island = EngineIsland::start_with_resources(
                island_plan.island_id,
                cfg.clone(),
                island_plan.device_ids.clone(),
                Arc::clone(&runtime),
                aot.clone(),
                engram_table.clone(),
                real_ple_table.clone(),
                Arc::clone(&metrics),
                Arc::clone(&spec_enabled),
                Some(router_hooks.clone()),
                shared_caches.clone(),
                shared_ssd.clone(),
                Some(Arc::clone(&vision_embed_cache)),
            )?;
            islands.push(island);
        }

        // Probe read-only 2-level P2P domain descriptors AFTER workers initialize BlockingSyncGuard.
        let mut island_topologies = Vec::with_capacity(islands.len());
        for island in &islands {
            let (_, domain) = P2pDomainTopology::probe_with_override(
                &runtime,
                island.device_ids(),
                cfg.topology.dcp,
                Some(island.pix_group_size()),
            )?;
            island_topologies.push(domain);
        }

        let active_prefix = shared_caches
            .as_ref()
            .and_then(|c| c.ranks.first())
            .and_then(|rank| rank.active.clone())
            .map(|tier| (crate::island::ssd_v5_identity_key(&cfg), tier));
        let engine = Self {
            active_prefix,
            config: cfg,
            topology_plan,
            island_topologies,
            runtime,
            metrics,
            spec_enabled,
            ssd_coord,
            ssd_drained_ok: AtomicBool::new(true),
            vision_embed_cache,
            islands,
            router,
            request_routing,
            last_route_decision: Mutex::new(None),
            ready: AtomicBool::new(true),
            shut_down: AtomicBool::new(false),
        };

        // Emit vLLM-compatible startup KV capacity lines parsed by Ultra console.
        let agg_stats = engine.kv_stats();
        for line in agg_stats.vllm_compat_startup_lines() {
            tracing::info!(target: "sm75_engine::startup", "{line}");
        }
        let island_devices: Vec<&[i32]> =
            engine.islands.iter().map(EngineIsland::device_ids).collect();
        tracing::info!(
            model = %engine.config.served_model_name,
            arch = ?engine.config.arch,
            quant = ?engine.config.quant,
            kv_dtype = ?engine.config.kv_dtype,
            spec_method = engine.config.spec_mode.method_name(),
            world_size = engine.topology_plan.world_size,
            tp = engine.config.topology.tp,
            ep = engine.config.topology.ep,
            effective_ep = engine.topology_plan.effective_ep,
            dcp = engine.config.topology.dcp,
            dp = engine.config.topology.dp,
            q_heads_per_rank = engine.topology_plan.q_heads_per_rank,
            kv_heads_per_rank = engine.topology_plan.kv_heads_per_rank,
            kv_replication_factor = engine.topology_plan.kv_replication_factor,
            dcp_qsa_packed_m = engine.topology_plan.dcp_qsa_packed_m,
            local_experts_per_rank = engine.topology_plan.local_experts_per_rank,
            dual_root_complex = engine.topology_plan.dual_root_complex,
            prefill_coalesce_wait_ms = prefill_coalesce.wait_ms,
            vision_residency_mode = vision_residency_mode.as_str(),
            image_embed_cache_mib = engine.vision_embed_cache.max_bytes() / (1024 * 1024),
            islands = engine.islands.len(),
            island_devices = ?island_devices,
            "Sm75Engine started and ready"
        );

        Ok(engine)
    }

    /// Enqueue a generation request and stream `TokenDelta`s over a bounded Tokio `mpsc::Receiver`.
    pub fn submit_request(
        &self,
        req_id: RequestId,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
        vision_batch: Option<VisionBatch>,
    ) -> Result<mpsc::Receiver<TokenDelta>> {
        self.submit_generation(req_id, prompt_tokens, sampling, vision_batch, Vec::new())
    }

    /// Enqueue a generation request with explicit multimodal `vision_token_positions` and stream
    /// `TokenDelta`s over a bounded Tokio `mpsc::Receiver`.
    pub fn submit_generation(
        &self,
        req_id: RequestId,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
        vision_batch: Option<VisionBatch>,
        vision_token_positions: Vec<u32>,
    ) -> Result<mpsc::Receiver<TokenDelta>> {
        self.submit_generation_with_grammar(
            req_id,
            prompt_tokens,
            sampling,
            vision_batch,
            vision_token_positions,
            None,
        )
    }

    /// Enqueue a generation request with optional request-level `TokenGrammarController`
    /// and stream `TokenDelta`s over a bounded Tokio `mpsc::Receiver`.
    pub fn submit_generation_with_grammar(
        &self,
        req_id: RequestId,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
        vision_batch: Option<VisionBatch>,
        vision_token_positions: Vec<u32>,
        grammar: Option<BoxedTokenGrammar>,
    ) -> Result<mpsc::Receiver<TokenDelta>> {
        let (island_idx, incoming) = self.prepare_routed_request(
            req_id,
            prompt_tokens,
            sampling,
            vision_batch,
            vision_token_positions,
        )?;
        let req_id_cleanup = incoming.request_id.clone();
        let prompt_len_cleanup = incoming.prompt_token_ids.len() as u64;
        match self.islands[island_idx].submit_bounded_with_grammar(incoming, grammar) {
            Ok(rx) => Ok(rx),
            Err(err) => {
                // Fixed lock order: `request_routing` -> `router` (matches `island.rs` & `prepare_routed_request`).
                let mut routing = self.request_routing.lock();
                let mut router = self.router.lock();
                routing.remove(&req_id_cleanup);
                router.on_request_finished(island_idx, prompt_len_cleanup);
                Err(err)
            }
        }
    }

    /// Enqueue a generation request returning an unbounded `tokio::sync::mpsc::UnboundedReceiver<TokenDelta>`
    /// so `sm75-rt` can bridge `sm75_server::RequestExecutor::submit` directly with zero adapter tasks!
    pub fn submit_generation_unbounded(
        &self,
        req_id: RequestId,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
        vision_batch: Option<VisionBatch>,
        vision_token_positions: Vec<u32>,
    ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        self.submit_generation_unbounded_with_grammar(
            req_id,
            prompt_tokens,
            sampling,
            vision_batch,
            vision_token_positions,
            None,
        )
    }

    /// Enqueue a generation request with optional request-level `TokenGrammarController`
    /// returning an unbounded `tokio::sync::mpsc::UnboundedReceiver<TokenDelta>`.
    pub fn submit_generation_unbounded_with_grammar(
        &self,
        req_id: RequestId,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
        vision_batch: Option<VisionBatch>,
        vision_token_positions: Vec<u32>,
        grammar: Option<BoxedTokenGrammar>,
    ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        let (island_idx, incoming) = self.prepare_routed_request(
            req_id,
            prompt_tokens,
            sampling,
            vision_batch,
            vision_token_positions,
        )?;
        let req_id_cleanup = incoming.request_id.clone();
        let prompt_len_cleanup = incoming.prompt_token_ids.len() as u64;
        match self.islands[island_idx].submit_unbounded_with_grammar(incoming, grammar) {
            Ok(rx) => Ok(rx),
            Err(err) => {
                // Fixed lock order: `request_routing` -> `router` (matches `island.rs` & `prepare_routed_request`).
                let mut routing = self.request_routing.lock();
                let mut router = self.router.lock();
                routing.remove(&req_id_cleanup);
                router.on_request_finished(island_idx, prompt_len_cleanup);
                Err(err)
            }
        }
    }

    fn prepare_routed_request(
        &self,
        req_id: RequestId,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
        vision_batch: Option<VisionBatch>,
        vision_token_positions: Vec<u32>,
    ) -> Result<(usize, IncomingRequest)> {
        if !self.is_ready() {
            return Err(Sm75Error::Internal(
                "Sm75Engine is not ready or has been shut down".to_string(),
            ));
        }
        if prompt_tokens.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{req_id}' has empty prompt_tokens"
            )));
        }
        let mm_block_hashes = vision_batch
            .as_ref()
            .map(|v| v.mm_block_hashes.clone())
            .unwrap_or_default();

        // Hash outside the router lock. The destination revalidates all shards.
        let portable = vision_batch.is_none()
            && self.active_prefix.as_ref().is_some_and(|(identity, tier)| {
                crate::island::active_candidate(tier, identity, &prompt_tokens).is_some()
            });
        // Fixed lock order: always acquire `request_routing` BEFORE `router` so `dispatch_request`
        // and `request_routing.insert()` execute atomically without deadlock against `island.rs`.
        let (island_idx, decision) = {
            let mut routing = self.request_routing.lock();
            let mut router = self.router.lock();
            if router.healthy_island_count() == 0 {
                return Err(Sm75Error::Internal(
                    "all DP islands are currently unhealthy".to_string(),
                ));
            }
            let decision =
                router.dispatch_with_snapshot(&prompt_tokens, &mm_block_hashes, portable);
            let island_idx = decision.island_id.min(self.islands.len().saturating_sub(1));
            routing.insert(req_id.clone(), (island_idx, prompt_tokens.len() as u64));
            (island_idx, decision)
        };
        *self.last_route_decision.lock() = Some(decision);

        let incoming = IncomingRequest {
            request_id: req_id,
            prompt_token_ids: prompt_tokens,
            sampling,
            mm_block_hashes,
            vision: vision_batch,
            vision_token_positions,
        };
        Ok((island_idx, incoming))
    }

    /// Abort an in-flight or queued request by `request_id`.
    pub fn abort_request(&self, req_id: &str) -> bool {
        let routed = self.request_routing.lock().get(req_id).copied();
        if let Some((island_idx, _)) = routed {
            if let Some(island) = self.islands.get(island_idx) {
                return island.abort_request(req_id.to_string());
            }
        }
        // Best-effort broadcast if routing entry was already cleared or not yet recorded.
        let mut any = false;
        for island in &self.islands {
            if island.abort_request(req_id.to_string()) {
                any = true;
            }
        }
        any
    }

    /// Whether speculative decoding is currently active.
    pub fn spec_enabled(&self) -> bool {
        self.spec_enabled.load(Ordering::Relaxed)
    }

    /// Live runtime speculative decoding toggle (wired to Ultra's `POST /monitor/spec_decode`).
    pub fn set_spec_enabled(&self, enabled: bool) -> bool {
        if matches!(self.config.spec_mode, SpecMode::Off) {
            return false;
        }
        self.spec_enabled.store(enabled, Ordering::Relaxed);
        enabled
    }

    pub fn num_islands(&self) -> usize {
        self.islands.len()
    }

    pub fn island_device_ids(&self, island_id: usize) -> Option<&[i32]> {
        self.islands.get(island_id).map(EngineIsland::device_ids)
    }

    pub fn last_route_decision(&self) -> Option<RouteDecision> {
        self.last_route_decision.lock().clone()
    }

    pub fn topology_plan(&self) -> &EngineTopologyPlan {
        &self.topology_plan
    }

    pub fn island_topology(&self, island_id: usize) -> Option<&P2pDomainTopology> {
        self.island_topologies.get(island_id)
    }

    pub fn set_island_healthy(&self, island_id: usize, healthy: bool) -> bool {
        self.router.lock().set_island_healthy(island_id, healthy)
    }

    pub fn is_island_healthy(&self, island_id: usize) -> bool {
        self.router.lock().is_island_healthy(island_id)
    }

    pub fn healthy_island_count(&self) -> usize {
        self.router.lock().healthy_island_count()
    }

    pub fn set_router_thresholds(&self, max_active_imbalance: u32, kv_saturation_threshold: f64) {
        self.router
            .lock()
            .set_thresholds(max_active_imbalance, kv_saturation_threshold);
    }

    pub fn update_island_telemetry(
        &self,
        island_id: usize,
        active_requests: u32,
        queued_tokens: u64,
        kv_usage_ratio: f64,
    ) {
        self.router.lock().update_island_telemetry(
            island_id,
            active_requests,
            queued_tokens,
            kv_usage_ratio,
        );
    }

    pub fn probe_prefix_hits(
        &self,
        prompt_tokens: &[u32],
        mm_block_hashes: &[[u8; 32]],
    ) -> Vec<usize> {
        self.router
            .lock()
            .probe_prefix_hits(prompt_tokens, mm_block_hashes)
    }

    pub fn router_snapshot(&self) -> DpRouterSnapshot {
        self.router.lock().snapshot()
    }

    /// Collect per-island topology, health, load, KV watermark, prefix, and graph telemetry (`R2-06`).
    pub fn island_statuses(&self) -> Vec<IslandStatus> {
        let router_snap = self.router.lock().snapshot();
        self.islands
            .iter()
            .enumerate()
            .map(|(id, island)| {
                let kv = island.kv_stats();
                let topo = self.island_topologies.get(id);
                let plan = self.topology_plan.island_plans.get(id);
                let r_state = router_snap.islands.get(id);
                let kv_usage_ratio = r_state.map(|s| s.kv_usage_ratio).unwrap_or_else(|| {
                    if kv.total_blocks > 0 {
                        (kv.used_blocks as f64) / (kv.total_blocks as f64)
                    } else {
                        0.0
                    }
                });
                IslandStatus {
                    island_id: id,
                    device_ids: island.device_ids().to_vec(),
                    root_complex_ids: plan
                        .map(|p| p.root_complex_ids.clone())
                        .unwrap_or_default(),
                    pix_group_size: topo
                        .map(|t| t.pix_group_size)
                        .unwrap_or_else(|| island.pix_group_size()),
                    node_group_size: topo.map_or(island.device_ids().len() as u32, |t| t.node_group_size),
                    node_group_count: topo.map_or(1, |t| t.node_group_count),
                    dual_root_complex: topo.is_some_and(|t| t.dual_root_complex),
                    dcp_intra_pix: topo.is_some_and(|t| t.dcp_intra_pix),
                    healthy: r_state.is_some_and(|s| s.healthy),
                    is_idle: island.is_idle(),
                    uses_real_weights: island.uses_real_weights(),
                    active_requests: r_state.map_or(0, |s| s.active_requests),
                    queued_tokens: r_state.map_or(0, |s| s.queued_tokens),
                    kv_usage_ratio,
                    kv_used_blocks: kv.used_blocks,
                    kv_total_blocks: kv.total_blocks,
                    prefix_hit_tokens: kv.prefix_hit_tokens,
                    prefix_query_tokens: kv.prefix_query_tokens,
                    tracked_prefix_blocks: r_state.map_or(0, |s| s.tracked_prefix_blocks),
                    routed_requests_total: r_state.map_or(0, |s| s.routed_requests_total),
                    prefix_hit_requests_total: r_state.map_or(0, |s| s.prefix_hit_requests_total),
                    overload_redirects_total: r_state.map_or(0, |s| s.overload_redirects_total),
                    unhealthy_failovers_total: r_state.map_or(0, |s| s.unhealthy_failovers_total),
                    cuda_graph_captures: island.cuda_graph_captures(),
                    cuda_graph_replays: island.cuda_graph_replays(),
                }
            })
            .collect()
    }

    pub fn startup_capacity_lines(&self) -> Vec<String> {
        self.kv_stats().vllm_compat_startup_lines()
    }

    /// True when all DP islands loaded real Safetensors weights onto GPU (`Qwen4FullGpuRunner`).
    pub fn uses_real_weights(&self) -> bool {
        !self.islands.is_empty() && self.islands.iter().all(EngineIsland::uses_real_weights)
    }

    /// True when every DP island coordinator and all its GPU worker threads are parked idle
    /// on Condvar (`BlockingSync` -> Tesla T10 P8 idle power drop).
    pub fn all_workers_idle(&self) -> bool {
        !self.islands.is_empty() && self.islands.iter().all(EngineIsland::is_idle)
    }

    /// True if `libnccl.so.2` was loaded by the underlying `CudaRuntime`.
    pub fn has_nccl(&self) -> bool {
        self.runtime.has_nccl()
    }

    /// Total decode CUDA Graph captures across all DP islands (per-step count).
    pub fn cuda_graph_captures(&self) -> u64 {
        self.islands.iter().map(EngineIsland::cuda_graph_captures).sum()
    }

    /// Total decode CUDA Graph replays across all DP islands (per-step count).
    pub fn cuda_graph_replays(&self) -> u64 {
        self.islands.iter().map(EngineIsland::cuda_graph_replays).sum()
    }

    /// Per-GPU `(device_id, weights_vram_bytes, kv_vram_bytes)` reported after real weight loading.
    pub fn worker_vram_reports(&self) -> Vec<(i32, u64, u64)> {
        self.islands
            .iter()
            .flat_map(|isl| isl.worker_vram_reports().iter().copied())
            .collect()
    }

    /// Live `(device_id, free_bytes, total_bytes)` queried from `cudaMemGetInfo` for every GPU
    /// assigned to this engine.
    pub fn gpu_mem_info(&self) -> Vec<(i32, usize, usize)> {
        let mut out = Vec::new();
        for island in &self.islands {
            for &dev in island.device_ids() {
                if let Ok((free_b, total_b)) = self.runtime.mem_get_info(dev) {
                    out.push((dev, free_b, total_b));
                }
            }
        }
        out
    }

    /// Shared multimodal `VisionEmbedCache` used across Rank-0 ViT pre-encoding and callers.
    pub fn vision_embed_cache(&self) -> Arc<VisionEmbedCache> {
        Arc::clone(&self.vision_embed_cache)
    }

    /// Active Vision residency mode (`Ephemeral`, `Resident`, or `Disabled`).
    pub fn vision_residency_mode(&self) -> VisionResidencyMode {
        if !self.config.vision_enabled {
            VisionResidencyMode::Disabled
        } else {
            parse_vision_residency_mode_env()
        }
    }

    /// Spawn non-blocking Rank-0 ViT pre-encoding backed by the engine's shared `VisionEmbedCache`.
    pub fn spawn_preencode_vision(
        &self,
        encoder: Arc<Qwen3VisionTransformer>,
        images: Vec<DecodedImage>,
    ) -> VisionPreencodeHandle {
        spawn_preencode_vision(encoder, images, Some(Arc::clone(&self.vision_embed_cache)))
    }

    /// Synchronize live L3 V5 SSD prefix cache metrics into `EngineMetrics`.
    pub fn sync_ssd_kv_metrics(&self) {
        if let Some(ref coord) = self.ssd_coord {
            self.metrics
                .record_ssd_kv_metrics(&convert_ssd_kv_snapshot(coord.metrics_snapshot()));
        }
    }

    /// Gracefully stop all DP islands, drain pending L3 V5 SSD prefix cache writes within
    /// `config.ssd_cache.ssd_cache_drain_timeout_ms`, and sync final SSD telemetry.
    pub fn shutdown_drain(&self) -> bool {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return self.ssd_drained_ok.load(Ordering::Acquire);
        }
        self.ready.store(false, Ordering::Release);
        {
            let mut router = self.router.lock();
            for id in 0..self.islands.len() {
                router.set_island_healthy(id, false);
            }
        }
        let mut all_drained = true;
        for island in &self.islands {
            if !island.shutdown_drain() {
                all_drained = false;
            }
        }
        if let Some(ref coord) = self.ssd_coord {
            let timeout_ms = self.config.ssd_cache.ssd_cache_drain_timeout_ms;
            let coord_drained = coord.shutdown_drain(timeout_ms);
            self.metrics
                .record_ssd_kv_metrics(&convert_ssd_kv_snapshot(coord.metrics_snapshot()));
            if !coord_drained {
                tracing::warn!(
                    timeout_ms,
                    "L3 V5 SSD write coordinator drain timed out or reported write failures"
                );
            }
            all_drained &= coord_drained;
        }
        self.ssd_drained_ok.store(all_drained, Ordering::Release);
        tracing::info!(
            model = %self.config.served_model_name,
            islands = self.islands.len(),
            ssd_drained = all_drained,
            drain_timeout_ms = self.config.ssd_cache.ssd_cache_drain_timeout_ms,
            "Sm75Engine shut down cleanly"
        );
        all_drained
    }

    /// Cleanly shut down all DP islands, drain SSD writes, and join every GPU worker thread.
    pub fn shutdown(&self) {
        let _ = self.shutdown_drain();
    }
}

impl Drop for Sm75Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl EngineHandle for Sm75Engine {
    fn config(&self) -> &Sm75Config {
        &self.config
    }

    fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.metrics)
    }

    fn kv_stats(&self) -> KvPoolStats {
        let Some(first) = self.islands.first() else {
            return KvPoolStats::default();
        };
        let mut agg = first.kv_stats();
        for island in self.islands.iter().skip(1) {
            let s = island.kv_stats();
            agg.total_blocks = agg.total_blocks.saturating_add(s.total_blocks);
            agg.used_blocks = agg.used_blocks.saturating_add(s.used_blocks);
            agg.cpu_kv_bytes = agg.cpu_kv_bytes.saturating_add(s.cpu_kv_bytes);
            agg.total_gpu_kv_tokens = agg.total_gpu_kv_tokens.saturating_add(s.total_gpu_kv_tokens);
            agg.prefix_hit_tokens = agg.prefix_hit_tokens.saturating_add(s.prefix_hit_tokens);
            agg.prefix_query_tokens = agg.prefix_query_tokens.saturating_add(s.prefix_query_tokens);
            agg.cpu_to_gpu_bytes = agg.cpu_to_gpu_bytes.saturating_add(s.cpu_to_gpu_bytes);
            agg.gpu_to_cpu_bytes = agg.gpu_to_cpu_bytes.saturating_add(s.gpu_to_cpu_bytes);
            agg.preemptions = agg.preemptions.saturating_add(s.preemptions);
        }
        if agg.effective_max_model_len > 0 {
            agg.max_concurrency_ratio =
                (agg.total_gpu_kv_tokens as f64) / (agg.effective_max_model_len as f64);
        }
        agg
    }

    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire) && !self.shut_down.load(Ordering::Acquire)
    }
}
