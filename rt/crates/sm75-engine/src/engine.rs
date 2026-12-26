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

use crate::island::{
    EngineIsland, IslandRouterHooks, SharedCpuStore, SharedDiskStore, SharedPool3Hashes,
};
use crate::worker::P2pDomainTopology;
use parking_lot::{Mutex, RwLock};
use sm75_core::{
    EngineHandle, EngineMetrics, KvPoolStats, ModelArch, RequestId, Result, SamplingParams,
    Sm75Config, Sm75Error, SpecMode, TokenDelta, VisionBatch,
};
use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
use sm75_kvcache::{
    compute_auto_capacity, estimate_available_kv_bytes_per_rank, DEFAULT_PAGE_SIZE,
};
use sm75_loader::PinnedEngramTable;
use sm75_models::{
    is_real_safetensors_dir, try_load_aot_library, RealPleDiskTable, Sm75AotLibrary,
};
use sm75_scheduler::dp_router::{DpRouterSnapshot, P2pLinkClass};
use sm75_scheduler::{DpIslandRouter, IncomingRequest, RouteDecision};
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
/// Outcome recorded for a completed hot KV P2P migration so deduplicated followers
/// know whether the prefix landed in destination GPU VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum P2pMigrationOutcome {
    Succeeded,
    FallbackCpu,
    Failed,
}

#[derive(Default)]
struct InflightP2pState {
    inflight: HashSet<(usize, usize, u64)>,
    outcomes: HashMap<(usize, usize, u64), (P2pMigrationOutcome, std::time::Instant)>,
}

impl InflightP2pState {
    const OUTCOME_TTL: std::time::Duration = std::time::Duration::from_secs(30);
    const MAX_OUTCOMES: usize = 1024;

    fn record_outcome(&mut self, key: (usize, usize, u64), outcome: P2pMigrationOutcome) {
        let now = std::time::Instant::now();
        if self.outcomes.len() >= Self::MAX_OUTCOMES {
            self.outcomes
                .retain(|_, (_, ts)| now.saturating_duration_since(*ts) < Self::OUTCOME_TTL);
            if self.outcomes.len() >= Self::MAX_OUTCOMES {
                self.outcomes.clear();
            }
        }
        self.outcomes.insert(key, (outcome, now));
    }

    fn recent_outcome(&self, key: &(usize, usize, u64)) -> Option<P2pMigrationOutcome> {
        self.outcomes.get(key).and_then(|(outcome, ts)| {
            (std::time::Instant::now().saturating_duration_since(*ts) < Self::OUTCOME_TTL)
                .then_some(*outcome)
        })
    }
}

/// Summary returned by [`Sm75Engine::sleep_all_islands`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SleepSummary {
    pub stopped_islands: usize,
    pub total_islands: usize,
    pub flushed_to_disk_blocks: usize,
    pub disk_flush_requested: bool,
}

/// Summary returned by [`Sm75Engine::wake_all_islands`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WakeSummary {
    pub started_islands: usize,
    pub total_islands: usize,
    pub healthy_islands: usize,
}

/// Return whether shutdown/sleep should drain hot GPU KV blocks and Pool 3 checkpoints
/// to shared CPU/disk offload before tearing down islands.
///
/// Defaults to `true` when `disk_kv_offload_dir` is non-empty or `cpu_kv_offload_gib > 0.0`.
/// Setting `SM75_DRAIN_KV_ON_SHUTDOWN` to `0`, `false`, `off`, or `no` disables draining.
pub fn drain_kv_on_shutdown_enabled(config: &Sm75Config) -> bool {
    if let Ok(raw) = std::env::var("SM75_DRAIN_KV_ON_SHUTDOWN") {
        return !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        );
    }
    let has_disk_dir = config
        .disk_kv_offload_dir
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    has_disk_dir || config.cpu_kv_offload_gib > 0.0
}

pub struct Sm75Engine {
    config: Sm75Config,
    topology_plan: EngineTopologyPlan,
    island_topologies: Vec<P2pDomainTopology>,
    runtime: Arc<CudaRuntime>,
    metrics: Arc<EngineMetrics>,
    spec_enabled: Arc<AtomicBool>,
    islands: Vec<RwLock<Option<EngineIsland>>>,
    island_lifecycle_locks: Vec<Mutex<()>>,
    aot: Option<Arc<Sm75AotLibrary>>,
    engram_table: Option<Arc<PinnedEngramTable>>,
    real_ple_table: Option<Arc<RealPleDiskTable>>,
    shared_disk: SharedDiskStore,
    shared_cpu: SharedCpuStore,
    shared_pool3_hashes: SharedPool3Hashes,
    hot_migrate_min_blocks: usize,
    hot_migrate_max_blocks: usize,
    hot_migrate_timeout_ms: u64,
    p2p_kv_migrate_enabled: bool,
    inflight_p2p: Arc<(std::sync::Mutex<InflightP2pState>, std::sync::Condvar)>,
    router_hooks: IslandRouterHooks,
    router: Arc<Mutex<DpIslandRouter>>,
    request_routing: Arc<Mutex<HashMap<RequestId, (usize, u64)>>>,
    last_route_decision: Mutex<Option<RouteDecision>>,
    ready: AtomicBool,
    shut_down: AtomicBool,
    shutdown_drain_failed: AtomicBool,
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

        let shared_disk: SharedDiskStore = Arc::new(Mutex::new(None));
        let shared_cpu: SharedCpuStore = Arc::new(Mutex::new(None));
        let shared_pool3_hashes: SharedPool3Hashes = Arc::new(Mutex::new(HashSet::new()));
        let mut islands = Vec::with_capacity(dp);
        for island_plan in &topology_plan.island_plans {
            let island = EngineIsland::start(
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
                Some(Arc::clone(&shared_disk)),
                Some(Arc::clone(&shared_cpu)),
                Some(Arc::clone(&shared_pool3_hashes)),
            )?;
            islands.push(RwLock::new(Some(island)));
        }

        // Probe read-only 2-level P2P domain descriptors AFTER workers initialize BlockingSyncGuard.
        let mut island_topologies = Vec::with_capacity(islands.len());
        for island_lock in &islands {
            let guard = island_lock.read();
            let island = guard.as_ref().expect("island just started");
            let (_, domain) = P2pDomainTopology::probe_with_override(
                &runtime,
                island.device_ids(),
                cfg.topology.dcp,
                Some(island.pix_group_size()),
            )?;
            island_topologies.push(domain);
        }

        let link_class = if !island_topologies.is_empty()
            && island_topologies
                .iter()
                .all(|t| t.all_pairs_connected && !t.dual_root_complex)
        {
            P2pLinkClass::PixPhb
        } else {
            P2pLinkClass::SysQpi
        };
        router.lock().set_link_class(link_class);

        let island_lifecycle_locks: Vec<Mutex<()>> =
            (0..dp).map(|_| Mutex::new(())).collect();
        let hot_migrate_min_blocks: usize = std::env::var("SM75_HOT_MIGRATE_MIN_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| link_class.default_hot_migrate_min_blocks());
        let hot_migrate_max_blocks: usize = std::env::var("SM75_HOT_MIGRATE_MAX_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| link_class.default_hot_migrate_max_blocks());
        let hot_migrate_timeout_ms: u64 = std::env::var("SM75_HOT_MIGRATE_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(4000);
        let p2p_kv_migrate_enabled: bool = std::env::var("SM75_P2P_KV_MIGRATE")
            .ok()
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
            && runtime.has_memcpy_peer_async();
        let engine = Self {
            config: cfg,
            topology_plan,
            island_topologies,
            runtime,
            metrics,
            spec_enabled,
            islands,
            island_lifecycle_locks,
            aot,
            engram_table,
            real_ple_table,
            shared_disk,
            shared_cpu,
            shared_pool3_hashes,
            hot_migrate_min_blocks,
            hot_migrate_max_blocks,
            hot_migrate_timeout_ms,
            p2p_kv_migrate_enabled,
            inflight_p2p: Arc::new((
                std::sync::Mutex::new(InflightP2pState::default()),
                std::sync::Condvar::new(),
            )),
            router_hooks,
            router,
            request_routing,
            last_route_decision: Mutex::new(None),
            ready: AtomicBool::new(true),
            shut_down: AtomicBool::new(false),
            shutdown_drain_failed: AtomicBool::new(false),
        };

        // Emit vLLM-compatible startup KV capacity lines parsed by Ultra console.
        let agg_stats = engine.kv_stats();
        for line in agg_stats.vllm_compat_startup_lines() {
            tracing::info!(target: "sm75_engine::startup", "{line}");
        }
        let island_devices: Vec<Vec<i32>> = engine
            .topology_plan
            .island_plans
            .iter()
            .map(|p| p.device_ids.clone())
            .collect();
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
        let submit_res = match self.islands[island_idx].read().as_ref() {
            Some(island) => island.submit_bounded_with_grammar(incoming, grammar),
            None => Err(Sm75Error::Internal(format!(
                "DP island {island_idx} is currently stopped"
            ))),
        };
        match submit_res {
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
        let submit_res = match self.islands[island_idx].read().as_ref() {
            Some(island) => island.submit_unbounded_with_grammar(incoming, grammar),
            None => Err(Sm75Error::Internal(format!(
                "DP island {island_idx} is currently stopped"
            ))),
        };
        match submit_res {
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
        let tokens_per_image: &[u32] = vision_batch
            .as_ref()
            .map(|v| v.tokens_per_image.as_slice())
            .unwrap_or(&[]);

        // Precompute block hashes once BEFORE acquiring `request_routing` and `router` mutexes
        // so routing and optional hot P2P migration share the same hash vector with zero lock-held hashing.
        let page_size = DEFAULT_PAGE_SIZE.saturating_mul(self.config.topology.dcp.max(1));
        let precomputed_hashes = if self.islands.len() > 1 {
            let mm_block_salts = sm75_kvcache::build_mm_block_salts(
                &vision_token_positions,
                tokens_per_image,
                &mm_block_hashes,
                page_size,
            );
            sm75_kvcache::compute_block_hashes_with_mm_salts(
                &prompt_tokens,
                page_size,
                &mm_block_salts,
            )
        } else {
            Vec::new()
        };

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
                router.dispatch_request_with_hashes(prompt_tokens.len(), &precomputed_hashes);
            let island_idx = decision.island_id.min(self.islands.len().saturating_sub(1));
            let matched_tokens = (decision.matched_prefix_blocks as u64)
                .saturating_mul(page_size as u64)
                .min(prompt_tokens.len() as u64);
            let net_unmatched = (prompt_tokens.len() as u64).saturating_sub(matched_tokens);
            routing.insert(req_id.clone(), (island_idx, net_unmatched));
            (island_idx, decision)
        };
        // On-demand hot KV migration when overload redirects a long prefix:
        // 1. Prefer direct intra-node GPU-to-GPU P2P copy (`cudaMemcpyPeerAsync`, bypassing host PCIe 3.0 x4 uplink).
        // 2. Deduplicate concurrent migrations of the same `(src, dst, prefix_tail_hash)` and propagate outcome.
        // 3. Fall back seamlessly to the shared Tier-2 CPU offload pool on any failure or insufficient free VRAM.
        if decision.load_balanced_override && self.hot_migrate_min_blocks > 0 {
            let best_src = decision.best_prefix_island_id;
            let best_blks = decision.best_prefix_blocks;
            if best_blks < self.hot_migrate_min_blocks || best_src.is_none() || best_src == Some(island_idx) {
                tracing::info!(
                    req_id = %req_id,
                    src_island = ?best_src,
                    dst_island = island_idx,
                    best_prefix_blocks = best_blks,
                    min_blocks = self.hot_migrate_min_blocks,
                    "skipping hot KV migration on overload redirect"
                );
            } else if let Some(src_id) = best_src {
                let total_deadline = std::time::Instant::now()
                    + std::time::Duration::from_millis(self.hot_migrate_timeout_ms);
                let remaining = || total_deadline.saturating_duration_since(std::time::Instant::now());
                let mut hashes = precomputed_hashes;
                if self.hot_migrate_max_blocks > 0 && hashes.len() > self.hot_migrate_max_blocks {
                    hashes.truncate(self.hot_migrate_max_blocks);
                }
                let dedup_key = (src_id, island_idx, hashes.last().copied().unwrap_or(0));
                let is_leader = {
                    let mut st = self
                        .inflight_p2p
                        .0
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    st.inflight.insert(dedup_key)
                };
                if !is_leader {
                    tracing::info!(
                        req_id = %req_id,
                        src_island = src_id,
                        dst_island = island_idx,
                        blocks = hashes.len(),
                        "joining in-flight hot KV migration for identical prefix"
                    );
                    let (mu, cv) = &*self.inflight_p2p;
                    let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
                    while st.inflight.contains(&dedup_key) {
                        let wait = remaining();
                        if wait.is_zero() {
                            break;
                        }
                        let (next, _) = cv
                            .wait_timeout(st, wait)
                            .unwrap_or_else(|e| e.into_inner());
                        st = next;
                    }
                    let follower_outcome = st
                        .recent_outcome(&dedup_key)
                        .unwrap_or(P2pMigrationOutcome::Failed);
                    tracing::info!(
                        req_id = %req_id,
                        src_island = src_id,
                        dst_island = island_idx,
                        outcome = ?follower_outcome,
                        "in-flight hot KV migration finished for follower"
                    );
                } else {
                    struct DedupGuard<'a> {
                        state: &'a (std::sync::Mutex<InflightP2pState>, std::sync::Condvar),
                        key: (usize, usize, u64),
                        outcome: P2pMigrationOutcome,
                    }
                    impl Drop for DedupGuard<'_> {
                        fn drop(&mut self) {
                            let mut st = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
                            st.inflight.remove(&self.key);
                            st.record_outcome(self.key, self.outcome);
                            self.state.1.notify_all();
                        }
                    }
                    let mut dedup_guard = DedupGuard {
                        state: &self.inflight_p2p,
                        key: dedup_key,
                        outcome: P2pMigrationOutcome::Failed,
                    };
                    let mut p2p_migrated = 0usize;
                    let mut skip_reason: Option<&'static str> = None;
                    if self.p2p_kv_migrate_enabled {
                        let dst_layouts_opt = self.islands.get(island_idx).and_then(|dst_lock| {
                            let guard = dst_lock.read();
                            let dst = guard.as_ref()?;
                            dst.has_full_p2p_layout().then(|| dst.p2p_layouts())
                        });
                        let src_has_p2p = self.islands.get(src_id).is_some_and(|src_lock| {
                            src_lock.read().as_ref().is_some_and(|s| s.has_full_p2p_layout())
                        });
                        if !(src_has_p2p && dst_layouts_opt.is_some()) {
                            skip_reason = Some("missing_p2p_layout");
                        } else if let Some(dst_layouts) = dst_layouts_opt {
                            let src_rx = self.islands.get(src_id).and_then(|l| {
                                l.read()
                                    .as_ref()?
                                    .try_enqueue_collect_gpu_prefix(hashes.clone(), remaining())
                            });
                            let (src_blocks, src_ckpt) = src_rx
                                .and_then(|rx| rx.recv_timeout(remaining()).ok())
                                .unwrap_or_else(|| (Vec::new(), None));
                            if src_blocks.is_empty() {
                                skip_reason = Some("empty_src_blocks_or_timeout");
                                if let Some((_, _, slot, _)) = src_ckpt {
                                    if let Some(l) = self.islands.get(src_id) {
                                        if let Some(src) = l.read().as_ref() {
                                            src.release_p2p_src_pins(Vec::new(), Some(slot));
                                        }
                                    }
                                }
                            } else {
                                let src_pin_hashes: Vec<sm75_kvcache::BlockHash> =
                                    src_blocks.iter().map(|&(h, _)| h).collect();
                                let dst_rx = self.islands.get(island_idx).and_then(|l| {
                                    l.read().as_ref()?.try_enqueue_reserve_p2p_resources(
                                        src_blocks.len(),
                                        src_ckpt.is_some(),
                                        remaining(),
                                    )
                                });
                                let (dst_bids, dst_ckpt_slot) = dst_rx
                                    .and_then(|rx| rx.recv_timeout(remaining()).ok())
                                    .unwrap_or_else(|| (Vec::new(), None));
                                let n = src_blocks.len().min(dst_bids.len());
                                let src_ckpt_slot = src_ckpt.map(|(_, _, s, _)| s);
                                if n == 0 {
                                    skip_reason = Some("no_dst_free_blocks_or_timeout");
                                    if !dst_bids.is_empty() || dst_ckpt_slot.is_some() {
                                        if let Some(l) = self.islands.get(island_idx) {
                                            if let Some(dst) = l.read().as_ref() {
                                                dst.release_reserved_p2p_blocks(
                                                    dst_bids,
                                                    dst_ckpt_slot,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    let pairs: Arc<Vec<(i32, i32)>> = Arc::new(
                                        src_blocks[..n]
                                            .iter()
                                            .zip(dst_bids[..n].iter())
                                            .map(|(&(_, sb), &db)| (sb, db))
                                            .collect(),
                                    );
                                    let t_copy = std::time::Instant::now();
                                    let copy_rx = self.islands.get(src_id).and_then(|l| {
                                        l.read().as_ref()?.try_enqueue_p2p_copy(
                                            dst_layouts,
                                            pairs,
                                            src_ckpt_slot,
                                            dst_ckpt_slot,
                                            remaining(),
                                        )
                                    });
                                    // Wait until src finishes (or disconnects) so dst_bids are never
                                    // freed while an async GPU peer write is still in flight.
                                    let copy_res = match copy_rx {
                                        Some(rx) => rx.recv().ok(),
                                        None => None,
                                    };
                                    let copy_ok = copy_res
                                        .as_ref()
                                        .and_then(|r| r.as_ref().ok().copied())
                                        .filter(|&(kb, _)| kb > 0);
                                    if let Some((kv_bytes, p3_bytes)) = copy_ok {
                                        let copy_ms = t_copy.elapsed().as_secs_f64() * 1e3;
                                        let entries: Vec<(sm75_kvcache::BlockHash, i32)> =
                                            src_blocks[..n]
                                                .iter()
                                                .zip(dst_bids[..n].iter())
                                                .map(|(&(h, _), &db)| (h, db))
                                                .collect();
                                        let commit_pool3 = match (src_ckpt, dst_ckpt_slot) {
                                            (Some((idx, h, _, tok_off)), Some(ds))
                                                if p3_bytes > 0 && idx < n =>
                                            {
                                                Some((idx, h, ds, tok_off))
                                            }
                                            _ => None,
                                        };
                                        let unused_p3_slot = if commit_pool3.is_none() {
                                            dst_ckpt_slot
                                        } else {
                                            None
                                        };
                                        let commit_state =
                                            Arc::new(std::sync::atomic::AtomicU8::new(0));
                                        let commit_rx =
                                            self.islands.get(island_idx).and_then(|l| {
                                                l.read()
                                                    .as_ref()?
                                                    .try_enqueue_commit_p2p_blocks(
                                                        entries,
                                                        commit_pool3,
                                                        Arc::clone(&commit_state),
                                                    )
                                            });
                                        // Always give the in-memory Radix commit a generous floor so
                                        // a completed 600+ MiB P2P copy is never discarded at 0ms remaining.
                                        let commit_timeout = remaining()
                                            .max(std::time::Duration::from_millis(500));
                                        let commit_enqueued = commit_rx.is_some();
                                        let committed = commit_rx
                                            .and_then(|rx| rx.recv_timeout(commit_timeout).ok())
                                            .is_some();
                                        if committed {
                                            if dst_bids.len() > n || unused_p3_slot.is_some() {
                                                if let Some(l) = self.islands.get(island_idx) {
                                                    if let Some(dst) = l.read().as_ref() {
                                                        dst.release_reserved_p2p_blocks(
                                                            dst_bids[n..].to_vec(),
                                                            unused_p3_slot,
                                                        );
                                                    }
                                                }
                                            }
                                            p2p_migrated = n;
                                            let total_bytes = kv_bytes + p3_bytes;
                                            let gbps = if copy_ms > 0.0 {
                                                (total_bytes as f64 / 1e9) / (copy_ms / 1e3)
                                            } else {
                                                0.0
                                            };
                                            tracing::info!(
                                                req_id = %req_id,
                                                src_island = src_id,
                                                dst_island = island_idx,
                                                migrated_blocks = n,
                                                kv_mib_tp_sum = kv_bytes / (1024 * 1024),
                                                pool3_mib_tp_sum = p3_bytes / (1024 * 1024),
                                                src_ckpt = ?src_ckpt,
                                                dst_ckpt_slot = ?dst_ckpt_slot,
                                                pool3_synced = commit_pool3.is_some(),
                                                copy_ms = format!("{copy_ms:.1}"),
                                                gbps_tp_sum = format!("{gbps:.2}"),
                                                "migrated hot KV + Pool3 prefix directly over GPU-to-GPU P2P"
                                            );
                                        } else {
                                            skip_reason = Some("dst_commit_timeout");
                                            if !commit_enqueued {
                                                // Commit command was never queued; engine owns all reservations.
                                                if let Some(l) = self.islands.get(island_idx) {
                                                    if let Some(dst) = l.read().as_ref() {
                                                        dst.release_reserved_p2p_blocks(
                                                            dst_bids,
                                                            dst_ckpt_slot,
                                                        );
                                                    }
                                                }
                                            } else {
                                                // Transition 0 -> 2 (aborted). If dst already moved to 1
                                                // (committed), dst owns `entries` and `commit_pool3`;
                                                // skip redundant CPU fallback. Either way, engine
                                                // releases only the un-enqueued tail.
                                                if commit_state
                                                    .compare_exchange(
                                                        0,
                                                        2,
                                                        Ordering::AcqRel,
                                                        Ordering::Acquire,
                                                    )
                                                    .is_err()
                                                {
                                                    p2p_migrated = n;
                                                    tracing::info!(
                                                        req_id = %req_id,
                                                        src_island = src_id,
                                                        dst_island = island_idx,
                                                        migrated_blocks = n,
                                                        "dst CommitP2pBlocks already committed after wait timeout; skipping CPU fallback"
                                                    );
                                                }
                                                if dst_bids.len() > n || unused_p3_slot.is_some() {
                                                    if let Some(l) = self.islands.get(island_idx) {
                                                        if let Some(dst) = l.read().as_ref() {
                                                            dst.release_reserved_p2p_blocks(
                                                                dst_bids[n..].to_vec(),
                                                                unused_p3_slot,
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        skip_reason = Some("p2p_copy_failed_or_zero");
                                        tracing::warn!(
                                            req_id = %req_id,
                                            src_island = src_id,
                                            dst_island = island_idx,
                                            blocks = n,
                                            copy_res = ?copy_res,
                                            "P2P KV copy failed; falling back to shared CPU pool"
                                        );
                                        if let Some(l) = self.islands.get(island_idx) {
                                            if let Some(dst) = l.read().as_ref() {
                                                dst.release_reserved_p2p_blocks(
                                                    dst_bids,
                                                    dst_ckpt_slot,
                                                );
                                            }
                                        }
                                    }
                                }
                                // Always release source Radix + Pool 3 pins after copy/abort completes.
                                if let Some(l) = self.islands.get(src_id) {
                                    if let Some(src) = l.read().as_ref() {
                                        src.release_p2p_src_pins(src_pin_hashes, src_ckpt_slot);
                                    }
                                }
                            }
                        }
                    } else {
                        skip_reason = Some("p2p_disabled");
                    }
                    if p2p_migrated > 0 {
                        dedup_guard.outcome = P2pMigrationOutcome::Succeeded;
                        self.router
                            .lock()
                            .record_committed_prefixes(island_idx, &hashes[..p2p_migrated.min(hashes.len())]);
                    } else {
                        let fallback_timeout = remaining().max(std::time::Duration::from_millis(500));
                        let rx_opt = self.islands.get(src_id).and_then(|src_lock| {
                            src_lock
                                .read()
                                .as_ref()?
                                .try_enqueue_export_prefix(hashes, fallback_timeout)
                        });
                        let exported = rx_opt
                            .and_then(|rx| rx.recv_timeout(fallback_timeout).ok())
                            .unwrap_or(0);
                        dedup_guard.outcome = if exported > 0 {
                            P2pMigrationOutcome::FallbackCpu
                        } else {
                            P2pMigrationOutcome::Failed
                        };
                        tracing::info!(
                            req_id = %req_id,
                            src_island = src_id,
                            dst_island = island_idx,
                            skip_reason = skip_reason.unwrap_or("unknown"),
                            exported_blocks = exported,
                            outcome = ?dedup_guard.outcome,
                            "P2P hot KV migration skipped/failed; CPU fallback result"
                        );
                    }
                }
            }
        }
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
            if let Some(island_lock) = self.islands.get(island_idx) {
                if let Some(island) = island_lock.read().as_ref() {
                    return island.abort_request(req_id.to_string());
                }
            }
        }
        // Best-effort broadcast if routing entry was already cleared or not yet recorded.
        let mut any = false;
        for island_lock in &self.islands {
            if let Some(island) = island_lock.read().as_ref() {
                if island.abort_request(req_id.to_string()) {
                    any = true;
                }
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
        self.topology_plan
            .island_plans
            .get(island_id)
            .map(|p| p.device_ids.as_slice())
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
            .map(|(id, island_lock)| {
                let guard = island_lock.read();
                let topo = self.island_topologies.get(id);
                let plan = self.topology_plan.island_plans.get(id);
                let r_state = router_snap.islands.get(id);
                let Some(island) = guard.as_ref() else {
                    return IslandStatus {
                        island_id: id,
                        device_ids: plan.map(|p| p.device_ids.clone()).unwrap_or_default(),
                        root_complex_ids: plan
                            .map(|p| p.root_complex_ids.clone())
                            .unwrap_or_default(),
                        pix_group_size: topo.map_or(0, |t| t.pix_group_size),
                        node_group_size: topo.map_or(0, |t| t.node_group_size),
                        node_group_count: topo.map_or(0, |t| t.node_group_count),
                        dual_root_complex: topo.is_some_and(|t| t.dual_root_complex),
                        dcp_intra_pix: topo.is_some_and(|t| t.dcp_intra_pix),
                        healthy: false,
                        is_idle: false,
                        uses_real_weights: false,
                        active_requests: 0,
                        queued_tokens: 0,
                        kv_usage_ratio: 0.0,
                        kv_used_blocks: 0,
                        kv_total_blocks: 0,
                        prefix_hit_tokens: 0,
                        prefix_query_tokens: 0,
                        tracked_prefix_blocks: 0,
                        routed_requests_total: r_state.map_or(0, |s| s.routed_requests_total),
                        prefix_hit_requests_total: r_state
                            .map_or(0, |s| s.prefix_hit_requests_total),
                        overload_redirects_total: r_state.map_or(0, |s| s.overload_redirects_total),
                        unhealthy_failovers_total: r_state
                            .map_or(0, |s| s.unhealthy_failovers_total),
                        cuda_graph_captures: 0,
                        cuda_graph_replays: 0,
                    };
                };
                let kv = island.kv_stats();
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

    /// True when any running DP island loaded real Safetensors weights onto GPU (`Qwen4FullGpuRunner`).
    pub fn uses_real_weights(&self) -> bool {
        !self.islands.is_empty()
            && self
                .islands
                .iter()
                .filter_map(|l| l.read().as_ref().map(EngineIsland::uses_real_weights))
                .any(|v| v)
    }

    /// True when every DP island coordinator and all its GPU worker threads are parked idle
    /// on Condvar (`BlockingSync` -> Tesla T10 P8 idle power drop).
    pub fn all_workers_idle(&self) -> bool {
        !self.islands.is_empty()
            && self
                .islands
                .iter()
                .all(|l| l.read().as_ref().is_none_or(EngineIsland::is_idle))
    }

    /// True if `libnccl.so.2` was loaded by the underlying `CudaRuntime`.
    pub fn has_nccl(&self) -> bool {
        self.runtime.has_nccl()
    }

    /// Total decode CUDA Graph captures across all DP islands (per-step count).
    pub fn cuda_graph_captures(&self) -> u64 {
        self.islands
            .iter()
            .filter_map(|l| l.read().as_ref().map(EngineIsland::cuda_graph_captures))
            .sum()
    }

    /// Total decode CUDA Graph replays across all DP islands (per-step count).
    pub fn cuda_graph_replays(&self) -> u64 {
        self.islands
            .iter()
            .filter_map(|l| l.read().as_ref().map(EngineIsland::cuda_graph_replays))
            .sum()
    }

    /// Per-GPU `(device_id, weights_vram_bytes, kv_vram_bytes)` reported after real weight loading.
    pub fn worker_vram_reports(&self) -> Vec<(i32, u64, u64)> {
        let mut out = Vec::new();
        for lock in &self.islands {
            if let Some(isl) = lock.read().as_ref() {
                out.extend_from_slice(isl.worker_vram_reports());
            }
        }
        out
    }

    /// Live `(device_id, free_bytes, total_bytes)` queried from `cudaMemGetInfo` for every GPU
    /// assigned to this engine.
    pub fn gpu_mem_info(&self) -> Vec<(i32, usize, usize)> {
        let mut out = Vec::new();
        for plan in &self.topology_plan.island_plans {
            for &dev in &plan.device_ids {
                if let Ok((free_b, total_b)) = self.runtime.mem_get_info(dev) {
                    out.push((dev, free_b, total_b));
                }
            }
        }
        out
    }

    /// Stop a single DP island cleanly (marks it unhealthy in the router first so new requests
    /// skip it, then shuts down and drops its worker threads to release GPU VRAM).
    /// Returns `Ok(true)` if the island was stopped, `Ok(false)` if already stopped or out of range.
    pub fn stop_island(&self, island_id: usize) -> Result<bool> {
        let (Some(lifecycle_lock), Some(lock)) = (
            self.island_lifecycle_locks.get(island_id),
            self.islands.get(island_id),
        ) else {
            return Ok(false);
        };
        let _lifecycle_guard = lifecycle_lock.lock();
        if lock.read().is_none() {
            return Ok(false);
        }
        // Mark unhealthy FIRST so incoming dispatches skip this island before teardown begins.
        let remaining_healthy = {
            let mut router = self.router.lock();
            router.set_island_healthy(island_id, false);
            router.snapshot().healthy_islands
        };
        if remaining_healthy == 0 {
            self.ready.store(false, Ordering::Release);
        }
        let stopped = {
            let mut guard = lock.write();
            guard.take()
        };
        let Some(island) = stopped else {
            self.router.lock().reset_island_prefixes(island_id);
            return Ok(false);
        };
        let devs = island.device_ids().to_vec();
        let drain_err = if drain_kv_on_shutdown_enabled(&self.config) {
            match island.drain_hot_kv_to_offload(0, std::time::Duration::from_secs(15)) {
                Ok((kv_blocks, pool3_ckpts)) => {
                    tracing::info!(
                        island_id,
                        kv_blocks_exported = kv_blocks,
                        pool3_ckpts_spilled = pool3_ckpts,
                        "drained hot KV and Pool 3 checkpoints before island shutdown"
                    );
                    None
                }
                Err(err) => {
                    tracing::error!(
                        island_id,
                        error = %err,
                        "failed to drain hot KV and Pool 3 checkpoints before island shutdown"
                    );
                    Some(err)
                }
            }
        } else {
            None
        };
        island.shutdown();
        drop(island);
        // Clear both tracked prefixes and stale load metrics after teardown finishes.
        self.router.lock().reset_island_prefixes(island_id);
        tracing::info!(
            island_id,
            devices = ?devs,
            remaining_healthy,
            "stopped single DP island"
        );
        if let Some(err) = drain_err {
            return Err(err);
        }
        Ok(true)
    }

    /// Restart a previously stopped DP island in-place, reusing the shared PLE table and
    /// shared Tier-3 `DiskKvOffloadStore`, then mark it healthy in the router.
    /// Returns `Ok(true)` if started, `Ok(false)` if already running, shut down, or out of range.
    pub fn start_island(&self, island_id: usize) -> Result<bool> {
        if self.shut_down.load(Ordering::Acquire) {
            return Ok(false);
        }
        let (Some(lifecycle_lock), Some(lock), Some(plan)) = (
            self.island_lifecycle_locks.get(island_id),
            self.islands.get(island_id),
            self.topology_plan.island_plans.get(island_id),
        ) else {
            return Ok(false);
        };
        let _lifecycle_guard = lifecycle_lock.lock();
        if self.shut_down.load(Ordering::Acquire) || lock.read().is_some() {
            return Ok(false);
        }
        let island = EngineIsland::start(
            plan.island_id,
            self.config.clone(),
            plan.device_ids.clone(),
            Arc::clone(&self.runtime),
            self.aot.clone(),
            self.engram_table.clone(),
            self.real_ple_table.clone(),
            Arc::clone(&self.metrics),
            Arc::clone(&self.spec_enabled),
            Some(self.router_hooks.clone()),
            Some(Arc::clone(&self.shared_disk)),
            Some(Arc::clone(&self.shared_cpu)),
            Some(Arc::clone(&self.shared_pool3_hashes)),
        )?;
        if self.shut_down.load(Ordering::Acquire) {
            island.shutdown();
            return Ok(false);
        }
        {
            let mut guard = lock.write();
            *guard = Some(island);
        }
        let healthy_now = {
            let mut router = self.router.lock();
            router.reset_island_prefixes(island_id);
            router.set_island_healthy(island_id, true);
            router.snapshot().healthy_islands
        };
        self.ready.store(true, Ordering::Release);
        tracing::info!(
            island_id,
            devices = ?plan.device_ids,
            healthy_islands = healthy_now,
            "restarted single DP island in-place"
        );
        Ok(true)
    }

    /// Return whether any KV drain or disk flush error occurred during [`Self::shutdown`].
    pub fn shutdown_drain_failed(&self) -> bool {
        self.shutdown_drain_failed.load(Ordering::Acquire)
    }

    /// Stop all running DP islands (draining hot KV + Pool 3 into shared RAM) while keeping
    /// the process alive with PLE table, shared CPU KV, and shared Pool 3 RAM intact.
    /// When `flush_to_disk` is `true`, also flushes shared CPU KV to Tier-3 disk.
    pub fn sleep_all_islands(&self, flush_to_disk: bool) -> Result<SleepSummary> {
        let total_islands = self.islands.len();
        let mut stopped_islands = 0usize;
        let mut errs: Vec<String> = Vec::new();
        for id in 0..total_islands {
            match self.stop_island(id) {
                Ok(true) => stopped_islands += 1,
                Ok(false) => {}
                Err(err) => {
                    tracing::error!(island_id = id, error = %err, "island stop drain failed during sleep");
                    errs.push(format!("island {id}: {err}"));
                }
            }
        }
        let flushed_to_disk_blocks = if flush_to_disk {
            let shared_cpu = self.shared_cpu.lock().clone();
            match shared_cpu {
                Some(cpu) => match cpu.flush_all_to_disk() {
                    Ok(n) => n,
                    Err(err) => {
                        tracing::error!(error = %err, "shared CPU KV disk flush failed during sleep");
                        errs.push(format!("disk flush: {err}"));
                        0
                    }
                },
                None => 0,
            }
        } else {
            0
        };
        if !errs.is_empty() {
            return Err(Sm75Error::Internal(format!(
                "sleep_all_islands drain failed: {}",
                errs.join("; ")
            )));
        }
        tracing::info!(
            stopped_islands,
            total_islands,
            flush_to_disk,
            flushed_to_disk_blocks,
            "Sm75Engine entered sleep mode"
        );
        Ok(SleepSummary {
            stopped_islands,
            total_islands,
            flushed_to_disk_blocks,
            disk_flush_requested: flush_to_disk,
        })
    }

    /// Start all stopped DP islands in order, reusing shared PLE/CPU/disk stores and restoring
    /// router health.
    pub fn wake_all_islands(&self) -> Result<WakeSummary> {
        let total_islands = self.islands.len();
        let mut started_islands = 0usize;
        for id in 0..total_islands {
            if self.start_island(id)? {
                started_islands += 1;
            }
        }
        let healthy_islands = self.router.lock().snapshot().healthy_islands;
        tracing::info!(
            started_islands,
            total_islands,
            healthy_islands,
            "Sm75Engine woke from sleep mode"
        );
        Ok(WakeSummary {
            started_islands,
            total_islands,
            healthy_islands,
        })
    }

    /// Cleanly shut down all DP islands and join every GPU worker thread.
    pub fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.ready.store(false, Ordering::Release);
        {
            let mut router = self.router.lock();
            for id in 0..self.islands.len() {
                router.set_island_healthy(id, false);
            }
        }
        let drain_enabled = drain_kv_on_shutdown_enabled(&self.config);
        for i in 0..self.islands.len() {
            // Serialize against concurrent `start_island`/`stop_island` so an island cannot be
            // resurrected after `shutdown()` marks `shut_down = true`.
            let _lifecycle_guard = self.island_lifecycle_locks[i].lock();
            if let Some(island) = self.islands[i].write().take() {
                if drain_enabled {
                    match island.drain_hot_kv_to_offload(0, std::time::Duration::from_secs(15)) {
                        Ok((kv_blocks, pool3_ckpts)) => {
                            tracing::info!(
                                island_id = i,
                                kv_blocks_exported = kv_blocks,
                                pool3_ckpts_spilled = pool3_ckpts,
                                "drained hot KV and Pool 3 checkpoints before engine shutdown"
                            );
                        }
                        Err(err) => {
                            self.shutdown_drain_failed.store(true, Ordering::Release);
                            tracing::error!(
                                island_id = i,
                                error = %err,
                                "failed to drain hot KV and Pool 3 checkpoints before engine shutdown"
                            );
                        }
                    }
                }
                island.shutdown();
            }
            self.router.lock().reset_island_prefixes(i);
        }
        if drain_enabled {
            let shared_cpu = self.shared_cpu.lock().clone();
            if let Some(cpu) = shared_cpu {
                match cpu.flush_all_to_disk() {
                    Ok(flushed) => {
                        tracing::info!(
                            flushed_blocks = flushed,
                            "flushed shared CPU KV offload to Tier-3 disk on shutdown"
                        );
                    }
                    Err(err) => {
                        self.shutdown_drain_failed.store(true, Ordering::Release);
                        tracing::error!(
                            error = %err,
                            "failed to flush shared CPU KV offload to Tier-3 disk on shutdown"
                        );
                    }
                }
            }
        }
        tracing::info!(
            model = %self.config.served_model_name,
            islands = self.islands.len(),
            "Sm75Engine shut down cleanly"
        );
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
        let mut agg = KvPoolStats::default();
        let mut initialized = false;
        for lock in &self.islands {
            let guard = lock.read();
            let Some(island) = guard.as_ref() else {
                continue;
            };
            let s = island.kv_stats();
            if !initialized {
                agg = s;
                initialized = true;
            } else {
                agg.total_blocks = agg.total_blocks.saturating_add(s.total_blocks);
                agg.used_blocks = agg.used_blocks.saturating_add(s.used_blocks);
                agg.cpu_kv_bytes = agg.cpu_kv_bytes.saturating_add(s.cpu_kv_bytes);
                agg.total_gpu_kv_tokens =
                    agg.total_gpu_kv_tokens.saturating_add(s.total_gpu_kv_tokens);
                agg.prefix_hit_tokens = agg.prefix_hit_tokens.saturating_add(s.prefix_hit_tokens);
                agg.prefix_query_tokens =
                    agg.prefix_query_tokens.saturating_add(s.prefix_query_tokens);
                agg.cpu_to_gpu_bytes = agg.cpu_to_gpu_bytes.saturating_add(s.cpu_to_gpu_bytes);
                agg.gpu_to_cpu_bytes = agg.gpu_to_cpu_bytes.saturating_add(s.gpu_to_cpu_bytes);
                agg.preemptions = agg.preemptions.saturating_add(s.preemptions);
            }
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

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use sm75_core::{KvCacheDType, ParallelTopology, QuantScheme};

    fn mock_dp2_engine() -> Arc<Sm75Engine> {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_model_len: -1,
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 2,
            },
            ..Default::default()
        };
        Arc::new(Sm75Engine::start(cfg, rt).expect("start mock dp2 engine"))
    }

    #[test]
    fn stop_island_marks_unhealthy_and_resets_prefix_and_load_state() {
        let engine = mock_dp2_engine();
        {
            let mut router = engine.router.lock();
            router.on_request_dispatched(0, 128, &[10, 20, 30, 40]);
            router.update_island_telemetry(0, 3, 2048, 0.75);
        }
        assert!(engine.stop_island(0).expect("stop island 0"));
        let snap = engine.router.lock().snapshot();
        let isl0 = &snap.islands[0];
        assert!(!isl0.healthy);
        assert_eq!(isl0.tracked_prefix_blocks, 0);
        assert_eq!(isl0.active_requests, 0);
        assert_eq!(isl0.queued_tokens, 0);
        assert_eq!(isl0.kv_usage_ratio, 0.0);

        // Second stop is a no-op returning Ok(false).
        assert!(!engine.stop_island(0).expect("stop island 0 again"));
        engine.shutdown();
    }

    #[test]
    fn shutdown_vs_concurrent_start_island_never_resurrects() {
        let engine = mock_dp2_engine();
        assert!(engine.stop_island(1).expect("stop island 1"));

        let e_start = Arc::clone(&engine);
        let e_shut = Arc::clone(&engine);
        let h_start = std::thread::spawn(move || e_start.start_island(1));
        let h_shut = std::thread::spawn(move || e_shut.shutdown());

        let _ = h_start.join().expect("join start_island");
        h_shut.join().expect("join shutdown");

        // Regardless of interleaving, after shutdown() completes no island may remain running
        // and no subsequent start_island may resurrect one.
        assert!(!engine.start_island(1).expect("start after shutdown"));
        assert!(engine.shut_down.load(Ordering::Acquire));
        for lock in &engine.islands {
            assert!(lock.read().is_none());
        }
        assert!(!engine.is_ready());
    }

    #[test]
    fn sleep_and_wake_all_islands_preserve_shared_offload_and_restore_health() {
        let engine = mock_dp2_engine();
        // Verify drain helper respects default config (cpu_kv_offload_gib > 0.0).
        assert!(drain_kv_on_shutdown_enabled(&engine.config));

        // Ensure shared CPU offload store is initialized and populated with a hot KV block.
        let shared_cpu = {
            let guard = engine.shared_cpu.lock();
            guard.clone()
        };
        if let Some(cpu) = shared_cpu.as_ref() {
            let payload = vec![0xA5u8; 64];
            let _ = cpu.save_block_bytes(4242, &payload);
        }

        let sleep = engine
            .sleep_all_islands(false)
            .expect("sleep_all_islands should succeed");
        assert_eq!(sleep.stopped_islands, 2);
        assert_eq!(sleep.total_islands, 2);
        assert!(!sleep.disk_flush_requested);
        assert!(!engine.is_ready());
        let snap_sleeping = engine.router.lock().snapshot();
        assert_eq!(snap_sleeping.healthy_islands, 0);
        for lock in &engine.islands {
            assert!(lock.read().is_none());
        }
        if let Some(cpu) = shared_cpu.as_ref() {
            assert!(
                cpu.is_committed(4242),
                "hot KV block must survive sleep_all_islands in shared CPU offload"
            );
        }

        let wake = engine
            .wake_all_islands()
            .expect("wake_all_islands should succeed");
        assert_eq!(wake.started_islands, 2);
        assert_eq!(wake.total_islands, 2);
        assert_eq!(wake.healthy_islands, 2);
        assert!(engine.is_ready());
        let snap_awake = engine.router.lock().snapshot();
        assert_eq!(snap_awake.healthy_islands, 2);
        for lock in &engine.islands {
            assert!(lock.read().is_some());
        }
        if let Some(cpu) = shared_cpu.as_ref() {
            assert!(
                cpu.is_committed(4242),
                "hot KV block must remain committed after wake_all_islands"
            );
        }

        engine.shutdown();
        assert!(!engine.shutdown_drain_failed());
    }
}
