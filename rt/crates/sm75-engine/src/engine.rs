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
//! `spec_enabled`, `shutdown`) directly compatible with `sm75-server`'s `RequestExecutor`.

use crate::island::{EngineIsland, IslandRouterHooks};
use crate::worker::{
    emit_stage_timing, last_live_runtime_facts, reset_live_runtime_facts, DeferredPleLoad,
    LiveRuntimeFacts, P2pDomainTopology, WorkerPool,
};
use parking_lot::Mutex;
use sm75_core::metrics::SsdKvMetricsSnapshot as CoreSsdKvMetricsSnapshot;
use sm75_core::{
    detect_host_ram_gib, DecodedImage, DpKvP2pMode, EngineHandle, EngineMetrics, KvOffloadMode,
    KvPoolStats, ModelArch, RequestId, Result, SamplingParams, Sm75Config, Sm75Error, SpecMode,
    TokenDelta, VisionBatch,
};
use sm75_cuda::{CudaRuntime, P2pTopologyMatrix, PeerKvDomain, DEFAULT_MOCK_T10_MEM_BYTES};
use sm75_kvcache::capacity::estimate_runtime_vram_overhead_bytes;
use sm75_kvcache::disk_v5_coord::default_ssd_staging_budget_bytes;
use sm75_kvcache::radix::{build_mm_block_salts, compute_block_hashes_with_mm_salts};
use sm75_kvcache::state_tier::ple_ram_reserve_bytes_for_arch;
use sm75_kvcache::{
    compute_auto_capacity, estimate_available_kv_bytes_per_rank, AdmissionPolicy, KvPoolLayout,
    L2HostPoolConfig, L2HostSlabPool, SsdKvMetricsSnapshot, TinyLfuAdmissionFilter,
    V5DiskPrefixStore, V5WriteCoordinator, DEFAULT_PAGE_SIZE,
};
use sm75_loader::PinnedEngramTable;
use sm75_models::common::kv_tier::{
    register_ssd_l2_pool_for_coord, unregister_ssd_l2_pool_for_coord,
};
use sm75_models::{
    is_real_safetensors_dir, try_load_aot_library, RealPleDiskTable, Sm75AotLibrary,
};
use sm75_scheduler::dp_router::{CostModelParams, DpRouterSnapshot, P2pLinkClass, PeerHint};
use sm75_scheduler::{DpIslandRouter, IncomingRequest, PrefillCoalesceConfig, RouteDecision};
use sm75_vision::{
    spawn_preencode_vision, Qwen3VisionTransformer, VisionEmbedCache, VisionPreencodeHandle,
    VisionResidencyMode,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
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

        let expected_pix_group_size = normalized
            .effective_tuning
            .as_ref()
            .map(|e| e.pix_group_size)
            .filter(|&g| g >= 1)
            .or_else(|| normalized.tuning.pix_group_size.filter(|&g| g >= 1))
            .unwrap_or_else(|| {
                if tp == 8 {
                    4
                } else if tp == 4 {
                    2
                } else {
                    tp
                }
            });
        let rc_group_span = expected_pix_group_size.max(4);
        let mut island_plans = Vec::with_capacity(dp as usize);
        for island_id in 0..(dp as usize) {
            let start_dev = (island_id * (tp as usize)) as i32;
            let device_ids: Vec<i32> = (start_dev..start_dev + (tp as i32)).collect();
            let mut root_complex_ids: Vec<u32> = device_ids
                .iter()
                .map(|&d| if d >= 0 { (d as u32) / rc_group_span } else { 0 })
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

        let dual_root_complex = world_size > rc_group_span;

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

/// Aggregate cold-start stage timings recorded during `Sm75Engine::start_with_resources` (C-501).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EngineStartupTimings {
    pub ple_ram_ms: f64,
    pub kv_alloc_ms: f64,
    pub cpu_offload_init_ms: f64,
    pub cudagraph_warmup_ms: f64,
    pub engine_ready_ms: f64,
}

/// Top-level VLLM-SM75-RT multi-GPU inference engine.
pub struct Sm75Engine {
    config: Sm75Config,
    topology_plan: EngineTopologyPlan,
    island_topologies: Vec<P2pDomainTopology>,
    runtime: Arc<CudaRuntime>,
    metrics: Arc<EngineMetrics>,
    spec_enabled: bool,
    ssd_coord: Option<Arc<V5WriteCoordinator>>,
    ssd_drained_ok: AtomicBool,
    l2_pool: Arc<L2HostSlabPool>,
    admission_filter: Arc<TinyLfuAdmissionFilter>,
    peer_kv_domain: Option<Arc<PeerKvDomain>>,
    vision_embed_cache: Arc<VisionEmbedCache>,
    islands: Vec<EngineIsland>,
    router: Arc<Mutex<DpIslandRouter>>,
    request_routing: Arc<Mutex<HashMap<RequestId, (usize, u64)>>>,
    last_route_decision: Mutex<Option<RouteDecision>>,
    startup_timings: EngineStartupTimings,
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
    VisionEmbedCache::from_config_with_ssd_dir(cfg, ssd_dir, None)
}

fn resolve_dp_kv_p2p_mode_from_env() -> DpKvP2pMode {
    match std::env::var("SM75_DP_KV_P2P") {
        Ok(raw) => DpKvP2pMode::parse_str(&raw).unwrap_or(DpKvP2pMode::Auto),
        Err(_) => DpKvP2pMode::Auto,
    }
}

/// Build the ONE global Manager-owned [`L2HostSlabPool`] shared across all DP islands
/// (`0 B` pinned at startup, anti-inversion sized via [`KvOffloadMode::resolve_gib`]).
fn build_shared_l2_host_slab_pool(
    cfg: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
    topology_plan: &EngineTopologyPlan,
    has_ssd: bool,
) -> Arc<L2HostSlabPool> {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let host_ram_bytes = ((detect_host_ram_gib().max(16.0)) * GIB) as u64;
    let ple_ram_bytes = ple_ram_reserve_bytes_for_arch(cfg.arch);
    let gpu_kv_total_bytes = topology_plan
        .estimated_kv_bytes_per_rank
        .saturating_mul(topology_plan.tp.max(1) as u64);
    let mode_hint = std::env::var("SM75_KV_OFFLOAD_MODE").ok();
    let mode = KvOffloadMode::from_legacy_gb(cfg.cpu_kv_offload_gib as f64, mode_hint.as_deref());
    let resolved_gib = mode.resolve_gib(host_ram_bytes, ple_ram_bytes, gpu_kv_total_bytes, 0);

    let kv_layout = KvPoolLayout::compute(cfg, DEFAULT_PAGE_SIZE);
    let tp_usize = cfg.topology.tp.max(1) as usize;
    let kv_block_bytes = (kv_layout.decoupled_page_bytes as usize)
        .saturating_mul(tp_usize)
        .max(4096);
    let raw_state_per_rank = kv_layout
        .gdn_slot_bytes_per_rank
        .saturating_add(kv_layout.ple_slot_bytes_per_rank)
        .max(kv_layout.swa_ring_slot_bytes_per_rank);
    let state_slot_bytes = (raw_state_per_rank as usize)
        .saturating_mul(tp_usize)
        .max(4096);

    let base_budget_bytes = if resolved_gib > 0.0 {
        (resolved_gib * GIB) as u64
    } else if has_ssd {
        // Reserve ClassB-only staging budget (0 B pinned at boot!) when L2 offload is Off but L3 SSD is On.
        512 * 1024 * 1024
    } else {
        0
    };
    let (max_kv_slots, max_state_slots) = if resolved_gib > 0.0 {
        let state_share = (base_budget_bytes / 6) as usize;
        let kv_share = base_budget_bytes.saturating_sub(state_share as u64) as usize;
        let kv_slots = (kv_share / kv_block_bytes).min(262_144);
        let state_slots = (state_share / state_slot_bytes).clamp(4, 256);
        (kv_slots, state_slots)
    } else {
        (0, 0)
    };
    L2HostSlabPool::new(
        runtime,
        L2HostPoolConfig {
            total_budget_bytes: base_budget_bytes.max(64 * 1024 * 1024),
            kv_block_bytes,
            max_kv_slots,
            state_slot_bytes,
            max_state_slots,
            max_cached_staging_bufs: 16,
            admission: AdmissionPolicy::default(),
            ..Default::default()
        },
    )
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
    /// Start `Sm75Engine` with default resource discovery (honoring `effective_tuning.aot_lib_path`
    /// & `effective_tuning.humming_lib_path` on RealCuda, clean `MockCpu` execution on `MockCpu`).
    pub fn start(cfg: Sm75Config, runtime: Arc<CudaRuntime>) -> Result<Self> {
        let aot = if !runtime.is_mock() {
            let aot_override = cfg
                .effective_tuning
                .as_ref()
                .and_then(|e| e.aot_lib_path.as_deref())
                .or(cfg.tuning.aot_lib_path.as_deref());
            let humming_override = cfg
                .effective_tuning
                .as_ref()
                .and_then(|e| e.humming_lib_path.as_deref())
                .or(cfg.tuning.humming_lib_path.as_deref());
            let load_res = if aot_override.is_some() || humming_override.is_some() {
                Sm75AotLibrary::load_default_with_overrides(
                    aot_override.map(std::path::Path::new),
                    humming_override.map(std::path::Path::new),
                )
            } else {
                try_load_aot_library()
            };
            match load_res {
                Ok(lib) => Some(Arc::new(lib)),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        aot_override = ?aot_override,
                        humming_override = ?humming_override,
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
        let t_engine_start = Instant::now();
        sm75_models::reset_startup_model_timings();
        reset_live_runtime_facts();
        if !runtime.is_mock() {
            sm75_loader::model_pack::reset_pack_commit_ready_gate();
        }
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
        let mut topology_plan = EngineTopologyPlan::from_config_with_gpu_mem(&cfg, gpu_mem_hint)?;
        // On multi-island (DP > 1) real-GPU deployments with >= 4 GPUs, apply NUMA + PCIe-switch
        // optimal logical rank ordering BEFORE partitioning islands so interleaved PCIe BDF layouts
        // (e.g. [0,2,4,6,1,3,5,7]) place each TP island strictly inside one NUMA socket & PIX pairs.
        let mut global_p2p_matrix: Option<P2pTopologyMatrix> = None;
        if !runtime.is_mock() && dp > 1 && required_gpus >= 4 {
            let all_devs: Vec<i32> = (0..required_gpus as i32).collect();
            match P2pTopologyMatrix::probe(&runtime, &all_devs) {
                Ok(global_p2p) => {
                    let ordered_devs = global_p2p.compute_optimal_rank_order(Some(&runtime));
                    if ordered_devs.len() == required_gpus && ordered_devs != all_devs {
                        let logical_to_physical: Vec<(usize, i32)> =
                            ordered_devs.iter().copied().enumerate().collect();
                        tracing::info!(
                            dp,
                            tp,
                            original_devices = ?all_devs,
                            ordered_devices = ?ordered_devs,
                            logical_to_physical = ?logical_to_physical,
                            "reordered global DP island physical GPU assignments to align NUMA sockets and PIX pairs"
                        );
                        for (island_id, plan) in topology_plan.island_plans.iter_mut().enumerate() {
                            let start = island_id * tp;
                            plan.device_ids = ordered_devs[start..start + tp].to_vec();
                        }
                    }
                    global_p2p_matrix = Some(global_p2p);
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "global DP rank-order probe skipped; using sequential island device assignment"
                    );
                }
            }
        }
        if !topology_plan.all_islands_disjoint() {
            return Err(Sm75Error::InvalidConfig(
                "DP island physical GPU assignments must be pairwise disjoint".to_string(),
            ));
        }

        // Optional Phase-3 PIX-only L1.5 cross-DP direct GPU<->GPU P2P domain (0 B VRAM tax!).
        let dp_kv_p2p_mode = resolve_dp_kv_p2p_mode_from_env();
        let peer_kv_domain: Option<Arc<PeerKvDomain>> = if dp > 1 {
            let island_dev_groups: Vec<Vec<i32>> = topology_plan
                .island_plans
                .iter()
                .map(|p| p.device_ids.clone())
                .collect();
            let probed = global_p2p_matrix.or_else(|| {
                let all_devs: Vec<i32> = island_dev_groups.iter().flatten().copied().collect();
                P2pTopologyMatrix::probe(&runtime, &all_devs).ok()
            });
            probed.and_then(|mat| {
                match WorkerPool::init_cross_dp_peer_kv_domain(
                    &runtime,
                    &island_dev_groups,
                    &mat,
                    dp_kv_p2p_mode,
                ) {
                    Ok(dom) => Some(dom),
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            mode = %dp_kv_p2p_mode,
                            "Phase-3 cross-DP PeerKvDomain init failed; falling back to Shared-L2"
                        );
                        None
                    }
                }
            })
        } else {
            None
        };

        let metrics = Arc::new(EngineMetrics::default());
        metrics
            .active_spec_k
            .store(cfg.spec_mode.num_draft_tokens() as u64, Ordering::Relaxed);
        let spec_enabled = !matches!(cfg.spec_mode, SpecMode::Off);

        let logical_page_size = DEFAULT_PAGE_SIZE.saturating_mul(cfg.topology.dcp.max(1));
        let router = Arc::new(Mutex::new(match cfg.effective_tuning.as_ref() {
            Some(eff) => DpIslandRouter::from_effective_tuning(dp, logical_page_size, eff),
            None => DpIslandRouter::new(dp, logical_page_size),
        }));
        let request_routing = Arc::new(Mutex::new(HashMap::new()));
        let router_hooks = IslandRouterHooks {
            router: Arc::clone(&router),
            request_routing: Arc::clone(&request_routing),
        };

        // Overlap `RealPleDiskTable::open_deferred_with_ram_mode` concurrently with L3 SSD open,
        // `VisionEmbedCache` setup, parallel `EngineIsland` / `WorkerPool` init, AND multi-GPU
        // weight hydration + KV pool allocation (workers join ONLY right before CUDA Graph warmup).
        let ple_ram_mode = cfg
            .effective_tuning
            .as_ref()
            .map(|e| e.ple_ram_mode)
            .or(Some(cfg.tuning.ple_ram_mode));
        let need_real_ple = !runtime.is_mock()
            && aot.is_some()
            && cfg.arch == ModelArch::Qwen4Moe35BA3B
            && is_real_safetensors_dir(&cfg.model_path);
        let deferred_ple = if need_real_ple {
            sm75_core::metrics::emit_startup_stage("stage_start", "ple_ram", None, None, None);
            match RealPleDiskTable::open_deferred_with_ram_mode(&cfg.model_path, ple_ram_mode) {
                Ok(tbl) => DeferredPleLoad::from_async_table(tbl),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        model_path = %cfg.model_path,
                        "RealPleDiskTable not loaded (checkpoint may omit PLE); continuing without PLE"
                    );
                    DeferredPleLoad::ready(None, 0.0)
                }
            }
        } else {
            DeferredPleLoad::ready(None, 0.0)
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

        // ONE global Manager-owned `Arc<L2HostSlabPool>` + `Arc<TinyLfuAdmissionFilter>` shared
        // across ALL DP islands (`0 B` pinned at boot! Eliminates per-island & ghost slab leaks).
        let l2_pool =
            build_shared_l2_host_slab_pool(&cfg, &runtime, &topology_plan, shared_ssd.is_some());
        let admission_filter = Arc::new(TinyLfuAdmissionFilter::new(AdmissionPolicy::default()));
        if let Some(ref coord) = ssd_coord {
            register_ssd_l2_pool_for_coord(coord, &l2_pool);
        }
        {
            let l2_snap = l2_pool.stats();
            let page_b = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE)
                .decoupled_page_bytes
                .max(1);
            let cap_tokens =
                (l2_snap.budget_limit_bytes / page_b).saturating_mul(logical_page_size as u64);
            metrics.set_cpu_kv_capacity(l2_snap.budget_limit_bytes, cap_tokens, 0);
            metrics.set_cpu_kv_resident_bytes(l2_snap.allocated_pinned_bytes);
        }

        // Initialize shared multimodal VisionEmbedCache (RAM LRU + optional `<ssd_dir>/v5/mm`).
        let vision_embed_cache = Arc::new(build_vision_embed_cache(
            &cfg,
            ssd_dir_opt.as_deref().map(std::path::Path::new),
        ));
        let prefill_coalesce = cfg
            .effective_tuning
            .as_ref()
            .map(PrefillCoalesceConfig::from_effective)
            .unwrap_or_else(PrefillCoalesceConfig::from_env);
        let vision_residency_mode = if cfg.vision_enabled {
            VisionResidencyMode::resolve_from_config(&cfg)
        } else {
            VisionResidencyMode::Disabled
        };

        // Parallelize `DP > 1` island initialization via `std::thread::scope` while preserving
        // deterministic `0..dp` island ordering and tearing down siblings cleanly on any error.
        if !runtime.is_mock() {
            sm75_core::metrics::emit_startup_stage("stage_start", "weights", None, None, None);
        }
        let island_results: Vec<Result<EngineIsland>> = if topology_plan.island_plans.len() > 1 {
            std::thread::scope(|s| {
                let handles: Vec<_> = topology_plan
                    .island_plans
                    .iter()
                    .map(|island_plan| {
                        let island_id = island_plan.island_id;
                        let cfg_i = cfg.clone();
                        let dev_ids = island_plan.device_ids.clone();
                        let rt_i = Arc::clone(&runtime);
                        let aot_i = aot.clone();
                        let eng_i = engram_table.clone();
                        let ple_i = Arc::clone(&deferred_ple);
                        let met_i = Arc::clone(&metrics);
                        let spec_i = spec_enabled;
                        let hooks_i = Some(router_hooks.clone());
                        let ssd_i = shared_ssd.clone();
                        let vis_i = Some(Arc::clone(&vision_embed_cache));
                        let l2_i = Some(Arc::clone(&l2_pool));
                        let adm_i = Some(Arc::clone(&admission_filter));
                        let p2p_i = peer_kv_domain.clone();
                        s.spawn(move || {
                            EngineIsland::start_with_shared_tiers(
                                island_id, cfg_i, dev_ids, rt_i, aot_i, eng_i, ple_i, met_i,
                                spec_i, hooks_i, ssd_i, vis_i, l2_i, adm_i, p2p_i,
                            )
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(Sm75Error::Internal(
                                "EngineIsland startup thread panicked".to_string(),
                            ))
                        })
                    })
                    .collect()
            })
        } else {
            topology_plan
                .island_plans
                .iter()
                .map(|island_plan| {
                    EngineIsland::start_with_shared_tiers(
                        island_plan.island_id,
                        cfg.clone(),
                        island_plan.device_ids.clone(),
                        Arc::clone(&runtime),
                        aot.clone(),
                        engram_table.clone(),
                        Arc::clone(&deferred_ple),
                        Arc::clone(&metrics),
                        spec_enabled,
                        Some(router_hooks.clone()),
                        shared_ssd.clone(),
                        Some(Arc::clone(&vision_embed_cache)),
                        Some(Arc::clone(&l2_pool)),
                        Some(Arc::clone(&admission_filter)),
                        peer_kv_domain.clone(),
                    )
                })
                .collect()
        };

        let mut islands = Vec::with_capacity(dp);
        let mut first_island_err: Option<Sm75Error> = None;
        for res in island_results {
            match res {
                Ok(island) => islands.push(island),
                Err(err) => {
                    if first_island_err.is_none() {
                        first_island_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_island_err {
            if !runtime.is_mock() {
                sm75_loader::model_pack::request_cancel_pending_pack_commits();
                let _ = sm75_loader::model_pack::wait_pending_pack_commits(
                    std::time::Duration::from_secs(5),
                );
            }
            for island in &islands {
                island.shutdown();
            }
            return Err(err);
        }

        let (_, ple_ram_ms) = deferred_ple.wait();
        if need_real_ple {
            emit_stage_timing("ple_ram", ple_ram_ms, None);
        }

        // Reuse each island's authoritative post-`enable_all_peers`, post-SM-UVA-canary,
        // post-rank-reordering `P2pDomainTopology` directly (never re-probing or clobbering
        // sysfs-probed `pix_group_size` / NUMA domains!).
        let mut island_topologies = Vec::with_capacity(islands.len());
        for (idx, island) in islands.iter().enumerate() {
            let domain = island.p2p_domain_topology().clone();
            if let Some(plan) = topology_plan.island_plans.get_mut(idx) {
                plan.device_ids = island.device_ids().to_vec();
                let mut probed_rcs: Vec<u32> = domain
                    .ranks
                    .iter()
                    .map(|r| r.physical_node_group_id)
                    .collect();
                probed_rcs.sort_unstable();
                probed_rcs.dedup();
                if !probed_rcs.is_empty() {
                    plan.root_complex_ids = probed_rcs;
                }
            }
            island_topologies.push(domain);
        }
        if let Some(first_topo) = island_topologies.first() {
            topology_plan.expected_pix_group_size = first_topo.pix_group_size;
            topology_plan.dual_root_complex =
                island_topologies.iter().any(|t| t.dual_root_complex);
        }

        // Calibrate `DpIslandRouter` with probed interconnect link class and model-aware KV bytes/token
        // (preserving SM75 Tesla T10 `prefill_tokens_per_ms = 8.0`).
        let link_class = if !island_topologies.is_empty()
            && island_topologies
                .iter()
                .all(|t| t.all_pairs_connected && !t.dual_root_complex)
        {
            P2pLinkClass::PixPhb
        } else {
            P2pLinkClass::SysQpi
        };
        let kv_layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        let model_bytes_per_token = ((kv_layout.decoupled_page_bytes as f64)
            * (cfg.topology.tp.max(1) as f64))
            / (logical_page_size.max(1) as f64);
        let pix_p2p_active = peer_kv_domain
            .as_ref()
            .is_some_and(|d| d.is_enabled())
            && link_class == P2pLinkClass::PixPhb;
        {
            let mut r = router.lock();
            r.set_link_class(link_class);
            r.set_dp_kv_p2p_enabled(pix_p2p_active);
            r.set_cost_model(CostModelParams::for_bytes_per_token(model_bytes_per_token));
        }

        let kv_alloc_ms = islands
            .iter()
            .map(EngineIsland::kv_alloc_ms)
            .fold(0.0_f64, f64::max);
        let cpu_offload_init_ms = islands
            .iter()
            .map(EngineIsland::cpu_offload_init_ms)
            .fold(0.0_f64, f64::max);
        let cudagraph_warmup_ms = islands
            .iter()
            .map(EngineIsland::cudagraph_warmup_ms)
            .fold(0.0_f64, f64::max);
        let engine_ready_ms = t_engine_start.elapsed().as_secs_f64() * 1000.0;
        let (model_ple_ram_ms, model_timing) = sm75_models::last_startup_model_timings();
        let (load_source, pack_or_io_ms, h2d_quant_ms, model_kv_alloc_ms) = match model_timing {
            Some(mt) => (
                mt.load_source,
                mt.pack_or_io_ms,
                mt.h2d_quant_ms,
                mt.kv_alloc_ms,
            ),
            None => (
                if runtime.is_mock() {
                    "mock".to_string()
                } else {
                    "safetensors".to_string()
                },
                0.0,
                0.0,
                0.0,
            ),
        };
        let merged_ple_ram_ms = ple_ram_ms.max(model_ple_ram_ms);
        let merged_kv_alloc_ms = if model_kv_alloc_ms > 0.0 {
            model_kv_alloc_ms
        } else {
            kv_alloc_ms
        };
        let metrics_timings = sm75_core::metrics::StartupTimingSnapshot {
            load_source,
            ple_ram_ms: merged_ple_ram_ms,
            pack_or_io_ms,
            h2d_quant_ms,
            kv_alloc_ms: merged_kv_alloc_ms,
            cudagraph_warmup_ms,
            vision_load_ms: 0.0,
            total_load_ms: engine_ready_ms,
        };
        metrics.set_startup_timings(metrics_timings.clone());
        sm75_core::metrics::emit_startup_stage(
            "startup_complete",
            "total",
            Some(metrics_timings.load_source.as_str()),
            Some(engine_ready_ms),
            Some(&metrics_timings),
        );
        emit_stage_timing("engine_ready", engine_ready_ms, None);
        let startup_timings = EngineStartupTimings {
            ple_ram_ms: merged_ple_ram_ms,
            kv_alloc_ms: merged_kv_alloc_ms,
            cpu_offload_init_ms,
            cudagraph_warmup_ms,
            engine_ready_ms,
        };

        let engine = Self {
            config: cfg,
            topology_plan,
            island_topologies,
            runtime,
            metrics,
            spec_enabled,
            ssd_coord,
            ssd_drained_ok: AtomicBool::new(true),
            l2_pool,
            admission_filter,
            peer_kv_domain,
            vision_embed_cache,
            islands,
            router,
            request_routing,
            last_route_decision: Mutex::new(None),
            startup_timings,
            ready: AtomicBool::new(true),
            shut_down: AtomicBool::new(false),
        };

        // Unblock deferred post-ready `.sm75pack` background committers ONLY after KV allocation,
        // CUDA Graph warmup, and engine readiness are complete (zero `/health` startup stall!).
        if !engine.runtime.is_mock() {
            sm75_loader::model_pack::notify_engine_ready_for_pack_commits();
        }

        // Emit vLLM-compatible startup KV capacity lines parsed by Ultra console.
        let agg_stats = engine.kv_stats();
        for line in agg_stats.vllm_compat_startup_lines() {
            tracing::info!(target: "sm75_engine::startup", "{line}");
        }
        let island_devices: Vec<&[i32]> =
            engine.islands.iter().map(EngineIsland::device_ids).collect();
        let host_ram_gib = detect_host_ram_gib();
        let runtime_vram_overhead_mib =
            estimate_runtime_vram_overhead_bytes(&engine.config, gpu_mem_hint) / (1024 * 1024);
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
            pix_group_size = engine.topology_plan.expected_pix_group_size,
            q_heads_per_rank = engine.topology_plan.q_heads_per_rank,
            kv_heads_per_rank = engine.topology_plan.kv_heads_per_rank,
            kv_replication_factor = engine.topology_plan.kv_replication_factor,
            dcp_qsa_packed_m = engine.topology_plan.dcp_qsa_packed_m,
            local_experts_per_rank = engine.topology_plan.local_experts_per_rank,
            dual_root_complex = engine.topology_plan.dual_root_complex,
            runtime_vram_overhead_mib,
            host_ram_gib = format_args!("{host_ram_gib:.1}"),
            muse_radix_slots = engine.config.muse_radix_slots,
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
        let (island_idx, net_unmatched_cleanup, peer_hint, incoming) = self.prepare_routed_request(
            req_id,
            prompt_tokens,
            sampling,
            vision_batch,
            vision_token_positions,
        )?;
        let req_id_cleanup = incoming.request_id.clone();
        match self.islands[island_idx]
            .submit_bounded_with_grammar_and_hint(incoming, grammar, peer_hint)
        {
            Ok(rx) => Ok(rx),
            Err(err) => {
                // Fixed lock order: `request_routing` -> `router` (matches `island.rs` & `prepare_routed_request`).
                let mut routing = self.request_routing.lock();
                let mut router = self.router.lock();
                routing.remove(&req_id_cleanup);
                router.on_request_finished(island_idx, net_unmatched_cleanup);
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
        let (island_idx, net_unmatched_cleanup, peer_hint, incoming) = self.prepare_routed_request(
            req_id,
            prompt_tokens,
            sampling,
            vision_batch,
            vision_token_positions,
        )?;
        let req_id_cleanup = incoming.request_id.clone();
        match self.islands[island_idx]
            .submit_unbounded_with_grammar_and_hint(incoming, grammar, peer_hint)
        {
            Ok(rx) => Ok(rx),
            Err(err) => {
                // Fixed lock order: `request_routing` -> `router` (matches `island.rs` & `prepare_routed_request`).
                let mut routing = self.request_routing.lock();
                let mut router = self.router.lock();
                routing.remove(&req_id_cleanup);
                router.on_request_finished(island_idx, net_unmatched_cleanup);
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
    ) -> Result<(usize, u64, Option<PeerHint>, IncomingRequest)> {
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

        // Precompute position-aware block hashes BEFORE locking `request_routing` and `router`
        // so routing never performs 128K-token hashing under mutexes.
        let page_size = DEFAULT_PAGE_SIZE.saturating_mul(self.config.topology.dcp.max(1));
        let precomputed_hashes = if self.islands.len() > 1 {
            let mm_block_salts = build_mm_block_salts(
                &vision_token_positions,
                tokens_per_image,
                &mm_block_hashes,
                page_size,
            );
            compute_block_hashes_with_mm_salts(&prompt_tokens, page_size, &mm_block_salts)
        } else {
            Vec::new()
        };

        // Fixed lock order: always acquire `request_routing` BEFORE `router` so `dispatch_request`
        // and `request_routing.insert()` execute atomically without deadlock against `island.rs`.
        let (island_idx, net_unmatched, decision) = {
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
            (island_idx, net_unmatched, decision)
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
        Ok((island_idx, net_unmatched, decision.peer_hint, incoming))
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

    /// Whether speculative decoding is active for this engine instance (immutable post-start).
    pub fn spec_enabled(&self) -> bool {
        self.spec_enabled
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
                let probed_root_complex_ids: Vec<u32> = topo
                    .map(|t| {
                        let mut rcs: Vec<u32> =
                            t.ranks.iter().map(|r| r.physical_node_group_id).collect();
                        rcs.sort_unstable();
                        rcs.dedup();
                        rcs
                    })
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| {
                        plan.map(|p| p.root_complex_ids.clone())
                            .unwrap_or_default()
                    });
                IslandStatus {
                    island_id: id,
                    device_ids: island.device_ids().to_vec(),
                    root_complex_ids: probed_root_complex_ids,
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

    /// Unified Manager-owned [`L2HostSlabPool`] shared across ALL DP islands (`0 B` pinned at boot).
    pub fn l2_pool(&self) -> &Arc<L2HostSlabPool> {
        &self.l2_pool
    }

    /// Unified 16 KiB TinyLFU admission filter shared across ALL DP islands.
    pub fn admission_filter(&self) -> &Arc<TinyLfuAdmissionFilter> {
        &self.admission_filter
    }

    /// Optional Phase-3 PIX-only `L1.5` cross-DP [`PeerKvDomain`] (`None` when `dp == 1`).
    pub fn peer_kv_domain(&self) -> Option<&Arc<PeerKvDomain>> {
        self.peer_kv_domain.as_ref()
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
            VisionResidencyMode::resolve_from_config(&self.config)
        }
    }

    /// Snapshot of post-probe live GPU runtime facts recorded during startup.
    pub fn live_runtime_facts(&self) -> Option<LiveRuntimeFacts> {
        last_live_runtime_facts()
    }

    /// Spawn non-blocking Rank-0 ViT pre-encoding backed by the engine's shared `VisionEmbedCache`.
    pub fn spawn_preencode_vision(
        &self,
        encoder: Arc<Qwen3VisionTransformer>,
        images: Vec<DecodedImage>,
    ) -> VisionPreencodeHandle {
        spawn_preencode_vision(encoder, images, Some(Arc::clone(&self.vision_embed_cache)))
    }

    /// Cold-start stage timings recorded during engine startup (`ple_ram_ms`, `kv_alloc_ms`,
    /// `cpu_offload_init_ms`, `cudagraph_warmup_ms`, `engine_ready_ms`).
    pub fn startup_timings(&self) -> EngineStartupTimings {
        self.startup_timings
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
        // Cancel and join any deferred post-ready `.sm75pack` background commit threads BEFORE
        // tearing down islands / dropping GPU weight `DeviceBuffer`s.
        if !self.runtime.is_mock() {
            sm75_loader::model_pack::request_cancel_pending_pack_commits();
            let _ = sm75_loader::model_pack::wait_pending_pack_commits(
                std::time::Duration::from_secs(5),
            );
        }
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
            unregister_ssd_l2_pool_for_coord(coord);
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

#[cfg(test)]
mod startup_and_routing_tests {
    use super::*;
    use sm75_core::{KvCacheDType, ParallelTopology, QuantScheme};

    #[test]
    fn dp2_parallel_startup_records_timings_and_routes_with_mm_salts() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_model_len: -1,
            max_num_seqs: 4,
            max_num_batched_tokens: 128,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 2,
            },
            ..Default::default()
        };
        let engine = Sm75Engine::start(cfg, rt).expect("parallel DP=2 mock startup");
        assert_eq!(engine.num_islands(), 2);
        assert_eq!(engine.island_device_ids(0), Some(&[0, 1, 2, 3][..]));
        assert_eq!(engine.island_device_ids(1), Some(&[4, 5, 6, 7][..]));

        let timings = engine.startup_timings();
        assert!(timings.engine_ready_ms >= 0.0 && timings.engine_ready_ms.is_finite());
        assert!(timings.kv_alloc_ms >= 0.0 && timings.kv_alloc_ms.is_finite());
        assert!(timings.cpu_offload_init_ms >= 0.0 && timings.cpu_offload_init_ms.is_finite());
        assert_eq!(timings.cudagraph_warmup_ms, 0.0);
        let metrics_st = engine
            .metrics()
            .startup_timings()
            .expect("EngineMetrics::startup_timings populated on start");
        assert_eq!(metrics_st.load_source, "mock");
        assert!(metrics_st.total_load_ms >= 0.0 && metrics_st.total_load_ms.is_finite());

        let cm = engine.router.lock().cost_model();
        assert_eq!(cm.prefill_tokens_per_ms, 8.0);
        assert!(cm.bytes_per_token > 0.0);

        // Turn 1: pure text prompt (64 tokens = 2 full 32-token logical blocks).
        let text_prompt: Vec<u32> = (100..164).collect();
        let (isl1, net1, _hint1, _) = engine
            .prepare_routed_request(
                "r1".to_string(),
                text_prompt.clone(),
                SamplingParams::default(),
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(net1, 64);
        assert_eq!(engine.l2_pool().allocated_pinned_bytes(), 0);
        // Complete Turn 1 before Turn 2 arrives (multi-turn conversation).
        engine.router.lock().on_request_finished(isl1, net1);

        // Turn 2: same Block 0 text (0..32) + Block 1 image at [36, 37] -> preserves Block 0 hit!
        let vb = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![2],
            grid_thw: vec![[1, 2, 2]],
            patch_embeds_f16: vec![1u16; 8],
            deepstack_embeds: Vec::new(),
            mrope_pos_ids: [vec![0; 64], vec![0; 64], vec![0; 64]],
            mrope_position_delta: 0,
            mm_block_hashes: vec![[0xAA; 32]],
        };
        let (isl2, net2, _hint2, _) = engine
            .prepare_routed_request(
                "r2".to_string(),
                text_prompt,
                SamplingParams::default(),
                Some(vb),
                vec![36, 37],
            )
            .unwrap();
        assert_eq!(isl2, isl1);
        assert_eq!(net2, 32); // 64 - 32 matched Block 0 tokens

        engine.shutdown();
    }
}
