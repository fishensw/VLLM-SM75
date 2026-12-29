use sm75_core::{KvPoolStats, Result as Sm75Result, Sm75Config, Sm75Error};
use sm75_engine::EngineTopologyPlan;

/// 24 GiB Turing SM75 VRAM budget (Titan RTX) used exclusively for offline `--check-config`
/// fallback when a profile exceeds 16 GiB Tesla T10 VRAM (`Sm75Error::OutOfKvBlocks`).
pub(crate) const TITAN_RTX_24GIB_BYTES: u64 = 24 * 1024 * 1024 * 1024;

pub(crate) fn plan_topology_for_check_config(cfg: &Sm75Config) -> Sm75Result<(EngineTopologyPlan, bool)> {
    match EngineTopologyPlan::from_config(cfg) {
        Ok(plan) => Ok((plan, false)),
        Err(Sm75Error::OutOfKvBlocks(_)) => {
            let plan = EngineTopologyPlan::from_config_with_gpu_mem(cfg, TITAN_RTX_24GIB_BYTES)?;
            Ok((plan, true))
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn kv_stats_from_topology_plan(cfg: &Sm75Config, plan: &EngineTopologyPlan) -> KvPoolStats {
    let cpu_kv_bytes = if cfg.cpu_kv_offload_gib > 0.0 && cfg.cpu_kv_offload_gib.is_finite() {
        ((cfg.cpu_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0) as u64
    } else {
        0
    };
    KvPoolStats {
        total_blocks: plan.total_blocks_per_island.saturating_mul(plan.dp as u64),
        used_blocks: 0,
        page_size: 16u32.saturating_mul(cfg.topology.dcp.max(1)),
        gpu_kv_bytes_per_rank: plan.estimated_kv_bytes_per_rank,
        cpu_kv_bytes,
        effective_max_model_len: plan.effective_max_model_len,
        total_gpu_kv_tokens: plan.aggregate_gpu_kv_tokens,
        max_concurrency_ratio: plan.max_concurrency_ratio,
        padding_reclaimed_bytes_per_rank: 0,
        prefix_hit_tokens: 0,
        prefix_query_tokens: 0,
        cpu_to_gpu_bytes: 0,
        gpu_to_cpu_bytes: 0,
        preemptions: 0,
    }
}


pub(crate) fn topology_plan_to_json(plan: &EngineTopologyPlan) -> serde_json::Value {
    let islands: Vec<serde_json::Value> = plan
        .island_plans
        .iter()
        .map(|isl| {
            serde_json::json!({
                "island_id": isl.island_id,
                "device_ids": isl.device_ids,
                "root_complex_ids": isl.root_complex_ids,
                "tp": isl.tp,
                "ep": isl.ep,
                "dcp": isl.dcp,
            })
        })
        .collect();
    serde_json::json!({
        "arch": plan.arch,
        "tp": plan.tp,
        "ep": plan.ep,
        "effective_ep": plan.effective_ep,
        "dcp": plan.dcp,
        "dp": plan.dp,
        "world_size": plan.world_size,
        "num_islands": plan.num_islands,
        "all_islands_disjoint": plan.all_islands_disjoint(),
        "island_plans": islands,
        "q_heads_per_rank": plan.q_heads_per_rank,
        "kv_heads_per_rank": plan.kv_heads_per_rank,
        "kv_replication_factor": plan.kv_replication_factor,
        "dcp_qsa_packed_m": plan.dcp_qsa_packed_m,
        "qsa_block_m_full": plan.qsa_block_m_full,
        "local_experts_per_rank": plan.local_experts_per_rank,
        "total_gpu_mem_bytes_per_rank": plan.total_gpu_mem_bytes_per_rank,
        "estimated_weights_and_overhead_bytes_per_rank": plan.estimated_weights_and_overhead_bytes_per_rank,
        "estimated_kv_bytes_per_rank": plan.estimated_kv_bytes_per_rank,
        "total_blocks_per_island": plan.total_blocks_per_island,
        "total_gpu_kv_tokens_per_island": plan.total_gpu_kv_tokens_per_island,
        "aggregate_gpu_kv_tokens": plan.aggregate_gpu_kv_tokens,
        "effective_max_model_len": plan.effective_max_model_len,
        "max_concurrency_ratio": (plan.max_concurrency_ratio * 100.0).round() / 100.0,
        "expected_pix_group_size": plan.expected_pix_group_size,
        "dual_root_complex": plan.dual_root_complex,
    })
}

pub(crate) fn format_ultra_combined_capacity_line(stats: &sm75_core::KvPoolStats) -> String {
    format!(
        "GPU KV cache size: {} tokens, Maximum concurrency for {} tokens per request: {:.2}x",
        stats.total_gpu_kv_tokens, stats.effective_max_model_len, stats.max_concurrency_ratio
    )
}

pub(crate) fn emit_startup_capacity_lines(stats: &sm75_core::KvPoolStats) {
    for line in stats.vllm_compat_startup_lines() {
        eprintln!("{line}");
    }
    // Single-line combined format matched verbatim by Ultra console's `standalone.mjs` regex.
    eprintln!("{}", format_ultra_combined_capacity_line(stats));
}


/// Proven 4xT10 dual-root-complex PCIe NCCL P2P defaults (`beta11` parity).
/// Without these, default NCCL disables cross-PIX P2P and falls back to CPU SHM/Socket.
pub(crate) const DEFAULT_NCCL_ENV: &[(&str, &str)] = &[
    ("NCCL_P2P_LEVEL", "SYS"),
    ("NCCL_P2P_DISABLE", "0"),
    ("NCCL_IB_DISABLE", "1"),
    ("NCCL_NET", "Socket"),
    ("NCCL_SOCKET_IFNAME", "lo"),
    ("NCCL_BUFFSIZE", "4194304"),
    ("NCCL_GIN_ENABLE", "0"),
    ("NCCL_SHM_DISABLE", "0"),
    ("NCCL_CUMEM_ENABLE", "0"),
    ("NCCL_IGNORE_CPU_AFFINITY", "1"),
];

pub(crate) fn apply_default_nccl_env_with<G, S>(mut is_set: G, mut set: S) -> Vec<(&'static str, &'static str)>
where
    G: FnMut(&str) -> bool,
    S: FnMut(&str, &str),
{
    let mut applied = Vec::new();
    for &(key, value) in DEFAULT_NCCL_ENV {
        if !is_set(key) {
            set(key, value);
            applied.push((key, value));
        }
    }
    applied
}

/// Apply proven 4xT10 PCIe NCCL P2P env defaults for any variable not already set by the user.
///
/// Must be called at the very top of `main()` before spawning worker threads (including the Tokio
/// runtime) or initializing CUDA/NCCL so `std::env::set_var` executes strictly single-threaded.
pub(crate) fn set_default_nccl_env() -> Vec<(&'static str, &'static str)> {
    let applied = apply_default_nccl_env_with(
        |k| std::env::var_os(k).is_some(),
        |k, v| std::env::set_var(k, v),
    );
    if !applied.is_empty() {
        tracing::debug!(
            defaults = ?applied,
            "applied default 4xT10 PCIe NCCL P2P environment variables"
        );
    }
    applied
}

