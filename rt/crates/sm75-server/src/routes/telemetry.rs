use super::*;

pub(super) fn arch_label(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Qwen4Moe35BA3B => "qwen4_moe_35b_a3b",
        ModelArch::Qwen38Dense27B => "qwen38_dense_27b",
        ModelArch::MuseGlimmer15_30B => "muse_glimmer_1_5_30b",
    }
}

pub(super) fn quant_label(quant: QuantScheme) -> &'static str {
    match quant {
        QuantScheme::Fp8 => "fp8",
        QuantScheme::Nvfp4Mixed => "nvfp4_mixed",
    }
}

const DEFAULT_PSTATE_STATE_PATH: &str = "/tmp/pstate-state.json";
const MAX_PSTATE_STATE_BYTES: u64 = 16 * 1024;

pub(super) fn read_pstate_status_from_path(path: &Path) -> PstateMetricsView {
    let Ok(file) = std::fs::File::open(path) else {
        return PstateMetricsView::unknown();
    };
    let mut buf = String::new();
    if file
        .take(MAX_PSTATE_STATE_BYTES)
        .read_to_string(&mut buf)
        .is_err()
    {
        return PstateMetricsView::unknown();
    }
    PstateMetricsView::from_supervisor_json(&buf)
}

fn read_pstate_status() -> PstateMetricsView {
    let path = std::env::var("SM75_PSTATE_STATE_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_PSTATE_STATE_PATH));
    read_pstate_status_from_path(&path)
}

pub(super) fn build_metrics_render_context(
    state: &ServerState,
) -> (MetricsRenderContext, KvPoolStats, Option<DpTelemetrySummary>) {
    let cfg = state.executor.config();
    let kv = state.executor.kv_stats();
    let dp = state.executor.dp_telemetry();
    let ready = state.executor.is_ready();
    let spec_enabled = state.executor.spec_enabled();
    let mut ctx = MetricsRenderContext::from_config_and_kv(cfg, &kv, ready, spec_enabled);
    if let Some(ref d) = dp {
        ctx.dp_summary = Some(DpMetricsSummaryView {
            num_islands: d.num_islands,
            healthy_islands: d.healthy_islands,
            total_routed_requests: d.total_routed_requests,
            total_prefix_hits: d.total_prefix_hits,
            total_overload_redirects: d.total_overload_redirects,
            total_unhealthy_failovers: d.total_unhealthy_failovers,
        });
    }
    ctx.pstate = read_pstate_status();
    (ctx, kv, dp)
}

/// Lock-free per-request telemetry observer feeding Prometheus v3 histograms and rolling
/// Prefill/Decode rate windows on both streaming SSE and non-streaming HTTP paths.
pub(crate) struct RequestTelemetryObserver {
    metrics: Arc<EngineMetrics>,
    submitted_at: Instant,
    first_token_at: Option<Instant>,
    last_delta_at: Option<Instant>,
    decode_deltas: u32,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    finished: bool,
}

impl RequestTelemetryObserver {
    pub(crate) fn with_submitted_at(
        metrics: Arc<EngineMetrics>,
        submitted_at: Instant,
        prompt_tokens: u64,
    ) -> Self {
        Self {
            metrics,
            submitted_at,
            first_token_at: None,
            last_delta_at: None,
            decode_deltas: 0,
            prompt_tokens,
            cached_tokens: 0,
            completion_tokens: 0,
            finished: false,
        }
    }

    pub(crate) fn on_delta(&mut self, td: &TokenDelta) {
        let now = Instant::now();
        if td.prompt_tokens > 0 {
            self.prompt_tokens = td.prompt_tokens as u64;
        }
        self.cached_tokens = td.cached_tokens as u64;
        self.completion_tokens = td.completion_tokens as u64;

        let new_toks = td.token_ids.len() as u64;
        if self.first_token_at.is_none() {
            if new_toks > 0 || td.finished {
                let ttft_us = duration_to_ceil_us(now.duration_since(self.submitted_at)).max(1);
                self.metrics.observe_request_first_token(
                    ttft_us,
                    self.prompt_tokens,
                    self.cached_tokens,
                );
                self.first_token_at = Some(now);
                self.last_delta_at = Some(now);
            }
        } else if new_toks > 0 {
            let prev = self.last_delta_at.unwrap_or(now);
            let delta_us = duration_to_ceil_us(now.duration_since(prev)).max(1);
            self.metrics
                .observe_request_decode_delta(new_toks, delta_us);
            self.last_delta_at = Some(now);
            self.decode_deltas = self.decode_deltas.saturating_add(1);
        }
    }

    pub(crate) fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let Some(first) = self.first_token_at else {
            // Request was cancelled/aborted before prefill produced any delta; skip all
            // completion histograms and prefill rate windows to avoid polluting telemetry.
            return;
        };
        let now = Instant::now();
        let e2e_us = duration_to_ceil_us(now.duration_since(self.submitted_at)).max(1);
        let ttft_us = duration_to_ceil_us(first.duration_since(self.submitted_at)).max(1);
        let decode_us = if self.decode_deltas >= 1 {
            self.last_delta_at
                .map(|last| duration_to_ceil_us(last.duration_since(first)))
                .unwrap_or(0)
        } else {
            0
        };
        self.metrics.observe_request_completed(
            self.prompt_tokens,
            self.cached_tokens,
            self.completion_tokens,
            ttft_us,
            decode_us,
            e2e_us,
            0,
        );
    }

    /// Mark an abnormally terminated stream as closed without recording completion histograms.
    pub(crate) fn abort(&mut self) {
        self.finished = true;
    }
}

impl Drop for RequestTelemetryObserver {
    fn drop(&mut self) {
        self.finish();
    }
}

fn has_prom_type_header(prom: &str, metric_name: &str) -> bool {
    let needle = format!("# TYPE {metric_name} ");
    prom.lines().any(|line| line.starts_with(&needle))
}

pub(super) fn push_prom_u64_if_absent(
    out: &mut String,
    name: &str,
    kind: &str,
    help: &str,
    model_escaped: &str,
    value: u64,
) {
    if has_prom_type_header(out, name) {
        return;
    }
    out.push_str(&format!(
        "# HELP {name} {help}\n\
         # TYPE {name} {kind}\n\
         {name}{{engine=\"0\",model_name=\"{model_escaped}\"}} {value}\n"
    ));
}

fn push_prom_f64_if_absent(
    out: &mut String,
    name: &str,
    kind: &str,
    help: &str,
    model_escaped: &str,
    value: f64,
) {
    if has_prom_type_header(out, name) {
        return;
    }
    let clean = if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    };
    out.push_str(&format!(
        "# HELP {name} {help}\n\
         # TYPE {name} {kind}\n\
         {name}{{engine=\"0\",model_name=\"{model_escaped}\"}} {clean:.3}\n"
    ));
}

pub(super) fn append_extra_prometheus_metrics(
    out: &mut String,
    model_name: &str,
    metrics: &EngineMetrics,
    kv: &KvPoolStats,
    ssd: &SsdKvTelemetrySnapshot,
    dp: Option<&DpTelemetrySummary>,
    default_dp_islands: usize,
    ready: bool,
) {
    let m = escape_prom_label(model_name);
    let gpu_to_cpu = kv
        .gpu_to_cpu_bytes
        .max(metrics.cpu_kv_saved_bytes_total.load(Ordering::Relaxed));
    let cpu_to_gpu = kv
        .cpu_to_gpu_bytes
        .max(metrics.cpu_kv_restored_bytes_total.load(Ordering::Relaxed));
    let prefix_hit = kv
        .prefix_hit_tokens
        .max(metrics.prefix_cache_hits_total.load(Ordering::Relaxed));
    let prefix_query = kv
        .prefix_query_tokens
        .max(metrics.prefix_cache_queries_total.load(Ordering::Relaxed));
    out.push_str(&format!(
        "# HELP sm75_kv_offload_gpu_to_cpu_bytes_total Total KV bytes offloaded from GPU to Tier-2 CPU RAM.\n\
         # TYPE sm75_kv_offload_gpu_to_cpu_bytes_total counter\n\
         sm75_kv_offload_gpu_to_cpu_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_offload_cpu_to_gpu_bytes_total Total KV bytes restored from Tier-2 CPU RAM to GPU.\n\
         # TYPE sm75_kv_offload_cpu_to_gpu_bytes_total counter\n\
         sm75_kv_offload_cpu_to_gpu_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_offload_cpu_capacity_bytes Configured Tier-2 CPU KV offload capacity in bytes.\n\
         # TYPE sm75_kv_offload_cpu_capacity_bytes gauge\n\
         sm75_kv_offload_cpu_capacity_bytes{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_prefix_hit_tokens_total Total prefix cache hit tokens observed by KV pool.\n\
         # TYPE sm75_kv_prefix_hit_tokens_total counter\n\
         sm75_kv_prefix_hit_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_prefix_query_tokens_total Total prefix cache query tokens observed by KV pool.\n\
         # TYPE sm75_kv_prefix_query_tokens_total counter\n\
         sm75_kv_prefix_query_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n",
        gpu_to_cpu,
        cpu_to_gpu,
        kv.cpu_kv_bytes,
        prefix_hit,
        prefix_query,
    ));

    // Contract C-107: export all 7 L3 V5 SSD Prometheus metrics without duplicating headers
    // if `sm75-core/src/metrics.rs` already emitted them inside `render_prometheus_v3`.
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_used_bytes",
        "gauge",
        "Current disk usage of the L3 V5 SSD prefix cache in bytes.",
        &m,
        ssd.used_bytes,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_quota_bytes",
        "gauge",
        "Configured disk quota of the L3 V5 SSD prefix cache in bytes.",
        &m,
        ssd.quota_bytes,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_restore_bytes_total",
        "counter",
        "Total KV bytes restored from the L3 V5 SSD prefix cache.",
        &m,
        ssd.restore_bytes_total,
    );
    push_prom_f64_if_absent(
        out,
        "sm75_ssd_kv_restore_mib_per_s",
        "gauge",
        "Most recent L3 V5 SSD prefix cache restore throughput in MiB/s.",
        &m,
        ssd.last_restore_mib_per_s,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_hit_tokens_total",
        "counter",
        "Total prompt tokens served from the L3 V5 SSD prefix cache.",
        &m,
        ssd.hit_tokens_total,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_skipped_quota_total",
        "counter",
        "Total L3 V5 SSD prefix cache writes skipped due to quota exhaustion.",
        &m,
        ssd.skipped_quota_total,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_d2_defer_timeouts_total",
        "counter",
        "Total D2 write coordinator defer timeouts on the L3 V5 SSD prefix cache.",
        &m,
        ssd.d2_defer_timeouts_total,
    );

    if let Some(dp) = dp {
        out.push_str(&format!(
            "# HELP sm75_dp_island_count Number of configured DP islands.\n\
             # TYPE sm75_dp_island_count gauge\n\
             sm75_dp_island_count{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_island_healthy_count Number of healthy DP islands.\n\
             # TYPE sm75_dp_island_healthy_count gauge\n\
             sm75_dp_island_healthy_count{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_routed_requests_total Total requests routed across DP islands.\n\
             # TYPE sm75_dp_router_routed_requests_total counter\n\
             sm75_dp_router_routed_requests_total{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_prefix_hits_total Total DP router prefix-affinity hits.\n\
             # TYPE sm75_dp_router_prefix_hits_total counter\n\
             sm75_dp_router_prefix_hits_total{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_overload_redirects_total Total DP router overload redirects.\n\
             # TYPE sm75_dp_router_overload_redirects_total counter\n\
             sm75_dp_router_overload_redirects_total{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_unhealthy_failovers_total Total DP router unhealthy island failovers.\n\
             # TYPE sm75_dp_router_unhealthy_failovers_total counter\n\
             sm75_dp_router_unhealthy_failovers_total{{model_name=\"{m}\"}} {}\n",
            dp.num_islands,
            dp.healthy_islands,
            dp.total_routed_requests,
            dp.total_prefix_hits,
            dp.total_overload_redirects,
            dp.total_unhealthy_failovers,
        ));
        if !dp.islands.is_empty() {
            out.push_str(
                "# TYPE sm75_dp_island_healthy gauge\n\
                 # TYPE sm75_dp_island_idle gauge\n\
                 # TYPE sm75_dp_island_active_requests gauge\n\
                 # TYPE sm75_dp_island_queued_tokens gauge\n\
                 # TYPE sm75_dp_island_kv_usage_ratio gauge\n\
                 # TYPE sm75_dp_island_kv_used_blocks gauge\n\
                 # TYPE sm75_dp_island_kv_total_blocks gauge\n\
                 # TYPE sm75_dp_island_prefix_hit_tokens_total counter\n\
                 # TYPE sm75_dp_island_prefix_query_tokens_total counter\n\
                 # TYPE sm75_dp_island_tracked_prefix_blocks gauge\n\
                 # TYPE sm75_dp_island_routed_requests_total counter\n\
                 # TYPE sm75_dp_island_prefix_hit_requests_total counter\n\
                 # TYPE sm75_dp_island_overload_redirects_total counter\n\
                 # TYPE sm75_dp_island_unhealthy_failovers_total counter\n\
                 # TYPE sm75_dp_island_cuda_graph_captures_total counter\n\
                 # TYPE sm75_dp_island_cuda_graph_replays_total counter\n",
            );
        }
        for isl in &dp.islands {
            let id = isl.island_id;
            let healthy = u8::from(isl.healthy);
            let idle = u8::from(isl.is_idle);
            let kv_usage_ratio = if isl.kv_usage_ratio.is_finite() {
                isl.kv_usage_ratio.clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.push_str(&format!(
                "sm75_dp_island_healthy{{model_name=\"{m}\",island=\"{id}\"}} {healthy}\n\
                 sm75_dp_island_idle{{model_name=\"{m}\",island=\"{id}\"}} {idle}\n\
                 sm75_dp_island_active_requests{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_queued_tokens{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_kv_usage_ratio{{model_name=\"{m}\",island=\"{id}\"}} {:.6}\n\
                 sm75_dp_island_kv_used_blocks{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_kv_total_blocks{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_prefix_hit_tokens_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_prefix_query_tokens_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_tracked_prefix_blocks{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_routed_requests_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_prefix_hit_requests_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_overload_redirects_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_unhealthy_failovers_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_cuda_graph_captures_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_cuda_graph_replays_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n",
                isl.active_requests,
                isl.queued_tokens,
                kv_usage_ratio,
                isl.kv_used_blocks,
                isl.kv_total_blocks,
                isl.prefix_hit_tokens,
                isl.prefix_query_tokens,
                isl.tracked_prefix_blocks,
                isl.routed_requests_total,
                isl.prefix_hit_requests_total,
                isl.overload_redirects_total,
                isl.unhealthy_failovers_total,
                isl.cuda_graph_captures,
                isl.cuda_graph_replays,
            ));
        }
    } else {
        let count = default_dp_islands.max(1);
        let healthy = if ready { count } else { 0 };
        out.push_str(&format!(
            "# HELP sm75_dp_island_count Number of configured DP islands.\n\
             # TYPE sm75_dp_island_count gauge\n\
             sm75_dp_island_count{{model_name=\"{m}\"}} {count}\n\
             # HELP sm75_dp_island_healthy_count Number of healthy DP islands.\n\
             # TYPE sm75_dp_island_healthy_count gauge\n\
             sm75_dp_island_healthy_count{{model_name=\"{m}\"}} {healthy}\n"
        ));
    }
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct SpecDecodeEndpointPayload {
    #[serde(flatten)]
    base: SpecDecodeResponse,
    spec_configured: bool,
    num_speculative_tokens: u32,
}

pub(super) fn build_spec_response(state: &ServerState) -> SpecDecodeResponse {
    let cfg = state.executor.config();
    let method = cfg.spec_mode.method_name();
    let snapshot = state.executor.metrics().spec_snapshot(method);
    let enabled = state.executor.spec_enabled();
    SpecDecodeResponse {
        snapshot,
        enabled,
        desired_enabled: enabled,
        pending: false,
        auth_required: cfg.api_key.as_deref().map_or(false, |k| !k.is_empty()),
    }
}

pub(super) fn build_spec_payload(state: &ServerState) -> SpecDecodeEndpointPayload {
    let cfg = state.executor.config();
    let spec_configured = !matches!(cfg.spec_mode, SpecMode::Off);
    let num_speculative_tokens = cfg.spec_mode.num_draft_tokens();
    SpecDecodeEndpointPayload {
        base: build_spec_response(state),
        spec_configured,
        num_speculative_tokens,
    }
}
