use super::*;

pub(super) async fn health_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let ready = state.executor.is_ready();
    let kv = state.executor.kv_stats();
    let m = state.executor.metrics();
    let dp = state.executor.dp_telemetry();
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(HealthResponse {
            status: if ready { "ok" } else { "starting" }.to_string(),
            engine_runtime: ENGINE_RUNTIME_NAME.to_string(),
            ready,
            dp_islands: dp.as_ref().map(|d| d.num_islands),
            healthy_dp_islands: dp.as_ref().map(|d| d.healthy_islands),
            gpu_to_cpu_bytes: Some(kv.gpu_to_cpu_bytes),
            cpu_to_gpu_bytes: Some(kv.cpu_to_gpu_bytes),
            prefix_cache_hits_total: Some(m.prefix_cache_hits_total.load(Ordering::Relaxed)),
            prefix_cache_queries_total: Some(m.prefix_cache_queries_total.load(Ordering::Relaxed)),
            ssd_cache_enabled: Some(cfg.ssd_cache.is_enabled()),
        }),
    )
        .into_response()
}

pub(super) async fn models_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let dp = state.executor.dp_telemetry();
    let has_audio = state.executor.has_audio_tower();
    let (max_images, max_videos, video_fps, video_max_frames) = state.executor.media_limits();
    let mut modalities = vec!["text".to_string()];
    if cfg.vision_enabled {
        modalities.push("image".to_string());
        if max_videos > 0 {
            modalities.push("video".to_string());
        }
    }
    if has_audio {
        modalities.push("audio".to_string());
    }
    let card = ModelCard {
        id: cfg.served_model_name.clone(),
        object: "model".to_string(),
        created: state.created_ts,
        owned_by: ENGINE_RUNTIME_NAME.to_string(),
        max_model_len: resolved_max_model_len(&state),
        engine_runtime: ENGINE_RUNTIME_NAME.to_string(),
        root: cfg.model_path.clone(),
        arch: Some(arch_label(cfg.arch).to_string()),
        quant: Some(quant_label(cfg.quant).to_string()),
        modalities,
        max_images_per_prompt: Some(max_images),
        max_videos_per_prompt: Some(max_videos),
        video_fps: Some(video_fps),
        video_max_frames: Some(video_max_frames),
        dp_islands: dp.as_ref().map(|d| d.num_islands),
        spec_method: Some(cfg.spec_mode.method_name().to_string()),
    };
    (
        StatusCode::OK,
        Json(ModelsListResponse {
            object: "list".to_string(),
            data: vec![card],
        }),
    )
        .into_response()
}

pub(super) async fn metrics_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let metrics = state.executor.metrics();
    let (ctx, kv, dp) = build_metrics_render_context(&state);
    // Sync live executor SSD telemetry into `EngineMetrics` BEFORE `render_prometheus_v3`
    // renders all 7 `sm75_ssd_kv_*` families from those atomics (prevents zeroed scrapes).
    let ssd = if let Some(snap) = state.executor.ssd_kv_telemetry() {
        metrics.record_ssd_kv_metrics(&sm75_core::metrics::SsdKvMetricsSnapshot {
            used_bytes: snap.used_bytes,
            quota_bytes: snap.quota_bytes,
            restore_bytes_total: snap.restore_bytes_total,
            last_restore_mib_per_s: snap.last_restore_mib_per_s,
            hit_tokens_total: snap.hit_tokens_total,
            skipped_quota_total: snap.skipped_quota_total,
            d2_defer_timeouts_total: snap.d2_defer_timeouts_total,
        });
        snap
    } else {
        let existing = metrics.ssd_kv_metrics();
        let quota_bytes = if cfg.ssd_cache.is_enabled() && existing.quota_bytes == 0 {
            let q = cfg.ssd_cache.quota_bytes();
            metrics.record_ssd_kv_metrics(&sm75_core::metrics::SsdKvMetricsSnapshot {
                quota_bytes: q,
                ..existing
            });
            q
        } else {
            existing.quota_bytes
        };
        SsdKvTelemetrySnapshot {
            used_bytes: existing.used_bytes,
            quota_bytes,
            restore_bytes_total: existing.restore_bytes_total,
            last_restore_mib_per_s: existing.last_restore_mib_per_s,
            hit_tokens_total: existing.hit_tokens_total,
            skipped_quota_total: existing.skipped_quota_total,
            d2_defer_timeouts_total: existing.d2_defer_timeouts_total,
        }
    };
    let mut body = metrics.render_prometheus_v3(&cfg.served_model_name, &ctx);
    append_extra_prometheus_metrics(
        &mut body,
        &cfg.served_model_name,
        &metrics,
        &kv,
        &ssd,
        dp.as_ref(),
        cfg.topology.dp.max(1) as usize,
        ctx.ready,
    );
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            ),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

pub(super) async fn monitor_summary_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let (ctx, _, _) = build_metrics_render_context(&state);
    let summary = state
        .executor
        .metrics()
        .monitor_summary(&cfg.served_model_name, &ctx);
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, "no-store")],
        Json(summary),
    )
        .into_response()
}

pub(super) async fn spec_decode_get_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
) -> Response {
    let expected = state.executor.config().api_key.as_deref();
    if !check_spec_monitor_auth(&headers, expected) {
        return unauthorized_response(
            "Invalid or missing x-api-key-hash / Bearer credential for /monitor/spec_decode",
        );
    }
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, "no-store")],
        Json(build_spec_payload(&state)),
    )
        .into_response()
}

pub(super) async fn spec_decode_post_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(body): Json<SpecDecodeToggleRequest>,
) -> Response {
    let expected = state.executor.config().api_key.as_deref();
    if !check_spec_monitor_auth(&headers, expected) {
        return unauthorized_response(
            "Invalid or missing x-api-key-hash / Bearer credential for /monitor/spec_decode",
        );
    }
    if matches!(state.executor.config().spec_mode, SpecMode::Off) {
        return error_response(
            StatusCode::CONFLICT,
            "spec_not_configured",
            "speculative decoding is not configured for this server instance",
        );
    }
    let _ = state.executor.set_spec_enabled(body.enabled);
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, "no-store")],
        Json(build_spec_payload(&state)),
    )
        .into_response()
}
