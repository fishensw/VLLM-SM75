use clap::Parser;
use serde_json::json;
use sm75_console::config::{normalize_ip, now_ms};
use sm75_console::hardware::read_local_pstate_state;
use sm75_console::{build_router, AppState, ConsoleConfig};
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "sm75-console",
    version = env!("CARGO_PKG_VERSION"),
    about = "VLLM-SM75-RT v0.2.2 Rust Axum 0.8 Control Plane"
)]
struct Cli {
    #[arg(long, env = "SM75_CONSOLE_HOST")]
    host: Option<String>,
    #[arg(long, env = "SM75_CONSOLE_PORT")]
    port: Option<u16>,
    #[arg(long, env = "SM75_CONSOLE_ROOT")]
    root: Option<PathBuf>,
    #[arg(long, env = "SM75_WEB_DIST_DIR")]
    web_dist: Option<PathBuf>,
    #[arg(long, env = "SM75_RT_BIN")]
    rt_bin: Option<PathBuf>,
    #[arg(long, env = "SM75_ENGINE_PORT")]
    engine_port: Option<u16>,
    #[arg(long, env = "SM75_DSH_ROOT")]
    dsh_root: Option<PathBuf>,
    #[arg(long, env = "SM75_DSH_WORKER_SCRIPT")]
    dsh_worker_script: Option<PathBuf>,
    #[arg(long, env = "SM75_DSH_MAX_WORKERS")]
    dsh_max_workers: Option<usize>,
    #[arg(long, env = "SM75_DSH_IDLE_SECS")]
    dsh_idle_secs: Option<u64>,
    #[arg(long, env = "SM75_BENCH_BROKER_SOCKET")]
    bench_socket: Option<PathBuf>,
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

fn spawn_background_tasks(state: Arc<AppState>) {
    // 1. Single 1s engine `/metrics` scraper -> TelemetryStore + SSE `metrics_tick`
    let st_metrics = Arc::clone(&state);
    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .unwrap_or_default();
        let mut ticker = tokio::time::interval(Duration::from_secs(1));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let Some(active) = st_metrics.supervisor.active_profile() else {
                continue;
            };
            if st_metrics.supervisor.phase() != "ready" {
                continue;
            }
            let url = format!("{}/metrics", st_metrics.cfg.engine_base_url());
            match client.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(text) = resp.text().await {
                        if let Some(tick) =
                            st_metrics.telemetry.observe(&active.id, &text, now_ms())
                        {
                            st_metrics.sse.emit_metrics_tick(tick);
                        }
                    }
                }
                _ => {
                    st_metrics.telemetry.mark_miss(&active.id);
                }
            }
        }
    });

    // 2. 2s passive P8-safe GPU telemetry sampler -> SSE `gpu_telemetry`
    let st_hw = Arc::clone(&state);
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(2));
        loop {
            ticker.tick().await;
            let snap = st_hw.hw.sample(false, true).await;
            st_hw.sse.emit_gpu_telemetry(json!({
                "available": snap.available,
                "time": snap.time,
                "gpus": snap.gpus,
                "pcieSampling": snap.pcie_sampling,
                "powerState": read_local_pstate_state(),
                "serverNowMs": now_ms(),
            }));
        }
    });

    // 3. 30s DSH smart idle worker reaper (respects min_warm_workers + user liveness) + expired session cleanup
    let st_reap = Arc::clone(&state);
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(30));
        loop {
            ticker.tick().await;
            st_reap
                .dsh_pool
                .reap_idle_workers_with(|uid| st_reap.db.is_user_active(uid))
                .await;
            let _ = st_reap.db.purge_expired_sessions();
        }
    });

    // 4. Optional autoStart default profile + DSH model broadcast
    let st_boot = Arc::clone(&state);
    tokio::spawn(async move {
        if let Ok(settings) = st_boot.db.get_settings(&st_boot.cfg.root_dir) {
            if settings.auto_start && !settings.default_profile.is_empty() {
                if let Ok(Some(prof)) = st_boot.db.get_profile(&settings.default_profile) {
                    tracing::info!(profile = %prof.id, "auto-starting default profile");
                    match st_boot.supervisor.apply_profile(prof).await {
                        Ok(_) => {
                            let info = sm75_console::routes::dsh_model_info_from_state(&st_boot);
                            let engine_key = st_boot.db.get_engine_api_key().unwrap_or_default();
                            st_boot
                                .dsh_pool
                                .broadcast_model_update(&info, &engine_key)
                                .await;
                        }
                        Err(err) => {
                            tracing::error!(%err, "default profile auto-start failed");
                        }
                    }
                }
            }
        }
    });

    // 5. Tier-A non-blocking DSH console boot pre-warm (runs in parallel with engine load;
    //    safely skips if no active persisted user exists yet).
    if state.cfg.dsh_prewarm {
        let st_prewarm = Arc::clone(&state);
        tokio::spawn(async move {
            let Ok(Some(user)) = st_prewarm.db.find_prewarm_candidate_user() else {
                return;
            };
            let Ok(ws) = st_prewarm
                .db
                .ensure_personal_workspace(&user.id, &user.username)
            else {
                return;
            };
            let model_info = sm75_console::routes::dsh_model_info_from_state(&st_prewarm);
            let engine_key = st_prewarm
                .db
                .get_engine_api_key()
                .ok()
                .filter(|k| !k.trim().is_empty());
            let started = st_prewarm
                .dsh_pool
                .prewarm_worker(
                    &user.id,
                    &ws.id,
                    user.role == "admin",
                    &model_info,
                    engine_key.as_deref(),
                )
                .await;
            if started {
                tracing::info!(
                    user_id = %user.id,
                    workspace_id = %ws.id,
                    "DSH Tier-A boot pre-warm worker ready"
                );
            }
        });
    }

    // 6. Startup cleanup of stale `.sm75pack.tmp-*` crash debris and orphaned `.sm75pack.lock` files
    tokio::task::spawn_blocking(|| {
        let pack_dir = std::env::var("SM75_PACK_CACHE_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "/var/cache/sm75-pack".to_string());
        let path = std::path::Path::new(&pack_dir);
        let report = sm75_loader::cache::cleanup_stale_pack_temps(path, Duration::from_secs(6 * 3600));
        let lock_report = sm75_loader::cache::cleanup_orphan_pack_locks(path);
        if report.removed_files > 0
            || report.skipped_locked > 0
            || lock_report.removed_locks > 0
        {
            tracing::info!(
                pack_dir = %pack_dir,
                removed_files = report.removed_files,
                freed_bytes = report.freed_bytes,
                skipped_locked = report.skipped_locked,
                removed_orphan_locks = lock_report.removed_locks,
                "startup .sm75pack stale temp & orphan lock cleanup complete"
            );
        }
    });
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let mut cfg = ConsoleConfig::default();
    if let Some(h) = cli.host {
        cfg.host = h;
    }
    if let Some(p) = cli.port {
        cfg.port = p;
    }
    if let Some(r) = cli.root {
        cfg.root_dir = r;
    }
    if let Some(w) = cli.web_dist {
        cfg.web_dist_dir = w;
    }
    if let Some(b) = cli.rt_bin {
        cfg.rt_bin = b;
    }
    if let Some(ep) = cli.engine_port {
        cfg.engine_port = ep;
    }
    if let Some(dr) = cli.dsh_root {
        cfg.dsh_root = dr;
    }
    if let Some(ds) = cli.dsh_worker_script {
        cfg.dsh_worker_script = ds;
    }
    if let Some(dm) = cli.dsh_max_workers {
        cfg.dsh_max_workers = dm.clamp(1, 32);
    }
    if let Some(di) = cli.dsh_idle_secs {
        cfg.dsh_idle_secs = di.clamp(60, 86_400);
    }
    if let Some(bs) = cli.bench_socket {
        cfg.bench_socket = bs;
    }

    let state = AppState::initialize(cfg.clone())
        .map_err(|e| format!("sm75-console init failed: {e}"))?;
    spawn_background_tasks(Arc::clone(&state));

    let ip: IpAddr = cfg
        .host
        .parse()
        .map(normalize_ip)
        .unwrap_or_else(|_| "0.0.0.0".parse().unwrap());
    let addr = SocketAddr::new(ip, cfg.port);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(
        addr = %addr,
        root = %cfg.root_dir.display(),
        web_dist = %cfg.web_dist_dir.display(),
        version = %cfg.version,
        "sm75-console listening"
    );

    let router = build_router(Arc::clone(&state));
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;

    tracing::info!("sm75-console shutting down; flushing telemetry, stopping downloads, SpeedTest app, DSH workers and engine");
    state.telemetry.flush_all();
    state.download_jobs.cancel_all();
    state.benchmarks.speedtest_app.shutdown().await;
    state.dsh_pool.shutdown_all().await;
    let _ = state.supervisor.stop_current().await;
    Ok(())
}
