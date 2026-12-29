use crate::cli::Cli;
use crate::config_builder::{build_config_with_detection, resolve_local_model_dir};
use crate::startup::emit_startup_capacity_lines;
use sm75_core::{EngineHandle, ModelArch, Result as Sm75Result, SamplingParams};
use sm75_cuda::CudaRuntime;
use sm75_engine::{Sm75Engine, ENGINE_RUNTIME_NAME};
use sm75_server::Sm75Tokenizer;
use sm75_tokenizer::chat::MuseGlimmerChatTemplate;
use sm75_tokenizer::{ChatEncodingOptions, ChatMessage, Qwen38ChatTemplate, Qwen4ChatEncoder};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing_subscriber::EnvFilter;

pub(crate) fn parse_u32_csv(raw: &str) -> std::result::Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        let v = s
            .parse::<u32>()
            .map_err(|_| format!("invalid integer '{s}' in CSV '{raw}'"))?;
        if v == 0 {
            return Err(format!("CSV '{raw}' contains 0; values must be >= 1"));
        }
        out.push(v);
    }
    Ok(out)
}

fn percentile_ms(sorted_ms: &[f64], pct: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ms.len() - 1) as f64) * pct).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)]
}

fn build_synthetic_prompt_tokens(tokenizer: &Sm75Tokenizer, target_len: usize) -> Vec<u32> {
    let base_text = concat!(
        "Large language model inference on SM75 Turing GPUs combines tensor parallelism, ",
        "expert parallelism, paged sparse attention, and gated delta rule recurrence to ",
        "deliver high throughput with compact NVFP4 quantization and low idle power. "
    );
    let mut chunk = tokenizer.encode_ordinary(base_text);
    if chunk.is_empty() {
        chunk = (1000u32..1064u32).collect();
    }
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let rem = target_len - out.len();
        let take = rem.min(chunk.len());
        out.extend_from_slice(&chunk[..take]);
    }
    out
}


pub(crate) async fn run_bench_real_model(
    mut cli: Cli,
    model_dir: PathBuf,
    applied_nccl_defaults: &[(&'static str, &'static str)],
) -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .init();
    if !applied_nccl_defaults.is_empty() {
        tracing::debug!(
            defaults = ?applied_nccl_defaults,
            "applied default 4xT10 PCIe NCCL P2P environment variables"
        );
    }

    let resolved_model_dir = PathBuf::from(resolve_local_model_dir(&model_dir.display().to_string()));
    cli.model = resolved_model_dir.display().to_string();

    let prompt_lens = match cli.prompt_lens.as_deref() {
        Some(csv) => match parse_u32_csv(csv) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("invalid --prompt-lens: {e}");
                return ExitCode::from(2);
            }
        },
        None => Vec::new(),
    };
    let concurrencies = match cli.concurrency_list.as_deref() {
        Some(csv) => match parse_u32_csv(csv) {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => vec![cli.concurrency.max(1)],
            Err(e) => {
                eprintln!("invalid --concurrency-list: {e}");
                return ExitCode::from(2);
            }
        },
        None => vec![cli.concurrency.max(1)],
    };
    let max_conc = concurrencies.iter().copied().max().unwrap_or(1);
    if cli.max_num_seqs < max_conc {
        cli.max_num_seqs = max_conc;
    }

    let (cfg, auto_det) = match build_config_with_detection(&cli) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("sm75-rt --bench-real-model configuration error: {msg}");
            return ExitCode::from(2);
        }
    };
    if let Some(ref det) = auto_det {
        tracing::info!(
            kind = det.kind.as_str(),
            arch = ?det.arch,
            quant = ?det.quant,
            layers = det.num_layers,
            experts = det.num_experts,
            has_mtp = det.has_mtp,
            has_vision = det.has_vision_encoder,
            "auto-detected Safetensors checkpoint"
        );
    }

    let tokenizer = match Sm75Tokenizer::from_dir(&resolved_model_dir) {
        Ok(tok) => Arc::new(tok),
        Err(err) => {
            eprintln!(
                "sm75-rt --bench-real-model failed to load tokenizer from {}: {err}",
                resolved_model_dir.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let runtime = match CudaRuntime::new_real() {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("sm75-rt --bench-real-model requires real CUDA GPUs: {err}");
            return ExitCode::FAILURE;
        }
    };

    let load_start = Instant::now();
    let engine = match Sm75Engine::start(cfg.clone(), runtime) {
        Ok(e) => Arc::new(e),
        Err(err) => {
            eprintln!("sm75-rt --bench-real-model failed to boot Sm75Engine: {err}");
            return ExitCode::FAILURE;
        }
    };
    let load_secs = load_start.elapsed().as_secs_f64();

    if !engine.uses_real_weights() {
        eprintln!(
            "sm75-rt --bench-real-model: engine did not load real GPU weights (check libvllm_sm75_aot.so & Safetensors directory)"
        );
        engine.shutdown();
        return ExitCode::FAILURE;
    }

    let kv_stats = engine.kv_stats();
    emit_startup_capacity_lines(&kv_stats);

    // ------------------------------------------------------------------
    // 1. Live Real-Weight Coherent Greedy Generation Test
    // ------------------------------------------------------------------
    let chat_msgs = [ChatMessage::user(&cli.prompt)];
    let chat_opts = ChatEncodingOptions {
        enable_thinking: cli.enable_thinking,
        add_generation_prompt: true,
        ..Default::default()
    };
    let encoded_prompt = match match cfg.arch {
        ModelArch::Qwen4Moe35BA3B => Qwen4ChatEncoder::new(&tokenizer).encode(&chat_msgs, &chat_opts),
        ModelArch::Qwen38Dense27B => {
            let tpl = tokenizer
                .chat_template()
                .and_then(|src| Qwen38ChatTemplate::new(src).ok())
                .unwrap_or_default();
            tpl.encode(&tokenizer, &chat_msgs, &chat_opts)
        }
        ModelArch::MuseGlimmer15_30B => {
            MuseGlimmerChatTemplate::default().encode(&tokenizer, &chat_msgs, &chat_opts)
        }
    } {
        Ok(enc) => enc,
        Err(err) => {
            eprintln!("failed to encode chat prompt: {err}");
            engine.shutdown();
            return ExitCode::FAILURE;
        }
    };

    let prompt_tokens = encoded_prompt.token_ids;
    let prompt_len = prompt_tokens.len();
    let stop_ids = tokenizer.special_tokens().default_stop_token_ids();
    let greedy_sampling = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        max_tokens: cli.max_new_tokens.max(1),
        stop_token_ids: stop_ids,
        seed: Some(0),
        ..Default::default()
    };

    let gen_start = Instant::now();
    let mut rx = match engine.submit_request(
        "bench-coherent-0".to_string(),
        prompt_tokens,
        greedy_sampling,
        None,
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("failed to submit coherent generation request: {err}");
            engine.shutdown();
            return ExitCode::FAILURE;
        }
    };

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut ttft_ms = 0.0f64;
    let mut first_tok_at: Option<Instant> = None;
    let mut prev_tok_at: Option<Instant> = None;
    let mut itl_ms_samples: Vec<f64> = Vec::new();
    let mut finish_reason: Option<String> = None;

    while let Some(delta) = rx.recv().await {
        let now = Instant::now();
        if !delta.token_ids.is_empty() {
            if first_tok_at.is_none() {
                ttft_ms = now.duration_since(gen_start).as_secs_f64() * 1000.0;
                first_tok_at = Some(now);
            } else if let Some(prev) = prev_tok_at {
                let dt_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
                itl_ms_samples.push(dt_ms / (delta.token_ids.len() as f64));
            }
            prev_tok_at = Some(now);
            generated_ids.extend_from_slice(&delta.token_ids);
        }
        if delta.finished {
            finish_reason = delta.finish_reason;
            break;
        }
    }
    let gen_total_s = gen_start.elapsed().as_secs_f64().max(1e-6);
    let decode_phase_s = first_tok_at
        .map(|t0| Instant::now().duration_since(t0).as_secs_f64())
        .unwrap_or(gen_total_s)
        .max(1e-6);
    let decode_tok_s = if generated_ids.len() > 1 {
        ((generated_ids.len() - 1) as f64) / decode_phase_s
    } else {
        (generated_ids.len() as f64) / gen_total_s
    };
    let generated_text = tokenizer.decode(&generated_ids, true);

    itl_ms_samples.sort_by(|a, b| a.total_cmp(b));
    let itl_avg_ms = if itl_ms_samples.is_empty() {
        0.0
    } else {
        itl_ms_samples.iter().sum::<f64>() / (itl_ms_samples.len() as f64)
    };
    let gen_ok = !generated_ids.is_empty()
        && !finish_reason
            .as_deref()
            .is_some_and(|r| r.starts_with("error:"));

    // ------------------------------------------------------------------
    // 2. Optional Prefill & Decode Throughput Sweeps (`--prompt-lens`)
    // ------------------------------------------------------------------
    let mut throughput_sweeps = Vec::new();
    let sweep_decode_tokens = cli.max_new_tokens.clamp(16, 64);

    for &plen in &prompt_lens {
        let base_prompt = build_synthetic_prompt_tokens(&tokenizer, plen as usize);
        for &conc in &concurrencies {
            let sweep_start = Instant::now();
            let mut tasks = Vec::with_capacity(conc as usize);
            for s in 0..conc {
                let eng = Arc::clone(&engine);
                let mut p_toks = base_prompt.clone();
                // Slightly perturb the first token per concurrent request for realistic distinct batches.
                if let Some(first) = p_toks.first_mut() {
                    *first = first.wrapping_add(s);
                }
                let req_id = format!("bench-p{plen}-c{conc}-r{s}");
                let sampling = SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 1,
                    max_tokens: sweep_decode_tokens,
                    seed: Some(s as u64),
                    ..Default::default()
                };
                tasks.push(tokio::spawn(async move {
                    let t_sub = Instant::now();
                    let mut rx = eng.submit_request(req_id, p_toks, sampling, None)?;
                    let mut first_at: Option<Instant> = None;
                    let mut last_at: Option<Instant> = None;
                    let mut gen_cnt = 0usize;
                    let mut err_reason: Option<String> = None;
                    while let Some(d) = rx.recv().await {
                        let now = Instant::now();
                        if !d.token_ids.is_empty() {
                            if first_at.is_none() {
                                first_at = Some(now);
                            }
                            last_at = Some(now);
                            gen_cnt += d.token_ids.len();
                        }
                        if d.finished {
                            if d.finish_reason
                                .as_deref()
                                .is_some_and(|r| r.starts_with("error:"))
                            {
                                err_reason = d.finish_reason;
                            }
                            break;
                        }
                    }
                    let ttft_s = first_at
                        .map(|t| t.duration_since(t_sub).as_secs_f64())
                        .unwrap_or_else(|| t_sub.elapsed().as_secs_f64());
                    let dec_s = match (first_at, last_at) {
                        (Some(f), Some(l)) if l > f => l.duration_since(f).as_secs_f64(),
                        _ => t_sub.elapsed().as_secs_f64().max(1e-6),
                    };
                    Sm75Result::Ok((ttft_s, dec_s, gen_cnt, err_reason))
                }));
            }

            let mut ttft_list = Vec::new();
            let mut dec_secs_list = Vec::new();
            let mut total_gen = 0usize;
            let mut sweep_err: Option<String> = None;
            for task in tasks {
                match task.await {
                    Ok(Ok((ttft_s, dec_s, gcnt, err_r))) => {
                        ttft_list.push(ttft_s);
                        dec_secs_list.push(dec_s);
                        total_gen += gcnt;
                        if sweep_err.is_none() {
                            sweep_err = err_r;
                        }
                    }
                    Ok(Err(e)) => {
                        if sweep_err.is_none() {
                            sweep_err = Some(e.to_string());
                        }
                    }
                    Err(e) => {
                        if sweep_err.is_none() {
                            sweep_err = Some(e.to_string());
                        }
                    }
                }
            }
            let wall_s = sweep_start.elapsed().as_secs_f64().max(1e-6);
            let ttft_max_s = ttft_list
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
                .max(1e-6);
            let ttft_avg_ms = if ttft_list.is_empty() {
                0.0
            } else {
                (ttft_list.iter().sum::<f64>() / (ttft_list.len() as f64)) * 1000.0
            };
            let dec_max_s = dec_secs_list
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
                .max(1e-6);
            let prefill_tok_s = ((plen as f64) * (conc as f64)) / ttft_max_s;
            let gen_after_first = total_gen.saturating_sub(conc as usize);
            let decode_tok_s_agg = if gen_after_first > 0 {
                (gen_after_first as f64) / dec_max_s
            } else {
                (total_gen as f64) / wall_s
            };
            let decode_tok_s_per_seq = decode_tok_s_agg / (conc as f64);
            let itl_ms = if decode_tok_s_per_seq > 0.0 {
                1000.0 / decode_tok_s_per_seq
            } else {
                0.0
            };

            throughput_sweeps.push(serde_json::json!({
                "prompt_len": plen,
                "concurrency": conc,
                "decode_tokens_target": sweep_decode_tokens,
                "total_generated_tokens": total_gen,
                "ttft_avg_ms": (ttft_avg_ms * 100.0).round() / 100.0,
                "ttft_max_ms": (ttft_max_s * 1000.0 * 100.0).round() / 100.0,
                "prefill_tok_per_s": (prefill_tok_s * 100.0).round() / 100.0,
                "decode_tok_per_s_agg": (decode_tok_s_agg * 100.0).round() / 100.0,
                "decode_tok_per_s_per_seq": (decode_tok_s_per_seq * 100.0).round() / 100.0,
                "itl_avg_ms": (itl_ms * 100.0).round() / 100.0,
                "wall_s": (wall_s * 1000.0).round() / 1000.0,
                "error": sweep_err,
            }));
        }
    }

    // ------------------------------------------------------------------
    // 3. P8 Idle Parking Verification & Per-GPU VRAM Snapshot
    // ------------------------------------------------------------------
    let mut workers_idle_parked = false;
    for _ in 0..50 {
        if engine.all_workers_idle() {
            workers_idle_parked = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let vram_weights_kv = engine.worker_vram_reports();
    let vram_live = engine.gpu_mem_info();
    let mut per_gpu_vram = Vec::new();
    for (idx, &(dev, free_b, total_b)) in vram_live.iter().enumerate() {
        let used_b = total_b.saturating_sub(free_b);
        let (w_b, k_b) = vram_weights_kv
            .get(idx)
            .map(|&(_, w, k)| (w, k))
            .unwrap_or((0, 0));
        per_gpu_vram.push(serde_json::json!({
            "device_id": dev,
            "weights_mib": w_b / (1024 * 1024),
            "kv_cache_mib": k_b / (1024 * 1024),
            "used_mib": used_b / (1024 * 1024),
            "free_mib": free_b / (1024 * 1024),
            "total_mib": total_b / (1024 * 1024),
        }));
    }

    let spec_snap = engine.metrics().spec_snapshot(cfg.spec_mode.method_name());
    let cuda_graph_replays = engine.cuda_graph_replays();
    let cuda_graph_captures = engine.cuda_graph_captures();
    let has_nccl = engine.has_nccl();
    let dcp_size = cfg.topology.dcp.max(1);

    let report = serde_json::json!({
        "status": if gen_ok { "passed" } else { "failed" },
        "engine_runtime": ENGINE_RUNTIME_NAME,
        "model_dir": resolved_model_dir.display().to_string(),
        "served_model_name": cfg.served_model_name,
        "topology": {
            "tp": cfg.topology.tp,
            "ep": cfg.topology.ep,
            "dcp": cfg.topology.dcp,
            "dp": cfg.topology.dp,
        },
        "dcp_size": dcp_size,
        "has_nccl": has_nccl,
        "spec_method": cfg.spec_mode.method_name(),
        "mean_accepted_tokens": (spec_snap.mean_acceptance_length * 100.0).round() / 100.0,
        "spec_decode_stats": spec_snap,
        "cuda_graph_captures": cuda_graph_captures,
        "cuda_graph_replays": cuda_graph_replays,
        "dense_quant": cfg.dense_quant.as_str(),
        "lm_head_quant": cfg.lm_head_quant.as_str(),
        "int8_sqnr_min_db": cfg.int8_sqnr_min_db,
        "kv_cache_dtype": format!("{:?}", cfg.kv_dtype),
        "moe_top_k": cfg.effective_moe_top_k(),
        "watch_your_norms_active": cfg.moe_norm_calibration,
        "startup_load_seconds": (load_secs * 100.0).round() / 100.0,
        "kv_pool_stats": kv_stats,
        "per_gpu_vram": per_gpu_vram,
        "p8_idle_check": {
            "blocking_sync_enabled": cfg.pstate_blocking_sync,
            "all_workers_parked_idle": workers_idle_parked,
        },
        "generation_test": {
            "prompt": cli.prompt,
            "prompt_tokens": prompt_len,
            "max_new_tokens": cli.max_new_tokens,
            "generated_tokens": generated_ids.len(),
            "finish_reason": finish_reason,
            "ttft_ms": (ttft_ms * 100.0).round() / 100.0,
            "itl_avg_ms": (itl_avg_ms * 100.0).round() / 100.0,
            "itl_p50_ms": (percentile_ms(&itl_ms_samples, 0.50) * 100.0).round() / 100.0,
            "itl_p95_ms": (percentile_ms(&itl_ms_samples, 0.95) * 100.0).round() / 100.0,
            "decode_tok_per_s": (decode_tok_s * 100.0).round() / 100.0,
            "e2e_tok_per_s": ((generated_ids.len() as f64 / gen_total_s) * 100.0).round() / 100.0,
            "generated_token_ids": generated_ids,
            "generated_text": generated_text,
        },
        "throughput_sweeps": throughput_sweeps,
    });

    let _ = engine.shutdown_drain();

    let json = match serde_json::to_string_pretty(&report) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to serialize benchmark JSON: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(ref out_path) = cli.bench_output_json {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Err(e) = std::fs::write(out_path, format!("{json}\n")) {
            eprintln!("failed to write {}: {e}", out_path.display());
            return ExitCode::FAILURE;
        }
    }
    println!("{json}");

    if gen_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

