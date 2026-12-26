use crate::grammar::CompiledGrammarConstraint;
use serde::{Deserialize, Serialize};
use sm75_core::{
    DecodedImage, EngineHandle, EngineMetrics, KvPoolStats, ModelArch, QuantScheme, RequestId,
    Result, SamplingParams, Sm75Config, SpecMode, TokenDelta, TokenLogprobEntry,
};
use sm75_engine::{BoxedTokenGrammar, TokenGrammarController};
use sm75_tokenizer::{ParserKind, Sm75Tokenizer};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Adapter bridging `sm75-server`'s `CompiledGrammarConstraint` + `Arc<Sm75Tokenizer>` into
/// `sm75_engine::TokenGrammarController` without introducing a circular crate dependency.
pub struct GrammarControllerAdapter {
    constraint: CompiledGrammarConstraint,
    tokenizer: Arc<Sm75Tokenizer>,
}

impl GrammarControllerAdapter {
    pub fn new(constraint: CompiledGrammarConstraint, tokenizer: Arc<Sm75Tokenizer>) -> Self {
        Self {
            constraint,
            tokenizer,
        }
    }

    pub fn into_boxed(self) -> BoxedTokenGrammar {
        Box::new(self)
    }

    pub fn inner(&self) -> &CompiledGrammarConstraint {
        &self.constraint
    }

    pub fn inner_mut(&mut self) -> &mut CompiledGrammarConstraint {
        &mut self.constraint
    }
}

impl TokenGrammarController for GrammarControllerAdapter {
    fn vocab_size(&self) -> usize {
        self.constraint.vocab_size()
    }

    fn next_token_mask(&mut self) -> Result<Option<Arc<[u32]>>> {
        self.constraint.compute_mask()
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool> {
        let out = self.constraint.commit_token(token_id, &self.tokenizer)?;
        Ok(out.stop)
    }

    fn is_finished(&self) -> bool {
        self.constraint.is_finished()
    }
}

/// Convenience helper wrapping a `CompiledGrammarConstraint` into `sm75_engine::BoxedTokenGrammar`.
pub fn adapt_compiled_grammar(
    constraint: CompiledGrammarConstraint,
    tokenizer: Arc<Sm75Tokenizer>,
) -> BoxedTokenGrammar {
    GrammarControllerAdapter::new(constraint, tokenizer).into_boxed()
}

/// Per-DP-island real telemetry snapshot bridged from `sm75_engine::IslandStatus`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DpIslandMetric {
    pub island_id: usize,
    pub device_ids: Vec<i32>,
    pub root_complex_ids: Vec<u32>,
    pub healthy: bool,
    pub is_idle: bool,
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

/// Aggregate DP router and island telemetry bridged from `Sm75Engine`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DpTelemetrySummary {
    pub num_islands: usize,
    pub healthy_islands: usize,
    pub total_routed_requests: u64,
    pub total_prefix_hits: u64,
    pub total_overload_redirects: u64,
    pub total_unhealthy_failovers: u64,
    pub islands: Vec<DpIslandMetric>,
}

/// Unified inference request submitted from `sm75-server` to `RequestExecutor` (`sm75-engine` or mock).
#[derive(Debug, Clone)]
pub struct ExecutionRequest {
    pub request_id: RequestId,
    pub prompt_token_ids: Vec<u32>,
    pub sampling: SamplingParams,
    pub images: Vec<DecodedImage>,
    pub mm_block_hashes: Vec<[u8; 32]>,
    pub vision_token_positions: Vec<u32>,
    pub enable_thinking: bool,
    pub has_tools: bool,
    pub first_tool_name: Option<String>,
}

/// Execution boundary between `sm75-server` and `sm75-engine` (implemented by the real
/// engine in Wave 2 and by `EchoMockExecutor` for standalone Wave 1 server testing).
pub trait RequestExecutor: EngineHandle + Send + Sync {
    /// Enqueue a tokenized prompt + optional multimodal images and stream token deltas.
    fn submit(&self, req: ExecutionRequest) -> Result<mpsc::UnboundedReceiver<TokenDelta>>;

    /// Optional grammar-aware submission entry point allowing `sm75-server` to pass a compiled
    /// `sm75_engine::TokenGrammarController` (`BoxedTokenGrammar`) straight to `Sm75Engine`.
    /// Defaults to `self.submit(req)` for backward compatibility with existing executors.
    fn submit_with_grammar(
        &self,
        req: ExecutionRequest,
        _grammar: Option<BoxedTokenGrammar>,
    ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        self.submit(req)
    }

    /// Best-effort request cancellation when a client disconnects.
    fn cancel(&self, _request_id: &str) {}

    /// Output parser family for this model (`Qwen4` or `Qwen3Coder`).
    fn parser_kind(&self) -> ParserKind {
        ParserKind::Qwen4
    }

    /// Whether speculative decoding is currently active.
    fn spec_enabled(&self) -> bool {
        !matches!(self.config().spec_mode, SpecMode::Off)
    }

    /// Runtime speculative decoding toggle invoked by Ultra's `POST /monitor/spec_decode`.
    fn set_spec_enabled(&self, _enabled: bool) -> bool {
        self.spec_enabled()
    }

    /// Optional hook allowing runtime adapters (`sm75-rt`) to decode up to `max_images`
    /// sources via `sm75_vision::{decode_image_sources, compute_images_mm_block_hashes}`.
    ///
    /// Returning `Ok(None)` instructs `sm75-server` to use its built-in lightweight decoder.
    fn decode_images_from_sources(
        &self,
        sources: &[&str],
        max_images: usize,
    ) -> Result<Option<(Vec<DecodedImage>, Vec<[u8; 32]>)>> {
        let _ = (sources, max_images);
        Ok(None)
    }

    /// Optional hook allowing runtime adapters (`sm75-rt`) to estimate exact merged visual
    /// token counts per decoded image via `sm75_vision::estimate_decoded_image_tokens`.
    fn estimate_image_token_counts(
        &self,
        images: &[DecodedImage],
        default_image_tokens: usize,
    ) -> Result<Vec<usize>> {
        Ok(vec![default_image_tokens; images.len()])
    }

    /// Optional real DP island/router telemetry bridged from `Sm75Engine`.
    /// Returns `None` when running standalone mock without an engine instance.
    fn dp_telemetry(&self) -> Option<DpTelemetrySummary> {
        None
    }

    /// Stop a single DP island by ID, draining it from the router and releasing its GPU workers.
    /// Returns `Ok(true)` if stopped, `Ok(false)` if unsupported or out of range.
    fn stop_island(&self, _island_id: usize) -> Result<bool> {
        Ok(false)
    }

    /// Restart a previously stopped DP island by ID and mark it healthy in the router.
    /// Returns `Ok(true)` if started, `Ok(false)` if already running, unsupported, or out of range.
    fn start_island(&self, _island_id: usize) -> Result<bool> {
        Ok(false)
    }

    /// Stop all running DP islands while keeping the process and shared KV/PLE stores alive.
    fn sleep_all(&self, _flush_to_disk: bool) -> Result<serde_json::Value> {
        Ok(serde_json::json!({ "supported": false }))
    }

    /// Restart all stopped DP islands in order, reusing shared KV/PLE stores.
    fn wake_all(&self) -> Result<serde_json::Value> {
        Ok(serde_json::json!({ "supported": false }))
    }

    /// Gracefully drain and shut down the underlying engine on server exit.
    fn shutdown(&self) {}

    /// Return whether KV drain or disk flush failed during [`Self::shutdown`].
    fn shutdown_drain_failed(&self) -> bool {
        false
    }
}

/// RAII guard that calls `executor.cancel(&request_id)` on drop unless `.disarm()`ed
/// or explicitly cancelled via `.cancel_now()`.
pub struct CancelOnDrop {
    executor: Arc<dyn RequestExecutor>,
    request_id: String,
    armed: bool,
}

impl CancelOnDrop {
    pub fn new(executor: Arc<dyn RequestExecutor>, request_id: impl Into<String>) -> Self {
        Self {
            executor,
            request_id: request_id.into(),
            armed: true,
        }
    }

    #[inline]
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    #[inline]
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    pub fn cancel_now(&mut self) {
        if self.armed {
            self.armed = false;
            self.executor.cancel(&self.request_id);
        }
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            self.executor.cancel(&self.request_id);
        }
    }
}

/// Estimate realistic 4-pool Turing (16 GiB / GPU) KV capacity stats for `--check-config`
/// and standalone mock execution without requiring a live CUDA driver.
pub fn estimate_kv_stats(cfg: &Sm75Config) -> KvPoolStats {
    let g = cfg.geometry();
    let tp = cfg.topology.tp.max(1) as u64;
    let dcp = cfg.topology.dcp.max(1) as u64;
    let physical_page_size: u64 = 16;
    let logical_page_size: u64 = physical_page_size.saturating_mul(dcp);

    // Approximate per-GPU weight footprint (16 GiB Turing T10/T4 class GPU).
    let gpu_total_bytes: u64 = 16 * 1024 * 1024 * 1024;
    let total_weight_gib: f64 = match (cfg.arch, cfg.quant) {
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed) => 22.5,
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8) => 36.0,
        (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed) => 17.5,
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8) => 28.5,
    };
    let weights_per_rank =
        ((total_weight_gib * 1024.0 * 1024.0 * 1024.0) / tp as f64) as u64;
    let usable_per_rank = (gpu_total_bytes as f64 * cfg.gpu_memory_utilization as f64) as u64;
    let runtime_overhead: u64 = 1_100 * 1024 * 1024; // CUDA context + GDN recurrent states + activations
    let gpu_kv_bytes_per_rank = usable_per_rank
        .saturating_sub(weights_per_rank)
        .saturating_sub(runtime_overhead)
        .max(512 * 1024 * 1024);

    // Effective KV bytes per token per rank across attention layers (K + V).
    let kv_heads_per_rank = (g.num_key_value_heads as u64).div_ceil(tp).max(1);
    let bytes_per_kv_vec = cfg.kv_dtype.bytes_per_kv_head_token(g.head_dim) as u64;
    let main_attn_bytes_per_tok = (g.num_attn_layers as u64) * 2 * kv_heads_per_rank * bytes_per_kv_vec;
    // QSA indexer adds unpadded FP16 [H_idx, 128] = 1 KiB/token/layer (decoupled pool!).
    let indexer_bytes_per_tok = if g.qsa_indexer_heads > 0 {
        (g.num_attn_layers as u64) * (g.qsa_indexer_heads as u64) * (g.qsa_indexer_dim as u64) * 2
    } else {
        0
    };
    let total_bytes_per_tok_per_rank = (main_attn_bytes_per_tok + indexer_bytes_per_tok).max(256);

    // DCP shards sequence length across `dcp` ranks, multiplying aggregate sequence token capacity.
    let tokens_per_rank = gpu_kv_bytes_per_rank / total_bytes_per_tok_per_rank;
    let total_gpu_kv_tokens = (tokens_per_rank * dcp / logical_page_size) * logical_page_size;
    let total_blocks = (total_gpu_kv_tokens / logical_page_size).max(1);

    let effective_max_model_len = if cfg.max_model_len <= 0 {
        (total_gpu_kv_tokens as u32).min(g.max_position_embeddings)
    } else {
        (cfg.max_model_len as u32).min(g.max_position_embeddings)
    }
    .max(logical_page_size as u32);

    let max_concurrency_ratio = if effective_max_model_len > 0 {
        total_gpu_kv_tokens as f64 / effective_max_model_len as f64
    } else {
        1.0
    };

    // Reclaimed padding vs vLLM's uniform 1.49-2.01 GiB/GPU padded page pool.
    let padding_reclaimed_bytes_per_rank: u64 = if g.qsa_indexer_heads > 0 {
        1_650 * 1024 * 1024
    } else {
        640 * 1024 * 1024
    };

    KvPoolStats {
        total_blocks,
        used_blocks: 0,
        page_size: logical_page_size as u32,
        gpu_kv_bytes_per_rank,
        cpu_kv_bytes: (cfg.cpu_kv_offload_gib.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64,
        effective_max_model_len,
        total_gpu_kv_tokens,
        max_concurrency_ratio,
        padding_reclaimed_bytes_per_rank,
        prefix_hit_tokens: 0,
        prefix_query_tokens: 0,
        cpu_to_gpu_bytes: 0,
        gpu_to_cpu_bytes: 0,
        preemptions: 0,
    }
}

/// Deterministic in-process mock executor for standalone Wave 1 server & CLI testing.
pub struct EchoMockExecutor {
    config: Sm75Config,
    metrics: Arc<EngineMetrics>,
    tokenizer: Arc<Sm75Tokenizer>,
    kv_stats: KvPoolStats,
    parser_kind: ParserKind,
    spec_enabled: AtomicBool,
    next_seq_id: AtomicU64,
    scripted_output: Option<String>,
}

impl EchoMockExecutor {
    pub fn new(config: Sm75Config, tokenizer: Arc<Sm75Tokenizer>) -> Self {
        let metrics = Arc::new(EngineMetrics::default());
        let spec_k = config.spec_mode.num_draft_tokens();
        metrics.active_spec_k.store(spec_k as u64, Ordering::Relaxed);
        let spec_active = !matches!(config.spec_mode, SpecMode::Off);
        let kv_stats = estimate_kv_stats(&config);
        Self {
            config,
            metrics,
            tokenizer,
            kv_stats,
            parser_kind: ParserKind::Qwen4,
            spec_enabled: AtomicBool::new(spec_active),
            next_seq_id: AtomicU64::new(1),
            scripted_output: None,
        }
    }

    pub fn with_parser_kind(mut self, kind: ParserKind) -> Self {
        self.parser_kind = kind;
        self
    }

    /// Force every submitted request to stream an exact scripted text payload (great for HTTP tests).
    pub fn with_scripted_output(mut self, output: impl Into<String>) -> Self {
        self.scripted_output = Some(output.into());
        self
    }
}

impl EngineHandle for EchoMockExecutor {
    fn config(&self) -> &Sm75Config {
        &self.config
    }

    fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.metrics)
    }

    fn kv_stats(&self) -> KvPoolStats {
        self.kv_stats.clone()
    }

    fn is_ready(&self) -> bool {
        true
    }
}

impl RequestExecutor for EchoMockExecutor {
    fn parser_kind(&self) -> ParserKind {
        self.parser_kind
    }

    fn spec_enabled(&self) -> bool {
        self.spec_enabled.load(Ordering::Relaxed)
    }

    fn set_spec_enabled(&self, enabled: bool) -> bool {
        if matches!(self.config.spec_mode, SpecMode::Off) {
            return false;
        }
        self.spec_enabled.store(enabled, Ordering::Relaxed);
        enabled
    }

    fn submit(&self, req: ExecutionRequest) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let seq_id = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        let prompt_tokens = req.prompt_token_ids.len() as u32;
        let metrics = Arc::clone(&self.metrics);
        let tokenizer = Arc::clone(&self.tokenizer);
        let spec_active = self.spec_enabled.load(Ordering::Relaxed);
        let spec_k = self.config.spec_mode.num_draft_tokens().max(1) as u64;

        let prompt_opened_think =
            matches!(self.config.arch, ModelArch::Qwen4Moe35BA3B) && req.enable_thinking;
        let think_open = if prompt_opened_think { "" } else { "<think>" };

        let output_text = if let Some(scripted) = &self.scripted_output {
            scripted.clone()
        } else if req.has_tools {
            let fn_name = req
                .first_tool_name
                .clone()
                .unwrap_or_else(|| "mock_tool".to_string());
            match self.parser_kind {
                ParserKind::Qwen3Coder | ParserKind::Qwen4 => format!(
                    "{think_open}Planning tool invocation.</think><tool_call>\n<function={fn_name}>\n<parameter=ok>\ntrue\n</parameter>\n</function>\n</tool_call>"
                ),
            }
        } else {
            let img_note = if req.images.is_empty() {
                String::new()
            } else {
                format!(" [images={}]", req.images.len())
            };
            if req.enable_thinking {
                format!(
                    "{think_open}Mock reasoning over {prompt_tokens} prompt tokens.</think>sm75-rt mock reply ({prompt_tokens} prompt tokens{img_note})."
                )
            } else {
                format!("sm75-rt mock reply ({prompt_tokens} prompt tokens{img_note}).")
            }
        };

        let mut token_ids = tokenizer.encode(&output_text, true);
        let max_tokens = req.sampling.max_tokens.max(1) as usize;
        let truncated = token_ids.len() > max_tokens;
        if truncated {
            token_ids.truncate(max_tokens);
        }

        let request_id = req.request_id.clone();
        let want_logprobs = req.sampling.logprobs;
        let top_k = req.sampling.top_logprobs as usize;

        tokio::spawn(async move {
            metrics.num_requests_running.fetch_add(1, Ordering::Relaxed);
            metrics
                .prompt_tokens_total
                .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
            metrics
                .prefix_cache_queries_total
                .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

            // Chunk into small groups (3 tokens per delta) to exercise multi-chunk boundary parsing.
            let total_gen = token_ids.len();
            let mut emitted = 0usize;
            for chunk in token_ids.chunks(3) {
                emitted += chunk.len();
                let is_last = emitted >= total_gen;
                if spec_active {
                    let accepted = (chunk.len() as u64).min(spec_k);
                    metrics.record_spec_step(spec_k, accepted);
                }
                metrics
                    .generation_tokens_total
                    .fetch_add(chunk.len() as u64, Ordering::Relaxed);
                let token_logprobs = if want_logprobs {
                    chunk
                        .iter()
                        .map(|&tid| {
                            let mut top_logprobs = Vec::with_capacity(top_k);
                            if top_k > 0 {
                                top_logprobs.push((tid, -0.05f32));
                                let base = tid.saturating_sub(32) % 95;
                                for rank in 1..top_k {
                                    let alt_tid = 32 + ((base + rank as u32) % 95);
                                    let alt_lp = -0.05f32 - (rank as f32) * 1.25f32;
                                    top_logprobs.push((alt_tid, alt_lp));
                                }
                            }
                            TokenLogprobEntry {
                                token_id: tid,
                                logprob: -0.05f32,
                                top_logprobs,
                            }
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let delta = TokenDelta {
                    seq_id,
                    request_id: request_id.clone(),
                    token_ids: chunk.to_vec(),
                    finished: is_last,
                    finish_reason: if is_last {
                        Some(if truncated { "length" } else { "stop" }.to_string())
                    } else {
                        None
                    },
                    prompt_tokens,
                    completion_tokens: emitted as u32,
                    cached_tokens: 0,
                    token_logprobs,
                };
                if tx.send(delta).is_err() {
                    metrics
                        .request_success_abort_total
                        .fetch_add(1, Ordering::Relaxed);
                    metrics.num_requests_running.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
                tokio::task::yield_now().await;
            }

            if total_gen == 0 {
                let _ = tx.send(TokenDelta {
                    seq_id,
                    request_id,
                    token_ids: Vec::new(),
                    finished: true,
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    token_logprobs: Vec::new(),
                });
            }

            if truncated {
                metrics
                    .request_success_length_total
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                metrics
                    .request_success_stop_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            metrics.ttft_sum_us.fetch_add(1_500, Ordering::Relaxed);
            metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
            metrics.e2e_sum_us.fetch_add(5_000, Ordering::Relaxed);
            metrics.e2e_count.fetch_add(1, Ordering::Relaxed);
            metrics.num_requests_running.fetch_sub(1, Ordering::Relaxed);
        });

        Ok(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{GrammarCompiler, GrammarConstraintSpec};
    use sm75_core::GrammarMaskHook;

    #[test]
    fn grammar_controller_adapter_bridges_compiled_constraint_and_bitmask() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let sp = tok.special_tokens();
        let compiler = GrammarCompiler::new(Arc::clone(&tok));
        let compiled = compiler
            .compile(GrammarConstraintSpec::JsonObject, true, false)
            .unwrap();

        let mut controller: BoxedTokenGrammar =
            adapt_compiled_grammar(compiled, Arc::clone(&tok));
        assert_eq!(controller.vocab_size(), tok.vocab_size());
        assert!(!controller.is_finished());

        // Inside `<think>`, grammar emits `Ok(None)` (zero masking overhead).
        assert!(controller.next_token_mask().unwrap().is_none());
        assert!(!controller.accept_token(b'x' as u32).unwrap());
        assert!(!controller.accept_token(sp.think_end).unwrap());

        // After `</think>`, grammar emits a packed bitmask allowing `{` and rejecting `a`.
        let mask = controller
            .next_token_mask()
            .unwrap()
            .expect("expected JSON object mask after </think>");
        let mut hook = GrammarMaskHook::new(controller.vocab_size(), 1);
        hook.set_slot_mask(0, Some(mask));
        let mut logits = vec![2.0f32; controller.vocab_size()];
        let masked = hook.apply_to_logits(0, &mut logits);
        assert!(masked > 0);
        assert_eq!(logits[b'{' as usize], 2.0);
        assert_eq!(logits[b'a' as usize], f32::NEG_INFINITY);

        assert!(!controller.accept_token(b'{' as u32).unwrap());
        let _ = controller.next_token_mask().unwrap();
        assert!(!controller.accept_token(b'}' as u32).unwrap());
        let eos_mask = controller
            .next_token_mask()
            .unwrap()
            .expect("expected mask allowing EOS after closing brace");
        let mut eos_hook = GrammarMaskHook::new(controller.vocab_size(), 1);
        eos_hook.set_slot_mask(0, Some(eos_mask));
        assert!(eos_hook.is_token_allowed(0, sp.im_end as usize));
        assert!(controller.is_finished() || controller.accept_token(sp.im_end).unwrap());
    }

    #[tokio::test]
    async fn echo_mock_executor_emits_native_xml_tool_call_for_qwen4() {
        let cfg = Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_parser_kind(ParserKind::Qwen4);
        let mut rx = exec
            .submit(ExecutionRequest {
                request_id: "req-xml".to_string(),
                prompt_token_ids: vec![1, 2, 3],
                sampling: SamplingParams::default(),
                images: Vec::new(),
                mm_block_hashes: Vec::new(),
                vision_token_positions: Vec::new(),
                enable_thinking: true,
                has_tools: true,
                first_tool_name: Some("get_weather".to_string()),
            })
            .unwrap();
        let mut ids = Vec::new();
        while let Some(td) = rx.recv().await {
            ids.extend(td.token_ids);
            if td.finished {
                break;
            }
        }
        let decoded = tok.decode(&ids, false);
        assert!(
            decoded.contains(
                "<tool_call>\n<function=get_weather>\n<parameter=ok>\ntrue\n</parameter>\n</function>\n</tool_call>"
            ),
            "expected native XML tool call, got: {decoded}"
        );
    }

    #[test]
    fn cancel_on_drop_cancels_once_unless_disarmed() {
        use std::sync::Mutex;

        struct RecordingCancelExecutor {
            inner: EchoMockExecutor,
            cancelled: Arc<Mutex<Vec<String>>>,
        }

        impl EngineHandle for RecordingCancelExecutor {
            fn config(&self) -> &Sm75Config {
                self.inner.config()
            }
            fn metrics(&self) -> Arc<EngineMetrics> {
                self.inner.metrics()
            }
            fn kv_stats(&self) -> KvPoolStats {
                self.inner.kv_stats()
            }
            fn is_ready(&self) -> bool {
                true
            }
        }

        impl RequestExecutor for RecordingCancelExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.inner.submit(req)
            }
            fn cancel(&self, request_id: &str) {
                self.cancelled.lock().unwrap().push(request_id.to_string());
            }
        }

        let cfg = Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let exec: Arc<dyn RequestExecutor> = Arc::new(RecordingCancelExecutor {
            inner: EchoMockExecutor::new(cfg, tok),
            cancelled: Arc::clone(&cancelled),
        });

        // 1. Dropping armed guard cancels once.
        {
            let guard = CancelOnDrop::new(Arc::clone(&exec), "req-drop");
            assert!(guard.is_armed());
        }
        assert_eq!(*cancelled.lock().unwrap(), vec!["req-drop".to_string()]);

        // 2. Disarming suppresses cancel on drop.
        {
            let mut guard = CancelOnDrop::new(Arc::clone(&exec), "req-ok");
            guard.disarm();
            assert!(!guard.is_armed());
        }
        assert_eq!(cancelled.lock().unwrap().len(), 1);

        // 3. Explicit cancel_now() cancels once and drop does not double-cancel.
        {
            let mut guard = CancelOnDrop::new(Arc::clone(&exec), "req-now");
            guard.cancel_now();
            assert!(!guard.is_armed());
            guard.cancel_now();
        }
        assert_eq!(
            *cancelled.lock().unwrap(),
            vec!["req-drop".to_string(), "req-now".to_string()]
        );
    }

    #[test]
    fn estimate_kv_stats_uses_logical_page_size_for_dcp() {
        for dcp in [1u32, 2, 4] {
            let mut cfg = Sm75Config::default();
            cfg.topology.tp = 4;
            cfg.topology.dcp = dcp;
            let stats = estimate_kv_stats(&cfg);
            assert_eq!(stats.page_size, 16 * dcp);
            assert_eq!(stats.total_blocks * stats.page_size as u64, stats.total_gpu_kv_tokens);
        }
    }
}
