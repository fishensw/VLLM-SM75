use crate::config::{ModelGeometry, Sm75Config};
use crate::error::{Result, Sm75Error};
use crate::kv::KvPoolStats;
use crate::metrics::{EngineMetrics, PackCacheStatus};
use crate::step::{
    DecodedImage, DraftProposal, GrammarMaskHook, KvBlockDmaOp, MediaInput, Pool3OpKind, StepPlan,
    TokenLogprobEntry, VerifyResult, VisionBatch,
};
use std::sync::Arc;

/// Output of a forward step on one worker rank.
#[derive(Debug, Clone, Default)]
pub struct ForwardOutput {
    /// Sampled or greedy next token IDs per sequence (length == sequences.len() or expanded for spec).
    pub next_token_ids: Vec<u32>,
    /// Optional target log-probabilities / probabilities for probabilistic speculative verification (DSpark-7).
    pub target_probs: Vec<f32>,
    /// Extracted auxiliary hidden states for DFlash2 / DSpark target layers.
    pub aux_hidden_layer_ids: Vec<u32>,
    /// Per-sequence emitted tokens (1 token for normal decode, `1..=K+1` for spec verify,
    /// empty for intermediate prefill chunks).
    pub emitted_tokens: Vec<Vec<u32>>,
    /// Number of accepted draft tokens (`0..=K`) per sequence from worker-colocated spec verify.
    pub accepted_drafts: Vec<u8>,
    /// Committed speculative recurrent state slot index (`0..=K`) per sequence for the next step.
    pub committed_slot_idx: Vec<u8>,
    /// Next step's `K` proposed draft tokens per sequence from worker-colocated GPU drafter.
    pub next_drafts: Vec<Vec<u32>>,
    /// Per-sequence emitted token logprobs (empty unless `sampling.logprobs` is requested).
    pub emitted_logprobs: Vec<Vec<TokenLogprobEntry>>,
}

/// Frozen cross-crate boundary between `sm75-models` and `sm75-engine`.
pub trait ModelForward: Send + Sync {
    fn geometry(&self) -> &ModelGeometry;
    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput>;

    /// Return the model's real `CudaStream` raw handle (`cudaStream_t`) so `WorkerPool`
    /// captures and replays decode CUDA Graphs on the exact stream the model uses.
    fn execution_stream_raw(&self) -> Option<*mut std::ffi::c_void> {
        None
    }

    /// True if this model supports split decode CUDA Graph capture/replay via
    /// `prepare_decode_graph_inputs` -> `run_decode_graph_body` -> `finish_decode_graph_outputs`.
    fn supports_decode_cuda_graph(&self) -> bool {
        false
    }

    /// Encode `(bucket_size, is_long_ctx, is_spec)` into a graph cache bucket key when `plan`
    /// is eligible for decode CUDA Graph capture/replay, or `None` to run eagerly.
    fn decode_graph_bucket_key(&self, _plan: &StepPlan) -> Option<usize> {
        None
    }

    /// Run host-side / H2D preparation (pinned H2D + PLE gather + slot resets) OUTSIDE capture/replay.
    fn prepare_decode_graph_inputs(&mut self, _plan: &StepPlan) -> Result<()> {
        Ok(())
    }

    /// Execute 100% pure GPU kernels captured and replayed by `ThreadLocalCudaGraph`.
    fn run_decode_graph_body(&mut self, _plan: &StepPlan) -> Result<()> {
        Err(Sm75Error::Internal("unimplemented".into()))
    }

    /// Run post-replay host readback (pinned 8B D2H + `TpSyncState` + GPU drafter propose) OUTSIDE replay.
    fn finish_decode_graph_outputs(&mut self, _plan: &StepPlan) -> Result<ForwardOutput> {
        Err(Sm75Error::Internal("unimplemented".into()))
    }

    /// Optional pre-capture warmup hook (e.g., Humming `cudaFuncSetAttribute` & cuBLAS workspace).
    fn warmup_for_cuda_graph(&mut self) -> Result<()> {
        Ok(())
    }

    /// Pre-warm and capture model-internal split decode/verify CUDA Graphs (e.g., Qwen4
    /// Split-Verify L0/L1) during startup `precapture_decode_graphs`, returning the number of
    /// newly captured graph executables on this rank.
    fn precapture_internal_decode_graph(&mut self, _plan: &StepPlan) -> Result<u64> {
        Ok(0)
    }

    /// Identity of the exact rank-local snapshot produced by a bounded host spill.
    /// The owner drops its token when the LRU removes or replaces the snapshot.
    fn pool3_host_snapshot(&self, _hash: u64) -> Option<(u32, std::sync::Weak<()>)> {
        None
    }

    /// Execute scheduler-planned Pool3 recurrent checkpoint operations (`Save`, `Restore`, `Evict`)
    /// directly on this worker rank's live GDN + PLE recurrent pools.
    fn execute_pool3_ops(&mut self, _ops: &[Pool3OpKind]) -> Result<usize> {
        Ok(0)
    }

    /// Execute real async pinned-DMA KV block transfers (`GpuToCpu` / `CpuToGpu`) on this rank's
    /// disjoint host slice `[rank * payload_per_rank .. (rank + 1) * payload_per_rank]`, returning
    /// exact transferred bytes per operation on this rank.
    fn execute_kv_block_dma(&mut self, _ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        Ok(vec![0; _ops.len()])
    }

    /// Exact serialized byte payload of one physical KV block on this single TP rank
    /// (Pool1 K + Pool1 V + optional Pool2 compressed K).
    fn kv_block_payload_bytes_per_rank(&self) -> usize {
        0
    }

    /// Optional per-step compact vocabulary grammar bitmask hook applied prior to sampling.
    fn set_grammar_mask_hook(&mut self, _hook: Option<&GrammarMaskHook>) -> Result<()> {
        Ok(())
    }

    /// Optional `.sm75pack` v2 warm-cache status recorded during model load for `/metrics`.
    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        None
    }

    /// Attach a shared `(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)` tuple (type-erased via
    /// `Any` so `sm75-core` stays a leaf crate without circular `sm75-kvcache` dependency) so all
    /// TP ranks share one V5 SSD store, coordinator, and `/metrics` ledger.
    fn attach_shared_ssd_v5(
        &mut self,
        _shared: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<()> {
        Ok(())
    }

    /// Publish an immutable device snapshot or pull it from a peer on this rank.
    #[allow(clippy::too_many_arguments)]
    fn active_prefix(
        &mut self,
        _key: &str,
        _tokens: u32,
        _blocks: &[i32],
        _slot: i32,
        _swa: i32,
        _checkpoint: bool,
        _publish: bool,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Persist a non-blocking L3 V5 SSD prefix checkpoint from live GPU KV + Pool 2/3/4 (Qwen4)
    /// or Pool 1B Global leader-only + Pool 1A SWA-2048 ring (Muse) on this rank.
    /// Returns `Ok(true)` if admitted to the background write coordinator, `Ok(false)` if skipped.
    #[allow(clippy::too_many_arguments)]
    fn export_ssd_v5_checkpoint(
        &mut self,
        _identity_key: &str,
        _checkpoint_key: &str,
        _token_len: u32,
        _is_on_grid: bool,
        _block_ids: &[i32],
        _state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Transfer one rank's immutable SWA boundary. A short or unsupported transfer is a miss.
    fn transfer_swa_boundary(
        &mut self,
        _slot: i32,
        _tokens: usize,
        _payload: &std::sync::OnceLock<Vec<u8>>,
        _save: bool,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Restore a cached prefix from L3 V5 SSD (`O_DIRECT` 8-thread streaming) directly into
    /// allocated GPU KV blocks + Pool 2/3/4 (Qwen4) or Pool 1B Global + Pool 1A SWA ring (Muse).
    /// Returns `Ok(restored_tokens)` (`0` on cache miss or unsupported arch).
    fn restore_ssd_v5_checkpoint(
        &mut self,
        _identity_key: &str,
        _checkpoint_key: &str,
        _token_len: u32,
        _block_ids: &[i32],
        _state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<u32> {
        Ok(0)
    }
}

/// Frozen cross-crate boundary for MTP3/4, DFlash2-7, and DSpark-7 drafters.
pub trait SpecDrafter: Send + Sync {
    fn method_name(&self) -> &'static str;
    fn num_draft_tokens(&self) -> u32;
    fn propose(&mut self, plan: &StepPlan, last_tokens: &[u32]) -> Result<Vec<DraftProposal>>;
    fn verify_and_accept(
        &mut self,
        proposals: &[DraftProposal],
        target: &ForwardOutput,
    ) -> Result<Vec<VerifyResult>>;
    fn rollback_recurrent_state(&mut self, seq_ids: &[u64], rewind_steps: &[u32]) -> Result<()>;
}

/// Frozen cross-crate boundary decoupling `sm75-vision` (Agent-5) from `sm75-models` (Agent-4).
pub trait VisionEncoder: Send + Sync {
    fn max_images_per_prompt(&self) -> u32;
    fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch>;

    /// Encode an ordered sequence of still images and decoded videos into a single `VisionBatch`.
    ///
    /// Default implementation forwards image-only slices to `encode_images` and returns a clear
    /// error when a `MediaInput::Video` item is passed to an encoder without video support.
    fn encode_media(&self, media: &[MediaInput]) -> Result<VisionBatch> {
        if media.is_empty() {
            return Ok(VisionBatch::default());
        }
        let mut images = Vec::with_capacity(media.len());
        for item in media {
            match item {
                MediaInput::Image(img) => images.push(img.clone()),
                MediaInput::Video(_) => {
                    return Err(Sm75Error::Vision(
                        "vision encoder does not implement video MediaInput encoding".to_string(),
                    ));
                }
            }
        }
        self.encode_images(&images)
    }
}

/// Frozen boundary between `sm75-engine` and `sm75-server`.
pub trait EngineHandle: Send + Sync {
    fn config(&self) -> &Sm75Config;
    fn metrics(&self) -> Arc<EngineMetrics>;
    fn kv_stats(&self) -> KvPoolStats;
    fn is_ready(&self) -> bool;
}
