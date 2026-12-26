use crate::config::{ModelGeometry, Sm75Config};
use crate::error::{Result, Sm75Error};
use crate::kv::KvPoolStats;
use crate::metrics::{EngineMetrics, PackCacheStatus};
use crate::step::{
    DecodedImage, DraftProposal, GrammarMaskHook, KvBlockDmaOp, Pool3OpKind, StepPlan,
    TokenLogprobEntry, VerifyResult, VisionBatch,
};
use std::sync::Arc;

/// Static per-rank UVA base pointers and strides for direct GPU-to-GPU P2P KV block copy.
#[derive(Debug, Clone, Default)]
pub struct KvPoolP2pLayout {
    pub device_id: i32,
    pub num_kv_blocks: u64,
    pub kv_one_block_bytes: usize,
    pub comp_one_block_bytes: usize,
    /// Per-layer `(k_base_ptr, v_base_ptr, optional_compressed_k_base_ptr)` device addresses.
    pub layers: Vec<(u64, u64, Option<u64>)>,
    /// Optional Pool 3 recurrent checkpoint bank layout for cross-island hybrid-state sync.
    pub pool3_ckpt_slots: usize,
    pub pool3_gdn_ssm_slot_bytes: usize,
    pub pool3_gdn_conv_slot_bytes: usize,
    pub pool3_ple_conv_slot_bytes: usize,
    pub pool3_gdn_layers: Vec<(u64, u64)>,
    pub pool3_ple_conv_ptr: Option<u64>,
}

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

    /// Optional static UVA layout of this rank's KV pool for direct GPU-to-GPU P2P block copy.
    fn kv_pool_p2p_layout(&self) -> Option<KvPoolP2pLayout> {
        None
    }

    /// Eagerly allocate the pre-budgeted Pool 3 checkpoint bank (if lazy) so both DP islands
    /// expose identical UVA pointers in `kv_pool_p2p_layout()` right after startup.
    fn ensure_pool3_p2p_ready(&mut self) -> Result<()> {
        Ok(())
    }

    /// Asynchronously copy `(src_block_id, dst_block_id)` pairs directly from this rank's KV pool
    /// to `peer`'s KV pool over PCIe/NVLink P2P (`cudaMemcpyPeerAsync`), synchronizing once at the
    /// end of the batch. Returns the total bytes copied.
    fn execute_kv_block_p2p_copy(
        &mut self,
        _peer: &KvPoolP2pLayout,
        _pairs: &[(i32, i32)],
    ) -> Result<usize> {
        Ok(0)
    }

    /// Asynchronously copy one Pool 3 recurrent checkpoint slot (`src_slot -> dst_slot`)
    /// directly over GPU-to-GPU P2P (`cudaMemcpyPeerAsync`), synchronizing once on completion.
    fn execute_pool3_p2p_copy(
        &mut self,
        _peer: &KvPoolP2pLayout,
        _src_ckpt_slot: i32,
        _dst_ckpt_slot: i32,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Update destination rank's Pool 3 GPU bank metadata after a P2P slot copy commits.
    fn commit_pool3_p2p_slot(&mut self, _ckpt_slot: i32, _block_hash: u64, _token_offset: i32) {}

    /// Spill all active GPU-resident Pool 3 checkpoint slots to shared RAM/disk.
    /// Returns the number of checkpoint slots spilled.
    fn drain_pool3_gpu_checkpoints(&mut self) -> Result<usize> {
        Ok(0)
    }

    /// Optional per-step compact vocabulary grammar bitmask hook applied prior to sampling.
    fn set_grammar_mask_hook(&mut self, _hook: Option<&GrammarMaskHook>) -> Result<()> {
        Ok(())
    }

    /// Optional `.sm75pack` v2 warm-cache status recorded during model load for `/metrics`.
    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        None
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
}

/// Frozen boundary between `sm75-engine` and `sm75-server`.
pub trait EngineHandle: Send + Sync {
    fn config(&self) -> &Sm75Config;
    fn metrics(&self) -> Arc<EngineMetrics>;
    fn kv_stats(&self) -> KvPoolStats;
    fn is_ready(&self) -> bool;
}
