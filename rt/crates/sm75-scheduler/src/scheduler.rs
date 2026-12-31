//! Continuous batching scheduler (`ContinuousBatchScheduler`) with:
//! - Waiting / Running / Swapped queues
//! - Radix prefix cache lookup + automatic CPU KV restore triggering
//! - Preemption under GPU KV pressure with CPU KV offload & priority swap-in
//! - Chunked prefill (`max_num_batched_tokens = 5376`, `long_prefill_token_threshold = 1280`)
//! - 4-way fair token budgeter protecting decode latency from prefill starvation
//! - Speculative `StepPlan` construction (`Off / MTP / DFlash2 / DSpark`)

use crate::policy::{
    PhaseSchedulerPolicy, PrefillCoalesceConfig, PrefillCoalesceDecision, StepPhase,
    WaitingCandidate,
};
use sm75_core::{
    EngineMetrics, RequestId, Result, SamplingParams, SeqId, SeqSpecMeta, SequenceStep, Sm75Config,
    Sm75Error, SpecMode, StepPlan, TokenDelta, TokenLogprobEntry, VisionBatch,
    DEFAULT_PLE_PAD_TOKEN_ID, PENALTY_PREFIX_CAP,
};
use sm75_kvcache::radix::{
    build_mm_block_salts, compute_block_hashes_with_mm_salts, compute_next_block_hash_at,
};
use sm75_kvcache::{
    is_swa_ring_snapshot_exact_for_offset, BlockHash, KvBlockTransferOp, KvCacheManager,
    KvTransferDirection, Pool3CheckpointOp, PrefixRestoreResult, SwaCheckpointOp,
};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Instant;

pub const MAX_BATCH_SEQS: u32 = 64;
const MAX_TRACKED_MTP_SUCCESSORS: usize = 131_072;

#[derive(Debug, Clone)]
pub struct IncomingRequest {
    pub request_id: RequestId,
    pub prompt_token_ids: Vec<u32>,
    pub sampling: SamplingParams,
    pub mm_block_hashes: Vec<[u8; 32]>,
    pub vision: Option<VisionBatch>,
    pub vision_token_positions: Vec<u32>,
}

/// External KV/state tier backing an asynchronous non-blocking request restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvLoadTier {
    L2Host,
    L3Ssd,
    PeerP2p,
}

/// Monotonic ticket identifying an in-flight asynchronous KV/state load in `loading_kv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KvLoadTicketId(pub u64);

/// Non-blocking KV/state load lifecycle for requests entering `ContinuousBatchScheduler`.
/// Requests in `LoadingFrom*` wait in `loading_kv` and NEVER block active `running` decode batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestKvLoadState {
    Ready,
    LoadingFromL2 {
        ticket: KvLoadTicketId,
        expected_tokens: u32,
    },
    LoadingFromL3 {
        ticket: KvLoadTicketId,
        expected_tokens: u32,
    },
    LoadingFromPeer {
        ticket: KvLoadTicketId,
        source_island: usize,
        expected_tokens: u32,
    },
}

/// Completion payload delivered once an asynchronous L2/L3/P2P restore finishes DMA.
#[derive(Debug, Clone)]
pub struct CompletedKvLoad {
    pub ticket: KvLoadTicketId,
    pub restored_block_hashes: Vec<BlockHash>,
    pub restored_block_ids: Vec<i32>,
    pub restored_tokens: u32,
    /// Optional pre-restored GPU Pool 3 GDN sequence slot (`-1` if none).
    pub preloaded_gdn_slot: i32,
    /// Optional pre-restored GPU Pool 3 PLE sequence slot (`-1` if none).
    pub preloaded_ple_slot: i32,
    /// Optional GPU Pool 3 checkpoint slot attached to the final restored block.
    pub restored_ckpt_slot: Option<i32>,
    /// Whether the restored blocks are also mirrored in L2 Host (`mark_in_cpu_offload`).
    pub mirrored_in_l2: bool,
}

#[derive(Debug, Clone)]
struct PendingKvLoad {
    ticket: KvLoadTicketId,
    seq_id: SeqId,
    request: IncomingRequest,
    state: RequestKvLoadState,
    reserved_block_ids: Vec<i32>,
    reserved_gdn_slot: i32,
    reserved_ple_slot: i32,
    reserved_swa_slot: i32,
    enqueued_step: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SeqStepOutcome {
    pub seq_id: SeqId,
    /// Newly generated committed token IDs (1 for normal decode, `1..=K+1` for spec verify,
    /// empty while still inside intermediate prefill chunks).
    pub new_token_ids: Vec<u32>,
    /// Optional per-token log-probabilities corresponding 1-to-1 with `new_token_ids`.
    pub new_token_logprobs: Vec<TokenLogprobEntry>,
    pub finish_reason_override: Option<String>,
    /// Committed speculative recurrent state slot index (`0..=K`) for the next step.
    pub committed_slot_idx: u8,
    /// Proposed draft tokens for the next decode step from worker-colocated GPU drafter.
    pub next_draft_tokens: Vec<u32>,
}

/// KV block DMA, Pool 3 GDN/PLE, & Pool 1A SWA-2048 checkpoint execution plan produced
/// alongside each scheduling / commit phase for `island.rs` and `R2-03` multi-rank GPU runners.
#[derive(Debug, Clone, Default)]
pub struct ExecutionPlan {
    /// Concrete GPU <-> pinned-CPU KV block transfer descriptors (evictions & prefix restores).
    pub kv_transfers: Vec<KvBlockTransferOp>,
    /// Atomic Pool 3 GDN SSM/Conv + PLE Conv checkpoint operations (`Save`, `Restore`, `Evict`).
    pub pool3_checkpoints: Vec<Pool3CheckpointOp>,
    /// Muse Pool 1A SWA-2048 ring checkpoint operations (`Save`, `Restore`, `Evict`).
    pub swa_checkpoints: Vec<SwaCheckpointOp>,
    /// Physical GPU block IDs restored from `CpuKvOffloadStore` in this step.
    pub cpu_restored_gpu_blocks: Vec<i32>,
    /// Physical GPU block IDs evicted to `CpuKvOffloadStore` in this step.
    pub cpu_evicted_gpu_blocks: Vec<i32>,
}

impl ExecutionPlan {
    pub fn from_drained(
        kv_transfers: Vec<KvBlockTransferOp>,
        pool3_checkpoints: Vec<Pool3CheckpointOp>,
    ) -> Self {
        Self::from_drained_all(kv_transfers, pool3_checkpoints, Vec::new())
    }

    pub fn from_drained_all(
        kv_transfers: Vec<KvBlockTransferOp>,
        pool3_checkpoints: Vec<Pool3CheckpointOp>,
        swa_checkpoints: Vec<SwaCheckpointOp>,
    ) -> Self {
        let mut cpu_restored_gpu_blocks = Vec::new();
        let mut cpu_evicted_gpu_blocks = Vec::new();
        for op in &kv_transfers {
            match op.direction {
                KvTransferDirection::CpuToGpu => cpu_restored_gpu_blocks.push(op.gpu_block_id),
                KvTransferDirection::GpuToCpu => cpu_evicted_gpu_blocks.push(op.gpu_block_id),
            }
        }
        Self {
            kv_transfers,
            pool3_checkpoints,
            swa_checkpoints,
            cpu_restored_gpu_blocks,
            cpu_evicted_gpu_blocks,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kv_transfers.is_empty()
            && self.pool3_checkpoints.is_empty()
            && self.swa_checkpoints.is_empty()
            && self.cpu_restored_gpu_blocks.is_empty()
            && self.cpu_evicted_gpu_blocks.is_empty()
    }

    pub fn merge(&mut self, other: ExecutionPlan) {
        self.kv_transfers.extend(other.kv_transfers);
        self.pool3_checkpoints.extend(other.pool3_checkpoints);
        self.swa_checkpoints.extend(other.swa_checkpoints);
        self.cpu_restored_gpu_blocks
            .extend(other.cpu_restored_gpu_blocks);
        self.cpu_evicted_gpu_blocks
            .extend(other.cpu_evicted_gpu_blocks);
    }
}

/// Copyable snapshot of live scheduler queue depths and KV block usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SchedulerMetricsSnapshot {
    pub running: usize,
    pub waiting: usize,
    pub kv_used_blocks: usize,
    pub kv_total_blocks: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ScheduleOutput {
    pub plan: StepPlan,
    pub execution_plan: ExecutionPlan,
    pub preempted_seqs: Vec<SeqId>,
    pub swapped_in_seqs: Vec<SeqId>,
    pub cpu_restored_blocks: usize,
    pub prefix_hit_tokens: u64,
}

#[derive(Debug, Clone, Copy)]
struct PendingPool3Export {
    block_hash: BlockHash,
    ckpt_slot: i32,
    token_offset: u32,
    block_index: usize,
}

#[derive(Debug, Clone)]
struct SeqState {
    seq_id: SeqId,
    request_id: RequestId,
    prompt_token_ids: Vec<u32>,
    replay_end: usize,
    local_swa: bool,
    generated_token_ids: Vec<u32>,
    sampling: SamplingParams,
    mm_block_hashes: Vec<[u8; 32]>,
    mm_tokens_per_image: Vec<u32>,
    vision: Option<VisionBatch>,
    vision_token_positions: Vec<u32>,
    pub mrope_position_delta: i32,
    num_computed_tokens: usize,
    cached_prompt_tokens: u32,
    block_table: Vec<i32>,
    cached_block_hashes: Vec<BlockHash>,
    gdn_state_slot: i32,
    ple_state_slot: i32,
    ckpt_offset: i32,
    ckpt_slot: i32,
    swa_ckpt_slot: Option<u32>,
    swa_ckpt_offset: i32,
    last_swa_saved_offset: usize,
    last_step_max_written_pos: usize,
    pending_export_ckpt: Option<PendingPool3Export>,
    prev_accepted_slot_idx: u8,
    pending_draft_tokens: Vec<u32>,
    last_scheduled_chunk_tokens: usize,
    last_scheduled_spec_tokens: usize,
    was_prefill_step: bool,
    enqueued_step: u64,
    spec_meta: SeqSpecMeta,
}

/// Slice a full-prompt `VisionBatch` and its prompt-relative `vision_token_positions`
/// to the prefill chunk `[chunk_start..chunk_end)`.
///
/// - Slices `mrope_pos_ids` across all 3 axes only when `prompt_len > 0`, `chunk_end <= prompt_len`,
///   and all 3 axes have exact length `prompt_len`, keeping 3D MRoPE active on every prefill chunk
///   (including text-only chunks after images) without ever treating vision-only `mrope_pos_ids`
///   (`len == total_vis_tokens`) as full-prompt MRoPE.
/// - Copies only the rows of `patch_embeds_f16` (and each `deepstack_embeds` layer) whose
///   visual token positions fall inside `[chunk_start..chunk_end)`, emitting chunk-relative
///   positions `pos - chunk_start`.
/// - Slices `tokens_per_image`, `grid_thw`, `mm_block_hashes`, and `num_images` to the images
///   contributing visual tokens to this chunk (handling images that straddle chunk boundaries).
/// - Returns `None` when the chunk has neither overlapping visual tokens nor full 3D MRoPE.
pub fn slice_vision_batch_for_chunk(
    vision: &VisionBatch,
    vision_token_positions: &[u32],
    prompt_len: usize,
    chunk_start: usize,
    chunk_end: usize,
) -> Option<(VisionBatch, Vec<u32>)> {
    if chunk_end <= chunk_start {
        return None;
    }

    let has_full_mrope = prompt_len > 0
        && chunk_end <= prompt_len
        && vision.mrope_pos_ids.iter().all(|ax| ax.len() == prompt_len);
    let mrope_pos_ids = if has_full_mrope {
        [
            vision.mrope_pos_ids[0][chunk_start..chunk_end].to_vec(),
            vision.mrope_pos_ids[1][chunk_start..chunk_end].to_vec(),
            vision.mrope_pos_ids[2][chunk_start..chunk_end].to_vec(),
        ]
    } else {
        [Vec::new(), Vec::new(), Vec::new()]
    };

    let pos_count = vision_token_positions.len();
    let tpi_sum: usize = vision.tokens_per_image.iter().map(|&c| c as usize).sum();
    let (total_vis_tokens, hidden_size) =
        if pos_count > 0 && vision.patch_embeds_f16.len() % pos_count == 0 {
            (pos_count, vision.patch_embeds_f16.len() / pos_count)
        } else if tpi_sum > 0 && vision.patch_embeds_f16.len() % tpi_sum == 0 {
            (tpi_sum, vision.patch_embeds_f16.len() / tpi_sum)
        } else {
            (pos_count, 0)
        };

    let mut chunk_vis_indices: Vec<usize> = Vec::new();
    let mut chunk_vis_positions: Vec<u32> = Vec::new();
    let mut patch_embeds_f16: Vec<u16> = Vec::new();

    if hidden_size > 0 {
        for (vis_idx, &pos) in vision_token_positions.iter().enumerate() {
            let pos_usize = pos as usize;
            if pos_usize >= chunk_start && pos_usize < chunk_end {
                let row_start = vis_idx.saturating_mul(hidden_size);
                let row_end = row_start.saturating_add(hidden_size);
                if row_end <= vision.patch_embeds_f16.len() {
                    patch_embeds_f16
                        .extend_from_slice(&vision.patch_embeds_f16[row_start..row_end]);
                    chunk_vis_indices.push(vis_idx);
                    chunk_vis_positions.push((pos_usize - chunk_start) as u32);
                }
            }
        }
    }

    if chunk_vis_positions.is_empty() && !has_full_mrope {
        return None;
    }

    debug_assert_eq!(
        patch_embeds_f16.len(),
        chunk_vis_positions.len().saturating_mul(hidden_size)
    );

    let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = Vec::new();
    if !chunk_vis_indices.is_empty() && total_vis_tokens > 0 {
        for (layer_idx, data) in &vision.deepstack_embeds {
            if data.is_empty() || data.len() % total_vis_tokens != 0 {
                continue;
            }
            let ds_hidden = data.len() / total_vis_tokens;
            if ds_hidden == 0 {
                continue;
            }
            let mut sliced = Vec::with_capacity(chunk_vis_indices.len() * ds_hidden);
            for &vis_idx in &chunk_vis_indices {
                let row_start = vis_idx.saturating_mul(ds_hidden);
                let row_end = row_start.saturating_add(ds_hidden);
                if row_end <= data.len() {
                    sliced.extend_from_slice(&data[row_start..row_end]);
                }
            }
            if !sliced.is_empty() {
                deepstack_embeds.push((*layer_idx, sliced));
            }
        }
    }

    let mut tokens_per_image: Vec<u32> = Vec::new();
    let mut grid_thw: Vec<[u32; 3]> = Vec::new();
    let mut mm_block_hashes: Vec<[u8; 32]> = Vec::new();
    if !chunk_vis_indices.is_empty() && !vision.tokens_per_image.is_empty() {
        let mut img_ends = Vec::with_capacity(vision.tokens_per_image.len());
        let mut acc = 0usize;
        for &count in &vision.tokens_per_image {
            acc = acc.saturating_add(count as usize);
            img_ends.push(acc);
        }
        let mut per_img_counts = vec![0u32; vision.tokens_per_image.len()];
        for &vis_idx in &chunk_vis_indices {
            let img_idx = img_ends.partition_point(|&end| end <= vis_idx);
            if img_idx < per_img_counts.len() {
                per_img_counts[img_idx] += 1;
            }
        }
        for (img_idx, cnt) in per_img_counts.into_iter().enumerate() {
            if cnt > 0 {
                tokens_per_image.push(cnt);
                if let Some(&g) = vision.grid_thw.get(img_idx) {
                    grid_thw.push(g);
                }
                if let Some(&h) = vision.mm_block_hashes.get(img_idx) {
                    mm_block_hashes.push(h);
                }
            }
        }
    }

    let num_images = tokens_per_image.len() as u32;
    Some((
        VisionBatch {
            num_images,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: vision.mrope_position_delta,
            mm_block_hashes,
        },
        chunk_vis_positions,
    ))
}

impl SeqState {
    fn total_tokens(&self) -> usize {
        self.prompt_token_ids.len() + self.generated_token_ids.len()
    }

    fn prefill_end(&self) -> usize {
        self.prompt_token_ids.len().max(self.replay_end)
    }

    fn is_prefill(&self) -> bool {
        self.num_computed_tokens < self.prefill_end()
    }

    fn token_at(&self, pos: usize) -> u32 {
        if pos < self.prompt_token_ids.len() {
            self.prompt_token_ids[pos]
        } else {
            let gen_idx = pos - self.prompt_token_ids.len();
            self.generated_token_ids[gen_idx]
        }
    }

    /// Exact committed `[tok[start_pos - 2], tok[start_pos - 1]]` padded with `248046`
    /// when `start_pos < 2` (immune to rejected speculative draft pollution).
    fn ple_prev2_at(&self, start_pos: usize) -> [u32; 2] {
        let pad = DEFAULT_PLE_PAD_TOKEN_ID;
        let t_minus_2 = if start_pos >= 2 {
            self.token_at(start_pos - 2)
        } else {
            pad
        };
        let t_minus_1 = if start_pos >= 1 {
            self.token_at(start_pos - 1)
        } else {
            pad
        };
        [t_minus_2, t_minus_1]
    }

    fn mm_block_salts(&self, page_size: u32) -> Vec<(usize, [u8; 32])> {
        build_mm_block_salts(
            &self.vision_token_positions,
            &self.mm_tokens_per_image,
            &self.mm_block_hashes,
            page_size,
        )
    }

    fn all_tokens_vec(&self) -> Vec<u32> {
        let mut v = Vec::with_capacity(self.total_tokens());
        v.extend_from_slice(&self.prompt_token_ids);
        v.extend_from_slice(&self.generated_token_ids);
        v
    }
}

#[inline]
fn div_ceil(a: usize, b: usize) -> usize {
    if a == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// Snap a prefill chunk end `[start_pos .. end_pos)` for V5 SSD cache alignment:
/// - Mid-prefill `ssd_interval` clamping is intentionally REMOVED (`v0.2.2-beta12`): intermediate
///   chunks always run at full `max_num_batched_tokens` (preventing ~2,000+ tok/s throughput loss
///   on 131K+ prompts when `--ssd-cache-interval-tokens` is set); SSD checkpoints export cleanly
///   at natural chunk / mid-chunk `BT=64` Pool 3 boundaries.
/// - When `snap_prompt_end` is `true` (SWA-only models such as Muse without mid-chunk Pool 3
///   capture, or when `external_pool3_ready` is disabled) and
///   `aligned_end = ((prompt_len - 1) / logical_ps) * logical_ps >= ssd_min_context - logical_ps`,
///   snap strictly `< prompt_len` so live SWA state matches the exact page-aligned full-prompt
///   SSD export boundary (leaving `1..=logical_ps` tail tokens for the final step).
///   Models with mid-chunk Pool 3 GDN/PLE capture (Qwen4/Qwen3.8) pass `snap_prompt_end = false`
///   and export directly from their `BT = 64` mid-chunk Pool 3 checkpoint without an extra tail step.
fn snap_prefill_chunk_for_ssd(
    start_pos: usize,
    end_pos: usize,
    prompt_len: usize,
    logical_ps: usize,
    ssd_min_context: usize,
    _ssd_interval: usize,
    snap_prompt_end: bool,
) -> usize {
    if logical_ps == 0 || end_pos <= start_pos || prompt_len < ssd_min_context {
        return end_pos;
    }
    let mut capped = end_pos;
    if snap_prompt_end {
        let aligned_end = (prompt_len.saturating_sub(1) / logical_ps) * logical_ps;
        let min_aligned_end = ssd_min_context.saturating_sub(logical_ps);
        if aligned_end > 0
            && aligned_end >= min_aligned_end
            && start_pos < aligned_end
            && capped > aligned_end
        {
            capped = aligned_end;
        }
    }
    capped
}

/// Compute the exact pre-forward Pool 3 checkpoint capture boundary (`block_end_offset`, aligned
/// to both `page_size` and `BT = 64` for fast `gdn_chunk.cu` mid-chunk export or exact chunk-end
/// boundary save) for a prefill chunk covering `[start_pos .. end_pos)`.
fn plan_prefill_pool3_export_offset(
    start_pos: usize,
    end_pos: usize,
    is_final_prefill_chunk: bool,
    page_size: usize,
) -> Option<usize> {
    if page_size == 0 || end_pos <= start_pos || end_pos - start_pos < page_size {
        return None;
    }
    let bt_align = if 64 % page_size == 0 {
        64
    } else {
        ((64 + page_size - 1) / page_size) * page_size
    };
    if !is_final_prefill_chunk {
        if end_pos % page_size == 0 {
            return Some(end_pos);
        }
        let k = (end_pos - start_pos) / bt_align;
        if k > 0 {
            let off = start_pos + k * bt_align;
            if off > start_pos
                && off < end_pos
                && (off - start_pos) % 64 == 0
                && off % page_size == 0
            {
                return Some(off);
            }
        }
        return None;
    }

    let chunk_len = end_pos - start_pos;
    if chunk_len > bt_align {
        // Strictly `< end_pos` and `(off - start_pos) % 64 == 0` so BOTH identical-prompt
        // repeats (which leave >= 1 token to compute) AND shared-prefix extensions hit on
        // the fast Tensor-Core `gdn_chunk.cu` path!
        let k = (end_pos - 1 - start_pos) / bt_align;
        if k > 0 {
            let off = start_pos + k * bt_align;
            if off > start_pos
                && off < end_pos
                && (off - start_pos) % 64 == 0
                && off % page_size == 0
            {
                return Some(off);
            }
        }
    }
    if end_pos % page_size == 0 {
        return Some(end_pos);
    }
    None
}

/// Compute `#1994` native MTP offset-successor block hashes.
///
/// Each full block `[blk * page_size .. (blk + 1) * page_size)` incorporates its
/// immediate successor token `tokens[(blk + 1) * page_size]` (`SeqSpecMeta::mtp_prefix_next`).
/// Trailing boundary blocks lacking a successor token are omitted from the returned hashes
/// and reported as `SeqSpecMeta { mtp_ready: false, mtp_prefix_next: None }`.
pub fn compute_mtp_offset_block_hashes(
    tokens: &[u32],
    page_size: usize,
    mm_block_hashes: &[[u8; 32]],
) -> (Vec<BlockHash>, Vec<u32>, SeqSpecMeta) {
    let salts: Vec<(usize, [u8; 32])> = mm_block_hashes.iter().map(|&h| (0, h)).collect();
    compute_mtp_offset_block_hashes_with_salts(tokens, page_size, &salts)
}

/// Position-aware variant of `compute_mtp_offset_block_hashes` injecting each
/// multimodal image digest at its exact logical block index.
pub fn compute_mtp_offset_block_hashes_with_salts(
    tokens: &[u32],
    page_size: usize,
    mm_block_salts: &[(usize, [u8; 32])],
) -> (Vec<BlockHash>, Vec<u32>, SeqSpecMeta) {
    if page_size == 0 || tokens.len() <= page_size {
        return (Vec::new(), Vec::new(), SeqSpecMeta::default());
    }
    let full_blocks = tokens.len() / page_size;
    let tail_end = full_blocks * page_size;
    let spec_meta = if tail_end < tokens.len() {
        SeqSpecMeta {
            mtp_ready: true,
            mtp_prefix_next: Some(tokens[tail_end]),
        }
    } else {
        SeqSpecMeta::default()
    };
    let ready_blocks = if tail_end < tokens.len() {
        full_blocks
    } else {
        full_blocks.saturating_sub(1)
    };
    let mut hashes = Vec::with_capacity(ready_blocks);
    let mut successors = Vec::with_capacity(ready_blocks);
    let mut buf = Vec::with_capacity(page_size + 1);
    let mut parent: Option<BlockHash> = None;

    for blk in 0..ready_blocks {
        let base = blk * page_size;
        let end = base + page_size;
        let succ = tokens[end];
        buf.clear();
        buf.extend_from_slice(&tokens[base..end]);
        buf.push(succ);
        let h = compute_next_block_hash_at(parent, blk, &buf, mm_block_salts);
        hashes.push(h);
        successors.push(succ);
        parent = Some(h);
    }
    (hashes, successors, spec_meta)
}

/// Tick-based amortized O(1) LRU tracking `#1994` MTP successor tokens per block hash.
/// Hit refreshes protect hot root/prefix blocks from eviction under long runs.
#[derive(Debug, Clone)]
struct MtpSuccessorLru {
    entries: HashMap<BlockHash, (u32, u64)>,
    order: VecDeque<(BlockHash, u64)>,
    tick: u64,
    cap: usize,
}

impl MtpSuccessorLru {
    fn new(cap: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            tick: 0,
            cap: cap.max(1),
        }
    }

    #[inline]
    fn get(&self, hash: BlockHash) -> Option<u32> {
        self.entries.get(&hash).map(|&(succ, _)| succ)
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    fn compact_if_needed(&mut self) {
        let limit = self.cap.saturating_mul(4).max(16);
        if self.order.len() <= limit {
            return;
        }
        let mut live: Vec<(BlockHash, u64)> = self
            .entries
            .iter()
            .map(|(&h, &(_, t))| (h, t))
            .collect();
        live.sort_by_key(|&(_, t)| t);
        self.order.clear();
        self.order.extend(live);
    }

    fn record(&mut self, hash: BlockHash, successor: u32) {
        let t = self.next_tick();
        if let Some(slot) = self.entries.get_mut(&hash) {
            // Preserve the immutable recorded successor on duplicate hash while refreshing LRU recency.
            slot.1 = t;
            self.order.push_back((hash, t));
            self.compact_if_needed();
            return;
        }
        self.entries.insert(hash, (successor, t));
        self.order.push_back((hash, t));
        while self.entries.len() > self.cap {
            let Some((cand_h, cand_t)) = self.order.pop_front() else {
                break;
            };
            if self
                .entries
                .get(&cand_h)
                .is_some_and(|&(_, cur_t)| cur_t == cand_t)
            {
                self.entries.remove(&cand_h);
            }
        }
        self.compact_if_needed();
    }

    fn touch_and_get(&mut self, hash: BlockHash) -> Option<u32> {
        let t = self.next_tick();
        let succ = {
            let slot = self.entries.get_mut(&hash)?;
            slot.1 = t;
            slot.0
        };
        self.order.push_back((hash, t));
        self.compact_if_needed();
        Some(succ)
    }
}

fn validate_mtp_prefix_adoption(
    matched_hashes: &[BlockHash],
    tokens: &[u32],
    page_size: usize,
    mtp_lru: &mut MtpSuccessorLru,
) -> usize {
    if page_size == 0 {
        return 0;
    }
    let mut valid_blocks = 0usize;
    for (blk, &h) in matched_hashes.iter().enumerate() {
        let Some(cp) = (blk + 1).checked_mul(page_size) else {
            break;
        };
        let Some(cached_succ) = mtp_lru.get(h) else {
            // Fail closed if an MTP block hash lacks a recorded successor identity.
            break;
        };
        if tokens.get(cp).copied() != Some(cached_succ) {
            break;
        }
        // Hit confirmed: refresh LRU recency so hot root/prefix blocks resist eviction.
        let _ = mtp_lru.touch_and_get(h);
        valid_blocks += 1;
    }
    valid_blocks
}

fn apply_mtp_adoption_guard(
    kv: &mut KvCacheManager,
    restored: &mut PrefixRestoreResult,
    tokens: &[u32],
    page_size: usize,
    enforce_ckpt: bool,
    mtp_lru: &mut MtpSuccessorLru,
) {
    if restored.matched_hashes.is_empty() {
        return;
    }
    let mut valid_len =
        validate_mtp_prefix_adoption(&restored.matched_hashes, tokens, page_size, mtp_lru)
            .min(restored.matched_hashes.len())
            .min(restored.block_ids.len());
    let kept_ckpt = restored.best_checkpoint.filter(|&(b, _)| b < valid_len);
    // P1: if truncation dropped the deepest Pool 3 checkpoint while checkpoints are enforced,
    // clear the entire prefix match and unpin so hybrid GDN/PLE never skips prefill zero-state.
    if enforce_ckpt && kept_ckpt.is_none() {
        valid_len = 0;
    }
    if valid_len < restored.matched_hashes.len() {
        kv.release_sequence_blocks(
            &restored.matched_hashes[valid_len..],
            &restored.block_ids[valid_len..],
        );
        restored.matched_hashes.truncate(valid_len);
        restored.block_ids.truncate(valid_len);
        restored.gpu_hit_blocks = restored.gpu_hit_blocks.min(valid_len);
        restored.best_checkpoint = kept_ckpt.filter(|&(b, _)| b < valid_len);
        restored.best_checkpoint_hash = restored
            .best_checkpoint
            .and_then(|(b, _)| restored.matched_hashes.get(b).copied());
    }
}

/// GPU KV blocks needed to admit `cand`: uncached prompt blocks plus CPU->GPU restored L2 blocks.
#[inline]
fn estimate_admission_gpu_blocks(cand: &WaitingCandidate, page_size: usize) -> usize {
    div_ceil(cand.remaining_tokens, page_size)
        .saturating_add(cand.l2_prefix_blocks)
        .max(1)
}

/// Ensure decode sequences hold GPU KV blocks for `total_tokens + 1 + spec_k` when entering
/// `PureSpecDecode` (including fallback from `PurePrefill`), shrinking `effective_spec_k` down
/// to allocated block capacity (possibly `0`) so `slot_mapping` never aliases physical block 0.
#[allow(clippy::too_many_arguments)]
fn allocate_pure_spec_decode_batch(
    running: &mut [SeqState],
    decode_indices: &[usize],
    kv: &mut KvCacheManager,
    page_size: usize,
    max_batched: usize,
    allow_spec: bool,
    cfg_spec_k: u32,
    token_allocs: &mut [usize],
    decode_rr_cursor: &mut usize,
) -> (bool, u32) {
    if decode_indices.is_empty() {
        return (false, 0);
    }
    let n = decode_indices.len();
    let start = *decode_rr_cursor % n;
    let mut rotated = Vec::with_capacity(n);
    for offset in 0..n {
        rotated.push(decode_indices[(start + offset) % n]);
    }

    let want_spec = if allow_spec { cfg_spec_k as usize } else { 0 };
    let mut effective_spec = want_spec;
    let mut runnable = Vec::with_capacity(n);
    let mut prev_lens = Vec::with_capacity(n);

    for &i in &rotated {
        let prev_len = running[i].block_table.len();
        prev_lens.push((i, prev_len));
        let total = running[i].total_tokens();
        let last_pos = total.saturating_sub(1);
        let needed_tokens = total + 1 + want_spec;
        let needed_blocks = div_ceil(needed_tokens, page_size);
        while running[i].block_table.len() < needed_blocks {
            match kv.allocate_block_with_eviction() {
                Ok(bid) => running[i].block_table.push(bid),
                Err(_) => break,
            }
        }
        let capacity = (running[i].block_table.len() * page_size).saturating_sub(last_pos);
        if capacity == 0 {
            token_allocs[i] = 0;
            continue;
        }
        let seq_max_spec = capacity.saturating_sub(1).min(want_spec);
        effective_spec = effective_spec.min(seq_max_spec);
        runnable.push(i);
    }

    if runnable.is_empty() {
        for (i, prev_len) in prev_lens {
            let floor_len = prev_len.max(running[i].cached_block_hashes.len());
            while running[i].block_table.len() > floor_len {
                if let Some(tail_bid) = running[i].block_table.pop() {
                    kv.allocator_mut().free_kv_block(tail_bid);
                }
            }
        }
        return (false, 0);
    }

    let mut remaining_budget = max_batched;
    let decode_step_tokens = 1 + effective_spec;
    let mut batch_spec = effective_spec;
    let mut scheduled = Vec::with_capacity(runnable.len());
    for &i in &runnable {
        if remaining_budget >= decode_step_tokens {
            token_allocs[i] = decode_step_tokens;
            remaining_budget -= decode_step_tokens;
            scheduled.push(i);
        } else if remaining_budget > 0 {
            token_allocs[i] = 1;
            remaining_budget -= 1;
            batch_spec = 0;
            scheduled.push(i);
        } else {
            token_allocs[i] = 0;
        }
    }
    if scheduled.is_empty() {
        for (i, prev_len) in prev_lens {
            let floor_len = prev_len.max(running[i].cached_block_hashes.len());
            while running[i].block_table.len() > floor_len {
                if let Some(tail_bid) = running[i].block_table.pop() {
                    kv.allocator_mut().free_kv_block(tail_bid);
                }
            }
        }
        return (false, 0);
    }
    if batch_spec < effective_spec {
        for &i in &scheduled {
            token_allocs[i] = 1 + batch_spec;
        }
    }
    // Release unused extra speculative KV blocks immediately when `batch_spec` degrades to 0
    // (including blocks pre-reserved in Step 1) or for sequences not scheduled this step.
    for (i, prev_len) in prev_lens {
        let is_sched = token_allocs[i] > 0;
        let keep_blocks = if !is_sched || (batch_spec == 0 && (want_spec > 0 || cfg_spec_k > 0)) {
            div_ceil(running[i].total_tokens().max(1), page_size)
                .max(running[i].cached_block_hashes.len())
        } else if batch_spec < want_spec {
            div_ceil(running[i].total_tokens().max(1) + batch_spec, page_size)
                .max(prev_len)
                .max(running[i].cached_block_hashes.len())
        } else {
            running[i].block_table.len()
        };
        while running[i].block_table.len() > keep_blocks {
            if let Some(tail_bid) = running[i].block_table.pop() {
                kv.allocator_mut().free_kv_block(tail_bid);
            }
        }
    }
    *decode_rr_cursor = if scheduled.len() < n {
        (start + scheduled.len()) % n
    } else {
        (start + 1) % n
    };
    (true, batch_spec as u32)
}

fn probe_prefix_tiers(
    kv: &KvCacheManager,
    hashes: &[BlockHash],
    tokens: &[u32],
    page_size: usize,
    is_mtp: bool,
    require_ckpt: bool,
    mtp_successors: &MtpSuccessorLru,
) -> (usize, usize) {
    let mut l1 = 0usize;
    let mut l2 = 0usize;
    let mut in_l2 = false;
    let mut deepest_ckpt_len: Option<usize> = None;
    let is_swa_arch = kv.capacity_plan().pool1a_swa_seq_slots > 0;
    if is_swa_arch && require_ckpt && kv.capacity_plan().pool1a_swa_ckpt_slots == 0 {
        return (0, 0);
    }

    for (blk, &h) in hashes.iter().enumerate() {
        if is_mtp {
            let Some(cp) = (blk + 1).checked_mul(page_size) else {
                break;
            };
            let ok = mtp_successors
                .get(h)
                .is_some_and(|succ| tokens.get(cp).copied() == Some(succ));
            if !ok {
                break;
            }
        }
        let Some(node) = kv.radix().get(h) else {
            break;
        };
        if !in_l2 && node.block_id.is_some() {
            l1 += 1;
        } else if node.in_cpu_offload || kv.offload().is_some_and(|o| o.contains(h)) {
            in_l2 = true;
            l2 += 1;
        } else {
            break;
        }
        if require_ckpt {
            let has_ckpt = if is_swa_arch {
                let expected_off = ((blk + 1) * page_size) as u32;
                let exact_rec = kv
                    .swa_ckpt_pool()
                    .get(h)
                    .is_some_and(|r| r.token_offset == expected_off);
                let l2_ready = exact_rec && kv.state_tier().is_some_and(|t| t.is_l2_ready(h));
                kv.swa_ckpt_pool().is_restorable_at_offset(h, expected_off) || l2_ready
            } else {
                node.checkpoint_slot.is_some()
                    || kv.pool3().is_restorable_from_cpu(h)
                    || kv.state_tier().is_some_and(|t| t.is_l2_ready(h))
            };
            if has_ckpt {
                deepest_ckpt_len = Some(blk + 1);
            }
        }
    }

    if require_ckpt {
        let keep = deepest_ckpt_len.unwrap_or(0);
        let kept_l1 = l1.min(keep);
        let kept_l2 = keep.saturating_sub(kept_l1).min(l2);
        (kept_l1, kept_l2)
    } else {
        (l1, l2)
    }
}

/// Compute the prefix-chained `BlockHash` at `target_block_idx` from `seq.prompt_token_ids`
/// BEFORE forward runs (reusing `seq.cached_block_hashes` for already-hashed blocks).
fn compute_prefill_block_hash_at(
    seq: &SeqState,
    target_block_idx: usize,
    page_size: usize,
    is_native_mtp: bool,
) -> Option<BlockHash> {
    if page_size == 0 {
        return None;
    }
    let end_limit = (target_block_idx + 1).checked_mul(page_size)?;
    if is_native_mtp {
        // #1994: native MTP requires a successor token strictly past the block boundary.
        if end_limit >= seq.prompt_token_ids.len() {
            return None;
        }
    } else if end_limit > seq.prompt_token_ids.len() {
        return None;
    }
    if let Some(&h) = seq.cached_block_hashes.get(target_block_idx) {
        return Some(h);
    }
    let mut parent = seq.cached_block_hashes.last().copied();
    let start_blk = seq.cached_block_hashes.len();
    let mut mtp_buf = if is_native_mtp {
        Vec::with_capacity(page_size + 1)
    } else {
        Vec::new()
    };
    let mm_block_salts = seq.mm_block_salts(page_size as u32);
    for blk in start_blk..=target_block_idx {
        let base = blk * page_size;
        let end = base + page_size;
        let h = if is_native_mtp {
            let &succ = seq.prompt_token_ids.get(end)?;
            mtp_buf.clear();
            mtp_buf.extend_from_slice(&seq.prompt_token_ids[base..end]);
            mtp_buf.push(succ);
            compute_next_block_hash_at(parent, blk, &mtp_buf, &mm_block_salts)
        } else {
            compute_next_block_hash_at(
                parent,
                blk,
                &seq.prompt_token_ids[base..end],
                &mm_block_salts,
            )
        };
        parent = Some(h);
    }
    parent
}

/// Continuous batching scheduler managing Waiting, Running, and Swapped queues.
pub struct ContinuousBatchScheduler {
    config: Sm75Config,
    prefix_caching_enabled: bool,
    require_pool3_checkpoint: bool,
    require_swa_checkpoint: bool,
    external_pool3_ready: bool,
    spec_enabled: bool,
    policy: PhaseSchedulerPolicy,
    next_seq_id: SeqId,
    next_kv_load_ticket: u64,
    step_counter: u64,
    waiting: VecDeque<SeqState>,
    loading_kv: Vec<PendingKvLoad>,
    running: Vec<SeqState>,
    swapped: VecDeque<SeqState>,
    mtp_block_successors: MtpSuccessorLru,
    decode_rr_cursor: usize,
    clock_origin: Instant,
    rejected_oversized: Vec<(SeqId, RequestId, String)>,
}

impl std::fmt::Debug for ContinuousBatchScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContinuousBatchScheduler")
            .field("step_counter", &self.step_counter)
            .field("prefix_caching_enabled", &self.prefix_caching_enabled)
            .field("require_pool3_checkpoint", &self.require_pool3_checkpoint)
            .field("require_swa_checkpoint", &self.require_swa_checkpoint)
            .field("external_pool3_ready", &self.external_pool3_ready)
            .field("spec_enabled", &self.spec_enabled)
            .field("pure_phase_interleave", &self.policy.pure_phase_interleave())
            .field("last_step_phase", &self.policy.last_phase())
            .field("waiting", &self.waiting.len())
            .field("loading_kv", &self.loading_kv.len())
            .field("running", &self.running.len())
            .field("swapped", &self.swapped.len())
            .finish()
    }
}

impl ContinuousBatchScheduler {
    pub fn new(config: Sm75Config) -> Self {
        let spec_enabled = config.spec_mode.num_draft_tokens() > 0;
        let policy = PhaseSchedulerPolicy::from_config(&config);
        Self {
            config,
            prefix_caching_enabled: true,
            require_pool3_checkpoint: false,
            require_swa_checkpoint: true,
            external_pool3_ready: false,
            spec_enabled,
            policy,
            next_seq_id: 1,
            next_kv_load_ticket: 1,
            step_counter: 0,
            waiting: VecDeque::new(),
            loading_kv: Vec::new(),
            running: Vec::new(),
            swapped: VecDeque::new(),
            mtp_block_successors: MtpSuccessorLru::new(MAX_TRACKED_MTP_SUCCESSORS),
            decode_rr_cursor: 0,
            clock_origin: Instant::now(),
            rejected_oversized: Vec::new(),
        }
    }

    pub fn with_prefix_caching_enabled(mut self, enabled: bool) -> Self {
        self.prefix_caching_enabled = enabled;
        self
    }

    pub fn set_prefix_caching_enabled(&mut self, enabled: bool) {
        self.prefix_caching_enabled = enabled;
    }

    pub fn prefix_caching_enabled(&self) -> bool {
        self.prefix_caching_enabled
    }

    pub fn with_require_pool3_checkpoint(mut self, require: bool) -> Self {
        self.require_pool3_checkpoint = require;
        self
    }

    pub fn set_require_pool3_checkpoint(&mut self, require: bool) {
        self.require_pool3_checkpoint = require;
    }

    pub fn require_pool3_checkpoint(&self) -> bool {
        self.require_pool3_checkpoint
    }

    pub fn with_require_swa_checkpoint(mut self, require: bool) -> Self {
        self.require_swa_checkpoint = require;
        self
    }

    pub fn set_require_swa_checkpoint(&mut self, require: bool) {
        self.require_swa_checkpoint = require;
    }

    pub fn require_swa_checkpoint(&self) -> bool {
        self.require_swa_checkpoint
    }

    /// Enable/disable pre-forward Pool 3 checkpoint planning & auto-commit.
    /// Defaults to `false` so hybrid GDN/PLE models NEVER skip prefill without a real
    /// backend Pool 3 Save/Restore kernel path or explicitly committed checkpoints!
    pub fn with_external_pool3_ready(mut self, ready: bool) -> Self {
        self.external_pool3_ready = ready;
        self
    }

    pub fn set_external_pool3_ready(&mut self, ready: bool) {
        self.external_pool3_ready = ready;
    }

    pub fn external_pool3_ready(&self) -> bool {
        self.external_pool3_ready
    }

    pub fn with_spec_enabled(mut self, enabled: bool) -> Self {
        self.spec_enabled = enabled;
        self
    }

    pub fn spec_enabled(&self) -> bool {
        self.spec_enabled
    }

    pub fn with_pure_phase_interleave(mut self, enabled: bool) -> Self {
        self.policy.set_pure_phase_interleave(enabled);
        self
    }

    pub fn set_pure_phase_interleave(&mut self, enabled: bool) {
        self.policy.set_pure_phase_interleave(enabled);
    }

    pub fn pure_phase_interleave(&self) -> bool {
        self.policy.pure_phase_interleave()
    }

    /// Last execution phase emitted by `schedule()`.
    pub fn last_step_phase(&self) -> StepPhase {
        self.policy.last_phase()
    }

    /// Feed observed prefill step timing into the calibrated stall-time budget EMA.
    pub fn record_prefill_step_timing(&mut self, tokens: usize, elapsed_secs: f64) {
        self.policy.record_prefill_step_timing(tokens, elapsed_secs);
    }

    pub fn policy(&self) -> &PhaseSchedulerPolicy {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut PhaseSchedulerPolicy {
        &mut self.policy
    }

    pub fn with_prefill_coalesce(mut self, cfg: PrefillCoalesceConfig) -> Self {
        self.policy.set_prefill_coalesce(cfg);
        self
    }

    pub fn set_prefill_coalesce(&mut self, cfg: PrefillCoalesceConfig) {
        self.policy.set_prefill_coalesce(cfg);
    }

    pub fn prefill_coalesce(&self) -> &PrefillCoalesceConfig {
        self.policy.prefill_coalesce()
    }

    pub fn is_native_mtp(&self) -> bool {
        matches!(self.config.spec_mode, SpecMode::Mtp { .. })
    }

    /// Returns `true` when this scheduler/KV configuration captures mid-chunk Pool 3 GDN/PLE
    /// checkpoints (`gdn_chunk.cu` `BT = 64` offset export), so V5 SSD prefill skips the extra
    /// `1..=logical_ps`-token prompt-end tail split. SWA-only models without Pool 3 (e.g.
    /// Muse-Glimmer) keep `snap_prompt_end = true` so their SWA-2048 ring snapshot stays exact.
    #[inline]
    fn supports_mid_chunk_pool3_export(&self, kv: &KvCacheManager) -> bool {
        let plan = kv.capacity_plan();
        self.external_pool3_ready
            && plan.pool3_ckpt_slots > 0
            && plan.pool1a_swa_seq_slots == 0
            && plan.layout.num_gdn_layers > 0
    }

    /// Total unallocated KV blocks still required by running prefill sequences.
    pub fn pending_running_prefill_blocks(&self, page_size: usize) -> usize {
        let ps = page_size.max(1);
        self.running
            .iter()
            .filter(|s| s.is_prefill())
            .map(|s| {
                let needed = div_ceil(s.prefill_end(), ps);
                needed.saturating_sub(s.block_table.len())
            })
            .sum()
    }

    /// Return the `#1994` MTP prefix readiness metadata for a running/waiting/swapped sequence.
    pub fn seq_spec_meta(&self, seq_id: SeqId) -> Option<SeqSpecMeta> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .chain(self.swapped.iter())
            .find(|s| s.seq_id == seq_id)
            .map(|s| s.spec_meta)
    }

    /// Lookup the recorded successor token for an MTP offset-keyed `BlockHash` (`#1994`).
    pub fn mtp_block_successor(&self, hash: BlockHash) -> Option<u32> {
        self.mtp_block_successors.get(hash)
    }

    pub fn config(&self) -> &Sm75Config {
        &self.config
    }

    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn num_loading_kv(&self) -> usize {
        self.loading_kv.len()
    }

    pub fn is_loading_kv(&self, request_id: &str) -> bool {
        self.loading_kv
            .iter()
            .any(|p| p.request.request_id == request_id)
    }

    pub fn loading_kv_state(&self, request_id: &str) -> Option<RequestKvLoadState> {
        self.loading_kv
            .iter()
            .find(|p| p.request.request_id == request_id)
            .map(|p| p.state)
    }

    pub fn loading_kv_state_by_seq(&self, seq_id: SeqId) -> Option<RequestKvLoadState> {
        self.loading_kv
            .iter()
            .find(|p| p.seq_id == seq_id)
            .map(|p| p.state)
    }

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn num_swapped(&self) -> usize {
        self.swapped.len()
    }

    pub fn has_pending_work(&self) -> bool {
        !self.waiting.is_empty()
            || !self.loading_kv.is_empty()
            || !self.running.is_empty()
            || !self.swapped.is_empty()
    }

    fn validate_incoming_request(&self, req: &IncomingRequest) -> Result<()> {
        if req.prompt_token_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' has empty prompt_token_ids",
                req.request_id
            )));
        }
        let max_model_len = if self.config.max_model_len > 0 {
            self.config.max_model_len as usize
        } else {
            self.config.geometry().max_position_embeddings as usize
        };
        if req.prompt_token_ids.len() >= max_model_len {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' prompt length {} >= max_model_len {}",
                req.request_id,
                req.prompt_token_ids.len(),
                max_model_len
            )));
        }
        Ok(())
    }

    /// Park a request in `loading_kv` while an asynchronous L2/L3/P2P KV+state restore runs off
    /// the critical decode path. Active `running` decode batches continue without stalling!
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_async_kv_load(
        &mut self,
        req: IncomingRequest,
        tier: KvLoadTier,
        expected_tokens: u32,
        source_island: Option<usize>,
        reserved_block_ids: Vec<i32>,
        reserved_gdn_slot: i32,
        reserved_ple_slot: i32,
        reserved_swa_slot: i32,
    ) -> Result<(SeqId, KvLoadTicketId)> {
        self.validate_incoming_request(&req)?;
        if (expected_tokens as usize) >= req.prompt_token_ids.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' expected_tokens {} >= prompt length {}",
                req.request_id,
                expected_tokens,
                req.prompt_token_ids.len()
            )));
        }
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        let ticket = KvLoadTicketId(self.next_kv_load_ticket);
        self.next_kv_load_ticket += 1;
        let state = match tier {
            KvLoadTier::L2Host => RequestKvLoadState::LoadingFromL2 {
                ticket,
                expected_tokens,
            },
            KvLoadTier::L3Ssd => RequestKvLoadState::LoadingFromL3 {
                ticket,
                expected_tokens,
            },
            KvLoadTier::PeerP2p => RequestKvLoadState::LoadingFromPeer {
                ticket,
                source_island: source_island.unwrap_or(0),
                expected_tokens,
            },
        };
        self.loading_kv.push(PendingKvLoad {
            ticket,
            seq_id,
            request: req,
            state,
            reserved_block_ids,
            reserved_gdn_slot,
            reserved_ple_slot,
            reserved_swa_slot,
            enqueued_step: self.step_counter,
        });
        Ok((seq_id, ticket))
    }

    fn release_pending_kv_load_resources(kv: &mut KvCacheManager, pending: &mut PendingKvLoad) {
        for bid in pending.reserved_block_ids.drain(..) {
            kv.allocator_mut().free_kv_block(bid);
        }
        if pending.reserved_gdn_slot >= 0 {
            kv.allocator_mut().free_gdn_seq_slot(pending.reserved_gdn_slot);
            pending.reserved_gdn_slot = -1;
        }
        if pending.reserved_ple_slot >= 0 {
            kv.allocator_mut().free_ple_slot(pending.reserved_ple_slot);
            pending.reserved_ple_slot = -1;
        }
        if pending.reserved_swa_slot >= 0 {
            kv.allocator_mut().free_swa_ring_slot(pending.reserved_swa_slot);
            pending.reserved_swa_slot = -1;
        }
    }

    /// Atomically promote a finished async KV load from `loading_kv` to `waiting` (`Ready`),
    /// injecting restored prefix blocks into `RadixPrefixCache` and returning `(seq_id, page_gens)`.
    /// Returns `Ok(None)` if the ticket was already aborted or cancelled.
    pub fn complete_async_kv_load(
        &mut self,
        kv: &mut KvCacheManager,
        completed: CompletedKvLoad,
    ) -> Result<Option<(SeqId, Vec<u64>)>> {
        let Some(pos) = self
            .loading_kv
            .iter()
            .position(|p| p.ticket == completed.ticket)
        else {
            return Ok(None);
        };
        let mut pending = self.loading_kv.remove(pos);
        let prompt_len = pending.request.prompt_token_ids.len();
        let restored_tokens = completed.restored_tokens as usize;
        if restored_tokens >= prompt_len
            || completed.restored_block_ids.len() != completed.restored_block_hashes.len()
            || (restored_tokens > 0 && completed.restored_block_ids.is_empty())
        {
            Self::release_pending_kv_load_resources(kv, &mut pending);
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid CompletedKvLoad for '{}' (restored_tokens={}, prompt_len={}, blocks={}, hashes={})",
                pending.request.request_id,
                restored_tokens,
                prompt_len,
                completed.restored_block_ids.len(),
                completed.restored_block_hashes.len(),
            )));
        }

        // Release any pre-reserved GPU KV blocks that were NOT adopted into `restored_block_ids`.
        for bid in pending.reserved_block_ids.drain(..) {
            if !completed.restored_block_ids.contains(&bid) {
                kv.allocator_mut().free_kv_block(bid);
            }
        }
        let gdn_slot = if completed.preloaded_gdn_slot >= 0 {
            if pending.reserved_gdn_slot >= 0
                && pending.reserved_gdn_slot != completed.preloaded_gdn_slot
            {
                kv.allocator_mut().free_gdn_seq_slot(pending.reserved_gdn_slot);
            }
            completed.preloaded_gdn_slot
        } else {
            pending.reserved_gdn_slot
        };
        let ple_slot = if completed.preloaded_ple_slot >= 0 {
            if pending.reserved_ple_slot >= 0
                && pending.reserved_ple_slot != completed.preloaded_ple_slot
            {
                kv.allocator_mut().free_ple_slot(pending.reserved_ple_slot);
            }
            completed.preloaded_ple_slot
        } else {
            pending.reserved_ple_slot
        };
        if restored_tokens == 0 && pending.reserved_swa_slot >= 0 {
            kv.allocator_mut().free_swa_ring_slot(pending.reserved_swa_slot);
        }

        let gens = if !completed.restored_block_ids.is_empty() {
            kv.inject_restored_prefix_blocks(
                &completed.restored_block_hashes,
                &completed.restored_block_ids,
                completed.mirrored_in_l2,
                completed.restored_ckpt_slot,
            )
        } else {
            Vec::new()
        };

        let req = pending.request;
        let mrope_position_delta = req
            .vision
            .as_ref()
            .map(|v| v.mrope_position_delta)
            .unwrap_or(0);
        let mm_tokens_per_image = req
            .vision
            .as_ref()
            .map(|v| v.tokens_per_image.clone())
            .unwrap_or_default();
        let (ckpt_slot, ckpt_offset) = match completed.restored_ckpt_slot {
            Some(slot) if slot >= 0 && restored_tokens > 0 => (slot, restored_tokens as i32),
            _ => (-1, -1),
        };
        self.waiting.push_back(SeqState {
            seq_id: pending.seq_id,
            request_id: req.request_id,
            replay_end: 0,
            local_swa: false,
            prompt_token_ids: req.prompt_token_ids,
            generated_token_ids: Vec::new(),
            sampling: req.sampling,
            mm_block_hashes: req.mm_block_hashes,
            mm_tokens_per_image,
            vision: req.vision,
            vision_token_positions: req.vision_token_positions,
            mrope_position_delta,
            num_computed_tokens: restored_tokens,
            cached_prompt_tokens: completed.restored_tokens,
            block_table: completed.restored_block_ids,
            cached_block_hashes: completed.restored_block_hashes,
            gdn_state_slot: gdn_slot,
            ple_state_slot: ple_slot,
            ckpt_offset,
            ckpt_slot,
            swa_ckpt_slot: None,
            swa_ckpt_offset: -1,
            last_swa_saved_offset: restored_tokens,
            last_step_max_written_pos: restored_tokens,
            pending_export_ckpt: None,
            prev_accepted_slot_idx: 0,
            pending_draft_tokens: Vec::new(),
            last_scheduled_chunk_tokens: 0,
            last_scheduled_spec_tokens: 0,
            was_prefill_step: false,
            enqueued_step: pending.enqueued_step,
            spec_meta: SeqSpecMeta::default(),
        });
        Ok(Some((pending.seq_id, gens)))
    }

    /// Fail-closed rollback when an async L2/L3/P2P load errors or times out: frees EVERY
    /// reserved GPU block and GDN/PLE/SWA slot (0 leaks), and optionally enqueues the request
    /// onto `waiting` for clean cold prefill from token 0.
    pub fn fail_or_cancel_async_kv_load(
        &mut self,
        kv: &mut KvCacheManager,
        ticket: KvLoadTicketId,
        fallback_to_cold_prefill: bool,
    ) -> Option<SeqId> {
        let pos = self.loading_kv.iter().position(|p| p.ticket == ticket)?;
        let mut pending = self.loading_kv.remove(pos);
        Self::release_pending_kv_load_resources(kv, &mut pending);
        let seq_id = pending.seq_id;
        if fallback_to_cold_prefill {
            let req = pending.request;
            let mrope_position_delta = req
                .vision
                .as_ref()
                .map(|v| v.mrope_position_delta)
                .unwrap_or(0);
            let mm_tokens_per_image = req
                .vision
                .as_ref()
                .map(|v| v.tokens_per_image.clone())
                .unwrap_or_default();
            self.waiting.push_back(SeqState {
                seq_id,
                request_id: req.request_id,
                replay_end: 0,
                local_swa: false,
                prompt_token_ids: req.prompt_token_ids,
                generated_token_ids: Vec::new(),
                sampling: req.sampling,
                mm_block_hashes: req.mm_block_hashes,
                mm_tokens_per_image,
                vision: req.vision,
                vision_token_positions: req.vision_token_positions,
                mrope_position_delta,
                num_computed_tokens: 0,
                cached_prompt_tokens: 0,
                block_table: Vec::new(),
                cached_block_hashes: Vec::new(),
                gdn_state_slot: -1,
                ple_state_slot: -1,
                ckpt_offset: -1,
                ckpt_slot: -1,
                swa_ckpt_slot: None,
                swa_ckpt_offset: -1,
                last_swa_saved_offset: 0,
                last_step_max_written_pos: 0,
                pending_export_ckpt: None,
                prev_accepted_slot_idx: 0,
                pending_draft_tokens: Vec::new(),
                last_scheduled_chunk_tokens: 0,
                last_scheduled_spec_tokens: 0,
                was_prefill_step: false,
                enqueued_step: pending.enqueued_step,
                spec_meta: SeqSpecMeta::default(),
            });
        }
        Some(seq_id)
    }

    /// Submit a new request to the waiting queue.
    pub fn add_request(&mut self, req: IncomingRequest) -> Result<SeqId> {
        self.add_request_with_preloaded_kv(req, Vec::new(), 0, -1)
    }

    /// Submit a request whose prefix KV blocks (and optional pre-allocated GDN/PLE slot, e.g.
    /// from V5 SSD restore for Qwen4 Plain/DFlash2/Native-MTP or Muse `SwaRing`) were already
    /// restored externally before enqueueing.
    ///
    /// Validates `req` identically to [`Self::add_request`], enforces `preloaded_tokens < prompt_len`,
    /// preserves `block_table` / `num_computed_tokens` / `cached_prompt_tokens` / `preloaded_gdn_slot`
    /// during admission without running a Radix lookup, and schedules only `preloaded_tokens..prompt_len`.
    pub fn add_request_with_preloaded_kv(
        &mut self,
        req: IncomingRequest,
        block_table: Vec<i32>,
        preloaded_tokens: u32,
        preloaded_gdn_slot: i32,
    ) -> Result<SeqId> {
        self.add_request_with_preloaded_kv_with_hashes(
            req,
            block_table,
            Vec::new(),
            preloaded_tokens,
            preloaded_gdn_slot,
        )
    }

    /// Submit a request whose prefix KV blocks were injected into `RadixPrefixCache` (pinned at
    /// `ref_count >= 1`, e.g. from V5 SSD restore) so `cached_block_hashes` preserves exact
    /// Radix ownership on admission, preemption, finish, and abort with ZERO double-free!
    pub fn add_request_with_preloaded_kv_with_hashes(
        &mut self,
        req: IncomingRequest,
        block_table: Vec<i32>,
        cached_block_hashes: Vec<BlockHash>,
        preloaded_tokens: u32,
        preloaded_gdn_slot: i32,
    ) -> Result<SeqId> {
        if req.prompt_token_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' has empty prompt_token_ids",
                req.request_id
            )));
        }
        let max_model_len = if self.config.max_model_len > 0 {
            self.config.max_model_len as usize
        } else {
            self.config.geometry().max_position_embeddings as usize
        };
        if req.prompt_token_ids.len() >= max_model_len {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' prompt length {} >= max_model_len {}",
                req.request_id,
                req.prompt_token_ids.len(),
                max_model_len
            )));
        }
        let preloaded = preloaded_tokens as usize;
        if preloaded >= req.prompt_token_ids.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' preloaded_tokens {} >= prompt length {}",
                req.request_id,
                preloaded,
                req.prompt_token_ids.len()
            )));
        }
        if preloaded > 0 && block_table.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' has preloaded_tokens={} with empty block_table",
                req.request_id, preloaded
            )));
        }
        if !cached_block_hashes.is_empty() && cached_block_hashes.len() != block_table.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' cached_block_hashes len {} != block_table len {}",
                req.request_id,
                cached_block_hashes.len(),
                block_table.len()
            )));
        }
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        let mrope_position_delta = req
            .vision
            .as_ref()
            .map(|v| v.mrope_position_delta)
            .unwrap_or(0);
        let mm_tokens_per_image = req
            .vision
            .as_ref()
            .map(|v| v.tokens_per_image.clone())
            .unwrap_or_default();
        self.waiting.push_back(SeqState {
            seq_id,
            request_id: req.request_id,
            replay_end: 0,
            local_swa: false,
            prompt_token_ids: req.prompt_token_ids,
            generated_token_ids: Vec::new(),
            sampling: req.sampling,
            mm_block_hashes: req.mm_block_hashes,
            mm_tokens_per_image,
            vision: req.vision,
            vision_token_positions: req.vision_token_positions,
            mrope_position_delta,
            num_computed_tokens: preloaded,
            cached_prompt_tokens: preloaded_tokens,
            block_table,
            cached_block_hashes,
            gdn_state_slot: preloaded_gdn_slot,
            ple_state_slot: preloaded_gdn_slot,
            ckpt_offset: -1,
            ckpt_slot: -1,
            swa_ckpt_slot: None,
            swa_ckpt_offset: -1,
            last_swa_saved_offset: preloaded,
            last_step_max_written_pos: preloaded,
            pending_export_ckpt: None,
            prev_accepted_slot_idx: 0,
            pending_draft_tokens: Vec::new(),
            last_scheduled_chunk_tokens: 0,
            last_scheduled_spec_tokens: 0,
            was_prefill_step: false,
            enqueued_step: self.step_counter,
            spec_meta: SeqSpecMeta::default(),
        });
        Ok(seq_id)
    }

    /// Supply draft token proposals from MTP / DFlash2 / DSpark for the next decode step.
    pub fn set_draft_proposals(&mut self, proposals: &[(SeqId, Vec<u32>)]) {
        let map: HashMap<SeqId, &[u32]> = proposals
            .iter()
            .map(|(id, toks)| (*id, toks.as_slice()))
            .collect();
        for seq in &mut self.running {
            if let Some(&drafts) = map.get(&seq.seq_id) {
                seq.pending_draft_tokens = drafts.to_vec();
            }
        }
    }

    /// Supply committed speculative recurrent state slot indices (`0..=K`) for the next decode step.
    pub fn set_committed_slot_indices(&mut self, slots: &[(SeqId, u8)]) {
        let map: HashMap<SeqId, u8> = slots.iter().copied().collect();
        for seq in &mut self.running {
            if let Some(&slot_idx) = map.get(&seq.seq_id) {
                seq.prev_accepted_slot_idx = slot_idx;
            }
        }
    }

    /// Abort a request by `request_id` from loading_kv, waiting, swapped, or running queues.
    pub fn abort_request(&mut self, kv: &mut KvCacheManager, request_id: &str) -> bool {
        if let Some(pos) = self
            .loading_kv
            .iter()
            .position(|p| p.request.request_id == request_id)
        {
            let mut removed = self.loading_kv.remove(pos);
            Self::release_pending_kv_load_resources(kv, &mut removed);
            return true;
        }
        if let Some(pos) = self.waiting.iter().position(|s| s.request_id == request_id) {
            if let Some(mut removed) = self.waiting.remove(pos) {
                Self::release_waiting_seq_resources(kv, &mut removed);
            }
            if self.waiting.is_empty() {
                self.policy.reset_prefill_coalesce_timer();
            }
            return true;
        }
        if let Some(pos) = self.swapped.iter().position(|s| s.request_id == request_id) {
            self.swapped.remove(pos);
            return true;
        }
        if let Some(pos) = self.running.iter().position(|s| s.request_id == request_id) {
            let mut seq = self.running.remove(pos);
            Self::release_seq_resources(kv, &mut seq);
            return true;
        }
        false
    }

    /// Build the next `StepPlan`: enforces pure-phase interleaving (when enabled),
    /// decode-protecting `AdmissionWatermark`, LPM + SJF + Aging-SRPT queue ordering,
    /// `#1994` native MTP offset-successor prefix validation, preemption + CPU KV restore,
    /// and calibrated stall-time chunked prefill.
    pub fn schedule(&mut self, kv: &mut KvCacheManager) -> Result<ScheduleOutput> {
        let now_ms = if self.policy.prefill_coalesce().is_enabled() {
            self.clock_origin.elapsed().as_millis().min(u64::MAX as u128) as u64
        } else {
            0
        };
        self.schedule_at_ms(kv, now_ms)
    }

    /// Deterministic clock-injected variant of [`Self::schedule`] enabling exact unit testing
    /// of the `pr/08` packed multi-request prefill coalescing hold-off window.
    pub fn schedule_at_ms(
        &mut self,
        kv: &mut KvCacheManager,
        now_ms: u64,
    ) -> Result<ScheduleOutput> {
        self.schedule_with_swa(kv, now_ms, None)
    }

    /// Only committed, non-final text boundaries can acquire an SWA snapshot.
    pub fn swa_boundary(&self, id: SeqId, tokens: usize) -> Option<(&[BlockHash], &[u32])> {
        let seq = self.running.iter().find(|s| s.seq_id == id)?;
        (seq.local_swa
            && seq.num_computed_tokens == tokens
            && seq.mm_block_hashes.is_empty()
            && seq.vision.is_none()
            && seq.generated_token_ids.is_empty())
        .then_some((&seq.cached_block_hashes, &seq.prompt_token_ids))
    }

    /// After restoring a complete TP ring, replace only its matched logical
    /// prefix with the exact physical Radix chain pinned by the scheduler.
    pub fn schedule_with_swa(
        &mut self,
        kv: &mut KvCacheManager,
        now_ms: u64,
        mut restore_swa: Option<
            &mut dyn FnMut(&mut KvCacheManager, SeqId, &mut [BlockHash]) -> usize,
        >,
    ) -> Result<ScheduleOutput> {
        let local_swa = restore_swa.is_some() && kv.capacity_plan().pool1a_swa_seq_slots > 0;
        let page_size = kv.logical_page_size() as usize;
        let max_seqs = self.config.max_num_seqs.min(MAX_BATCH_SEQS) as usize;
        let max_batched = self.config.max_num_batched_tokens.max(1) as usize;
        // `long_prefill_token_threshold == 0` means disabled (do not clamp to 1 tok/step!).
        let long_thresh = if self.config.long_prefill_token_threshold == 0 {
            usize::MAX
        } else {
            self.config.long_prefill_token_threshold as usize
        };
        let total_blocks = kv.capacity_plan().pool1_blocks as usize;
        let ssd_active_for_snap =
            local_swa || self.config.ssd_cache.is_enabled() || kv.ssd_store().is_some();
        let supports_mid_chunk_pool3 = self.supports_mid_chunk_pool3_export(kv);
        let snap_min = if local_swa {
            page_size
        } else {
            self.config.ssd_cache.ssd_cache_min_context_tokens as usize
        };
        let snap_interval = self.config.ssd_cache.ssd_cache_interval_tokens as usize;
        let snap_end = |start: usize, feasible: usize| {
            if local_swa {
                (start + feasible).min((start / 8192 + 1) * 8192)
            } else {
                start + feasible
            }
        };
        let ssd_snap_prompt_end = !supports_mid_chunk_pool3;
        let is_native_mtp = self.is_native_mtp();
        let cfg_spec_k = self.config.spec_mode.num_draft_tokens();
        let allow_spec = self.spec_enabled && cfg_spec_k > 0;
        let enforce_pool3 =
            self.require_pool3_checkpoint && kv.capacity_plan().pool3_ckpt_slots > 0;
        let enforce_swa =
            !local_swa && self.require_swa_checkpoint && kv.capacity_plan().pool1a_swa_seq_slots > 0;
        let enforce_ckpt = enforce_pool3 || enforce_swa;

        let mut output = ScheduleOutput::default();
        let mut extra_pool3_ops: Vec<Pool3CheckpointOp> = Vec::new();
        let mut extra_swa_ops: Vec<SwaCheckpointOp> = Vec::new();

        // 1. Ensure active decode sequences have GPU KV blocks (preempt LIFO if GPU KV exhausted).
        //    Only reserve `spec_extra` blocks when spec decode is enabled AND expected on this step.
        let pre_has_decode = self.running.iter().any(|s| !s.is_prefill());
        let pre_has_prefill = self.running.iter().any(|s| s.is_prefill());
        let predicted_phase = self.policy.select_phase(pre_has_decode, pre_has_prefill);
        let decode_reserve_spec_extra =
            if allow_spec && predicted_phase == StepPhase::PureSpecDecode {
                cfg_spec_k as usize
            } else {
                0
            };
        let mut idx = 0usize;
        while idx < self.running.len() {
            if self.running[idx].is_prefill() {
                idx += 1;
                continue;
            }
            let needed_tokens = self.running[idx].total_tokens() + 1 + decode_reserve_spec_extra;
            let needed_blocks = div_ceil(needed_tokens, page_size);

            while self.running[idx].block_table.len() < needed_blocks {
                match kv.allocate_block_with_eviction() {
                    Ok(bid) => {
                        self.running[idx].block_table.push(bid);
                    }
                    Err(_) => {
                        // Preempt the most recently admitted OTHER running sequence.
                        if self.running.len() > 1 {
                            let victim_idx = if self.running.len() - 1 == idx {
                                self.running.len() - 2
                            } else {
                                self.running.len() - 1
                            };
                            let mut victim = self.running.remove(victim_idx);
                            if victim_idx < idx {
                                idx -= 1;
                            }
                            let victim_id = victim.seq_id;
                            Self::preempt_sequence(
                                self.prefix_caching_enabled,
                                is_native_mtp,
                                &mut self.mtp_block_successors,
                                kv,
                                &mut victim,
                            )?;
                            self.swapped.push_front(victim);
                            output.preempted_seqs.push(victim_id);
                        } else {
                            // Cannot preempt our own sole running sequence; break and proceed with available blocks.
                            break;
                        }
                    }
                }
            }
            idx += 1;
        }

        // 2. Priority Swap-In: restore preempted sequences from CPU KV offload when headroom exists
        //    (skip on steps where a preemption just occurred to prevent thrashing).
        if output.preempted_seqs.is_empty() {
            while self.running.len() < max_seqs && !self.swapped.is_empty() {
                let need_gdn = kv.capacity_plan().pool3_seq_slots > 0;
                if need_gdn && kv.allocator().free_gdn_seq_slot_count() == 0 {
                    break;
                }
                let need_swa = kv.capacity_plan().pool1a_swa_seq_slots > 0;
                if need_swa && kv.allocator().free_swa_ring_slot_count() == 0 {
                    break;
                }
                let Some(front) = self.swapped.front() else {
                    break;
                };
                let min_blocks_needed = (front.total_tokens() / page_size).max(1);
                let available_blocks = (kv.allocator().free_kv_blocks() as usize)
                    + kv.radix().evictable_gpu_block_count();
                let active_decoders = self.running.iter().filter(|s| !s.is_prefill()).count();
                let pending_prefill = self.pending_running_prefill_blocks(page_size);
                let can_swap_in = if self.running.is_empty() {
                    available_blocks >= min_blocks_needed
                } else {
                    self.policy.watermark().can_admit(
                        available_blocks,
                        total_blocks,
                        active_decoders,
                        pending_prefill,
                        min_blocks_needed,
                    )
                };
                if !can_swap_in {
                    break;
                }

                let Some(mut seq) = self.swapped.pop_front() else {
                    break;
                };
                let gdn_slot = if need_gdn {
                    match Self::alloc_min_gdn_seq_slot(kv) {
                        Ok(s) => s,
                        Err(_) => {
                            self.swapped.push_front(seq);
                            break;
                        }
                    }
                } else {
                    -1
                };
                let ple_slot = Self::alloc_min_ple_slot(kv).unwrap_or(-1);

                if need_swa {
                    seq.gdn_state_slot = gdn_slot;
                    seq.ple_state_slot = ple_slot;
                    seq.spec_meta = SeqSpecMeta::default();
                    seq.ckpt_slot = -1;
                    seq.ckpt_offset = -1;
                    seq.swa_ckpt_slot = None;
                    seq.swa_ckpt_offset = -1;

                    let swa_prefix_ready = !local_swa
                        && !seq.local_swa
                        && self.prefix_caching_enabled
                        && (!self.require_swa_checkpoint
                            || kv.capacity_plan().pool1a_swa_ckpt_slots > 0);
                    if swa_prefix_ready {
                        let prefix_limit = seq.prompt_token_ids.len().saturating_sub(1);
                        let mm_block_salts = seq.mm_block_salts(page_size as u32);
                        let hashes = compute_block_hashes_with_mm_salts(
                            &seq.prompt_token_ids[..prefix_limit],
                            page_size as u32,
                            &mm_block_salts,
                        );
                        let protected_swa_slots: Vec<u32> = self
                            .running
                            .iter()
                            .filter_map(|s| s.swa_ckpt_slot)
                            .collect();
                        let restored = kv.match_and_restore_prefix_aligned_with_protected_slots(
                            &hashes,
                            self.require_swa_checkpoint,
                            &[],
                            &protected_swa_slots,
                        )?;
                        let hit_tokens = (restored.block_ids.len() * page_size).min(prefix_limit);
                        seq.block_table = restored.block_ids;
                        seq.cached_block_hashes = restored.matched_hashes;
                        seq.num_computed_tokens = hit_tokens;
                        seq.cached_prompt_tokens = hit_tokens as u32;
                        seq.last_swa_saved_offset = hit_tokens;
                        if let Some((blk_idx, swa_slot)) = restored.best_swa_checkpoint {
                            let off = ((blk_idx + 1) * page_size) as u32;
                            seq.swa_ckpt_slot = Some(swa_slot);
                            seq.swa_ckpt_offset = off as i32;
                            if let Some(swa_hash) = restored
                                .best_swa_checkpoint_hash
                                .or_else(|| seq.cached_block_hashes.get(blk_idx).copied())
                            {
                                extra_swa_ops.push(SwaCheckpointOp::Restore {
                                    seq_id: seq.seq_id,
                                    block_hash: swa_hash,
                                    swa_ring_slot: -1,
                                    swa_ckpt_slot: swa_slot,
                                    token_offset: off,
                                    from_host_payload: restored.swa_restored_from_l2,
                                });
                            }
                        }
                        output.cpu_restored_blocks += restored.cpu_restored_blocks;
                        output.prefix_hit_tokens += hit_tokens as u64;
                    } else {
                        // Pool 1A SWA-2048 rings cannot be reconstructed from global Radix blocks alone;
                        // reset `num_computed_tokens = 0` to refill the fresh ring cleanly without dirty KV.
                        seq.block_table.clear();
                        seq.cached_block_hashes.clear();
                        if seq.local_swa {
                            seq.replay_end = seq.total_tokens();
                        }
                        seq.num_computed_tokens = 0;
                        seq.cached_prompt_tokens = 0;
                        seq.last_swa_saved_offset = 0;
                    }

                    let next_needed_blocks = div_ceil(seq.num_computed_tokens + 1, page_size);
                    while seq.block_table.len() < next_needed_blocks {
                        match kv.allocate_block_with_eviction() {
                            Ok(bid) => seq.block_table.push(bid),
                            Err(_) => break,
                        }
                    }

                    output.swapped_in_seqs.push(seq.seq_id);
                    self.running.push(seq);
                    continue;
                }

                let all_toks = seq.all_tokens_vec();
                let prefix_limit = all_toks.len().saturating_sub(1);
                let mm_block_salts = seq.mm_block_salts(page_size as u32);
                let (hashes, mtp_meta) = if is_native_mtp {
                    let (h, _succs, meta) = compute_mtp_offset_block_hashes_with_salts(
                        &all_toks,
                        page_size,
                        &mm_block_salts,
                    );
                    (h, meta)
                } else {
                    (
                        compute_block_hashes_with_mm_salts(
                            &all_toks[..prefix_limit],
                            page_size as u32,
                            &mm_block_salts,
                        ),
                        SeqSpecMeta::default(),
                    )
                };
                let protected_restore_slots: Vec<i32> = self
                    .running
                    .iter()
                    .filter_map(|s| (s.ckpt_slot >= 0).then_some(s.ckpt_slot))
                    .collect();
                let mut restored = kv.match_and_restore_prefix_aligned_with_protected(
                    &hashes,
                    self.require_pool3_checkpoint,
                    &protected_restore_slots,
                )?;
                if is_native_mtp {
                    apply_mtp_adoption_guard(
                        kv,
                        &mut restored,
                        &all_toks,
                        page_size,
                        enforce_ckpt,
                        &mut self.mtp_block_successors,
                    );
                }

                seq.gdn_state_slot = gdn_slot;
                seq.ple_state_slot = ple_slot;
                seq.spec_meta = mtp_meta;
                seq.block_table = restored.block_ids;
                seq.cached_block_hashes = restored.matched_hashes;
                seq.num_computed_tokens =
                    (seq.cached_block_hashes.len() * page_size).min(prefix_limit);
                if let Some((blk_idx, ckpt_slot)) = restored.best_checkpoint {
                    seq.ckpt_slot = ckpt_slot;
                    seq.ckpt_offset = ((blk_idx + 1) * page_size) as i32;
                    if let Some(ckpt_hash) = restored
                        .best_checkpoint_hash
                        .or_else(|| seq.cached_block_hashes.get(blk_idx).copied())
                    {
                        extra_pool3_ops.push(Pool3CheckpointOp::Restore {
                            seq_id: seq.seq_id,
                            block_hash: ckpt_hash,
                            gdn_state_slot: seq.gdn_state_slot,
                            ple_state_slot: seq.ple_state_slot,
                            ckpt_slot,
                            token_offset: seq.ckpt_offset as u32,
                            gdn_layer_indices: kv.pool3().gdn_layer_indices().to_vec(),
                            ple_layer_indices: kv.pool3().ple_layer_indices().to_vec(),
                            from_host_payload: blk_idx >= restored.gpu_hit_blocks,
                        });
                    }
                } else {
                    seq.ckpt_slot = -1;
                    seq.ckpt_offset = -1;
                }

                // Ensure at least 1 block for the next token/chunk.
                let next_needed_blocks = div_ceil(seq.num_computed_tokens + 1, page_size);
                while seq.block_table.len() < next_needed_blocks {
                    match kv.allocate_block_with_eviction() {
                        Ok(bid) => seq.block_table.push(bid),
                        Err(_) => break,
                    }
                }

                output.cpu_restored_blocks += restored.cpu_restored_blocks;
                output.prefix_hit_tokens += (seq.cached_block_hashes.len() * page_size) as u64;
                output.swapped_in_seqs.push(seq.seq_id);
                self.running.push(seq);
            }
        }

        // 3. Evaluate `pr/08` packed multi-request prefill coalescing hold-off window, then admit
        //    Waiting requests (only if no preempted requests are waiting to swap back in),
        //    ordered by LPM (L1 > L2 > Cold) + SJF fast lane + Aging-SRPT and gated by `AdmissionWatermark`.
        let mut defer_prefill_coalesce = false;
        let mut coalesced_budget_cap: Option<usize> = None;
        let mut coalesced_admit_limit: Option<usize> = None;
        if self.swapped.is_empty() && !self.waiting.is_empty() {
            let coalesce_cfg = *self.policy.prefill_coalesce();
            let active_decode = self.running.iter().filter(|s| !s.is_prefill()).count();
            let has_running_prefill = self.running.iter().any(|s| s.is_prefill());
            let free_batch_slots = max_seqs.saturating_sub(self.running.len());
            if coalesce_cfg.is_enabled()
                && !has_running_prefill
                && active_decode >= coalesce_cfg.min_active_decode
                && free_batch_slots >= 2
            {
                let mut fresh_count = 0usize;
                let mut fresh_tokens = 0usize;
                let mut any_ineligible = false;
                for w in &self.waiting {
                    let plen = w.prompt_token_ids.len();
                    if plen < coalesce_cfg.min_prompt_len || plen > coalesce_cfg.max_tokens {
                        any_ineligible = true;
                        break;
                    }
                    let has_cached = if !w.block_table.is_empty() && w.num_computed_tokens > 0 {
                        true
                    } else if self.prefix_caching_enabled {
                        let w_salts = w.mm_block_salts(page_size as u32);
                        let (l1, l2) = if is_native_mtp {
                            let (h, _succs, _meta) = compute_mtp_offset_block_hashes_with_salts(
                                &w.prompt_token_ids,
                                page_size,
                                &w_salts,
                            );
                            probe_prefix_tiers(
                                kv,
                                &h,
                                &w.prompt_token_ids,
                                page_size,
                                true,
                                enforce_ckpt,
                                &self.mtp_block_successors,
                            )
                        } else {
                            let plim = plen.saturating_sub(1);
                            let h = compute_block_hashes_with_mm_salts(
                                &w.prompt_token_ids[..plim],
                                page_size as u32,
                                &w_salts,
                            );
                            probe_prefix_tiers(
                                kv,
                                &h,
                                &w.prompt_token_ids,
                                page_size,
                                false,
                                enforce_ckpt,
                                &self.mtp_block_successors,
                            )
                        };
                        l1 > 0 || l2 > 0
                    } else {
                        false
                    };
                    if has_cached {
                        any_ineligible = true;
                        break;
                    }
                    fresh_count += 1;
                    fresh_tokens = fresh_tokens.saturating_add(plen);
                }
                match self.policy.evaluate_prefill_coalesce(
                    active_decode,
                    free_batch_slots,
                    fresh_count,
                    fresh_tokens,
                    any_ineligible,
                    now_ms,
                ) {
                    PrefillCoalesceDecision::Inactive => {}
                    PrefillCoalesceDecision::DeferPrefill => {
                        defer_prefill_coalesce = true;
                    }
                    PrefillCoalesceDecision::FirePacked {
                        target_batch,
                        budget_cap,
                    } => {
                        coalesced_admit_limit = Some(target_batch);
                        coalesced_budget_cap = Some(budget_cap);
                    }
                }
            } else {
                self.policy.reset_prefill_coalesce_timer();
            }
        } else {
            self.policy.reset_prefill_coalesce_timer();
        }

        let mut admitted_this_step = 0usize;
        if self.swapped.is_empty() && !defer_prefill_coalesce {
            while self.running.len() < max_seqs && !self.waiting.is_empty() {
                if coalesced_admit_limit.is_some_and(|lim| admitted_this_step >= lim) {
                    break;
                }
                let need_gdn = kv.capacity_plan().pool3_seq_slots > 0;
                let need_swa = kv.capacity_plan().pool1a_swa_seq_slots > 0;
                let gdn_exhausted = need_gdn && kv.allocator().free_gdn_seq_slot_count() == 0;
                let swa_exhausted = need_swa && kv.allocator().free_swa_ring_slot_count() == 0;
                let has_preloaded_gdn = self.waiting.iter().any(|w| w.gdn_state_slot >= 0);
                let has_preloaded_swa = self
                    .waiting
                    .iter()
                    .any(|w| !w.block_table.is_empty() && w.num_computed_tokens > 0);
                if gdn_exhausted && !has_preloaded_gdn {
                    break;
                }
                if swa_exhausted && !has_preloaded_swa {
                    break;
                }
                let available_blocks = (kv.allocator().free_kv_blocks() as usize)
                    + kv.radix().evictable_gpu_block_count();
                if available_blocks == 0 {
                    break;
                }
                let active_decoders = self.running.iter().filter(|s| !s.is_prefill()).count();
                let pending_prefill = self.pending_running_prefill_blocks(page_size);

                let chosen_pos = if self.waiting.len() == 1 && !self.prefix_caching_enabled {
                    let w = &self.waiting[0];
                    let total_needed = div_ceil(w.prompt_token_ids.len(), page_size).max(1);
                    let need_blocks = if !w.block_table.is_empty() && w.num_computed_tokens > 0 {
                        total_needed.saturating_sub(w.block_table.len()).max(1)
                    } else {
                        total_needed
                    };
                    if total_needed > total_blocks {
                        let mut oversized = self.waiting.pop_front().unwrap();
                        Self::release_waiting_seq_resources(kv, &mut oversized);
                        let err_msg = format!(
                            "request '{}' requires {} KV blocks, exceeding total pool capacity {}",
                            oversized.request_id, need_blocks, total_blocks
                        );
                        tracing::warn!(
                            seq_id = oversized.seq_id,
                            request_id = %oversized.request_id,
                            need_blocks,
                            total_blocks,
                            "rejecting oversized prompt exceeding total KV block pool"
                        );
                        self.rejected_oversized
                            .push((oversized.seq_id, oversized.request_id, err_msg));
                        None
                    } else if (gdn_exhausted && w.gdn_state_slot < 0)
                        || (swa_exhausted && (w.block_table.is_empty() || w.num_computed_tokens == 0))
                    {
                        None
                    } else if self.running.is_empty()
                        || self.policy.watermark().can_admit(
                            available_blocks,
                            total_blocks,
                            active_decoders,
                            pending_prefill,
                            need_blocks,
                        )
                    {
                        Some(0)
                    } else {
                        None
                    }
                } else {
                    let mut candidates = Vec::with_capacity(self.waiting.len());
                    for (q_idx, w) in self.waiting.iter().enumerate() {
                        let is_preloaded = !w.block_table.is_empty() && w.num_computed_tokens > 0;
                        let (l1_blks, l2_blks) = if is_preloaded {
                            (0, 0)
                        } else if self.prefix_caching_enabled {
                            let w_salts = w.mm_block_salts(page_size as u32);
                            if is_native_mtp {
                                let (h, _succs, _meta) = compute_mtp_offset_block_hashes_with_salts(
                                    &w.prompt_token_ids,
                                    page_size,
                                    &w_salts,
                                );
                                probe_prefix_tiers(
                                    kv,
                                    &h,
                                    &w.prompt_token_ids,
                                    page_size,
                                    true,
                                    enforce_ckpt,
                                    &self.mtp_block_successors,
                                )
                            } else {
                                let plim = w.prompt_token_ids.len().saturating_sub(1);
                                let h = compute_block_hashes_with_mm_salts(
                                    &w.prompt_token_ids[..plim],
                                    page_size as u32,
                                    &w_salts,
                                );
                                probe_prefix_tiers(
                                    kv,
                                    &h,
                                    &w.prompt_token_ids,
                                    page_size,
                                    false,
                                    enforce_ckpt,
                                    &self.mtp_block_successors,
                                )
                            }
                        } else {
                            (0, 0)
                        };
                        let hit_toks = if is_preloaded {
                            w.num_computed_tokens
                        } else {
                            (l1_blks + l2_blks).saturating_mul(page_size)
                        };
                        let remaining_tokens = w.prompt_token_ids.len().saturating_sub(hit_toks).max(1);
                        candidates.push(WaitingCandidate {
                            queue_index: q_idx,
                            seq_id: w.seq_id,
                            prompt_tokens: w.prompt_token_ids.len(),
                            l1_prefix_blocks: l1_blks,
                            l2_prefix_blocks: l2_blks,
                            remaining_tokens,
                            waited_steps: self.step_counter.saturating_sub(w.enqueued_step),
                        });
                    }
                    self.policy.queue_sorter().sort_candidates(&mut candidates);

                    let mut picked = None;
                    let mut rejected_in_iter = false;
                    for cand in &candidates {
                        let w_ref = &self.waiting[cand.queue_index];
                        let cand_blocks = if !w_ref.block_table.is_empty()
                            && w_ref.num_computed_tokens > 0
                        {
                            div_ceil(w_ref.prompt_token_ids.len(), page_size)
                                .saturating_sub(w_ref.block_table.len())
                                .max(1)
                        } else {
                            estimate_admission_gpu_blocks(cand, page_size)
                        };
                        if cand_blocks > total_blocks {
                            let mut oversized = self.waiting.remove(cand.queue_index).unwrap();
                            Self::release_waiting_seq_resources(kv, &mut oversized);
                            let err_msg = format!(
                                "request '{}' requires {} KV blocks, exceeding total pool capacity {}",
                                oversized.request_id, cand_blocks, total_blocks
                            );
                            tracing::warn!(
                                seq_id = oversized.seq_id,
                                request_id = %oversized.request_id,
                                cand_blocks,
                                total_blocks,
                                "rejecting oversized prompt exceeding total KV block pool"
                            );
                            self.rejected_oversized.push((
                                oversized.seq_id,
                                oversized.request_id,
                                err_msg,
                            ));
                            rejected_in_iter = true;
                            break;
                        }
                        let is_preloaded_swa =
                            !w_ref.block_table.is_empty() && w_ref.num_computed_tokens > 0;
                        if (gdn_exhausted && w_ref.gdn_state_slot < 0)
                            || (swa_exhausted && !is_preloaded_swa)
                        {
                            continue;
                        }
                        let fits = (self.running.is_empty() && cand_blocks <= total_blocks)
                            || self.policy.watermark().can_admit(
                                available_blocks,
                                total_blocks,
                                active_decoders,
                                pending_prefill,
                                cand_blocks,
                            );
                        if fits {
                            picked = Some(cand.queue_index);
                            break;
                        }
                        // Do not let younger requests bypass an aged-promoted head request
                        // so active work drains cleanly and prevents starvation.
                        if self.policy.queue_sorter().is_aged_promoted(cand) {
                            break;
                        }
                    }
                    if rejected_in_iter {
                        continue;
                    }
                    picked
                };

                let Some(pos) = chosen_pos else {
                    break;
                };
                let Some(mut seq) = self.waiting.remove(pos) else {
                    break;
                };
                if seq.gdn_state_slot < 0 {
                    let gdn_slot = if need_gdn {
                        match Self::alloc_min_gdn_seq_slot(kv) {
                            Ok(s) => s,
                            Err(_) => {
                                self.waiting.insert(pos.min(self.waiting.len()), seq);
                                break;
                            }
                        }
                    } else {
                        -1
                    };
                    let ple_slot = Self::alloc_min_ple_slot(kv).unwrap_or(-1);
                    seq.gdn_state_slot = gdn_slot;
                    seq.ple_state_slot = ple_slot;
                }

                // Only text requests without a penalty history can skip prompt tokens.
                seq.local_swa = local_swa
                    && seq.sampling.repetition_penalty == 1.0
                    && seq.mm_block_hashes.is_empty()
                    && seq.vision.is_none();
                if !seq.block_table.is_empty() && seq.num_computed_tokens > 0 {
                    // Externally preloaded KV (e.g. Muse V5 SSD restore of Pool 1B + Pool 1A SwaRing):
                    // preserve `block_table`, `num_computed_tokens`, and `cached_prompt_tokens`
                    // without running Radix lookup so restored blocks are never overwritten.
                    let preloaded = seq
                        .num_computed_tokens
                        .min(seq.prompt_token_ids.len().saturating_sub(1));
                    seq.num_computed_tokens = preloaded;
                    seq.cached_prompt_tokens = preloaded as u32;
                    output.prefix_hit_tokens += preloaded as u64;
                } else if self.prefix_caching_enabled
                    && !(need_swa
                        && !local_swa
                        && self.require_swa_checkpoint
                        && kv.capacity_plan().pool1a_swa_ckpt_slots == 0)
                {
                    // Prefix cache lookup (+ automatic CPU KV restore) leaving >= 1 token to compute.
                    let prefix_limit = seq.prompt_token_ids.len().saturating_sub(1);
                    let mm_block_salts = seq.mm_block_salts(page_size as u32);
                    let (mut prompt_hashes, mtp_meta) = if is_native_mtp {
                        let (h, _succs, meta) = compute_mtp_offset_block_hashes_with_salts(
                            &seq.prompt_token_ids,
                            page_size,
                            &mm_block_salts,
                        );
                        (h, meta)
                    } else {
                        (
                            compute_block_hashes_with_mm_salts(
                                &seq.prompt_token_ids[..prefix_limit],
                                page_size as u32,
                                &mm_block_salts,
                            ),
                            SeqSpecMeta::default(),
                        )
                    };
                    let protected_restore_slots: Vec<i32> = self
                        .running
                        .iter()
                        .filter_map(|s| (s.ckpt_slot >= 0).then_some(s.ckpt_slot))
                        .collect();
                    let protected_swa_slots: Vec<u32> = self
                        .running
                        .iter()
                        .filter_map(|s| s.swa_ckpt_slot)
                        .collect();
                    let eligible = if local_swa {
                        if !seq.local_swa {
                            0
                        } else {
                            restore_swa.as_mut().map_or(0, |restore| {
                                restore(kv, seq.seq_id, &mut prompt_hashes)
                                    .min(prompt_hashes.len())
                            })
                        }
                    } else {
                        prompt_hashes.len()
                    };
                    if local_swa {
                        kv.record_prefix_queries(prompt_hashes.len() - eligible);
                    }
                    let require_ckpt_arg = if local_swa {
                        false
                    } else if need_swa {
                        self.require_swa_checkpoint
                    } else {
                        self.require_pool3_checkpoint
                    };
                    let mut restored = kv.match_and_restore_prefix_aligned_with_protected_slots(
                        &prompt_hashes[..eligible],
                        require_ckpt_arg,
                        &protected_restore_slots,
                        &protected_swa_slots,
                    )?;
                    if is_native_mtp {
                        apply_mtp_adoption_guard(
                            kv,
                            &mut restored,
                            &seq.prompt_token_ids,
                            page_size,
                            enforce_ckpt,
                            &mut self.mtp_block_successors,
                        );
                    }
                    let hit_tokens = restored.block_ids.len() * page_size;

                    seq.spec_meta = mtp_meta;
                    seq.block_table = restored.block_ids;
                    seq.cached_block_hashes = restored.matched_hashes;
                    seq.num_computed_tokens = hit_tokens.min(prefix_limit);
                    seq.cached_prompt_tokens = seq.num_computed_tokens as u32;
                    seq.last_swa_saved_offset = seq.num_computed_tokens;
                    if let Some((blk_idx, ckpt_slot)) = restored.best_checkpoint {
                        seq.ckpt_slot = ckpt_slot;
                        seq.ckpt_offset = ((blk_idx + 1) * page_size) as i32;
                        if let Some(ckpt_hash) = restored
                            .best_checkpoint_hash
                            .or_else(|| seq.cached_block_hashes.get(blk_idx).copied())
                        {
                            extra_pool3_ops.push(Pool3CheckpointOp::Restore {
                                seq_id: seq.seq_id,
                                block_hash: ckpt_hash,
                                gdn_state_slot: seq.gdn_state_slot,
                                ple_state_slot: seq.ple_state_slot,
                                ckpt_slot,
                                token_offset: seq.ckpt_offset as u32,
                                gdn_layer_indices: kv.pool3().gdn_layer_indices().to_vec(),
                                ple_layer_indices: kv.pool3().ple_layer_indices().to_vec(),
                                from_host_payload: blk_idx >= restored.gpu_hit_blocks,
                            });
                        }
                    } else {
                        seq.ckpt_slot = -1;
                        seq.ckpt_offset = -1;
                    }
                    if !local_swa {
                        if let Some((blk_idx, swa_slot)) = restored.best_swa_checkpoint {
                            let off = ((blk_idx + 1) * page_size) as u32;
                            seq.swa_ckpt_slot = Some(swa_slot);
                            seq.swa_ckpt_offset = off as i32;
                            if let Some(swa_hash) = restored
                                .best_swa_checkpoint_hash
                                .or_else(|| seq.cached_block_hashes.get(blk_idx).copied())
                            {
                                extra_swa_ops.push(SwaCheckpointOp::Restore {
                                    seq_id: seq.seq_id,
                                    block_hash: swa_hash,
                                    swa_ring_slot: -1,
                                    swa_ckpt_slot: swa_slot,
                                    token_offset: off,
                                    from_host_payload: restored.swa_restored_from_l2,
                                });
                            }
                        } else {
                            seq.swa_ckpt_slot = None;
                            seq.swa_ckpt_offset = -1;
                        }
                    } else {
                        seq.swa_ckpt_slot = None;
                        seq.swa_ckpt_offset = -1;
                    }

                    output.cpu_restored_blocks += restored.cpu_restored_blocks;
                    output.prefix_hit_tokens += hit_tokens as u64;
                } else {
                    seq.spec_meta = SeqSpecMeta::default();
                    seq.block_table.clear();
                    seq.cached_block_hashes.clear();
                    seq.num_computed_tokens = 0;
                    seq.cached_prompt_tokens = 0;
                    seq.ckpt_slot = -1;
                    seq.ckpt_offset = -1;
                    seq.swa_ckpt_slot = None;
                    seq.swa_ckpt_offset = -1;
                    seq.last_swa_saved_offset = 0;
                }
                self.running.push(seq);
                admitted_this_step += 1;
            }
        }
        if coalesced_budget_cap.is_some() && admitted_this_step > 0 {
            self.policy.reset_prefill_coalesce_timer();
        }

        // 4. Phase-Aware Token Budgeter: strict PureSpecDecode <-> PurePrefill interleaving
        //    (preserving `spec_k > 0` & CUDA Graph!) or legacy MixedFallback when disabled.
        let mut decode_indices = Vec::new();
        let mut prefill_indices = Vec::new();
        for (i, seq) in self.running.iter().enumerate() {
            if seq.is_prefill() {
                prefill_indices.push(i);
            } else {
                decode_indices.push(i);
            }
        }

        let has_decode = !decode_indices.is_empty();
        let has_prefill = !prefill_indices.is_empty();
        let mut phase = if coalesced_budget_cap.is_some()
            && has_prefill
            && self.policy.pure_phase_interleave()
        {
            // Fire the coalesced packed prefill batch immediately once threshold/deadline triggers.
            StepPhase::PurePrefill
        } else {
            self.policy.select_phase(has_decode, has_prefill)
        };
        let mut token_allocs = vec![0usize; self.running.len()];
        let (is_pure_decode, spec_k) = match phase {
            StepPhase::PureSpecDecode => allocate_pure_spec_decode_batch(
                &mut self.running,
                &decode_indices,
                kv,
                page_size,
                max_batched,
                allow_spec,
                cfg_spec_k,
                &mut token_allocs,
                &mut self.decode_rr_cursor,
            ),
            StepPhase::PurePrefill => {
                let prefill_budget = if let Some(cap) = coalesced_budget_cap {
                    // Lift `calibrated_prefill_budget` for a coalesced packed batch so it runs
                    // in 1x MoE weight read without exceeding `max_num_batched_tokens`.
                    max_batched.min(cap).max(1)
                } else if has_decode {
                    self.policy.calibrated_prefill_budget(max_batched)
                } else {
                    max_batched
                };
                let mut remaining_budget = prefill_budget;
                let caps: Vec<(usize, usize)> = prefill_indices
                    .iter()
                    .map(|&i| {
                        let rem = self.running[i].prefill_end()
                            - self.running[i].num_computed_tokens;
                        (i, rem.min(prefill_budget))
                    })
                    .collect();

                let mut active: Vec<usize> = (0..caps.len()).collect();
                while !active.is_empty() && remaining_budget > 0 {
                    let share = (remaining_budget / active.len()).max(1);
                    let mut next_active = Vec::new();
                    let mut progressed = false;
                    for &slot in &active {
                        if remaining_budget == 0 {
                            break;
                        }
                        let (seq_idx, cap) = caps[slot];
                        let need = cap.saturating_sub(token_allocs[seq_idx]);
                        if need == 0 {
                            continue;
                        }
                        let grant = need.min(share).min(remaining_budget);
                        token_allocs[seq_idx] += grant;
                        remaining_budget -= grant;
                        progressed = true;
                        if token_allocs[seq_idx] < cap {
                            next_active.push(slot);
                        }
                    }
                    if !progressed {
                        break;
                    }
                    active = next_active;
                }

                let mut any_prefill_allocated = false;
                for &i in &prefill_indices {
                    let want_chunk = token_allocs[i];
                    if want_chunk == 0 {
                        continue;
                    }
                    let start_pos = self.running[i].num_computed_tokens;
                    let needed_blocks = div_ceil(start_pos + want_chunk, page_size);
                    while self.running[i].block_table.len() < needed_blocks {
                        match kv.allocate_block_with_eviction() {
                            Ok(bid) => self.running[i].block_table.push(bid),
                            Err(_) => break,
                        }
                    }
                    let max_pos = self.running[i].block_table.len() * page_size;
                    let mut feasible = max_pos.saturating_sub(start_pos).min(want_chunk);
                    if ssd_active_for_snap && feasible > 0 {
                        let snapped_end = snap_prefill_chunk_for_ssd(
                            start_pos,
                            snap_end(start_pos, feasible),
                            self.running[i].prefill_end(),
                            page_size,
                            snap_min,
                            snap_interval,
                            ssd_snap_prompt_end,
                        );
                        feasible = snapped_end.saturating_sub(start_pos);
                    }
                    // For hybrid GDN/PLE models requiring Pool 3 checkpoints, when a multimodal
                    // prefill chunk covers a substantial (>=256 tok) pure-text prefix BEFORE the
                    // first visual token AND crosses into the image, snap the chunk right before
                    // the image's block boundary so a reusable Pool 3 checkpoint is captured on
                    // the unsalted text prefix! Follow-up requests sharing that text prefix with
                    // a DIFFERENT image then hit Radix + Pool 3 directly instead of recomputing.
                    let ckpt_pre_vis_enabled = (self.require_pool3_checkpoint
                        && self.external_pool3_ready)
                        || (self.require_swa_checkpoint && kv.has_swa_checkpoints_enabled());
                    if self.prefix_caching_enabled
                        && ckpt_pre_vis_enabled
                        && feasible > 0
                        && page_size > 0
                        && !self.running[i].vision_token_positions.is_empty()
                    {
                        let first_vis_pos = self.running[i].vision_token_positions[0] as usize;
                        let pre_vis_off = (first_vis_pos / page_size) * page_size;
                        let end_pos = start_pos + feasible;
                        if pre_vis_off > start_pos
                            && pre_vis_off < end_pos
                            && (pre_vis_off - start_pos) >= 256
                        {
                            feasible = pre_vis_off - start_pos;
                        }
                    }
                    token_allocs[i] = feasible;
                    if feasible > 0 {
                        any_prefill_allocated = true;
                    }
                }

                // Deadlock guard: if GPU KV cannot advance any prefill chunk while decoders
                // are runnable, switch to PureSpecDecode and ensure/cap draft KV blocks so
                // `slot_mapping` never overflows to physical block 0.
                if !any_prefill_allocated && has_decode {
                    phase = StepPhase::PureSpecDecode;
                    allocate_pure_spec_decode_batch(
                        &mut self.running,
                        &decode_indices,
                        kv,
                        page_size,
                        max_batched,
                        allow_spec,
                        cfg_spec_k,
                        &mut token_allocs,
                        &mut self.decode_rr_cursor,
                    )
                } else {
                    (false, 0)
                }
            }
            StepPhase::MixedFallback => {
                let pure_dec = prefill_indices.is_empty() && has_decode;
                if pure_dec {
                    allocate_pure_spec_decode_batch(
                        &mut self.running,
                        &decode_indices,
                        kv,
                        page_size,
                        max_batched,
                        allow_spec,
                        cfg_spec_k,
                        &mut token_allocs,
                        &mut self.decode_rr_cursor,
                    )
                } else {
                    let mut remaining_budget = max_batched;
                    for &i in &decode_indices {
                        let last_pos = self.running[i].total_tokens().saturating_sub(1);
                        let capacity =
                            (self.running[i].block_table.len() * page_size).saturating_sub(last_pos);
                        if capacity == 0 {
                            continue;
                        }
                        if remaining_budget > 0 {
                            token_allocs[i] = 1;
                            remaining_budget -= 1;
                        }
                    }
                    if !prefill_indices.is_empty() && remaining_budget > 0 {
                        let per_seq_cap = if decode_indices.is_empty() {
                            max_batched
                        } else {
                            long_thresh
                        };
                        let caps: Vec<(usize, usize)> = prefill_indices
                            .iter()
                            .map(|&i| {
                                let rem = self.running[i].prefill_end()
                                    - self.running[i].num_computed_tokens;
                                (i, rem.min(per_seq_cap))
                            })
                            .collect();
                        let mut active: Vec<usize> = (0..caps.len()).collect();
                        while !active.is_empty() && remaining_budget > 0 {
                            let share = (remaining_budget / active.len()).max(1);
                            let mut next_active = Vec::new();
                            let mut progressed = false;
                            for &slot in &active {
                                if remaining_budget == 0 {
                                    break;
                                }
                                let (seq_idx, cap) = caps[slot];
                                let need = cap.saturating_sub(token_allocs[seq_idx]);
                                if need == 0 {
                                    continue;
                                }
                                let grant = need.min(share).min(remaining_budget);
                                token_allocs[seq_idx] += grant;
                                remaining_budget -= grant;
                                progressed = true;
                                if token_allocs[seq_idx] < cap {
                                    next_active.push(slot);
                                }
                            }
                            if !progressed {
                                break;
                            }
                            active = next_active;
                        }
                        for &i in &prefill_indices {
                            let want_chunk = token_allocs[i];
                            if want_chunk == 0 {
                                continue;
                            }
                            let start_pos = self.running[i].num_computed_tokens;
                            let needed_blocks = div_ceil(start_pos + want_chunk, page_size);
                            while self.running[i].block_table.len() < needed_blocks {
                                match kv.allocate_block_with_eviction() {
                                    Ok(bid) => self.running[i].block_table.push(bid),
                                    Err(_) => break,
                                }
                            }
                            let max_pos = self.running[i].block_table.len() * page_size;
                            let mut feasible = max_pos.saturating_sub(start_pos).min(want_chunk);
                            if ssd_active_for_snap && feasible > 0 {
                                let snapped_end = snap_prefill_chunk_for_ssd(
                                    start_pos,
                                    snap_end(start_pos, feasible),
                                    self.running[i].prefill_end(),
                                    page_size,
                                    snap_min,
                                    snap_interval,
                                    ssd_snap_prompt_end,
                                );
                                feasible = snapped_end.saturating_sub(start_pos);
                            }
                            token_allocs[i] = feasible;
                        }
                    }
                    (false, 0)
                }
            }
        };

        // 5. Assemble StepPlan.
        self.step_counter += 1;
        let mut step_sequences = Vec::new();
        let mut total_tokens = 0u32;
        let mut batch_vision: Option<VisionBatch> = None;

        // Protect any GPU Pool 3 `ckpt_slot` already scheduled for Restore in this step so
        // slot recycling for long (>16-chunk) prefills never evicts a slot about to be restored!
        let mut protected_ckpt_slots: Vec<i32> = self
            .running
            .iter()
            .filter_map(|s| (s.ckpt_slot >= 0).then_some(s.ckpt_slot))
            .collect();
        let has_ssd_store = kv.ssd_store().is_some();
        let ssd_min_ctx = self.config.ssd_cache.ssd_cache_min_context_tokens as usize;
        let ssd_interval = self.config.ssd_cache.ssd_cache_interval_tokens as usize;
        let ssd_interval_aligned = if page_size > 0 && ssd_interval >= page_size {
            (ssd_interval / page_size) * page_size
        } else {
            0
        };

        for (i, seq) in self.running.iter_mut().enumerate() {
            let count = token_allocs[i];
            if count == 0 {
                seq.last_scheduled_chunk_tokens = 0;
                seq.last_scheduled_spec_tokens = 0;
                continue;
            }
            let is_prefill = seq.is_prefill();
            let (prefill_start_pos, prefill_end_pos) = if is_prefill {
                let start = seq.num_computed_tokens;
                let end = (start + count).min(seq.prefill_end());
                (start, end)
            } else {
                (0, 0)
            };
            let chunk_vision = if is_prefill {
                seq.vision.as_ref().and_then(|vb| {
                    slice_vision_batch_for_chunk(
                        vb,
                        &seq.vision_token_positions,
                        seq.prompt_token_ids.len(),
                        prefill_start_pos,
                        prefill_end_pos,
                    )
                })
            } else {
                None
            };
            if chunk_vision.is_some() && batch_vision.is_some() {
                // Defer any subsequent sequence carrying chunk visual embeddings or 3D MRoPE
                // to the next step so every multimodal chunk receives its own exact slice.
                seq.last_scheduled_chunk_tokens = 0;
                seq.last_scheduled_spec_tokens = 0;
                continue;
            }
            seq.last_scheduled_chunk_tokens = count;
            seq.was_prefill_step = is_prefill;

            let (token_ids, start_pos, is_final_prefill_chunk, draft_token_ids) = if is_prefill {
                let start = seq.num_computed_tokens;
                let end = (start + count).min(seq.prefill_end());
                let is_final = end >= seq.prefill_end();
                (
                    if end <= seq.prompt_token_ids.len() {
                        seq.prompt_token_ids[start..end].to_vec()
                    } else {
                        (start..end).map(|i| seq.token_at(i)).collect()
                    },
                    start,
                    is_final,
                    Vec::new(),
                )
            } else {
                let last_pos = seq.total_tokens() - 1;
                let last_tok = seq.token_at(last_pos);
                let mut toks = Vec::with_capacity(count);
                toks.push(last_tok);
                let mut drafts = Vec::new();
                if spec_k > 0 {
                    let take = (spec_k as usize).min(count.saturating_sub(1));
                    for d in 0..take {
                        let tok = seq.pending_draft_tokens.get(d).copied().unwrap_or(last_tok);
                        toks.push(tok);
                        drafts.push(tok);
                    }
                }
                (toks, last_pos, true, drafts)
            };
            seq.last_scheduled_spec_tokens = draft_token_ids.len();
            let ple_prev2_tokens = seq.ple_prev2_at(start_pos);
            let prev_accepted_slot_idx = if is_prefill {
                0
            } else {
                seq.prev_accepted_slot_idx
            };

            let mut slot_mapping = Vec::with_capacity(token_ids.len());
            for offset in 0..token_ids.len() {
                let pos = start_pos + offset;
                let blk_idx = pos / page_size;
                let blk_off = pos % page_size;
                let Some(&phys_blk_i32) = seq.block_table.get(blk_idx) else {
                    return Err(Sm75Error::OutOfKvBlocks(format!(
                        "seq {} position {} (blk_idx {}) exceeds allocated block_table len {}",
                        seq.seq_id,
                        pos,
                        blk_idx,
                        seq.block_table.len()
                    )));
                };
                let phys_blk = phys_blk_i32 as i64;
                slot_mapping.push(phys_blk * (page_size as i64) + (blk_off as i64));
            }

            let chunk_vision_positions = if let Some((vb_chunk, rel_positions)) = chunk_vision {
                batch_vision = Some(vb_chunk);
                rel_positions
            } else {
                Vec::new()
            };

            total_tokens += token_ids.len() as u32;
            let context_len = (start_pos + token_ids.len()) as u32;
            seq.last_step_max_written_pos = context_len as usize;
            let draft_tokens = draft_token_ids.clone();

            // Cancel any leftover unconsumed export reservation before planning this step.
            if let Some(stale) = seq.pending_export_ckpt.take() {
                kv.cancel_planned_pool3_checkpoint(stale.ckpt_slot);
            }

            // Plan Pool 3 GDN/PLE checkpoint capture BEFORE forward runs so `SequenceStep.{ckpt_slot, ckpt_offset}`
            // and `Pool3CheckpointOp::Save` align with the exact chunk capture boundary (`BT=64` mid-chunk
            // or chunk-end boundary) rather than running out-of-phase after forward!
            // Also populate `(ckpt_slot, ckpt_offset)` for V5 SSD export on Qwen4/Qwen3.8 final chunks
            // (and exact `ssd_interval` grid boundaries) even when `prefix_caching_enabled == false`.
            let end_pos = start_pos + token_ids.len();
            let ssd_on_grid = ssd_interval_aligned > 0
                && end_pos >= ssd_interval_aligned
                && end_pos % ssd_interval_aligned == 0;
            let ssd_export_active = is_prefill
                && has_ssd_store
                && supports_mid_chunk_pool3
                && seq.prompt_token_ids.len() >= ssd_min_ctx
                && (is_final_prefill_chunk || ssd_on_grid);
            // Evaluate export offset BEFORE falling back to a restored prefix checkpoint so partial
            // L1/L2 prefix-hit extensions (e.g. Turn 1 cached 4032 -> Turn 2 extends to 8192) still
            // reserve a distinct export slot (excluding `protected_ckpt_slots`, which keeps the
            // restore slot intact for `PreForward::Restore`) and emit the new Pool 3 / V5 SSD export.
            let (step_ckpt_slot, step_ckpt_offset) = if is_prefill
                && self.external_pool3_ready
                && kv.capacity_plan().pool3_ckpt_slots > 0
                && (self.prefix_caching_enabled || ssd_export_active)
            {
                let mut planned: Option<(i32, i32)> = None;
                if let Some(export_off) = plan_prefill_pool3_export_offset(
                    start_pos,
                    end_pos,
                    is_final_prefill_chunk,
                    page_size,
                ) {
                    if export_off > start_pos {
                        let export_blk_idx = export_off / page_size - 1;
                        if let Some(export_hash) = compute_prefill_block_hash_at(
                            seq,
                            export_blk_idx,
                            page_size,
                            is_native_mtp,
                        ) {
                            let already_gpu_resident = kv
                                .pool3()
                                .get_block(export_hash)
                                .is_some_and(|b| b.gpu_resident && b.ckpt_slot >= 0);
                            if !already_gpu_resident {
                                if let Some(export_slot) =
                                    kv.reserve_pool3_ckpt_slot_excluding(&protected_ckpt_slots)
                                {
                                    protected_ckpt_slots.push(export_slot);
                                    extra_pool3_ops.push(Pool3CheckpointOp::Save {
                                        seq_id: seq.seq_id,
                                        block_hash: export_hash,
                                        gdn_state_slot: seq.gdn_state_slot,
                                        ple_state_slot: seq.ple_state_slot,
                                        ckpt_slot: export_slot,
                                        token_offset: export_off as u32,
                                        gdn_layer_indices: kv.pool3().gdn_layer_indices().to_vec(),
                                        ple_layer_indices: kv.pool3().ple_layer_indices().to_vec(),
                                    });
                                    seq.pending_export_ckpt = Some(PendingPool3Export {
                                        block_hash: export_hash,
                                        ckpt_slot: export_slot,
                                        token_offset: export_off as u32,
                                        block_index: export_blk_idx,
                                    });
                                    planned = Some((export_slot, export_off as i32));
                                }
                            }
                        }
                    }
                }
                planned.unwrap_or_else(|| {
                    if seq.ckpt_slot >= 0 {
                        (seq.ckpt_slot, seq.ckpt_offset)
                    } else {
                        (-1, -1)
                    }
                })
            } else if seq.ckpt_slot >= 0 {
                (seq.ckpt_slot, seq.ckpt_offset)
            } else {
                (-1, -1)
            };

            let penalty_prefix = if is_prefill
                && (seq.sampling.repetition_penalty - 1.0).abs() > 1e-6
                && seq.cached_prompt_tokens > 0
                && start_pos == seq.cached_prompt_tokens as usize
            {
                let prefix_end = start_pos.min(seq.prompt_token_ids.len());
                let prefix_start = prefix_end.saturating_sub(PENALTY_PREFIX_CAP);
                seq.prompt_token_ids[prefix_start..prefix_end].to_vec()
            } else {
                Vec::new()
            };

            step_sequences.push(SequenceStep {
                seq_id: seq.seq_id,
                token_ids,
                context_len,
                is_prefill,
                is_final_prefill_chunk,
                block_table: seq.block_table.clone(),
                slot_mapping,
                gdn_state_slot: seq.gdn_state_slot,
                swa_ring_slot: -1,
                ckpt_offset: step_ckpt_offset,
                ckpt_slot: step_ckpt_slot,
                prev_accepted_slot_idx,
                ple_prev2_tokens,
                draft_token_ids,
                draft_tokens,
                sampling: seq.sampling.clone(),
                vision_token_positions: chunk_vision_positions,
                mrope_position_delta: seq.mrope_position_delta,
                penalty_prefix,
            });
        }

        if !step_sequences.is_empty() {
            self.policy.record_phase(phase);
        }

        let kv_transfers = kv.drain_pending_kv_transfers();
        let mut pool3_ops = kv.drain_pending_pool3_ops();
        pool3_ops.extend(extra_pool3_ops);
        let mut swa_ops = kv.drain_pending_swa_ops();
        swa_ops.extend(extra_swa_ops);
        output.execution_plan =
            ExecutionPlan::from_drained_all(kv_transfers, pool3_ops, swa_ops);

        output.plan = StepPlan {
            step_id: self.step_counter,
            sequences: step_sequences,
            total_tokens,
            is_pure_decode,
            spec_k,
            vision: batch_vision,
        };
        Ok(output)
    }

    /// Commit forward step outputs, register newly completed full blocks into `RadixPrefixCache`
    /// + Pool 3 checkpoints, detect stop/length completion, and emit `TokenDelta`s.
    pub fn commit_step_outputs(
        &mut self,
        kv: &mut KvCacheManager,
        outcomes: &[SeqStepOutcome],
    ) -> Vec<TokenDelta> {
        let (deltas, _exec_plan) = self.commit_step_outputs_with_plan(kv, outcomes);
        deltas
    }

    /// Same as `commit_step_outputs`, also returning the post-step `ExecutionPlan` containing
    /// any newly emitted Pool 3 checkpoint `Save`/`Evict` operations for `R2-03` GPU runners.
    pub fn commit_step_outputs_with_plan(
        &mut self,
        kv: &mut KvCacheManager,
        outcomes: &[SeqStepOutcome],
    ) -> (Vec<TokenDelta>, ExecutionPlan) {
        let page_size = kv.logical_page_size() as usize;
        let max_model_len = kv.capacity_plan().stats.effective_max_model_len as usize;
        let is_native_mtp = self.is_native_mtp();
        let outcome_map: HashMap<SeqId, &SeqStepOutcome> =
            outcomes.iter().map(|o| (o.seq_id, o)).collect();

        let mut deltas = Vec::new();
        let mut finished_indices = Vec::new();
        let swa_ckpt_active = self.prefix_caching_enabled
            && kv.capacity_plan().pool1a_swa_seq_slots > 0
            && kv.has_swa_checkpoints_enabled();
        let swa_sliding_window = kv.capacity_plan().layout.sliding_window as usize;
        let swa_ring_cap = kv.allocator().swa_ring_cap() as usize;
        let mut protected_swa_slots: Vec<u32> = self
            .running
            .iter()
            .filter_map(|s| s.swa_ckpt_slot)
            .collect();

        for (i, seq) in self.running.iter_mut().enumerate() {
            if seq.last_scheduled_chunk_tokens == 0 {
                continue;
            }
            let had_spec = seq.last_scheduled_spec_tokens > 0;
            seq.pending_draft_tokens.clear();

            let outcome = outcome_map.get(&seq.seq_id).copied();
            let mut emitted = Vec::new();
            let mut emitted_logprobs = Vec::new();
            let mut finished = false;
            let mut finish_reason = outcome.and_then(|o| o.finish_reason_override.clone());
            if finish_reason.is_some() {
                finished = true;
            }

            if let Some(o) = outcome {
                seq.prev_accepted_slot_idx = o.committed_slot_idx;
                if !o.next_draft_tokens.is_empty() {
                    seq.pending_draft_tokens = o.next_draft_tokens.clone();
                }
                for (tok_idx, &tok) in o.new_token_ids.iter().enumerate() {
                    seq.generated_token_ids.push(tok);
                    emitted.push(tok);
                    if let Some(lp) = o.new_token_logprobs.get(tok_idx) {
                        emitted_logprobs.push(lp.clone());
                    }
                    if seq.sampling.stop_token_ids.contains(&tok) {
                        finished = true;
                        finish_reason = Some("stop".to_string());
                        break;
                    }
                    if seq.generated_token_ids.len() >= seq.sampling.max_tokens as usize
                        || seq.total_tokens() >= max_model_len
                    {
                        finished = true;
                        finish_reason = Some("length".to_string());
                        break;
                    }
                }
            }

            if seq.was_prefill_step {
                seq.num_computed_tokens = (seq.num_computed_tokens
                    + seq.last_scheduled_chunk_tokens)
                    .min(seq.prefill_end());
                // Clear one-shot restored prefix checkpoint after the first prefill chunk runs.
                seq.ckpt_slot = -1;
                seq.ckpt_offset = -1;
                seq.swa_ckpt_slot = None;
                seq.swa_ckpt_offset = -1;
            } else if !emitted.is_empty() {
                // Decode step computed `last_tok` + `(emitted.len() - 1)` accepted drafts (`1..=K+1` total);
                // the final bonus token sits at `total_tokens - 1` ready to be fed on the next step.
                seq.num_computed_tokens = seq.total_tokens().saturating_sub(1);
            } else {
                // Empty decode outcome: do NOT advance `num_computed_tokens` past actual emitted tokens.
                seq.num_computed_tokens =
                    seq.num_computed_tokens.min(seq.total_tokens().saturating_sub(1));
            }
            seq.last_scheduled_chunk_tokens = 0;
            seq.last_scheduled_spec_tokens = 0;

            // Roll back unused trailing KV blocks if rejected speculative drafts crossed a page boundary.
            if !seq.was_prefill_step && !finished && had_spec {
                let keep_blocks = div_ceil(seq.num_computed_tokens.max(1), page_size)
                    .max(seq.cached_block_hashes.len());
                while seq.block_table.len() > keep_blocks {
                    if let Some(tail_bid) = seq.block_table.pop() {
                        kv.allocator_mut().free_kv_block(tail_bid);
                    }
                }
            }

            // Register newly completed full KV blocks into the unified Radix Prefix Tree in O(1)
            // per newly filled block (avoids O(N) token copy & full re-hash at 131K!), and commit
            // only the Pool 3 checkpoint that was actually planned & captured BEFORE forward.
            if self.prefix_caching_enabled {
                let cost_base = if seq.mm_block_hashes.is_empty() {
                    1.0
                } else {
                    4.0 // Higher recompute cost for multimodal vision prefixes!
                };
                Self::register_new_full_blocks(
                    kv,
                    seq,
                    page_size,
                    cost_base,
                    is_native_mtp,
                    &mut self.mtp_block_successors,
                );
            }
            if let Some(pending) = seq.pending_export_ckpt.take() {
                let valid = self.prefix_caching_enabled
                    && self.external_pool3_ready
                    && pending.block_index < seq.cached_block_hashes.len()
                    && seq.cached_block_hashes[pending.block_index] == pending.block_hash
                    && seq.num_computed_tokens >= pending.token_offset as usize;
                if valid {
                    kv.commit_planned_pool3_checkpoint(
                        pending.block_hash,
                        pending.ckpt_slot,
                        pending.token_offset,
                        pending.block_index,
                    );
                } else {
                    kv.cancel_planned_pool3_checkpoint(pending.ckpt_slot);
                }
            }

            // Capture Muse Pool 1A SWA-2048 checkpoint strictly when the physical SWA ring
            // snapshot is 100% lossless at the exact page-aligned target offset:
            // - Trigger A (prefill chunk): `align_down(prompt_len - 1, page_size)` on final chunk
            //   (so identical prompt repeats & multi-turn extensions both hit without 0-tok prefill),
            //   or `align_down(num_computed_tokens, page_size)` on intermediate chunk boundaries.
            // - Trigger B (non-abort decode finish): `align_down(num_computed_tokens, page_size)`
            //   caching full multi-turn prompt+reply whenever SWA ring wraparound stayed lossless.
            if swa_ckpt_active && !seq.local_swa && page_size > 0 {
                let target_swa_off = if seq.was_prefill_step {
                    if seq.num_computed_tokens >= seq.prompt_token_ids.len() {
                        Some((seq.prompt_token_ids.len().saturating_sub(1) / page_size) * page_size)
                    } else {
                        Some((seq.num_computed_tokens / page_size) * page_size)
                    }
                } else if finished && finish_reason.as_deref() != Some("abort") {
                    Some((seq.num_computed_tokens / page_size) * page_size)
                } else {
                    None
                };
                if let Some(target_off) = target_swa_off {
                    let written_end = seq.last_step_max_written_pos;
                    if target_off >= page_size
                        && target_off > seq.last_swa_saved_offset
                        && target_off <= seq.num_computed_tokens
                        && is_swa_ring_snapshot_exact_for_offset(
                            written_end,
                            target_off,
                            swa_sliding_window,
                            swa_ring_cap,
                        )
                    {
                        let blk_idx = target_off / page_size - 1;
                        if let Some(&block_hash) = seq.cached_block_hashes.get(blk_idx) {
                            if let Some(saved_slot) = kv.save_swa_checkpoint_for_block_excluding(
                                seq.seq_id,
                                block_hash,
                                blk_idx,
                                -1,
                                written_end as u64,
                                &protected_swa_slots,
                            ) {
                                protected_swa_slots.push(saved_slot);
                                seq.last_swa_saved_offset = target_off;
                            }
                        }
                    }
                }
            }

            if emitted.is_empty() && finish_reason.is_none() {
                continue;
            }

            deltas.push(TokenDelta {
                seq_id: seq.seq_id,
                request_id: seq.request_id.clone(),
                token_ids: emitted,
                finished,
                finish_reason,
                prompt_tokens: seq.prompt_token_ids.len() as u32,
                completion_tokens: seq.generated_token_ids.len() as u32,
                cached_tokens: seq.cached_prompt_tokens,
                token_logprobs: emitted_logprobs,
            });

            if finished {
                finished_indices.push(i);
            }
        }

        // Remove finished sequences and release their GDN/PLE slots in ascending slot order
        // (preserving cached Radix blocks while preventing slot fragmentation!).
        let mut finished_seqs = Vec::with_capacity(finished_indices.len());
        for idx in finished_indices.into_iter().rev() {
            finished_seqs.push(self.running.remove(idx));
        }
        finished_seqs.sort_by_key(|s| s.gdn_state_slot);
        for seq in &mut finished_seqs {
            Self::release_seq_resources(kv, seq);
        }

        let commit_plan = ExecutionPlan::from_drained_all(
            kv.drain_pending_kv_transfers(),
            kv.drain_pending_pool3_ops(),
            kv.drain_pending_swa_ops(),
        );
        (deltas, commit_plan)
    }

    /// Drain `(seq_id, request_id, reason)` entries for waiting requests rejected because
    /// they exceeded the total GPU KV block pool capacity.
    pub fn take_rejected_oversized(&mut self) -> Vec<(SeqId, RequestId, String)> {
        std::mem::take(&mut self.rejected_oversized)
    }

    /// Copyable snapshot of live scheduler queue depths and KV block usage.
    pub fn metrics_snapshot(&self, kv: &KvCacheManager) -> SchedulerMetricsSnapshot {
        let stats = kv.stats();
        SchedulerMetricsSnapshot {
            running: self.running.len(),
            waiting: self.waiting.len() + self.swapped.len(),
            kv_used_blocks: stats.used_blocks as usize,
            kv_total_blocks: stats.total_blocks as usize,
        }
    }

    /// Synchronize live scheduler and KV usage gauges into `EngineMetrics`.
    pub fn sync_metrics(&self, metrics: &EngineMetrics, kv: &KvCacheManager) {
        metrics
            .num_requests_running
            .store(self.running.len() as u64, Ordering::Relaxed);
        metrics.num_requests_waiting.store(
            (self.waiting.len() + self.swapped.len()) as u64,
            Ordering::Relaxed,
        );
        let stats = kv.stats();
        let permille = if stats.total_blocks > 0 {
            ((stats.used_blocks * 1000) / stats.total_blocks).min(1000)
        } else {
            0
        };
        metrics
            .kv_cache_usage_permille
            .store(permille, Ordering::Relaxed);
    }

    fn register_new_full_blocks(
        kv: &mut KvCacheManager,
        seq: &mut SeqState,
        page_size: usize,
        cost_base: f64,
        is_native_mtp: bool,
        mtp_lru: &mut MtpSuccessorLru,
    ) {
        if page_size == 0 {
            return;
        }
        let total = seq.total_tokens();
        let full_blocks = total / page_size;
        let tail_end = full_blocks * page_size;
        let actual_full = if is_native_mtp {
            // #1994: keep trailing full boundary block private until its successor token exists.
            seq.spec_meta = if full_blocks > 0 && tail_end < total {
                SeqSpecMeta {
                    mtp_ready: true,
                    mtp_prefix_next: Some(seq.token_at(tail_end)),
                }
            } else {
                SeqSpecMeta::default()
            };
            (seq.num_computed_tokens / page_size)
                .min(seq.block_table.len())
                .min(total.saturating_sub(1) / page_size)
        } else {
            seq.spec_meta = SeqSpecMeta::default();
            (seq.num_computed_tokens / page_size)
                .min(seq.block_table.len())
                .min(full_blocks)
        };
        let prev_reg = seq.cached_block_hashes.len();
        if actual_full <= prev_reg {
            return;
        }
        let mut blk_toks = Vec::with_capacity(page_size + usize::from(is_native_mtp));
        let mm_block_salts = seq.mm_block_salts(page_size as u32);
        seq.cached_block_hashes.reserve(actual_full - prev_reg);
        for blk in prev_reg..actual_full {
            blk_toks.clear();
            let base = blk * page_size;
            for j in 0..page_size {
                blk_toks.push(seq.token_at(base + j));
            }
            let succ_opt = if is_native_mtp {
                let end = base + page_size;
                if end >= total {
                    break;
                }
                let succ = seq.token_at(end);
                blk_toks.push(succ);
                Some(succ)
            } else {
                None
            };
            let parent = seq.cached_block_hashes.last().copied();
            let blk_idx = seq.cached_block_hashes.len();
            let mut h = compute_next_block_hash_at(parent, blk_idx, &blk_toks, &mm_block_salts);
            // A recomputed Muse page belongs to the new ring, even when
            // another live branch has the same token prefix. Fork once at
            // the collision; the remaining pages chain from the new key.
            if seq.local_swa
                && kv
                    .radix()
                    .get(h)
                    .is_some_and(|node| node.block_id != Some(seq.block_table[blk]))
            {
                use std::hash::BuildHasher;
                let branch = std::collections::hash_map::RandomState::new();
                while kv.radix().get(h).is_some() {
                    h = branch.hash_one((seq.seq_id, blk, h));
                }
            }
            seq.cached_block_hashes.push(h);
            if let Some(succ) = succ_opt {
                mtp_lru.record(h, succ);
            }
        }
        if seq.cached_block_hashes.len() > prev_reg {
            kv.register_computed_blocks(
                &seq.cached_block_hashes,
                &seq.block_table,
                prev_reg,
                cost_base,
                None,
            );
        }
    }

    fn preempt_sequence(
        prefix_caching_enabled: bool,
        is_native_mtp: bool,
        mtp_lru: &mut MtpSuccessorLru,
        kv: &mut KvCacheManager,
        seq: &mut SeqState,
    ) -> Result<()> {
        let page_size = kv.logical_page_size() as usize;
        if let Some(pending) = seq.pending_export_ckpt.take() {
            kv.cancel_planned_pool3_checkpoint(pending.ckpt_slot);
        }
        let need_swa = kv.capacity_plan().pool1a_swa_seq_slots > 0;
        let swa_can_reuse = need_swa
            && !seq.local_swa
            && prefix_caching_enabled
            && kv.capacity_plan().pool1a_swa_ckpt_slots > 0;
        if need_swa && !swa_can_reuse {
            // Bug A fix: when Muse SWA checkpointing/prefix caching is disabled, NEVER waste
            // D2H CPU offload bandwidth copying global Pool 1B blocks that swap-in would discard.
            kv.release_sequence_blocks(&seq.cached_block_hashes, &seq.block_table);
            seq.cached_block_hashes.clear();
            seq.last_swa_saved_offset = 0;
        } else if swa_can_reuse {
            // Only offload Pool 1B prefix blocks backed by an exact saved SWA checkpoint;
            // uncheckpointed tail blocks cannot be resumed on swap-in so free them directly.
            let ckpt_blocks = if page_size > 0 {
                (seq.last_swa_saved_offset / page_size).min(seq.cached_block_hashes.len())
            } else {
                0
            };
            if ckpt_blocks < seq.cached_block_hashes.len() {
                kv.radix_mut()
                    .unpin_chain(&seq.cached_block_hashes[ckpt_blocks..]);
                seq.cached_block_hashes.truncate(ckpt_blocks);
            }
            if ckpt_blocks > 0 {
                let _saved =
                    kv.offload_and_free_sequence(&seq.cached_block_hashes, &seq.block_table)?;
            } else {
                kv.release_sequence_blocks(&[], &seq.block_table);
            }
        } else {
            // Commit any full computed blocks into Radix cache BEFORE offloading so they are saved to CPU!
            if prefix_caching_enabled || kv.offload().is_some() {
                Self::register_new_full_blocks(kv, seq, page_size, 2.0, is_native_mtp, mtp_lru);
            }
            let _saved = kv.offload_and_free_sequence(&seq.cached_block_hashes, &seq.block_table)?;
        }
        kv.record_preemption();
        seq.swa_ckpt_slot = None;
        seq.swa_ckpt_offset = -1;

        if seq.gdn_state_slot >= 0 {
            kv.allocator_mut().free_gdn_seq_slot(seq.gdn_state_slot);
            seq.gdn_state_slot = -1;
        }
        if seq.ple_state_slot >= 0 {
            kv.allocator_mut().free_ple_slot(seq.ple_state_slot);
            seq.ple_state_slot = -1;
        }
        seq.block_table.clear();
        seq.num_computed_tokens = seq.cached_block_hashes.len() * page_size;
        seq.last_scheduled_chunk_tokens = 0;
        seq.last_scheduled_spec_tokens = 0;
        seq.prev_accepted_slot_idx = 0;
        seq.pending_draft_tokens.clear();

        tracing::info!(
            seq_id = seq.seq_id,
            request_id = %seq.request_id,
            offloaded_blocks = seq.cached_block_hashes.len(),
            "preempted sequence and offloaded KV blocks to CPU store"
        );
        Ok(())
    }

    fn alloc_min_gdn_seq_slot(kv: &mut KvCacheManager) -> Result<i32> {
        let mut available = BTreeSet::new();
        while let Ok(slot) = kv.allocator_mut().alloc_gdn_seq_slot() {
            available.insert(slot);
        }
        let mut iter = available.into_iter();
        let Some(min_slot) = iter.next() else {
            return Err(Sm75Error::OutOfKvBlocks(
                "Pool3 (GdnRecurrent) sequence slots exhausted".to_string(),
            ));
        };
        for rest in iter {
            kv.allocator_mut().free_gdn_seq_slot(rest);
        }
        Ok(min_slot)
    }

    fn alloc_min_ple_slot(kv: &mut KvCacheManager) -> Option<i32> {
        let mut available = BTreeSet::new();
        while let Some(slot) = kv.allocator_mut().alloc_ple_slot() {
            available.insert(slot);
        }
        let mut iter = available.into_iter();
        let min_slot = iter.next()?;
        for rest in iter {
            kv.allocator_mut().free_ple_slot(rest);
        }
        Some(min_slot)
    }

    fn release_waiting_seq_resources(kv: &mut KvCacheManager, seq: &mut SeqState) {
        if !seq.cached_block_hashes.is_empty() {
            kv.release_sequence_blocks(&seq.cached_block_hashes, &seq.block_table);
            seq.cached_block_hashes.clear();
            seq.block_table.clear();
        } else {
            for bid in seq.block_table.drain(..) {
                kv.allocator_mut().free_kv_block(bid);
            }
        }
        if seq.gdn_state_slot >= 0 {
            kv.allocator_mut().free_gdn_seq_slot(seq.gdn_state_slot);
            seq.gdn_state_slot = -1;
        }
        if seq.ple_state_slot >= 0 {
            kv.allocator_mut().free_ple_slot(seq.ple_state_slot);
            seq.ple_state_slot = -1;
        }
    }

    fn release_seq_resources(kv: &mut KvCacheManager, seq: &mut SeqState) {
        if let Some(pending) = seq.pending_export_ckpt.take() {
            kv.cancel_planned_pool3_checkpoint(pending.ckpt_slot);
        }
        kv.release_sequence_blocks(&seq.cached_block_hashes, &seq.block_table);
        if seq.gdn_state_slot >= 0 {
            kv.allocator_mut().free_gdn_seq_slot(seq.gdn_state_slot);
        }
        if seq.ple_state_slot >= 0 {
            kv.allocator_mut().free_ple_slot(seq.ple_state_slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{KvCacheDType, ModelArch, ParallelTopology, QuantScheme, SpecMode};
    use sm75_kvcache::{
        compute_auto_capacity, estimate_available_kv_bytes_per_rank, DEFAULT_PAGE_SIZE,
    };

    #[test]
    fn long_80k_16chunk_prefill_recycles_pool3_slots_and_hits_over_99_percent_on_repeat() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 4,
            max_num_batched_tokens: 5120,
            long_prefill_token_threshold: 1280,
            max_model_len: 131_072,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        // Fixed Pool 3 checkpoint budget for max_num_seqs=4 is (4*4).clamp(16, 24) == 16.
        assert_eq!(plan.pool3_ckpt_slots, 16);

        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_require_pool3_checkpoint(true)
            .with_external_pool3_ready(true);

        // 85,004 tokens = 17 chunks at 5,120 tok/chunk (> 16 Pool 3 ckpt slots!), exercising
        // pinned-slot recycling on chunk 17 (final chunk [81,920 .. 85,004), BT=64 boundary = 84,992).
        let prompt_len = 85_004usize;
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i % 50_000) + 1).collect();
        let req1 = IncomingRequest {
            request_id: "long-85k-cold".to_string(),
            prompt_token_ids: prompt.clone(),
            sampling: SamplingParams {
                max_tokens: 1,
                ..Default::default()
            },
            mm_block_hashes: Vec::new(),
            vision: None,
            vision_token_positions: Vec::new(),
        };
        let id1 = sched.add_request(req1).unwrap();

        let mut chunks = 0usize;
        let mut saw_recycled_evict = false;
        let mut final_ckpt_slot = -1i32;
        let mut final_ckpt_offset = -1i32;
        loop {
            let out = sched.schedule(&mut kv).unwrap();
            assert_eq!(out.plan.sequences.len(), 1);
            let s = &out.plan.sequences[0];
            chunks += 1;
            assert!(
                s.ckpt_slot >= 0,
                "chunk {chunks} must always acquire or recycle a Pool 3 ckpt_slot"
            );
            if out
                .execution_plan
                .pool3_checkpoints
                .iter()
                .any(|op| matches!(op, Pool3CheckpointOp::Evict { .. }))
            {
                saw_recycled_evict = true;
            }
            let is_final = s.is_final_prefill_chunk;
            if is_final {
                final_ckpt_slot = s.ckpt_slot;
                final_ckpt_offset = s.ckpt_offset;
            }
            let outcome = SeqStepOutcome {
                seq_id: id1,
                new_token_ids: if is_final { vec![42] } else { Vec::new() },
                ..Default::default()
            };
            let deltas = sched.commit_step_outputs(&mut kv, &[outcome]);
            if is_final {
                assert_eq!(deltas.len(), 1);
                assert!(deltas[0].finished);
                break;
            }
        }
        assert_eq!(chunks, 17);
        assert!(
            saw_recycled_evict,
            "17-chunk prefill (> 16 Pool 3 slots) must recycle earliest committed checkpoint slot"
        );
        assert!(final_ckpt_slot >= 0);
        assert_eq!(final_ckpt_offset, 84_992);

        // Warm repeat of the exact 85,004-token prompt MUST hit 84,992 tokens (>99.9% hit, <=64 uncached)!
        let req2 = IncomingRequest {
            request_id: "long-85k-warm".to_string(),
            prompt_token_ids: prompt,
            sampling: SamplingParams {
                max_tokens: 1,
                ..Default::default()
            },
            mm_block_hashes: Vec::new(),
            vision: None,
            vision_token_positions: Vec::new(),
        };
        let _id2 = sched.add_request(req2).unwrap();
        let warm = sched.schedule(&mut kv).unwrap();
        assert_eq!(warm.prefix_hit_tokens, 84_992);
        assert_eq!(warm.plan.sequences[0].token_ids.len(), prompt_len - 84_992);
        assert!(warm.plan.sequences[0].token_ids.len() <= 64);
        assert_eq!(warm.plan.sequences[0].ckpt_slot, final_ckpt_slot);
        assert_eq!(warm.plan.sequences[0].ckpt_offset, 84_992);
        assert!(warm.execution_plan.pool3_checkpoints.iter().any(|op| matches!(
            op,
            Pool3CheckpointOp::Restore {
                ckpt_slot,
                token_offset: 84_992,
                ..
            } if *ckpt_slot == final_ckpt_slot
        )));
    }

    #[test]
    fn validate_mtp_prefix_adoption_fails_closed_on_missing_or_mismatched_successor() {
        let mut lru = MtpSuccessorLru::new(8);
        lru.record(101u64, 17u32);
        lru.record(202u64, 777u32);
        let mut toks: Vec<u32> = (1..=32).collect();
        toks.push(777);

        // Both successors match at cp=16 (17) and cp=32 (777).
        assert_eq!(
            validate_mtp_prefix_adoption(&[101, 202], &toks, 16, &mut lru),
            2
        );

        // Divergent token at cp=32 rejects block 1 while retaining verified block 0.
        let mut forked = toks.clone();
        forked[32] = 888;
        assert_eq!(
            validate_mtp_prefix_adoption(&[101, 202], &forked, 16, &mut lru),
            1
        );

        // Unrecorded hash (e.g. external pre-seed) fails closed immediately.
        assert_eq!(
            validate_mtp_prefix_adoption(&[101, 999], &toks, 16, &mut lru),
            1
        );
    }

    #[test]
    fn mtp_successor_lru_refreshes_hot_root_block_on_hit() {
        let mut lru = MtpSuccessorLru::new(2);
        lru.record(1, 10);
        lru.record(2, 20);
        // Hit refreshes block 1 recency so inserting block 3 evicts cold block 2 instead.
        assert_eq!(lru.touch_and_get(1), Some(10));
        lru.record(3, 30);
        assert_eq!(lru.get(1), Some(10));
        assert_eq!(lru.get(2), None);
        assert_eq!(lru.get(3), Some(30));

        // Duplicate record preserves immutable original successor while refreshing recency.
        lru.record(1, 999);
        assert_eq!(lru.get(1), Some(10));
        lru.record(4, 40);
        assert_eq!(lru.get(1), Some(10));
        assert_eq!(lru.get(3), None);
        assert_eq!(lru.get(4), Some(40));
    }

    #[test]
    fn mtp_prefix_adoption_clears_all_blocks_when_truncation_drops_checkpoint() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let b0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let b1 = kv.allocator_mut().alloc_kv_block().unwrap();
        let ckpt_slot = kv.allocator_mut().alloc_gdn_ckpt_slot().unwrap();
        kv.register_computed_blocks(&[11, 22], &[b0, b1], 0, 1.0, Some((1, ckpt_slot)));

        let mut restored = PrefixRestoreResult {
            block_ids: vec![b0, b1],
            matched_hashes: vec![11, 22],
            gpu_hit_blocks: 2,
            cpu_restored_blocks: 0,
            best_checkpoint: Some((1, ckpt_slot)),
            best_checkpoint_hash: Some(22),
            best_swa_checkpoint: None,
            best_swa_checkpoint_hash: None,
            swa_restored_from_l2: false,
            restored_transfers: Vec::new(),
        };
        let mut lru = MtpSuccessorLru::new(8);
        lru.record(11, 17);
        // Block 22 mismatches cp=32 -> truncates to 1 -> drops checkpoint at blk=1 -> MUST clear to 0!
        let mut toks: Vec<u32> = (1..=32).collect();
        toks.push(999);
        apply_mtp_adoption_guard(&mut kv, &mut restored, &toks, 16, true, &mut lru);
        assert!(restored.matched_hashes.is_empty());
        assert!(restored.block_ids.is_empty());
        assert!(restored.best_checkpoint.is_none());
        assert_eq!(restored.best_checkpoint_hash, None);
        assert_eq!(kv.radix().get(11).unwrap().ref_count, 0);
        assert_eq!(kv.radix().get(22).unwrap().ref_count, 0);
    }

    #[test]
    fn admission_watermark_counts_l2_cpu_restore_blocks() {
        let cand = WaitingCandidate {
            queue_index: 0,
            seq_id: 7,
            prompt_tokens: 160,
            l1_prefix_blocks: 1,
            l2_prefix_blocks: 8,
            remaining_tokens: 16,
            waited_steps: 0,
        };
        assert_eq!(estimate_admission_gpu_blocks(&cand, 16), 9);
    }

    #[test]
    fn pure_prefill_to_pure_spec_decode_fallback_caps_spec_k_and_never_aliases_block_zero() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_num_seqs: 2,
            max_num_batched_tokens: 61,
            long_prefill_token_threshold: 32,
            pure_phase_interleave: true,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        // Build a valid plan from a realistic budget, then pin Pool 1/2 to exactly 4 blocks
        // (independent of fixed Pool 3/4 overhead for MTP 5x SSM slots).
        let mut plan = compute_auto_capacity(&cfg, 1024 * 1024 * 1024, DEFAULT_PAGE_SIZE).unwrap();
        plan.pool1_blocks = 4;
        plan.pool1_bytes_per_rank = 4 * plan.layout.main_all_layers_page_bytes;
        plan.pool2_blocks = if plan.layout.has_qsa_indexer { 4 } else { 0 };
        plan.pool2_bytes_per_rank = plan.pool2_blocks * plan.layout.indexer_all_layers_page_bytes;
        plan.stats.total_blocks = 4;
        plan.stats.total_gpu_kv_tokens = 4 * (plan.page_size as u64) * (plan.dcp_size as u64);
        plan.stats.gpu_kv_bytes_per_rank = plan.pool1_bytes_per_rank
            + plan.pool2_bytes_per_rank
            + plan.pool3_bytes_per_rank
            + plan.pool4_bytes_per_rank;
        assert_eq!(plan.pool1_blocks, 4);

        let mut kv = KvCacheManager::new(plan, None);
        let logical_ps = kv.logical_page_size() as usize;
        assert_eq!(logical_ps, 32);
        let held_a = kv.allocator_mut().alloc_kv_block().unwrap();
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // With 3 free logical blocks (32 tok/blk @ DCP=2) left, d0 (29 tok -> 1 blk) + p0 (33 tok -> 2 blk) fit admission.
        let d0 = sched
            .add_request(IncomingRequest {
                request_id: "d0".to_string(),
                prompt_token_ids: (1..=29).collect(),
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let _p0 = sched
            .add_request(IncomingRequest {
                request_id: "p0".to_string(),
                prompt_token_ids: (100..133).collect(),
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();

        // Step 1 (PurePrefill, max_batched=61): d0 finishes 29 tok (1 blk), p0 takes 32 tok (1 blk, 1 left).
        let s1 = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert_eq!(s1.plan.sequences.len(), 2);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: d0,
                new_token_ids: vec![99],
                ..Default::default()
            }],
        );

        // Step 2 (PureSpecDecode): d0 temporarily uses the 3rd free block for spec_k=4, then
        // rejecting all 4 drafts (bonus=100, total=31, num_computed=30) rolls it back cleanly.
        let s2 = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PureSpecDecode);
        assert_eq!(s2.plan.spec_k, 4);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: d0,
                new_token_ids: vec![100],
                committed_slot_idx: 0,
                ..Default::default()
            }],
        );

        // Occupy the rolled-back free block externally so free_kv_blocks() == 0.
        let held_b = kv.allocator_mut().alloc_kv_block().unwrap();
        assert_eq!(kv.allocator().free_kv_blocks(), 0);

        // Step 3 predicts PurePrefill (no spec_extra reserved; d0 fits in 1 logical block with total+1=32),
        // p0 gets 0 feasible tokens -> forces deadlock fallback to PureSpecDecode!
        // `allocate_pure_spec_decode_batch` MUST cap spec_k from 4 down to 1 (capacity=32-30=2)
        // and keep every slot strictly inside d0's allocated block (never aliasing block 0).
        let s3 = sched.schedule(&mut kv).unwrap();
        assert!(s3.preempted_seqs.is_empty());
        assert_eq!(sched.last_step_phase(), StepPhase::PureSpecDecode);
        assert_eq!(s3.plan.spec_k, 1);
        let d_step3 = &s3.plan.sequences[0];
        assert_eq!(d_step3.seq_id, d0);
        assert_eq!(d_step3.slot_mapping.len(), 2);
        for &slot in &d_step3.slot_mapping {
            let blk = (slot / (logical_ps as i64)) as i32;
            assert!(d_step3.block_table.contains(&blk));
            assert_ne!(blk, held_a);
            assert_ne!(blk, held_b);
        }
    }

    #[test]
    fn plan_prefill_pool3_export_offset_enforces_exact_tail_or_chunk64_mid() {
        // Non-tail, non-64-relative mid-chunk boundaries MUST return None (never break gdn_chunk.cu!).
        assert_eq!(plan_prefill_pool3_export_offset(384, 432, true, 32), None);
        assert_eq!(plan_prefill_pool3_export_offset(0, 48, true, 32), None);
        assert_eq!(plan_prefill_pool3_export_offset(0, 48, false, 32), None);

        // Valid BT=64 mid-chunk exports (strictly `< end_pos`, `(off - start_pos) % 64 == 0`, `off % page_size == 0`).
        assert_eq!(
            plan_prefill_pool3_export_offset(0, 415, true, 32),
            Some(384)
        );
        assert_eq!(
            plan_prefill_pool3_export_offset(32, 464, false, 32),
            Some(416)
        );

        // Valid exact tail boundaries (`off == end_pos && end_pos % page_size == 0`).
        assert_eq!(
            plan_prefill_pool3_export_offset(384, 448, true, 32),
            Some(448)
        );
        assert_eq!(
            plan_prefill_pool3_export_offset(0, 64, true, 64),
            Some(64)
        );

        // page_size = 64 (DCP=4) boundaries.
        assert_eq!(
            plan_prefill_pool3_export_offset(0, 96, true, 64),
            Some(64)
        );
        assert_eq!(
            plan_prefill_pool3_export_offset(0, 128, true, 64),
            Some(64)
        );
        assert_eq!(
            plan_prefill_pool3_export_offset(64, 160, false, 64),
            Some(128)
        );
        assert_eq!(plan_prefill_pool3_export_offset(64, 112, true, 64), None);
        assert_eq!(plan_prefill_pool3_export_offset(384, 432, true, 64), None);
        assert_eq!(
            plan_prefill_pool3_export_offset(0, 128, false, 64),
            Some(128)
        );
    }

    #[test]
    fn multi_seq_multimodal_prefill_defers_second_vision_batch_without_drop() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 4,
            max_num_batched_tokens: 200,
            long_prefill_token_threshold: 100,
            max_model_len: 8192,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        let vb1 = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![16],
            patch_embeds_f16: vec![0x1111; 4],
            mm_block_hashes: vec![[1u8; 32]],
            ..Default::default()
        };
        let vb2 = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![32],
            patch_embeds_f16: vec![0x2222; 4],
            mm_block_hashes: vec![[2u8; 32]],
            ..Default::default()
        };
        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "mm-1".to_string(),
                prompt_token_ids: (1..=200).collect(),
                sampling: SamplingParams {
                    max_tokens: 8,
                    ..Default::default()
                },
                mm_block_hashes: vec![[1u8; 32]],
                vision: Some(vb1),
                vision_token_positions: vec![4],
            })
            .unwrap();
        let id2 = sched
            .add_request(IncomingRequest {
                request_id: "mm-2".to_string(),
                prompt_token_ids: (200..400).collect(),
                sampling: SamplingParams {
                    max_tokens: 8,
                    ..Default::default()
                },
                mm_block_hashes: vec![[2u8; 32]],
                vision: Some(vb2),
                vision_token_positions: vec![8],
            })
            .unwrap();

        // Step 1: only mm-1 runs (100-token chunk 1) with vb1; mm-2 MUST be deferred intact.
        let s1 = sched.schedule(&mut kv).unwrap();
        assert_eq!(s1.plan.sequences.len(), 1);
        assert_eq!(s1.plan.sequences[0].seq_id, id1);
        assert_eq!(
            s1.plan.vision.as_ref().unwrap().patch_embeds_f16,
            vec![0x1111; 4]
        );
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: Vec::new(),
                ..Default::default()
            }],
        );

        // Step 2: both mm-1 (chunk 2, vision already dispatched) and mm-2 (chunk 1) run,
        // dispatching vb2 cleanly with zero drop or substitution.
        let s2 = sched.schedule(&mut kv).unwrap();
        assert_eq!(s2.plan.sequences.len(), 2);
        assert!(s2.plan.sequences.iter().any(|s| s.seq_id == id2));
        assert_eq!(
            s2.plan.vision.as_ref().unwrap().patch_embeds_f16,
            vec![0x2222; 4]
        );
        sched.commit_step_outputs(
            &mut kv,
            &[
                SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: vec![7],
                    ..Default::default()
                },
                SeqStepOutcome {
                    seq_id: id2,
                    new_token_ids: Vec::new(),
                    ..Default::default()
                },
            ],
        );

        // Step 3: neither sequence re-emits a duplicate VisionBatch.
        let s3 = sched.schedule(&mut kv).unwrap();
        assert!(s3.plan.vision.is_none());
    }

    #[test]
    fn slice_vision_batch_64_images_across_3_prefill_chunks_preserves_all_tokens_and_mrope() {
        let num_images = 64usize;
        let tokens_per_img = 64usize;
        let total_vis_tokens = num_images * tokens_per_img; // 4096
        let hidden_size = 8usize;
        let prompt_len = 5120usize; // Spans 3 chunks at max_num_batched_tokens=2048: [0..2048), [2048..4096), [4096..5120)

        // Place 64 images separated by 12 text tokens (stride = 76), starting at token 32.
        // Last visual token sits at 32 + 63*76 + 63 = 4883 < 5120.
        // Images intentionally straddle both chunk boundaries (2048 and 4096).
        let mut vision_token_positions = Vec::with_capacity(total_vis_tokens);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut grid_thw = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        for img_idx in 0..num_images {
            let base = 32 + img_idx * 76;
            for t in 0..tokens_per_img {
                vision_token_positions.push((base + t) as u32);
            }
            tokens_per_image.push(tokens_per_img as u32);
            grid_thw.push([1, 16, 16 + img_idx as u32]);
            mm_block_hashes.push([img_idx as u8; 32]);
        }

        let mut patch_embeds_f16 = Vec::with_capacity(total_vis_tokens * hidden_size);
        let mut ds8 = Vec::with_capacity(total_vis_tokens * hidden_size);
        let mut ds16 = Vec::with_capacity(total_vis_tokens * hidden_size);
        for vis_idx in 0..total_vis_tokens {
            for d in 0..hidden_size {
                let base = (vis_idx * hidden_size + d) as u16;
                patch_embeds_f16.push(base);
                ds8.push(base.wrapping_add(1000));
                ds16.push(base.wrapping_add(2000));
            }
        }
        let mrope_pos_ids: [Vec<i32>; 3] = [
            (0..prompt_len).map(|p| p as i32).collect(),
            (0..prompt_len).map(|p| (p as i32) * 2 + 1).collect(),
            (0..prompt_len).map(|p| (p as i32) * 3 + 2).collect(),
        ];

        let full_vb = VisionBatch {
            num_images: num_images as u32,
            tokens_per_image: tokens_per_image.clone(),
            grid_thw: grid_thw.clone(),
            patch_embeds_f16: patch_embeds_f16.clone(),
            deepstack_embeds: vec![(8, ds8.clone()), (16, ds16.clone())],
            mrope_pos_ids: mrope_pos_ids.clone(),
            mrope_position_delta: 0,
            mm_block_hashes: mm_block_hashes.clone(),
        };

        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_num_batched_tokens: 2048,
            long_prefill_token_threshold: 2048,
            max_model_len: 8192,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        let seq_id = sched
            .add_request(IncomingRequest {
                request_id: "mm-64".to_string(),
                prompt_token_ids: (1..=prompt_len as u32).collect(),
                sampling: SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
                mm_block_hashes,
                vision: Some(full_vb),
                vision_token_positions: vision_token_positions.clone(),
            })
            .unwrap();

        let expected_chunks = [(0usize, 2048usize), (2048usize, 4096usize), (4096usize, 5120usize)];
        let mut seen_global_positions = Vec::new();
        let mut seen_patch_embeds = Vec::new();
        let mut seen_ds8 = Vec::new();
        let mut seen_ds16 = Vec::new();

        for (chunk_idx, &(chunk_start, chunk_end)) in expected_chunks.iter().enumerate() {
            let chunk_len = chunk_end - chunk_start;
            let step = sched.schedule(&mut kv).unwrap();
            assert_eq!(step.plan.sequences.len(), 1, "chunk {chunk_idx}");
            let seq_step = &step.plan.sequences[0];
            assert_eq!(seq_step.seq_id, seq_id);
            assert_eq!(seq_step.token_ids.len(), chunk_len, "chunk {chunk_idx} len");

            let vb = step
                .plan
                .vision
                .as_ref()
                .unwrap_or_else(|| panic!("chunk {chunk_idx} missing sliced VisionBatch"));

            // 3D MRoPE must stay active with len == chunk_len on EVERY chunk.
            for axis in 0..3 {
                assert_eq!(vb.mrope_pos_ids[axis].len(), chunk_len, "chunk {chunk_idx} axis {axis}");
                assert_eq!(
                    vb.mrope_pos_ids[axis],
                    mrope_pos_ids[axis][chunk_start..chunk_end],
                    "chunk {chunk_idx} axis {axis} values"
                );
            }

            // Embeddings and DeepStack tensors must match chunk-relative positions exactly.
            let chunk_vis_count = seq_step.vision_token_positions.len();
            assert!(chunk_vis_count > 0, "chunk {chunk_idx} should carry visual tokens");
            assert_eq!(vb.patch_embeds_f16.len(), chunk_vis_count * hidden_size);
            assert_eq!(vb.deepstack_embeds.len(), 2);
            assert_eq!(vb.deepstack_embeds[0].0, 8);
            assert_eq!(vb.deepstack_embeds[0].1.len(), chunk_vis_count * hidden_size);
            assert_eq!(vb.deepstack_embeds[1].0, 16);
            assert_eq!(vb.deepstack_embeds[1].1.len(), chunk_vis_count * hidden_size);
            assert_eq!(vb.num_images as usize, vb.tokens_per_image.len());
            assert_eq!(vb.grid_thw.len(), vb.tokens_per_image.len());
            assert_eq!(vb.mm_block_hashes.len(), vb.tokens_per_image.len());
            assert_eq!(
                vb.tokens_per_image.iter().sum::<u32>() as usize,
                chunk_vis_count
            );

            for &rel_pos in &seq_step.vision_token_positions {
                assert!((rel_pos as usize) < chunk_len);
                seen_global_positions.push(chunk_start as u32 + rel_pos);
            }
            seen_patch_embeds.extend_from_slice(&vb.patch_embeds_f16);
            seen_ds8.extend_from_slice(&vb.deepstack_embeds[0].1);
            seen_ds16.extend_from_slice(&vb.deepstack_embeds[1].1);

            let new_toks = if chunk_idx == 2 { vec![42] } else { Vec::new() };
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id,
                    new_token_ids: new_toks,
                    ..Default::default()
                }],
            );
        }

        assert_eq!(seen_global_positions, vision_token_positions);
        assert_eq!(seen_patch_embeds, patch_embeds_f16);
        assert_eq!(seen_ds8, ds8);
        assert_eq!(seen_ds16, ds16);

        // Verify decode step emits no VisionBatch.
        let decode_step = sched.schedule(&mut kv).unwrap();
        assert!(decode_step.plan.vision.is_none());
        assert!(decode_step.plan.sequences[0].vision_token_positions.is_empty());
    }

    #[test]
    fn slice_vision_batch_text_only_tail_chunk_preserves_mrope() {
        let hidden_size = 4usize;
        let prompt_len = 128usize;
        let vb = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![2],
            grid_thw: vec![[1, 2, 2]],
            patch_embeds_f16: vec![0x1001, 0x1002, 0x1003, 0x1004, 0x2001, 0x2002, 0x2003, 0x2004],
            deepstack_embeds: vec![(8, vec![9u16; 2 * hidden_size])],
            mrope_pos_ids: [
                (0..prompt_len).map(|i| i as i32).collect(),
                (0..prompt_len).map(|i| i as i32 + 10).collect(),
                (0..prompt_len).map(|i| i as i32 + 20).collect(),
            ],
            mrope_position_delta: 0,
            mm_block_hashes: vec![[7u8; 32]],
        };
        let (tail_vb, tail_pos) =
            slice_vision_batch_for_chunk(&vb, &[4, 5], prompt_len, 64, 128)
                .expect("tail chunk keeps MRoPE");
        assert!(tail_pos.is_empty());
        assert_eq!(tail_vb.num_images, 0);
        assert!(tail_vb.tokens_per_image.is_empty());
        assert!(tail_vb.grid_thw.is_empty());
        assert!(tail_vb.mm_block_hashes.is_empty());
        assert!(tail_vb.patch_embeds_f16.is_empty());
        assert!(tail_vb.deepstack_embeds.is_empty());
        for axis in 0..3 {
            assert_eq!(tail_vb.mrope_pos_ids[axis].len(), 64);
            assert_eq!(tail_vb.mrope_pos_ids[axis], vb.mrope_pos_ids[axis][64..128]);
        }

        // Without MRoPE, text-only tail returns None.
        let mut no_mrope = vb;
        no_mrope.mrope_pos_ids = [Vec::new(), Vec::new(), Vec::new()];
        assert!(slice_vision_batch_for_chunk(&no_mrope, &[4, 5], prompt_len, 64, 128).is_none());
    }

    #[test]
    fn slice_vision_batch_ignores_vision_only_mrope_shorter_than_prompt_len() {
        let total_vis_tokens = 128usize;
        let prompt_len = 256usize;
        let hidden_size = 4usize;
        let positions: Vec<u32> = (8..8 + total_vis_tokens as u32).collect();
        let vb = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![total_vis_tokens as u32],
            grid_thw: vec![[1, 16, 16]],
            patch_embeds_f16: (0..(total_vis_tokens * hidden_size) as u16).collect(),
            deepstack_embeds: Vec::new(),
            // Vision-only MRoPE (len = 128 >= chunk_end = 64, but len != prompt_len = 256).
            mrope_pos_ids: [
                (0..total_vis_tokens).map(|i| i as i32).collect(),
                (0..total_vis_tokens).map(|i| i as i32 + 100).collect(),
                (0..total_vis_tokens).map(|i| i as i32 + 200).collect(),
            ],
            mrope_position_delta: 0,
            mm_block_hashes: vec![[3u8; 32]],
        };

        // Overlapping chunk still slices visual embeddings, but MUST clear vision-only mrope_pos_ids.
        let (chunk_vb, rel_pos) =
            slice_vision_batch_for_chunk(&vb, &positions, prompt_len, 0, 64)
                .expect("overlapping visual tokens still emitted");
        assert_eq!(rel_pos.len(), 56);
        assert_eq!(chunk_vb.patch_embeds_f16.len(), 56 * hidden_size);
        for axis in 0..3 {
            assert!(
                chunk_vb.mrope_pos_ids[axis].is_empty(),
                "vision-only MRoPE axis {axis} must not be sliced as full-prompt MRoPE"
            );
        }

        // Non-overlapping chunk with vision-only MRoPE returns None.
        assert!(slice_vision_batch_for_chunk(&vb, &positions, prompt_len, 160, 256).is_none());
        // Zero prompt_len guard also suppresses MRoPE slicing.
        let (zero_prompt_vb, _) =
            slice_vision_batch_for_chunk(&vb, &positions, 0, 0, 64).expect("visual rows kept");
        assert!(zero_prompt_vb.mrope_pos_ids.iter().all(|ax| ax.is_empty()));
    }

    #[test]
    fn add_request_and_schedule_reject_oversized_prompts_and_report_metrics_snapshot() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 4,
            max_num_batched_tokens: 256,
            long_prefill_token_threshold: 64,
            max_model_len: 128,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        let mut plan = compute_auto_capacity(&cfg, 1024 * 1024 * 1024, DEFAULT_PAGE_SIZE).unwrap();
        plan.pool1_blocks = 2;
        plan.pool1_bytes_per_rank = 2 * plan.layout.main_all_layers_page_bytes;
        plan.pool2_blocks = if plan.layout.has_qsa_indexer { 2 } else { 0 };
        plan.pool2_bytes_per_rank = plan.pool2_blocks * plan.layout.indexer_all_layers_page_bytes;
        plan.stats.total_blocks = 2;
        plan.stats.total_gpu_kv_tokens = 2 * (plan.page_size as u64) * (plan.dcp_size as u64);
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // prompt_len >= max_model_len rejected in add_request.
        let err = sched
            .add_request(IncomingRequest {
                request_id: "too-long-model".to_string(),
                prompt_token_ids: vec![1u32; 128],
                sampling: SamplingParams::default(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap_err();
        assert!(matches!(err, Sm75Error::InvalidConfig(_)));

        // prompt_len < max_model_len but cand_blocks (64/16 = 4) > total_blocks (2) rejected in schedule()
        // via `rejected_oversized` without leaking GDN slots or spinning forever.
        let free_gdn_before = kv.allocator().free_gdn_seq_slot_count();
        let oversized_id = sched
            .add_request(IncomingRequest {
                request_id: "too-big-kv".to_string(),
                prompt_token_ids: vec![1u32; 64],
                sampling: SamplingParams::default(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let snap_wait = sched.metrics_snapshot(&kv);
        assert_eq!(snap_wait.running, 0);
        assert_eq!(snap_wait.waiting, 1);
        assert_eq!(snap_wait.kv_total_blocks, 2);

        let out_empty = sched.schedule(&mut kv).unwrap();
        assert!(out_empty.plan.sequences.is_empty());
        assert_eq!(sched.num_waiting(), 0);
        assert_eq!(sched.num_running(), 0);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn_before);
        let rejected = sched.take_rejected_oversized();
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].0, oversized_id);
        assert_eq!(rejected[0].1, "too-big-kv");
        assert!(rejected[0].2.contains("too-big-kv"));
        assert!(rejected[0].2.contains("exceeding total pool capacity 2"));
        assert!(sched.take_rejected_oversized().is_empty());

        // Also cover prefix-caching-disabled single-waiter path and multi-waiter continuation.
        let mut sched_no_pc = ContinuousBatchScheduler::new(sched.config().clone())
            .with_prefix_caching_enabled(false);
        let no_pc_id = sched_no_pc
            .add_request(IncomingRequest {
                request_id: "too-big-no-pc".to_string(),
                prompt_token_ids: vec![2u32; 64],
                sampling: SamplingParams::default(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out_no_pc = sched_no_pc.schedule(&mut kv).unwrap();
        assert!(out_no_pc.plan.sequences.is_empty());
        let rejected_no_pc = sched_no_pc.take_rejected_oversized();
        assert_eq!(rejected_no_pc.len(), 1);
        assert_eq!(rejected_no_pc[0].0, no_pc_id);
        assert_eq!(rejected_no_pc[0].1, "too-big-no-pc");
        assert!(rejected_no_pc[0].2.contains("exceeding total pool capacity 2"));
        assert!(sched_no_pc.take_rejected_oversized().is_empty());

        // Oversized request followed by a valid request: oversized is surfaced and valid runs immediately.
        let bad_id2 = sched
            .add_request(IncomingRequest {
                request_id: "too-big-first".to_string(),
                prompt_token_ids: vec![3u32; 64],
                sampling: SamplingParams::default(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let ok_id = sched
            .add_request(IncomingRequest {
                request_id: "fits-ok".to_string(),
                prompt_token_ids: vec![4u32; 16],
                sampling: SamplingParams::default(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out_mixed = sched.schedule(&mut kv).unwrap();
        let rejected_mixed = sched.take_rejected_oversized();
        assert_eq!(rejected_mixed.len(), 1);
        assert_eq!(rejected_mixed[0].0, bad_id2);
        assert_eq!(rejected_mixed[0].1, "too-big-first");
        assert_eq!(out_mixed.plan.sequences.len(), 1);
        assert_eq!(out_mixed.plan.sequences[0].seq_id, ok_id);
        assert!(sched.take_rejected_oversized().is_empty());
    }

    #[test]
    fn fair_decode_rotation_serves_all_32_seqs_and_empty_outcome_does_not_advance() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 32,
            max_num_batched_tokens: 8,
            long_prefill_token_threshold: 4,
            max_model_len: 1024,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // Admit 32 single-token prompts and finish their prefill so all 32 are decoding.
        let mut ids = Vec::new();
        for i in 0..32u32 {
            ids.push(
                sched
                    .add_request(IncomingRequest {
                        request_id: format!("d-{i}"),
                        prompt_token_ids: vec![i + 1],
                        sampling: SamplingParams {
                            max_tokens: 64,
                            ..Default::default()
                        },
                        mm_block_hashes: Vec::new(),
                        vision: None,
                        vision_token_positions: Vec::new(),
                    })
                    .unwrap(),
            );
        }
        // Complete prefill for all 32 sequences (handling pure-phase decode interleaving).
        let mut guard = 0usize;
        while sched.running.iter().any(|s| s.is_prefill()) || sched.num_waiting() > 0 {
            guard += 1;
            assert!(guard <= 16, "prefill phase should drain within 16 steps");
            let out = sched.schedule(&mut kv).unwrap();
            let outcomes: Vec<SeqStepOutcome> = out
                .plan
                .sequences
                .iter()
                .map(|s| SeqStepOutcome {
                    seq_id: s.seq_id,
                    new_token_ids: vec![42],
                    ..Default::default()
                })
                .collect();
            sched.commit_step_outputs(&mut kv, &outcomes);
        }
        assert_eq!(sched.num_running(), 32);

        // Over 4 decode steps of budget 8, round-robin MUST serve all 32 sequences once each!
        let mut seen = BTreeSet::new();
        for step in 0..4 {
            let out = sched.schedule(&mut kv).unwrap();
            assert_eq!(out.plan.sequences.len(), 8);
            for s in &out.plan.sequences {
                seen.insert(s.seq_id);
            }
            // On step 0, return EMPTY outcomes to verify `num_computed_tokens` does NOT advance.
            let outcomes: Vec<SeqStepOutcome> = if step == 0 {
                out.plan
                    .sequences
                    .iter()
                    .map(|s| SeqStepOutcome {
                        seq_id: s.seq_id,
                        new_token_ids: Vec::new(),
                        ..Default::default()
                    })
                    .collect()
            } else {
                out.plan
                    .sequences
                    .iter()
                    .map(|s| SeqStepOutcome {
                        seq_id: s.seq_id,
                        new_token_ids: vec![43],
                        ..Default::default()
                    })
                    .collect()
            };
            let deltas = sched.commit_step_outputs(&mut kv, &outcomes);
            if step == 0 {
                assert!(deltas.is_empty());
                for s in &out.plan.sequences {
                    let st = sched.running.iter().find(|r| r.seq_id == s.seq_id).unwrap();
                    assert_eq!(st.num_computed_tokens, st.total_tokens() - 1);
                }
            }
        }
        assert_eq!(seen.len(), 32, "all 32 decode sequences must be rotated fairly");
    }

    #[test]
    fn spec_decode_degrading_to_zero_releases_extra_step1_blocks_immediately() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_num_batched_tokens: 5,
            long_prefill_token_threshold: 4,
            max_model_len: 1024,
            pure_phase_interleave: true,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // Prompt length 29 -> after 1 emitted token, total = 30 (fits in 1 logical block of 32!).
        // Step 1 pre-reserves total + 1 + spec_k(4) = 35 -> 2 blocks per seq!
        // With max_batched = 5 and 2 seqs, seq0 takes 5 tokens, seq1 gets 0 OR Wait:
        // Use max_batched = 6 so seq0 takes 5 (1+4), seq1 sees remaining=1 < 5 -> degrades batch_spec=0!
        sched.config.max_num_batched_tokens = 6;
        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "sd-1".to_string(),
                prompt_token_ids: (1..=29).collect(),
                sampling: SamplingParams {
                    max_tokens: 8,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let id2 = sched
            .add_request(IncomingRequest {
                request_id: "sd-2".to_string(),
                prompt_token_ids: (100..=128).collect(),
                sampling: SamplingParams {
                    max_tokens: 8,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        // Manually finish prefill state for both 29-token prompts -> total=30, block_table.len()=1 each.
        sched.config.max_num_batched_tokens = 64;
        let _ = sched.schedule(&mut kv).unwrap();
        sched.commit_step_outputs(
            &mut kv,
            &[
                SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: vec![7],
                    ..Default::default()
                },
                SeqStepOutcome {
                    seq_id: id2,
                    new_token_ids: vec![8],
                    ..Default::default()
                },
            ],
        );
        let free_before_spec = kv.allocator().free_kv_blocks();

        // Now shrink max_batched to 6 -> PureSpecDecode degrades batch_spec from 4 to 0!
        // Extra speculative block #2 reserved in Step 1 for both sequences MUST be released immediately.
        sched.config.max_num_batched_tokens = 6;
        let out = sched.schedule(&mut kv).unwrap();
        assert_eq!(out.plan.spec_k, 0);
        assert_eq!(out.plan.sequences.len(), 2);
        assert_eq!(kv.allocator().free_kv_blocks(), free_before_spec);
        for s in &out.plan.sequences {
            assert_eq!(s.block_table.len(), 1);
        }
    }

    #[test]
    fn add_request_with_preloaded_kv_skips_prefix_and_schedules_suffix_only() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_model_len: 4096,
            max_num_seqs: 4,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let logical_ps = kv.logical_page_size() as usize;
        let mut sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(false);

        let b0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let b1 = kv.allocator_mut().alloc_kv_block().unwrap();
        let preloaded = (2 * logical_ps) as u32;
        let prompt: Vec<u32> = (1..=(preloaded + 12)).collect();

        // Reject invalid `preloaded_tokens >= prompt_len` and empty `block_table`.
        assert!(sched
            .add_request_with_preloaded_kv(
                IncomingRequest {
                    request_id: "bad-full".to_string(),
                    prompt_token_ids: prompt.clone(),
                    sampling: SamplingParams::default(),
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                vec![b0, b1],
                prompt.len() as u32,
                -1,
            )
            .is_err());

        let seq_id = sched
            .add_request_with_preloaded_kv(
                IncomingRequest {
                    request_id: "muse-ssd".to_string(),
                    prompt_token_ids: prompt.clone(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                vec![b0, b1],
                preloaded,
                -1,
            )
            .unwrap();

        let out = sched.schedule(&mut kv).unwrap();
        assert_eq!(out.prefix_hit_tokens, preloaded as u64);
        let seq = &out.plan.sequences[0];
        assert_eq!(seq.seq_id, seq_id);
        assert_eq!(seq.token_ids, prompt[preloaded as usize..]);
        assert_eq!(&seq.block_table[..2], &[b0, b1]);
        assert_eq!(seq.block_table.len(), 3);
        let deltas = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );
        assert_eq!(deltas[0].cached_tokens, preloaded);
    }

    #[test]
    fn waiting_abort_and_oversized_rejection_free_preloaded_kv_and_gdn_slot() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_model_len: 4096,
            max_num_seqs: 4,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let mut plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        plan.pool1_blocks = 4;
        plan.pool1_bytes_per_rank = 4 * plan.layout.main_all_layers_page_bytes;
        plan.pool2_blocks = if plan.layout.has_qsa_indexer { 4 } else { 0 };
        plan.pool2_bytes_per_rank = plan.pool2_blocks * plan.layout.indexer_all_layers_page_bytes;
        plan.stats.total_blocks = 4;
        let mut kv = KvCacheManager::new(plan, None);
        let logical_ps = kv.logical_page_size() as usize;
        let mut sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(false);

        let free_kv0 = kv.allocator().free_kv_blocks();
        let free_gdn0 = kv.allocator().free_gdn_seq_slot_count();

        // 1) Preloaded waiting abort frees both block_table and gdn_state_slot (zero leak).
        let b0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let g0 = kv.allocator_mut().alloc_gdn_seq_slot().unwrap();
        let _id_abort = sched
            .add_request_with_preloaded_kv(
                IncomingRequest {
                    request_id: "abort-preloaded".to_string(),
                    prompt_token_ids: (1..=(logical_ps as u32 + 8)).collect(),
                    sampling: SamplingParams::default(),
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                vec![b0],
                logical_ps as u32,
                g0,
            )
            .unwrap();
        assert!(sched.abort_request(&mut kv, "abort-preloaded"));
        assert_eq!(kv.allocator().free_kv_blocks(), free_kv0);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn0);

        // 2) Preloaded waiting request preserves `gdn_state_slot` through admission.
        let b1 = kv.allocator_mut().alloc_kv_block().unwrap();
        let g1 = kv.allocator_mut().alloc_gdn_seq_slot().unwrap();
        let id_keep = sched
            .add_request_with_preloaded_kv(
                IncomingRequest {
                    request_id: "keep-gdn".to_string(),
                    prompt_token_ids: (1..=(logical_ps as u32 + 8)).collect(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                vec![b1],
                logical_ps as u32,
                g1,
            )
            .unwrap();
        let out = sched.schedule(&mut kv).unwrap();
        assert_eq!(out.plan.sequences[0].seq_id, id_keep);
        assert_eq!(out.plan.sequences[0].gdn_state_slot, g1);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn0 - 1);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_keep,
                new_token_ids: vec![99],
                ..Default::default()
            }],
        );
        assert_eq!(kv.allocator().free_kv_blocks(), free_kv0);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn0);

        // 3) Oversized waiting rejection frees preloaded block_table & gdn_state_slot.
        let b2 = kv.allocator_mut().alloc_kv_block().unwrap();
        let g2 = kv.allocator_mut().alloc_gdn_seq_slot().unwrap();
        let _id_big = sched
            .add_request_with_preloaded_kv(
                IncomingRequest {
                    request_id: "oversized-preloaded".to_string(),
                    prompt_token_ids: vec![7u32; logical_ps * 6],
                    sampling: SamplingParams::default(),
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                vec![b2],
                logical_ps as u32,
                g2,
            )
            .unwrap();
        let out_empty = sched.schedule(&mut kv).unwrap();
        assert!(out_empty.plan.sequences.is_empty());
        assert_eq!(sched.take_rejected_oversized().len(), 1);
        assert_eq!(kv.allocator().free_kv_blocks(), free_kv0);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn0);
    }

    #[test]
    fn ssd_chunk_snap_aligns_interval_and_non_page_aligned_prompt_end() {
        // Below min_context -> untouched.
        assert_eq!(snap_prefill_chunk_for_ssd(0, 1000, 1000, 32, 2048, 98_304, true), 1000);
        // v0.2.2-beta12: mid-prefill `ssd_interval` clamping is REMOVED so long prompts never
        // lose throughput to artificial grid clamps (whether snap_prompt_end is true or false).
        assert_eq!(
            snap_prefill_chunk_for_ssd(95_000, 100_000, 120_000, 32, 2048, 98_304, true),
            100_000
        );
        assert_eq!(
            snap_prefill_chunk_for_ssd(95_000, 100_000, 100_000, 32, 2048, 98_304, false),
            100_000
        );
        // Even with aggressive `--ssd-cache-interval-tokens 2048`, 12288-token chunks stay intact!
        assert_eq!(
            snap_prefill_chunk_for_ssd(0, 12_288, 149_504, 32, 2048, 2048, false),
            12_288
        );
        // Non-page-aligned prompt_len (2060 = 2048 + 12) -> penultimate step ends at 2048 when snap_prompt_end=true.
        assert_eq!(
            snap_prefill_chunk_for_ssd(0, 2060, 2060, 32, 2048, 98_304, true),
            2048
        );
        // Mid-chunk Pool 3 models (snap_prompt_end=false) keep full 2060 without tail split.
        assert_eq!(
            snap_prefill_chunk_for_ssd(0, 2060, 2060, 32, 2048, 98_304, false),
            2060
        );
        // Final tail step from 2048 -> 2060 runs remaining 12 tokens.
        assert_eq!(
            snap_prefill_chunk_for_ssd(2048, 2060, 2060, 32, 2048, 98_304, true),
            2060
        );
        // Intermediate chunk not reaching prompt_len -> untouched.
        assert_eq!(
            snap_prefill_chunk_for_ssd(0, 1280, 2060, 32, 2048, 98_304, true),
            1280
        );
    }

    #[test]
    fn muse_max_seqs_1_preloaded_swa_slot_admits_without_deadlock() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_model_len: 4096,
            max_num_seqs: 1,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool1a_swa_seq_slots, 1);

        let mut kv = KvCacheManager::new(plan, None);
        let logical_ps = kv.logical_page_size() as usize;
        let mut sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(false);

        // Pre-allocate the sole SWA ring slot + 1 prefix KV block (simulating V5 SSD restore).
        let swa_slot = kv.allocator_mut().alloc_swa_ring_slot().unwrap();
        assert_eq!(kv.allocator().free_swa_ring_slot_count(), 0);
        let b0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let preloaded = logical_ps as u32;
        let prompt: Vec<u32> = (1..=(preloaded + 8)).collect();

        // Also place a cold request ahead in waiting to verify candidate skipping never blocks preloaded.
        let _cold_id = sched
            .add_request(IncomingRequest {
                request_id: "cold-ahead".to_string(),
                prompt_token_ids: vec![1u32; 8],
                sampling: SamplingParams::default(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let seq_id = sched
            .add_request_with_preloaded_kv(
                IncomingRequest {
                    request_id: "muse-preloaded-1".to_string(),
                    prompt_token_ids: prompt.clone(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                vec![b0],
                preloaded,
                -1,
            )
            .unwrap();

        let out = sched.schedule(&mut kv).unwrap();
        assert_eq!(out.plan.sequences.len(), 1);
        assert_eq!(out.plan.sequences[0].seq_id, seq_id);
        assert_eq!(out.plan.sequences[0].token_ids, prompt[preloaded as usize..]);
        let deltas = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id,
                new_token_ids: vec![77],
                ..Default::default()
            }],
        );
        assert_eq!(deltas.len(), 1);
        assert!(deltas[0].finished);
        assert_eq!(deltas[0].cached_tokens, preloaded);
        kv.allocator_mut().free_swa_ring_slot(swa_slot);
        assert_eq!(kv.allocator().free_swa_ring_slot_count(), 1);
    }

    #[test]
    fn ssd_cache_aligned_prefill_split_for_35347_tokens() {
        // Exact page-aligned prompt (35_328) snaps strictly `< prompt_len` to 35_296 (32 tail tokens)
        // when `snap_prompt_end == true` (Muse SWA-only or `external_pool3_ready == false`).
        assert_eq!(
            snap_prefill_chunk_for_ssd(24_576, 35_328, 35_328, 32, 4_096, 98_304, true),
            35_296
        );
        assert_eq!(
            snap_prefill_chunk_for_ssd(35_296, 35_328, 35_328, 32, 4_096, 98_304, true),
            35_328
        );

        let prompt_len = 35_347usize;
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i % 50_000) + 1).collect();

        let run_case = |ssd_dir: Option<&str>| -> (Vec<u32>, Vec<usize>) {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Fp8,
                max_num_seqs: 2,
                max_num_batched_tokens: 12_288,
                long_prefill_token_threshold: 1_280,
                max_model_len: 65_536,
                spec_mode: SpecMode::Off,
                topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
                ..Default::default()
            };
            cfg.ssd_cache.ssd_cache_min_context_tokens = 4_096;
            cfg.normalize_and_validate().unwrap();
            cfg.ssd_cache.ssd_cache_dir = ssd_dir.map(|s| s.to_string());
            let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
            let mut kv = KvCacheManager::new(plan, None);
            assert_eq!(kv.logical_page_size(), 32);
            let mut sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(false);
            let seq_id = sched
                .add_request(IncomingRequest {
                    request_id: "g3b-35347".to_string(),
                    prompt_token_ids: prompt.clone(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                })
                .unwrap();

            let mut ends = Vec::new();
            let mut lens = Vec::new();
            loop {
                let out = sched.schedule(&mut kv).unwrap();
                let s = &out.plan.sequences[0];
                ends.push(s.context_len);
                lens.push(s.token_ids.len());
                let is_final = s.is_final_prefill_chunk;
                let outcome = SeqStepOutcome {
                    seq_id,
                    new_token_ids: if is_final { vec![42] } else { Vec::new() },
                    ..Default::default()
                };
                sched.commit_step_outputs(&mut kv, &[outcome]);
                if is_final {
                    break;
                }
            }
            (ends, lens)
        };

        let (ends_on, lens_on) = run_case(Some("/tmp/v5-ssd-test"));
        assert_eq!(ends_on, vec![12_288, 24_576, 35_328, 35_347]);
        assert_eq!(lens_on, vec![12_288, 12_288, 10_752, 19]);

        let (ends_off, lens_off) = run_case(None);
        assert_eq!(ends_off, vec![12_288, 24_576, 35_347]);
        assert_eq!(lens_off, vec![12_288, 12_288, 10_771]);
    }

    #[test]
    fn mrope_position_delta_persists_across_chunked_prefill_and_decode() {
        let prompt_len = 256usize;
        let hidden_size = 4usize;
        let expected_delta = -17i32;
        let vb = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![4],
            grid_thw: vec![[1, 4, 4]],
            patch_embeds_f16: vec![0x3C00; 4 * hidden_size],
            deepstack_embeds: Vec::new(),
            mrope_pos_ids: [
                (0..prompt_len).map(|i| i as i32).collect(),
                (0..prompt_len).map(|i| i as i32).collect(),
                (0..prompt_len).map(|i| i as i32).collect(),
            ],
            mrope_position_delta: expected_delta,
            mm_block_hashes: vec![[9u8; 32]],
        };

        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_num_batched_tokens: 128,
            long_prefill_token_threshold: 128,
            max_model_len: 1024,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        let seq_id = sched
            .add_request(IncomingRequest {
                request_id: "mm-delta-persist".to_string(),
                prompt_token_ids: (1..=prompt_len as u32).collect(),
                sampling: SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
                mm_block_hashes: vec![[9u8; 32]],
                vision: Some(vb),
                vision_token_positions: vec![4, 5, 6, 7],
            })
            .unwrap();

        // Prefill chunk 1 [0..128)
        let s1 = sched.schedule(&mut kv).unwrap();
        assert!(s1.plan.sequences[0].is_prefill);
        assert_eq!(s1.plan.sequences[0].mrope_position_delta, expected_delta);
        assert_eq!(
            s1.plan.vision.as_ref().unwrap().mrope_position_delta,
            expected_delta
        );
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id,
                new_token_ids: Vec::new(),
                ..Default::default()
            }],
        );

        // Prefill chunk 2 [128..256)
        let s2 = sched.schedule(&mut kv).unwrap();
        assert!(s2.plan.sequences[0].is_prefill);
        assert_eq!(s2.plan.sequences[0].mrope_position_delta, expected_delta);
        assert_eq!(
            s2.plan.vision.as_ref().unwrap().mrope_position_delta,
            expected_delta
        );
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id,
                new_token_ids: vec![100],
                ..Default::default()
            }],
        );

        // Decode step 1: plan.vision is None, but SequenceStep MUST retain mrope_position_delta!
        let d1 = sched.schedule(&mut kv).unwrap();
        assert!(!d1.plan.sequences[0].is_prefill);
        assert!(d1.plan.vision.is_none());
        assert_eq!(d1.plan.sequences[0].mrope_position_delta, expected_delta);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id,
                new_token_ids: vec![101],
                ..Default::default()
            }],
        );

        // Decode step 2: continues retaining mrope_position_delta cleanly.
        let d2 = sched.schedule(&mut kv).unwrap();
        assert!(!d2.plan.sequences[0].is_prefill);
        assert!(d2.plan.vision.is_none());
        assert_eq!(d2.plan.sequences[0].mrope_position_delta, expected_delta);
    }

    #[test]
    fn c401_qwen4_skips_ssd_tail_split_and_plans_mid_chunk_pool3_export() {
        let run_qwen4 = |prompt_len: usize,
                         prefix_caching: bool,
                         attach_ssd: bool|
         -> (Vec<usize>, Vec<(i32, i32)>) {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Fp8,
                max_num_seqs: 2,
                max_num_batched_tokens: 12_288,
                long_prefill_token_threshold: 1_920,
                max_model_len: 131_200,
                spec_mode: SpecMode::Off,
                cpu_kv_offload_gib: 0.0,
                topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
                ..Default::default()
            };
            cfg.ssd_cache.ssd_cache_min_context_tokens = 2_048;
            cfg.ssd_cache.ssd_cache_interval_tokens = 98_304;
            cfg.ssd_cache.ssd_cache_direct_io = false;
            cfg.normalize_and_validate().unwrap();
            assert_eq!(cfg.topology.dcp, 2);

            let tmp_dir = if attach_ssd {
                let dir = std::env::temp_dir().join(format!(
                    "sm75_c401_qwen4_{}_{}_{}_{}",
                    std::process::id(),
                    prompt_len,
                    u8::from(prefix_caching),
                    u8::from(attach_ssd)
                ));
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                cfg.ssd_cache.ssd_cache_dir = Some(dir.to_string_lossy().to_string());
                Some(dir)
            } else {
                cfg.ssd_cache.ssd_cache_dir = Some("/tmp/v5-c401-qwen4".to_string());
                None
            };

            let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
            assert!(plan.pool3_ckpt_slots > 0);
            assert_eq!(plan.pool1a_swa_seq_slots, 0);
            assert!(plan.layout.num_gdn_layers > 0);

            let mut kv = KvCacheManager::new(plan, None);
            assert_eq!(kv.logical_page_size(), 32);
            if attach_ssd {
                kv.enable_ssd_v5(&cfg.ssd_cache, 64 * 1024 * 1024).unwrap();
                assert!(kv.ssd_store().is_some());
            }

            let mut sched = ContinuousBatchScheduler::new(cfg)
                .with_prefix_caching_enabled(prefix_caching)
                .with_external_pool3_ready(true);
            let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i % 50_000) + 1).collect();
            let seq_id = sched
                .add_request(IncomingRequest {
                    request_id: format!("c401-{prompt_len}"),
                    prompt_token_ids: prompt,
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                })
                .unwrap();

            let mut chunk_lens = Vec::new();
            let mut ckpt_plans = Vec::new();
            loop {
                let out = sched.schedule(&mut kv).unwrap();
                let s = &out.plan.sequences[0];
                chunk_lens.push(s.token_ids.len());
                ckpt_plans.push((s.ckpt_slot, s.ckpt_offset));
                let is_final = s.is_final_prefill_chunk;
                sched.commit_step_outputs(
                    &mut kv,
                    &[SeqStepOutcome {
                        seq_id,
                        new_token_ids: if is_final { vec![42] } else { Vec::new() },
                        ..Default::default()
                    }],
                );
                if is_final {
                    break;
                }
            }

            if let Some(dir) = tmp_dir {
                if let Some(coord) = kv.ssd_coord() {
                    let _ = coord.shutdown_drain(5_000);
                }
                drop(kv);
                let _ = std::fs::remove_dir_all(&dir);
            }
            (chunk_lens, ckpt_plans)
        };

        // 4096: 1 single step `[4096]`, Pool 3 export offset = 4032 (with prefix caching on).
        let (lens_4k, ckpt_4k) = run_qwen4(4_096, true, false);
        assert_eq!(lens_4k, vec![4_096]);
        assert!(ckpt_4k[0].0 >= 0);
        assert_eq!(ckpt_4k[0].1, 4_032);

        // 8192: 1 single step `[8192]`, Pool 3 export offset = 8128 (with prefix caching on).
        let (lens_8k, ckpt_8k) = run_qwen4(8_192, true, false);
        assert_eq!(lens_8k, vec![8_192]);
        assert!(ckpt_8k[0].0 >= 0);
        assert_eq!(ckpt_8k[0].1, 8_128);

        // 4096 & 8192 with prefix caching & L2 CPU offload OFF, SSD store ON: still populated!
        let (lens_4k_ssd, ckpt_4k_ssd) = run_qwen4(4_096, false, true);
        assert_eq!(lens_4k_ssd, vec![4_096]);
        assert!(ckpt_4k_ssd[0].0 >= 0);
        assert_eq!(ckpt_4k_ssd[0].1, 4_032);

        let (lens_8k_ssd, ckpt_8k_ssd) = run_qwen4(8_192, false, true);
        assert_eq!(lens_8k_ssd, vec![8_192]);
        assert!(ckpt_8k_ssd[0].0 >= 0);
        assert_eq!(ckpt_8k_ssd[0].1, 8_128);

        // 131072: 11 steps (`[12288 * 8 = 98304, 12288, 12288, 8192]`), zero 32-tok tail!
        let (lens_128k, ckpt_128k) = run_qwen4(131_072, true, false);
        assert_eq!(
            lens_128k,
            vec![
                12_288, 12_288, 12_288, 12_288, 12_288, 12_288, 12_288, 12_288, 12_288, 12_288,
                8_192,
            ]
        );
        assert_eq!(lens_128k.len(), 11);
        assert_eq!(ckpt_128k[7].1, 98_304);
        assert!(ckpt_128k[10].0 >= 0);
        assert_eq!(ckpt_128k[10].1, 131_008);
    }

    #[test]
    fn c401_muse_preserves_ssd_aligned_end_tail_split() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            max_num_batched_tokens: 32_768,
            long_prefill_token_threshold: 1_920,
            max_model_len: 65_536,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.ssd_cache.ssd_cache_min_context_tokens = 2_048;
        cfg.ssd_cache.ssd_cache_interval_tokens = 98_304;
        cfg.normalize_and_validate().unwrap();
        cfg.ssd_cache.ssd_cache_dir = Some("/tmp/v5-c401-muse".to_string());

        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, 32).unwrap();
        assert_eq!(plan.pool3_ckpt_slots, 0);
        assert!(plan.pool1a_swa_seq_slots > 0);
        assert_eq!(plan.layout.num_gdn_layers, 0);

        let mut kv = KvCacheManager::new(plan, None);
        assert_eq!(kv.logical_page_size(), 32);
        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_prefix_caching_enabled(false)
            .with_external_pool3_ready(true);

        let prompt: Vec<u32> = (1..=32_768u32).collect();
        let seq_id = sched
            .add_request(IncomingRequest {
                request_id: "c401-muse-32k".to_string(),
                prompt_token_ids: prompt,
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();

        let mut lens = Vec::new();
        loop {
            let out = sched.schedule(&mut kv).unwrap();
            let s = &out.plan.sequences[0];
            lens.push(s.token_ids.len());
            let is_final = s.is_final_prefill_chunk;
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id,
                    new_token_ids: if is_final { vec![7] } else { Vec::new() },
                    ..Default::default()
                }],
            );
            if is_final {
                break;
            }
        }
        assert_eq!(lens, vec![32_736, 32]);
    }

    #[test]
    fn c404_long_prefill_token_threshold_zero_does_not_clamp_to_one() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 4,
            max_num_batched_tokens: 4_096,
            long_prefill_token_threshold: 0,
            pure_phase_interleave: false,
            max_model_len: 16_384,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg).with_pure_phase_interleave(false);

        // Admit a decode sequence first and advance it into decode phase.
        let dec_id = sched
            .add_request(IncomingRequest {
                request_id: "c404-dec".to_string(),
                prompt_token_ids: vec![1, 2, 3, 4],
                sampling: SamplingParams {
                    max_tokens: 8,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let _ = sched.schedule(&mut kv).unwrap();
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: dec_id,
                new_token_ids: vec![10],
                ..Default::default()
            }],
        );

        // Now add a 2048-token prefill sequence alongside the active decoder in MixedFallback.
        let pre_id = sched
            .add_request(IncomingRequest {
                request_id: "c404-pre".to_string(),
                prompt_token_ids: (1..=2_048u32).collect(),
                sampling: SamplingParams {
                    max_tokens: 2,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::MixedFallback);
        let pre_step = out
            .plan
            .sequences
            .iter()
            .find(|s| s.seq_id == pre_id)
            .expect("prefill sequence scheduled in MixedFallback");
        // Threshold == 0 means disabled (usize::MAX), so prefill gets the entire 2048-tok prompt
        // in one step instead of clamping to 1 tok/step.
        assert_eq!(pre_step.token_ids.len(), 2_048);
    }

    #[test]
    fn c401_turn2_prefix_hit_extension_restores_and_exports_distinct_pool3_slot() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_num_batched_tokens: 12_288,
            long_prefill_token_threshold: 1_920,
            max_model_len: 16_384,
            spec_mode: SpecMode::Off,
            cpu_kv_offload_gib: 0.0,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.ssd_cache.ssd_cache_min_context_tokens = 2_048;
        cfg.ssd_cache.ssd_cache_interval_tokens = 98_304;
        cfg.normalize_and_validate().unwrap();
        cfg.ssd_cache.ssd_cache_dir = Some("/tmp/v5-c401-turn2-ext".to_string());

        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        assert!(plan.pool3_ckpt_slots >= 2);
        let mut kv = KvCacheManager::new(plan, None);
        assert_eq!(kv.logical_page_size(), 32);

        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_prefix_caching_enabled(true)
            .with_require_pool3_checkpoint(true)
            .with_external_pool3_ready(true);

        // Turn 1: 4096 tokens -> 1 step, exports mid-chunk Pool 3 checkpoint at offset 4032.
        let base_4k: Vec<u32> = (1..=4_096u32).collect();
        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "c401-turn1".to_string(),
                prompt_token_ids: base_4k.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out1 = sched.schedule(&mut kv).unwrap();
        let s1 = &out1.plan.sequences[0];
        assert_eq!(s1.token_ids.len(), 4_096);
        let slot_4032 = s1.ckpt_slot;
        assert!(slot_4032 >= 0);
        assert_eq!(s1.ckpt_offset, 4_032);
        let hash_4032 = out1
            .execution_plan
            .pool3_checkpoints
            .iter()
            .find_map(|op| match op {
                Pool3CheckpointOp::Save {
                    seq_id,
                    block_hash,
                    ckpt_slot,
                    token_offset,
                    ..
                } if *seq_id == id1 && *ckpt_slot == slot_4032 && *token_offset == 4_032 => {
                    Some(*block_hash)
                }
                _ => None,
            })
            .expect("Turn 1 must emit Pool3 Save at 4032");
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );
        assert_eq!(
            kv.pool3().get_block(hash_4032).map(|b| b.ckpt_slot),
            Some(slot_4032)
        );

        // Turn 2: extend 4096 -> 8192 (prefix hit at 4032, 4160 uncached tokens in 1 step).
        let mut ext_8k = base_4k;
        ext_8k.extend(4_097..=8_192u32);
        let id2 = sched
            .add_request(IncomingRequest {
                request_id: "c401-turn2".to_string(),
                prompt_token_ids: ext_8k,
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out2 = sched.schedule(&mut kv).unwrap();
        let s2 = &out2.plan.sequences[0];
        assert_eq!(s2.token_ids.len(), 4_160);
        assert_eq!(s2.context_len, 8_192);
        let new_export_slot = s2.ckpt_slot;
        assert!(new_export_slot >= 0);
        assert_ne!(new_export_slot, slot_4032);
        assert_eq!(s2.ckpt_offset, 8_128);

        let saw_restore = out2.execution_plan.pool3_checkpoints.iter().any(|op| {
            matches!(
                op,
                Pool3CheckpointOp::Restore {
                    seq_id,
                    block_hash,
                    ckpt_slot,
                    token_offset,
                    ..
                } if *seq_id == id2
                    && *block_hash == hash_4032
                    && *ckpt_slot == slot_4032
                    && *token_offset == 4_032
            )
        });
        assert!(saw_restore, "Turn 2 must keep PreForward Restore(slot_4032)");

        let hash_8128 = out2
            .execution_plan
            .pool3_checkpoints
            .iter()
            .find_map(|op| match op {
                Pool3CheckpointOp::Save {
                    seq_id,
                    block_hash,
                    ckpt_slot,
                    token_offset,
                    ..
                } if *seq_id == id2 && *ckpt_slot == new_export_slot && *token_offset == 8_128 => {
                    Some(*block_hash)
                }
                _ => None,
            })
            .expect("Turn 2 must emit Pool3 Save at 8128");

        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id2,
                new_token_ids: vec![99],
                ..Default::default()
            }],
        );
        // Both checkpoints must remain committed and distinct after Turn 2 finishes.
        let b1 = kv.pool3().get_block(hash_4032).expect("4032 checkpoint kept");
        assert!(b1.gpu_resident);
        assert_eq!(b1.ckpt_slot, slot_4032);
        assert_eq!(b1.token_offset, 4_032);
        let b2 = kv
            .pool3()
            .get_block(hash_8128)
            .expect("8128 checkpoint committed");
        assert!(b2.gpu_resident);
        assert_eq!(b2.ckpt_slot, new_export_slot);
        assert_eq!(b2.token_offset, 8_128);
    }

    #[test]
    fn mid_conversation_image_preserves_block0_text_prefix_cache_in_plain_and_mtp() {
        for spec_mode in [SpecMode::Off, SpecMode::Mtp { num_spec_tokens: 2 }] {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                quant: sm75_core::QuantScheme::Nvfp4Mixed,
                kv_dtype: sm75_core::KvCacheDType::Nvfp4,
                max_model_len: 1024,
                max_num_seqs: 4,
                max_num_batched_tokens: 256,
                spec_mode: spec_mode.clone(),
                topology: ParallelTopology {
                    tp: 4,
                    ep: 4,
                    dcp: 2,
                    dp: 1,
                },
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
            let mut kv = KvCacheManager::new(plan, None);
            let mut sched = ContinuousBatchScheduler::new(cfg);

            // Turn 1: pure text conversation occupying Block 0 (tokens 0..32) + tail (32..40).
            let text_turn1: Vec<u32> = (100..140).collect();
            let id1 = sched
                .add_request(IncomingRequest {
                    request_id: "text-turn1".to_string(),
                    prompt_token_ids: text_turn1.clone(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                })
                .unwrap();
            let out1 = sched.schedule(&mut kv).unwrap();
            assert_eq!(out1.prefix_hit_tokens, 0);
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: vec![7],
                    ..Default::default()
                }],
            );

            // Turn 2: same Block 0 text prefix (0..32) + Block 1 carries an image at positions [36, 37].
            let mut turn2 = text_turn1.clone();
            turn2.extend(200..236); // total 76 tokens (2 full 32-token blocks + tail)
            let vb_a = VisionBatch {
                num_images: 1,
                tokens_per_image: vec![2],
                grid_thw: vec![[1, 2, 2]],
                patch_embeds_f16: vec![1u16; 2 * 4],
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: [vec![0; turn2.len()], vec![0; turn2.len()], vec![0; turn2.len()]],
                mrope_position_delta: 0,
                mm_block_hashes: vec![[0xAA; 32]],
            };
            let id2 = sched
                .add_request(IncomingRequest {
                    request_id: "mm-turn2".to_string(),
                    prompt_token_ids: turn2.clone(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: vec![[0xAA; 32]],
                    vision: Some(vb_a),
                    vision_token_positions: vec![36, 37],
                })
                .unwrap();
            let out2 = sched.schedule(&mut kv).unwrap();
            // Block 0 (32 tokens) MUST hit from pure-text Turn 1 despite Turn 2 adding an image in Block 1!
            assert_eq!(
                out2.prefix_hit_tokens, 32,
                "mid-conversation image must preserve Block 0 text prefix for spec_mode={spec_mode:?}"
            );
            // Superior v0.2.1 chunk vision slicing still delivers the Block 1 image cleanly!
            let vis_out = out2.plan.vision.as_ref().expect("Block 1 image slice present");
            assert_eq!(vis_out.tokens_per_image, vec![2]);
            assert_eq!(out2.plan.sequences[0].vision_token_positions, vec![4, 5]);
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id2,
                    new_token_ids: vec![8],
                    ..Default::default()
                }],
            );

            // Turn 3: same tokens, DIFFERENT image digest in Block 1 -> still hits Block 0 (32 tok), misses Block 1!
            let vb_b = VisionBatch {
                num_images: 1,
                tokens_per_image: vec![2],
                grid_thw: vec![[1, 2, 2]],
                patch_embeds_f16: vec![2u16; 2 * 4],
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: [vec![0; turn2.len()], vec![0; turn2.len()], vec![0; turn2.len()]],
                mrope_position_delta: 0,
                mm_block_hashes: vec![[0xBB; 32]],
            };
            let _id3 = sched
                .add_request(IncomingRequest {
                    request_id: "mm-turn3-diff-img".to_string(),
                    prompt_token_ids: turn2,
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: vec![[0xBB; 32]],
                    vision: Some(vb_b),
                    vision_token_positions: vec![36, 37],
                })
                .unwrap();
            let out3 = sched.schedule(&mut kv).unwrap();
            assert_eq!(
                out3.prefix_hit_tokens, 32,
                "different image in Block 1 must hit Block 0 (32) and miss Block 1 for spec_mode={spec_mode:?}"
            );
        }
    }

    #[test]
    fn pool3_multimodal_text_prefix_split_preserves_cached_tokens_across_different_images() {
        // Hybrid GDN/PLE model requiring Pool 3 checkpoints (`require_pool3_checkpoint=true`,
        // `external_pool3_ready=true`, `page_size=32`): when Request 1 sends [520 text + imgA + tail],
        // the scheduler splits Chunk 1 at `pre_vis_off = 512` (block 15) so a Pool 3 checkpoint is
        // saved on the pure-text prefix BEFORE imgA. Request 2 with [520 text + imgB + tail] must
        // then hit all 512 text tokens (`cached_tokens == 512`) and recompute only imgB + tail!
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            max_num_batched_tokens: 4096,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_require_pool3_checkpoint(true)
            .with_external_pool3_ready(true);

        let prompt_len = 600usize;
        let prompt: Vec<u32> = (1000..1000 + prompt_len as u32).collect();
        let vis_positions: Vec<u32> = (520..536).collect(); // 16 visual tokens starting in block 16 (512..544)
        let make_vb = |tag: u8| VisionBatch {
            num_images: 1,
            tokens_per_image: vec![16],
            grid_thw: vec![[1, 4, 4]],
            patch_embeds_f16: vec![tag as u16; 16 * 4],
            deepstack_embeds: Vec::new(),
            mrope_pos_ids: [vec![0; prompt_len], vec![0; prompt_len], vec![0; prompt_len]],
            mrope_position_delta: 0,
            mm_block_hashes: vec![[tag; 32]],
        };

        // Request 1: [520 text + imgA + 64 tail]
        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "mm-pool3-img-a".to_string(),
                prompt_token_ids: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![[0xA1; 32]],
                vision: Some(make_vb(0xA1)),
                vision_token_positions: vis_positions.clone(),
            })
            .unwrap();

        // Step 1a: snapped right before imgA at pre_vis_off = 512 (saves Pool 3 checkpoint at 512!)
        let out1a = sched.schedule(&mut kv).unwrap();
        assert_eq!(out1a.prefix_hit_tokens, 0);
        assert_eq!(out1a.plan.sequences[0].token_ids.len(), 512);
        assert!(!out1a.plan.sequences[0].is_final_prefill_chunk);
        assert_eq!(out1a.plan.sequences[0].ckpt_offset, 512);
        assert!(out1a.plan.sequences[0].vision_token_positions.is_empty());
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                ..Default::default()
            }],
        );

        // Step 1b: computes [512..600) containing imgA + tail and finishes
        let out1b = sched.schedule(&mut kv).unwrap();
        assert_eq!(out1b.plan.sequences[0].token_ids.len(), 88);
        assert!(out1b.plan.sequences[0].is_final_prefill_chunk);
        assert_eq!(out1b.plan.sequences[0].vision_token_positions.len(), 16);
        assert_eq!(out1b.plan.sequences[0].vision_token_positions[0], 8); // 520 - 512
        let deltas1 = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );
        assert_eq!(deltas1[0].cached_tokens, 0);

        // Request 2: SAME 520 text prefix + DIFFERENT imgB + tail -> MUST hit 512 cached_tokens!
        let id2 = sched
            .add_request(IncomingRequest {
                request_id: "mm-pool3-img-b".to_string(),
                prompt_token_ids: prompt,
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![[0xB2; 32]],
                vision: Some(make_vb(0xB2)),
                vision_token_positions: vis_positions,
            })
            .unwrap();
        let out2 = sched.schedule(&mut kv).unwrap();
        assert_eq!(
            out2.prefix_hit_tokens, 512,
            "different image after >=256 pure-text prefix must hit Pool 3 checkpoint at 512"
        );
        // Single remaining chunk [512..600) with zero extra split!
        assert_eq!(out2.plan.sequences[0].token_ids.len(), 88);
        assert!(out2.plan.sequences[0].is_final_prefill_chunk);
        let deltas2 = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id2,
                new_token_ids: vec![43],
                ..Default::default()
            }],
        );
        assert_eq!(deltas2[0].cached_tokens, 512);
    }

    #[test]
    fn muse_scheduler_swa_prefix_cache_reuses_prompt_and_multiturn_without_pool3() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: -1,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        assert!(plan.pool1a_swa_ckpt_slots >= 2);
        assert_eq!(plan.pool3_ckpt_slots, 0);

        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_prefix_caching_enabled(true)
            .with_require_swa_checkpoint(true);

        // Turn 1: 64-token prompt (exact multiple of page_size=16), generates 20 tokens -> 84 total.
        let prompt1: Vec<u32> = (10..74).collect();
        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "muse-t1".to_string(),
                prompt_token_ids: prompt1.clone(),
                sampling: SamplingParams {
                    max_tokens: 20,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out1 = sched.schedule(&mut kv).unwrap();
        assert_eq!(out1.prefix_hit_tokens, 0);
        assert!(out1.execution_plan.pool3_checkpoints.is_empty());
        assert!(out1.execution_plan.swa_checkpoints.is_empty());

        // Commit prefill chunk -> emits SWA checkpoint Save at aligned `prompt_len - 1 = 48`!
        let (deltas1, commit1) = sched.commit_step_outputs_with_plan(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![500],
                ..Default::default()
            }],
        );
        assert_eq!(deltas1[0].cached_tokens, 0);
        assert!(commit1.swa_checkpoints.iter().any(|op| matches!(
            op,
            SwaCheckpointOp::Save {
                seq_id,
                token_offset: 48,
                ..
            } if *seq_id == id1
        )));

        // Decode 19 more tokens -> Trigger B captures full Turn 1 checkpoint at offset 80!
        let mut gen1 = vec![500u32];
        let mut saw_decode_save = false;
        for step in 1..20u32 {
            let _ = sched.schedule(&mut kv).unwrap();
            let tok = 500 + step;
            gen1.push(tok);
            let (_, commit_d) = sched.commit_step_outputs_with_plan(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: vec![tok],
                    ..Default::default()
                }],
            );
            if commit_d.swa_checkpoints.iter().any(|op| matches!(
                op,
                SwaCheckpointOp::Save {
                    seq_id,
                    token_offset: 80,
                    ..
                } if *seq_id == id1
            )) {
                saw_decode_save = true;
            }
        }
        assert!(saw_decode_save, "decode completion must save lossless Turn-1 SWA checkpoint at 80");

        // Turn 2A (identical 64-token prompt): hits L1 SWA checkpoint at offset 48 (75%)!
        let id2a = sched
            .add_request(IncomingRequest {
                request_id: "muse-t2-repeat".to_string(),
                prompt_token_ids: prompt1.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out2a = sched.schedule(&mut kv).unwrap();
        assert_eq!(out2a.prefix_hit_tokens, 48);
        assert!(out2a.execution_plan.pool3_checkpoints.is_empty());
        assert!(out2a.execution_plan.swa_checkpoints.iter().any(|op| matches!(
            op,
            SwaCheckpointOp::Restore {
                seq_id,
                token_offset: 48,
                from_host_payload: false,
                ..
            } if *seq_id == id2a
        )));
        let _ = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id2a,
                new_token_ids: vec![900],
                ..Default::default()
            }],
        );

        // Turn 2B (multi-turn continuation: prompt1 + gen1 + 16 new user tokens): hits offset 80!
        let mut prompt2b = prompt1;
        prompt2b.extend_from_slice(&gen1);
        prompt2b.extend(1000..1016);
        let id2b = sched
            .add_request(IncomingRequest {
                request_id: "muse-t2-continue".to_string(),
                prompt_token_ids: prompt2b,
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let out2b = sched.schedule(&mut kv).unwrap();
        assert_eq!(out2b.prefix_hit_tokens, 80);
        assert!(out2b.execution_plan.swa_checkpoints.iter().any(|op| matches!(
            op,
            SwaCheckpointOp::Restore {
                seq_id,
                token_offset: 80,
                ..
            } if *seq_id == id2b
        )));
    }

    #[test]
    fn muse_scheduler_bug_c_exact_2048_prompt_snaps_for_ssd_export() {
        // Bug C: exact `prompt_len == 2048` with `ssd_min_context == 2048` MUST snap to
        // `align_down(2047, ps)` (`2032` at ps=16, `2016` at ps=32) instead of skipping!
        assert_eq!(
            snap_prefill_chunk_for_ssd(0, 2048, 2048, 16, 2048, 0, true),
            2032
        );
        assert_eq!(
            snap_prefill_chunk_for_ssd(0, 2048, 2048, 32, 2048, 0, true),
            2016
        );
        // Prompts strictly below `ssd_min_context` (2047 < 2048) MUST NOT snap.
        assert_eq!(
            snap_prefill_chunk_for_ssd(0, 2047, 2047, 16, 2048, 0, true),
            2047
        );
    }

    #[test]
    fn muse_scheduler_bug_a_preemption_skips_wasted_d2h_when_swa_ckpt_disabled() {
        use sm75_kvcache::CpuKvOffloadStore;
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: -1,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let mut plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        plan.pool1_blocks = 4;
        plan.pool1a_swa_ckpt_slots = 0; // SWA checkpoints unavailable -> cannot resume CPU offload!
        let page_bytes = plan.layout.decoupled_page_bytes as usize;
        let offload = CpuKvOffloadStore::new_mock_cpu(page_bytes * 8, page_bytes).unwrap();
        let mut kv = KvCacheManager::new(plan, Some(offload));
        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_prefix_caching_enabled(false)
            .with_pure_phase_interleave(false);

        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "r1".to_string(),
                prompt_token_ids: (1..=32).collect(),
                sampling: SamplingParams {
                    max_tokens: 64,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let id2 = sched
            .add_request(IncomingRequest {
                request_id: "r2".to_string(),
                prompt_token_ids: (100..=131).collect(),
                sampling: SamplingParams {
                    max_tokens: 64,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let _ = sched.schedule(&mut kv).unwrap();
        let _ = sched.commit_step_outputs(
            &mut kv,
            &[
                SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: vec![7],
                    ..Default::default()
                },
                SeqStepOutcome {
                    seq_id: id2,
                    new_token_ids: vec![8],
                    ..Default::default()
                },
            ],
        );
        // Next decode needs a 3rd block for r1 -> preempts r2 WITHOUT doing any wasted D2H copy!
        let out_preempt = sched.schedule(&mut kv).unwrap();
        assert_eq!(out_preempt.preempted_seqs, vec![id2]);
        assert!(
            out_preempt.execution_plan.kv_transfers.is_empty(),
            "Muse preemption without SWA checkpoints must emit 0 wasted D2H KV transfers"
        );
        assert_eq!(kv.stats().gpu_to_cpu_bytes, 0);
    }

    #[test]
    fn muse_radix_restores_only_exact_swa_boundaries() {
        for len in [2047usize, 2048, 2049, 4161] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Fp8,
                max_model_len: 8192,
                max_num_seqs: 2,
                max_num_batched_tokens: 2048,
                spec_mode: SpecMode::Off,
                topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 << 30);
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
            let mut kv = KvCacheManager::new(plan, None);
            let page = kv.logical_page_size() as usize;
            let end = (len - 1) / page * page;
            let mut sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(true);
            let mut prompt: Vec<u32> = (1..=len as u32).collect();
            let mut saved = Vec::new();
            for turn in 0..3 {
                prompt[len - 1] += 1;
                let id = sched
                    .add_request(IncomingRequest {
                        request_id: format!("muse-{turn}"),
                        prompt_token_ids: prompt.clone(),
                        sampling: SamplingParams {
                            max_tokens: 1,
                            repetition_penalty: if turn == 2 { 1.1 } else { 1.0 },
                            ..Default::default()
                        },
                        mm_block_hashes: Vec::new(),
                        vision: None,
                        vision_token_positions: Vec::new(),
                    })
                    .unwrap();
                let mut expected = prompt.clone();
                let mut pos = if turn == 1 { end } else { 0 };
                loop {
                    let out = sched
                        .schedule_with_swa(
                            &mut kv,
                            0,
                            Some(&mut |_, _, hashes| {
                                if !saved.is_empty() && hashes == saved {
                                    hashes.len()
                                } else {
                                    0
                                }
                            }),
                        )
                        .unwrap();
                    let step = &out.plan.sequences[0];
                    assert_eq!(step.token_ids, expected[pos..step.context_len as usize]);
                    pos = step.context_len as usize;
                    let done = pos == expected.len();
                    sched.commit_step_outputs(
                        &mut kv,
                        &[SeqStepOutcome {
                            seq_id: id,
                            new_token_ids: if done { vec![42] } else { vec![] },
                            ..Default::default()
                        }],
                    );
                    if turn == 0 && pos == end && saved.is_empty() {
                        saved = sched.swa_boundary(id, pos).unwrap().0.to_vec();
                        assert_eq!(saved.len() * page, end);
                        let mut seq = sched.running.pop().unwrap();
                        seq.generated_token_ids.extend([81, 82, 83]);
                        expected.extend([81, 82, 83]);
                        pos = 0;
                        kv.release_sequence_blocks(&seq.cached_block_hashes, &seq.block_table);
                        seq.block_table.clear();
                        sched.swapped.push_back(seq);
                    }
                    if done {
                        break;
                    }
                }
                assert!(!saved.is_empty());
                assert_eq!(kv.radix().get(saved[0]).unwrap().ref_count, 0);
            }
            assert_eq!(kv.stats().prefix_hit_tokens, end as u64);
        }
    }

    #[test]
    fn nonblocking_async_kv_load_never_stalls_decode_and_handles_complete_fail_and_abort() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 4,
            max_num_batched_tokens: 4096,
            max_model_len: 8192,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let logical_ps = kv.logical_page_size() as usize;
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // 1. Put request A into active decode.
        let id_a = sched
            .add_request(IncomingRequest {
                request_id: "active-decode".to_string(),
                prompt_token_ids: (1..=64).collect(),
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let p_a = sched.schedule(&mut kv).unwrap();
        assert_eq!(p_a.plan.sequences.len(), 1);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_a,
                new_token_ids: vec![501],
                ..Default::default()
            }],
        );

        // 2. Enqueue request B into `loading_kv` (LoadingFromL3) with pre-reserved GPU blocks + GDN slot.
        let free_kv_before_b = kv.allocator().free_kv_blocks();
        let free_gdn_before_b = kv.allocator().free_gdn_seq_slot_count();
        let b0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let b1 = kv.allocator_mut().alloc_kv_block().unwrap();
        let b_unused = kv.allocator_mut().alloc_kv_block().unwrap();
        let g_b = kv.allocator_mut().alloc_gdn_seq_slot().unwrap();
        let prompt_b: Vec<u32> = (1000..1000 + (logical_ps as u32) * 2 + 12).collect();
        let (id_b, ticket_b) = sched
            .enqueue_async_kv_load(
                IncomingRequest {
                    request_id: "l3-loading".to_string(),
                    prompt_token_ids: prompt_b.clone(),
                    sampling: SamplingParams {
                        max_tokens: 2,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                KvLoadTier::L3Ssd,
                (logical_ps * 2) as u32,
                None,
                vec![b0, b1, b_unused],
                g_b,
                -1,
                -1,
            )
            .unwrap();
        assert_eq!(sched.num_loading_kv(), 1);
        assert!(matches!(
            sched.loading_kv_state("l3-loading"),
            Some(RequestKvLoadState::LoadingFromL3 { ticket, .. }) if ticket == ticket_b
        ));

        // Active decode request A MUST keep scheduling uninterrupted while B is loading!
        let dec = sched.schedule(&mut kv).unwrap();
        assert!(dec.plan.is_pure_decode);
        assert_eq!(dec.plan.sequences.len(), 1);
        assert_eq!(dec.plan.sequences[0].seq_id, id_a);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_a,
                new_token_ids: vec![502],
                ..Default::default()
            }],
        );

        // 3. Complete B's L3 load (adopting [b0, b1], auto-returning unused `b_unused`):
        // Note: Request A's decode step above crossed its 64-token page boundary (64 -> 65) and
        // allocated 1 new block for A, so `free_kv_before_complete == free_kv_before_b - 4`.
        let free_kv_before_complete = kv.allocator().free_kv_blocks();
        assert_eq!(free_kv_before_complete, free_kv_before_b - 4);
        let hashes_b = compute_block_hashes_with_mm_salts(
            &prompt_b[..logical_ps * 2],
            logical_ps as u32,
            &[],
        );
        let (completed_id, gens) = sched
            .complete_async_kv_load(
                &mut kv,
                CompletedKvLoad {
                    ticket: ticket_b,
                    restored_block_hashes: hashes_b.clone(),
                    restored_block_ids: vec![b0, b1],
                    restored_tokens: (logical_ps * 2) as u32,
                    preloaded_gdn_slot: g_b,
                    preloaded_ple_slot: -1,
                    restored_ckpt_slot: None,
                    mirrored_in_l2: false,
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(completed_id, id_b);
        assert_eq!(gens.len(), 2);
        assert_eq!(sched.num_loading_kv(), 0);
        // `b_unused` was released immediately (+1 block back to allocator while [b0, b1] stay pinned)!
        assert_eq!(kv.allocator().free_kv_blocks(), free_kv_before_complete + 1);
        assert!(kv.verify_prefix_block_generations(&[
            (hashes_b[0], b0, gens[0]),
            (hashes_b[1], b1, gens[1]),
        ]));

        // Next schedule admits B directly at `num_computed_tokens == 2 * logical_ps` (12 tail tokens)!
        let out_b = sched.schedule(&mut kv).unwrap();
        let step_b = out_b
            .plan
            .sequences
            .iter()
            .find(|s| s.seq_id == id_b)
            .expect("B must be scheduled after complete_async_kv_load");
        assert_eq!(step_b.token_ids.len(), 12);
        assert_eq!(out_b.prefix_hit_tokens, (logical_ps * 2) as u64);

        // 4. Fail-closed rollback on L2/P2P failure frees ALL reserved blocks/slots & falls back cold.
        let free_kv_before_c = kv.allocator().free_kv_blocks();
        let free_gdn_before_c = kv.allocator().free_gdn_seq_slot_count();
        let c0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let g_c = kv.allocator_mut().alloc_gdn_seq_slot().unwrap();
        let (id_c, ticket_c) = sched
            .enqueue_async_kv_load(
                IncomingRequest {
                    request_id: "p2p-fail".to_string(),
                    prompt_token_ids: (2000..2048).collect(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                KvLoadTier::PeerP2p,
                logical_ps as u32,
                Some(1),
                vec![c0],
                g_c,
                -1,
                -1,
            )
            .unwrap();
        assert_eq!(
            sched.fail_or_cancel_async_kv_load(&mut kv, ticket_c, true),
            Some(id_c)
        );
        assert_eq!(kv.allocator().free_kv_blocks(), free_kv_before_c);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn_before_c);
        assert_eq!(sched.num_waiting(), 1);

        // 5. Aborting a request while in `loading_kv` frees ALL reserved blocks & slots (0 leaks).
        let d0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let g_d = kv.allocator_mut().alloc_gdn_seq_slot().unwrap();
        let (_id_d, _ticket_d) = sched
            .enqueue_async_kv_load(
                IncomingRequest {
                    request_id: "l2-abort".to_string(),
                    prompt_token_ids: (3000..3048).collect(),
                    sampling: SamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                KvLoadTier::L2Host,
                logical_ps as u32,
                None,
                vec![d0],
                g_d,
                -1,
                -1,
            )
            .unwrap();
        assert!(sched.abort_request(&mut kv, "l2-abort"));
        assert_eq!(sched.num_loading_kv(), 0);
        assert_eq!(kv.allocator().free_kv_blocks(), free_kv_before_c);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn_before_c);
        let _ = free_gdn_before_b;
    }

    #[test]
    fn beta12_sync_preloaded_kv_pins_radix_and_releases_without_double_free() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 8,
            max_num_batched_tokens: 4096,
            max_model_len: 8192,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        let logical_ps = kv.logical_page_size() as usize;
        let prompt_tokens: Vec<u32> = (1000..(1000 + logical_ps * 2 + 17) as u32).collect();
        let b0 = kv.allocator_mut().alloc_kv_block().unwrap();
        let b1 = kv.allocator_mut().alloc_kv_block().unwrap();
        let gdn_slot = kv.allocator_mut().alloc_gdn_seq_slot().unwrap();
        let free_after_alloc = kv.allocator().free_kv_blocks();
        let free_gdn_after_alloc = kv.allocator().free_gdn_seq_slot_count();

        let hashes = compute_block_hashes_with_mm_salts(
            &prompt_tokens[..logical_ps * 2],
            logical_ps as u32,
            &[],
        );
        assert_eq!(hashes.len(), 2);

        // Inject into Radix and keep pinned (`ref_count == 1`).
        let gens = kv.inject_restored_prefix_blocks(&hashes, &[b0, b1], false, None);
        assert_eq!(gens.len(), 2);
        assert_eq!(kv.radix().get(hashes[0]).unwrap().ref_count, 1);
        assert_eq!(kv.radix().get(hashes[1]).unwrap().ref_count, 1);
        assert_eq!(kv.radix().evictable_gpu_block_count(), 0);

        let seq_id = sched
            .add_request_with_preloaded_kv_with_hashes(
                IncomingRequest {
                    request_id: "sync-l3-pinned".to_string(),
                    prompt_token_ids: prompt_tokens.clone(),
                    sampling: SamplingParams {
                        max_tokens: 4,
                        ..Default::default()
                    },
                    mm_block_hashes: Vec::new(),
                    vision: None,
                    vision_token_positions: Vec::new(),
                },
                vec![b0, b1],
                hashes.clone(),
                (logical_ps * 2) as u32,
                gdn_slot,
            )
            .unwrap();
        assert!(seq_id > 0);
        // Blocks MUST stay pinned (`ref_count == 1`, NOT evictable) while waiting!
        assert_eq!(kv.radix().get(hashes[0]).unwrap().ref_count, 1);
        assert_eq!(kv.radix().get(hashes[1]).unwrap().ref_count, 1);
        assert_eq!(kv.radix().evictable_gpu_block_count(), 0);

        // Aborting the waiting request unpins cleanly (`ref_count -> 0`) WITHOUT double-freeing
        // Radix-indexed blocks back into the free list!
        assert!(sched.abort_request(&mut kv, "sync-l3-pinned"));
        assert_eq!(kv.allocator().free_kv_blocks(), free_after_alloc);
        assert_eq!(kv.allocator().free_gdn_seq_slot_count(), free_gdn_after_alloc + 1);
        assert_eq!(kv.radix().get(hashes[0]).unwrap().ref_count, 0);
        assert_eq!(kv.radix().get(hashes[1]).unwrap().ref_count, 0);
        assert_eq!(kv.radix().get(hashes[0]).unwrap().block_id, Some(b0));
        assert_eq!(kv.radix().get(hashes[1]).unwrap().block_id, Some(b1));
        assert_eq!(kv.radix().evictable_gpu_block_count(), 2);
    }
}
