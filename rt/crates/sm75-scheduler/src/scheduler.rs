//! Continuous batching scheduler (`ContinuousBatchScheduler`) with:
//! - Waiting / Running / Swapped queues
//! - Radix prefix cache lookup + automatic CPU KV restore triggering
//! - Preemption under GPU KV pressure with CPU KV offload & priority swap-in
//! - Chunked prefill (`max_num_batched_tokens = 5376`, `long_prefill_token_threshold = 1280`)
//! - 4-way fair token budgeter protecting decode latency from prefill starvation
//! - Speculative `StepPlan` construction (`Off / MTP / DFlash2 / DSpark`)

use crate::policy::{PhaseSchedulerPolicy, StepPhase, WaitingCandidate};
use sm75_core::{
    EngineMetrics, RequestId, Result, SamplingParams, SeqId, SeqSpecMeta, SequenceStep, Sm75Config,
    Sm75Error, SpecMode, StepPlan, TokenDelta, TokenLogprobEntry, VisionBatch,
    DEFAULT_PLE_PAD_TOKEN_ID,
};
use sm75_kvcache::{
    build_mm_block_salts, compute_block_hashes_with_mm_salts, compute_next_block_hash_at,
    BlockHash, KvBlockTransferOp, KvCacheManager, KvTransferDirection, Pool3CheckpointOp,
    PrefixRestoreResult,
};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::Ordering;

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

/// KV block DMA & Pool 3 GDN/PLE checkpoint execution plan produced alongside each
/// scheduling / commit phase for `island.rs` and `R2-03` multi-rank GPU runners.
#[derive(Debug, Clone, Default)]
pub struct ExecutionPlan {
    /// Concrete GPU <-> pinned-CPU KV block transfer descriptors (evictions & prefix restores).
    pub kv_transfers: Vec<KvBlockTransferOp>,
    /// Atomic Pool 3 GDN SSM/Conv + PLE Conv checkpoint operations (`Save`, `Restore`, `Evict`).
    pub pool3_checkpoints: Vec<Pool3CheckpointOp>,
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
            cpu_restored_gpu_blocks,
            cpu_evicted_gpu_blocks,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kv_transfers.is_empty()
            && self.pool3_checkpoints.is_empty()
            && self.cpu_restored_gpu_blocks.is_empty()
            && self.cpu_evicted_gpu_blocks.is_empty()
    }

    pub fn merge(&mut self, other: ExecutionPlan) {
        self.kv_transfers.extend(other.kv_transfers);
        self.pool3_checkpoints.extend(other.pool3_checkpoints);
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
    generated_token_ids: Vec<u32>,
    sampling: SamplingParams,
    mm_block_hashes: Vec<[u8; 32]>,
    mm_tokens_per_image: Vec<u32>,
    vision: Option<VisionBatch>,
    vision_token_positions: Vec<u32>,
    vision_dispatched: bool,
    num_computed_tokens: usize,
    cached_prompt_tokens: u32,
    block_table: Vec<i32>,
    cached_block_hashes: Vec<BlockHash>,
    gdn_state_slot: i32,
    ple_state_slot: i32,
    ckpt_offset: i32,
    ckpt_slot: i32,
    pending_export_ckpt: Option<PendingPool3Export>,
    prev_accepted_slot_idx: u8,
    pending_draft_tokens: Vec<u32>,
    last_scheduled_chunk_tokens: usize,
    last_scheduled_spec_tokens: usize,
    was_prefill_step: bool,
    enqueued_step: u64,
    spec_meta: SeqSpecMeta,
}

impl SeqState {
    fn total_tokens(&self) -> usize {
        self.prompt_token_ids.len() + self.generated_token_ids.len()
    }

    fn is_prefill(&self) -> bool {
        self.num_computed_tokens < self.prompt_token_ids.len()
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
        if require_ckpt
            && (node.checkpoint_slot.is_some() || kv.pool3().is_restorable_from_cpu(h))
        {
            deepest_ckpt_len = Some(blk + 1);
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
/// Parse `SM75_SPEC_CONCURRENCY_THROTTLE` (default enabled; disabled on `0|off|false|disabled|none`).
pub fn parse_spec_concurrency_throttle_env_value(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !matches!(
        s.to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "disabled" | "none"
    )
}

fn parse_spec_concurrency_throttle_env() -> bool {
    parse_spec_concurrency_throttle_env_value(
        std::env::var("SM75_SPEC_CONCURRENCY_THROTTLE")
            .ok()
            .as_deref(),
    )
}

/// Concurrency-aware dynamic `spec_k` throttling for `PureSpecDecode` to prevent
/// TP2 `c>=6` speculative degradation.
pub fn effective_spec_k_for_concurrency(
    cfg_spec_k: u32,
    decode_concurrency: usize,
    throttle_enabled: bool,
) -> u32 {
    if !throttle_enabled || cfg_spec_k == 0 {
        return cfg_spec_k;
    }
    match decode_concurrency {
        0..=4 => cfg_spec_k,
        5 => cfg_spec_k.min(2),
        6..=7 => cfg_spec_k.min(1),
        _ => 0,
    }
}

pub struct ContinuousBatchScheduler {
    config: Sm75Config,
    prefix_caching_enabled: bool,
    require_pool3_checkpoint: bool,
    external_pool3_ready: bool,
    spec_enabled: bool,
    spec_concurrency_throttle: bool,
    policy: PhaseSchedulerPolicy,
    next_seq_id: SeqId,
    step_counter: u64,
    waiting: VecDeque<SeqState>,
    running: Vec<SeqState>,
    swapped: VecDeque<SeqState>,
    mtp_block_successors: MtpSuccessorLru,
    decode_rr_cursor: usize,
    rejected_oversized: Vec<(SeqId, RequestId, String)>,
}

impl std::fmt::Debug for ContinuousBatchScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContinuousBatchScheduler")
            .field("step_counter", &self.step_counter)
            .field("prefix_caching_enabled", &self.prefix_caching_enabled)
            .field("require_pool3_checkpoint", &self.require_pool3_checkpoint)
            .field("external_pool3_ready", &self.external_pool3_ready)
            .field("spec_enabled", &self.spec_enabled)
            .field("pure_phase_interleave", &self.policy.pure_phase_interleave())
            .field("last_step_phase", &self.policy.last_phase())
            .field("waiting", &self.waiting.len())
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
            external_pool3_ready: false,
            spec_enabled,
            spec_concurrency_throttle: parse_spec_concurrency_throttle_env(),
            policy,
            next_seq_id: 1,
            step_counter: 0,
            waiting: VecDeque::new(),
            running: Vec::new(),
            swapped: VecDeque::new(),
            mtp_block_successors: MtpSuccessorLru::new(MAX_TRACKED_MTP_SUCCESSORS),
            decode_rr_cursor: 0,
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

    /// Enable or disable concurrency-aware dynamic `spec_k` throttling for `PureSpecDecode`.
    pub fn with_spec_concurrency_throttle(mut self, enabled: bool) -> Self {
        self.spec_concurrency_throttle = enabled;
        self
    }

    /// Mutably toggle concurrency-aware dynamic `spec_k` throttling for `PureSpecDecode`.
    pub fn set_spec_concurrency_throttle(&mut self, enabled: bool) {
        self.spec_concurrency_throttle = enabled;
    }

    pub fn set_require_pool3_checkpoint(&mut self, require: bool) {
        self.require_pool3_checkpoint = require;
    }

    pub fn require_pool3_checkpoint(&self) -> bool {
        self.require_pool3_checkpoint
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

    pub fn set_spec_enabled(&mut self, enabled: bool) {
        self.spec_enabled = enabled;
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

    pub fn is_native_mtp(&self) -> bool {
        matches!(self.config.spec_mode, SpecMode::Mtp { .. })
    }

    /// Total unallocated KV blocks still required by running prefill sequences.
    pub fn pending_running_prefill_blocks(&self, page_size: usize) -> usize {
        let ps = page_size.max(1);
        self.running
            .iter()
            .filter(|s| s.is_prefill())
            .map(|s| {
                let needed = div_ceil(s.prompt_token_ids.len(), ps);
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

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn num_swapped(&self) -> usize {
        self.swapped.len()
    }

    pub fn has_pending_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty() || !self.swapped.is_empty()
    }

    /// Submit a new request to the waiting queue.
    pub fn add_request(&mut self, req: IncomingRequest) -> Result<SeqId> {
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
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        let mm_tokens_per_image = req
            .vision
            .as_ref()
            .map(|v| v.tokens_per_image.clone())
            .unwrap_or_default();
        self.waiting.push_back(SeqState {
            seq_id,
            request_id: req.request_id,
            prompt_token_ids: req.prompt_token_ids,
            generated_token_ids: Vec::new(),
            sampling: req.sampling,
            mm_block_hashes: req.mm_block_hashes,
            mm_tokens_per_image,
            vision: req.vision,
            vision_token_positions: req.vision_token_positions,
            vision_dispatched: false,
            num_computed_tokens: 0,
            cached_prompt_tokens: 0,
            block_table: Vec::new(),
            cached_block_hashes: Vec::new(),
            gdn_state_slot: -1,
            ple_state_slot: -1,
            ckpt_offset: -1,
            ckpt_slot: -1,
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

    /// Abort a request by `request_id` from waiting, swapped, or running queues.
    pub fn abort_request(&mut self, kv: &mut KvCacheManager, request_id: &str) -> bool {
        if let Some(pos) = self.waiting.iter().position(|s| s.request_id == request_id) {
            self.waiting.remove(pos);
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
        let page_size = kv.logical_page_size() as usize;
        let max_seqs = self.config.max_num_seqs.min(MAX_BATCH_SEQS) as usize;
        let max_batched = self.config.max_num_batched_tokens.max(1) as usize;
        let long_thresh = self.config.long_prefill_token_threshold.max(1) as usize;
        let total_blocks = kv.capacity_plan().pool1_blocks as usize;
        let is_native_mtp = self.is_native_mtp();
        let cfg_spec_k = self.config.spec_mode.num_draft_tokens();
        let allow_spec = self.spec_enabled && cfg_spec_k > 0;
        let enforce_ckpt =
            self.require_pool3_checkpoint && kv.capacity_plan().pool3_ckpt_slots > 0;

        let mut output = ScheduleOutput::default();
        let mut extra_pool3_ops: Vec<Pool3CheckpointOp> = Vec::new();

        // 1. Ensure active decode sequences have GPU KV blocks (preempt LIFO if GPU KV exhausted).
        //    Only reserve `spec_extra` blocks when spec decode is enabled AND expected on this step.
        let pre_decode_count = self.running.iter().filter(|s| !s.is_prefill()).count();
        let pre_has_decode = pre_decode_count > 0;
        let pre_has_prefill = self.running.iter().any(|s| s.is_prefill());
        let pre_effective_spec_k = effective_spec_k_for_concurrency(
            cfg_spec_k,
            pre_decode_count,
            self.spec_concurrency_throttle,
        );
        let predicted_phase = self.policy.select_phase(pre_has_decode, pre_has_prefill);
        let decode_reserve_spec_extra =
            if allow_spec && predicted_phase == StepPhase::PureSpecDecode {
                pre_effective_spec_k as usize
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

        // 3. Admit Waiting requests (only if no preempted requests are waiting to swap back in),
        //    ordered by LPM (L1 > L2 > Cold) + SJF fast lane + Aging-SRPT and gated by `AdmissionWatermark`.
        if self.swapped.is_empty() {
            while self.running.len() < max_seqs && !self.waiting.is_empty() {
                let need_gdn = kv.capacity_plan().pool3_seq_slots > 0;
                if need_gdn && kv.allocator().free_gdn_seq_slot_count() == 0 {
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
                    let need_blocks = div_ceil(w.prompt_token_ids.len(), page_size).max(1);
                    if need_blocks > total_blocks {
                        let oversized = self.waiting.pop_front().unwrap();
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
                        let (l1_blks, l2_blks) = if self.prefix_caching_enabled {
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
                        let hit_toks = (l1_blks + l2_blks).saturating_mul(page_size);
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
                        let cand_blocks = estimate_admission_gpu_blocks(cand, page_size);
                        if cand_blocks > total_blocks {
                            let oversized = self.waiting.remove(cand.queue_index).unwrap();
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

                if self.prefix_caching_enabled {
                    // Prefix cache lookup (+ automatic CPU KV restore) leaving >= 1 token to compute.
                    let prefix_limit = seq.prompt_token_ids.len().saturating_sub(1);
                    let mm_block_salts = seq.mm_block_salts(page_size as u32);
                    let (prompt_hashes, mtp_meta) = if is_native_mtp {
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
                    let mut restored = kv.match_and_restore_prefix_aligned_with_protected(
                        &prompt_hashes,
                        self.require_pool3_checkpoint,
                        &protected_restore_slots,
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
                }
                self.running.push(seq);
            }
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
        let effective_cfg_spec_k = effective_spec_k_for_concurrency(
            cfg_spec_k,
            decode_indices.len(),
            self.spec_concurrency_throttle,
        );
        let mut phase = self.policy.select_phase(has_decode, has_prefill);
        let mut token_allocs = vec![0usize; self.running.len()];
        let (is_pure_decode, spec_k) = match phase {
            StepPhase::PureSpecDecode => allocate_pure_spec_decode_batch(
                &mut self.running,
                &decode_indices,
                kv,
                page_size,
                max_batched,
                allow_spec,
                effective_cfg_spec_k,
                &mut token_allocs,
                &mut self.decode_rr_cursor,
            ),
            StepPhase::PurePrefill => {
                let prefill_budget = if has_decode {
                    self.policy.calibrated_prefill_budget(max_batched)
                } else {
                    max_batched
                };
                let mut remaining_budget = prefill_budget;
                let caps: Vec<(usize, usize)> = prefill_indices
                    .iter()
                    .map(|&i| {
                        let rem = self.running[i].prompt_token_ids.len()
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
                    let feasible = max_pos.saturating_sub(start_pos).min(want_chunk);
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
                        effective_cfg_spec_k,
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
                        effective_cfg_spec_k,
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
                                let rem = self.running[i].prompt_token_ids.len()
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
                            let feasible = max_pos.saturating_sub(start_pos).min(want_chunk);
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

        for (i, seq) in self.running.iter_mut().enumerate() {
            let count = token_allocs[i];
            if count == 0 {
                seq.last_scheduled_chunk_tokens = 0;
                seq.last_scheduled_spec_tokens = 0;
                continue;
            }
            let is_prefill = seq.is_prefill();
            let has_pending_vision = is_prefill && !seq.vision_dispatched && seq.vision.is_some();
            if has_pending_vision && batch_vision.is_some() {
                // Defer any subsequent sequence carrying an undispatched VisionBatch to the next
                // step so every multimodal request receives its own real visual embeddings.
                seq.last_scheduled_chunk_tokens = 0;
                seq.last_scheduled_spec_tokens = 0;
                continue;
            }
            seq.last_scheduled_chunk_tokens = count;
            seq.was_prefill_step = is_prefill;

            let (token_ids, start_pos, is_final_prefill_chunk, draft_token_ids) = if is_prefill {
                let start = seq.num_computed_tokens;
                let end = (start + count).min(seq.prompt_token_ids.len());
                let is_final = end >= seq.prompt_token_ids.len();
                (
                    seq.prompt_token_ids[start..end].to_vec(),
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

            let chunk_end = start_pos + token_ids.len();
            let total_vis_pos = seq.vision_token_positions.len();
            let vis_before = seq
                .vision_token_positions
                .iter()
                .filter(|&&p| (p as usize) < start_pos)
                .count();
            let vis_in_chunk = seq
                .vision_token_positions
                .iter()
                .filter(|&&p| (p as usize) >= start_pos && (p as usize) < chunk_end)
                .count();
            let chunk_covers_vision = total_vis_pos == 0 || vis_in_chunk > 0;
            let all_vision_covered = total_vis_pos == 0 || (vis_before + vis_in_chunk >= total_vis_pos);
            if has_pending_vision
                && total_vis_pos > 0
                && vis_before >= total_vis_pos
                && vis_in_chunk == 0
            {
                // All vision tokens were already satisfied by cached prefix blocks.
                seq.vision_dispatched = true;
            } else if has_pending_vision && chunk_covers_vision {
                if let Some(vb) = seq.vision.as_ref() {
                    let sliced_vb = if total_vis_pos > 0
                        && (vis_before > 0 || vis_in_chunk < total_vis_pos)
                        && vb.patch_embeds_f16.len() % total_vis_pos == 0
                    {
                        let hidden = vb.patch_embeds_f16.len() / total_vis_pos;
                        let lo = vis_before * hidden;
                        let hi = (vis_before + vis_in_chunk) * hidden;
                        VisionBatch {
                            num_images: vb.num_images,
                            tokens_per_image: vb.tokens_per_image.clone(),
                            grid_thw: vb.grid_thw.clone(),
                            patch_embeds_f16: vb.patch_embeds_f16[lo..hi].to_vec(),
                            deepstack_embeds: vb.deepstack_embeds.clone(),
                            mrope_pos_ids: vb.mrope_pos_ids.clone(),
                            mm_block_hashes: vb.mm_block_hashes.clone(),
                        }
                    } else {
                        vb.clone()
                    };
                    batch_vision = Some(sliced_vb);
                    if all_vision_covered {
                        seq.vision_dispatched = true;
                    }
                }
            }

            total_tokens += token_ids.len() as u32;
            let context_len = (start_pos + token_ids.len()) as u32;
            let draft_tokens = if draft_token_ids.is_empty() {
                Vec::new()
            } else {
                draft_token_ids.clone()
            };

            // Cancel any leftover unconsumed export reservation before planning this step.
            if let Some(stale) = seq.pending_export_ckpt.take() {
                kv.cancel_planned_pool3_checkpoint(stale.ckpt_slot);
            }

            // Plan Pool 3 GDN/PLE checkpoint capture BEFORE forward runs so `SequenceStep.{ckpt_slot, ckpt_offset}`
            // and `Pool3CheckpointOp::Save` align with the exact chunk capture boundary (`BT=64` mid-chunk
            // or chunk-end boundary) rather than running out-of-phase after forward!
            let (step_ckpt_slot, step_ckpt_offset) = if seq.ckpt_slot >= 0 {
                (seq.ckpt_slot, seq.ckpt_offset)
            } else if is_prefill
                && self.prefix_caching_enabled
                && self.external_pool3_ready
                && kv.capacity_plan().pool3_ckpt_slots > 0
            {
                let end_pos = start_pos + token_ids.len();
                let mut planned = (-1i32, -1i32);
                if let Some(export_off) = plan_prefill_pool3_export_offset(
                    start_pos,
                    end_pos,
                    is_final_prefill_chunk,
                    page_size,
                ) {
                    let export_blk_idx = export_off / page_size - 1;
                    if let Some(export_hash) =
                        compute_prefill_block_hash_at(seq, export_blk_idx, page_size, is_native_mtp)
                    {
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
                                planned = (export_slot, export_off as i32);
                            }
                        }
                    }
                }
                planned
            } else {
                (-1, -1)
            };

            let step_vision_positions: Vec<u32> = if is_prefill {
                let chunk_start = start_pos as u32;
                let chunk_len = token_ids.len() as u32;
                seq.vision_token_positions
                    .iter()
                    .filter_map(|&p| p.checked_sub(chunk_start).filter(|&rel| rel < chunk_len))
                    .collect()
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
                ckpt_offset: step_ckpt_offset,
                ckpt_slot: step_ckpt_slot,
                prev_accepted_slot_idx,
                ple_prev2_tokens,
                draft_token_ids,
                draft_tokens,
                sampling: seq.sampling.clone(),
                vision_token_positions: step_vision_positions,
            });
        }

        if !step_sequences.is_empty() {
            self.policy.record_phase(phase);
        }

        let kv_transfers = kv.drain_pending_kv_transfers();
        let mut pool3_ops = kv.drain_pending_pool3_ops();
        pool3_ops.extend(extra_pool3_ops);
        output.execution_plan = ExecutionPlan::from_drained(kv_transfers, pool3_ops);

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
                    .min(seq.prompt_token_ids.len());
                // Clear one-shot restored prefix checkpoint after the first prefill chunk runs.
                seq.ckpt_slot = -1;
                seq.ckpt_offset = -1;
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

        let commit_plan = ExecutionPlan::from_drained(
            kv.drain_pending_kv_transfers(),
            kv.drain_pending_pool3_ops(),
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
            let mm_block_salts = seq.mm_block_salts(page_size as u32);
            let h = compute_next_block_hash_at(parent, blk_idx, &blk_toks, &mm_block_salts);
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
        // Commit any full computed blocks into Radix cache BEFORE offloading so they are saved to CPU!
        if prefix_caching_enabled || kv.offload().is_some() {
            Self::register_new_full_blocks(kv, seq, page_size, 2.0, is_native_mtp, mtp_lru);
        }

        let _saved = kv.offload_and_free_sequence(&seq.cached_block_hashes, &seq.block_table)?;
        kv.record_preemption();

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
    fn vision_all_cached_marks_vision_dispatched_true() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: sm75_core::QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Nvfp4,
            max_model_len: 1024,
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // Prompt of 48 tokens with vision tokens at positions [1, 2] (inside first 32-token cached prefix @ dcp=2).
        let logical_page_size = DEFAULT_PAGE_SIZE * 2;
        let prompt: Vec<u32> = (100..148).collect();
        let vb = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![2],
            grid_thw: vec![[1, 2, 2]],
            patch_embeds_f16: vec![1u16; 2 * 4],
            deepstack_embeds: Vec::new(),
            mrope_pos_ids: [vec![0; 48], vec![0; 48], vec![0; 48]],
            mm_block_hashes: vec![[0x11; 32]],
        };
        let mm_salts =
            sm75_kvcache::build_mm_block_salts(&[1, 2], &[2], &[[0x11; 32]], logical_page_size);
        let prefix_hashes = sm75_kvcache::compute_block_hashes_with_mm_salts(
            &prompt[..32],
            logical_page_size,
            &mm_salts,
        );
        let b0 = kv.allocate_block_with_eviction().unwrap();
        kv.radix_mut()
            .insert_or_touch(None, prefix_hashes[0], b0, 0.0, None);

        sched
            .add_request(IncomingRequest {
                request_id: "vis-cached".to_string(),
                prompt_token_ids: prompt,
                sampling: SamplingParams::default(),
                mm_block_hashes: vec![[0x11; 32]],
                vision: Some(vb),
                vision_token_positions: vec![1, 2],
            })
            .unwrap();
        let out = sched.schedule(&mut kv).unwrap();
        assert_eq!(out.plan.sequences.len(), 1);
        assert!(out.plan.vision.is_none());
        assert!(sched.running[0].vision_dispatched);
    }

    #[test]
    fn dynamic_spec_k_throttles_at_high_decode_concurrency() {
        assert!(parse_spec_concurrency_throttle_env_value(None));
        assert!(parse_spec_concurrency_throttle_env_value(Some("1")));
        assert!(!parse_spec_concurrency_throttle_env_value(Some("0")));
        assert!(!parse_spec_concurrency_throttle_env_value(Some("off")));
        assert!(!parse_spec_concurrency_throttle_env_value(Some("false")));
        assert!(!parse_spec_concurrency_throttle_env_value(Some("disabled")));

        assert_eq!(effective_spec_k_for_concurrency(4, 1, true), 4);
        assert_eq!(effective_spec_k_for_concurrency(4, 4, true), 4);
        assert_eq!(effective_spec_k_for_concurrency(4, 5, true), 2);
        assert_eq!(effective_spec_k_for_concurrency(4, 6, true), 1);
        assert_eq!(effective_spec_k_for_concurrency(4, 7, true), 1);
        assert_eq!(effective_spec_k_for_concurrency(4, 8, true), 0);
        assert_eq!(effective_spec_k_for_concurrency(4, 12, false), 4);
    }
}
