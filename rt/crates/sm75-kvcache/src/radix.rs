//! Unified Radix Prefix Tree (`RadixPrefixCache`) with:
//! - Deterministic chained block hashing + multimodal `mm_block_hashes` salt
//! - GDS cost-aware + Leaf-Last eviction (PR #16) with `leaf_idle_seconds` active suffix protection:
//!   evicts unpinned expired leaves before active protected leaves and preserves shared interior nodes
//! - Atomic GDN/PLE mid-prefill checkpoint slot binding (`checkpoint_slot`)
//! - `dflash_window_lookup` / `dflash_window_lookup_from` for DFlash2/DSpark draft KV window reuse

use ahash::{AHashMap, RandomState};
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::hash::{BuildHasher, Hasher};
use std::time::Instant;

pub type BlockHash = u64;

/// Default active suffix leaf protection window (seconds), matching v0.1.7-beta5 PR #16.
pub const DEFAULT_LEAF_IDLE_SECONDS: f64 = 60.0;
/// Default linear prefill cost coefficient (seconds per token), matching PR #16 `PrefillCostModel`.
pub const DEFAULT_PREFILL_COST_PER_TOKEN: f64 = 2.230e-5;
/// Default quadratic attention prefill cost coefficient per 100K context, matching PR #16.
pub const DEFAULT_PREFILL_COST_PER_TOKEN_PER_100K: f64 = 4.34e-6;

/// Prefill recompute cost model (`gain(a, b) = (b - a) * c1 + c2 * (b^2 - a^2) / 2e5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillCostModel {
    pub per_token: f64,
    pub per_token_per_100k: f64,
}

impl Default for PrefillCostModel {
    fn default() -> Self {
        Self {
            per_token: DEFAULT_PREFILL_COST_PER_TOKEN,
            per_token_per_100k: DEFAULT_PREFILL_COST_PER_TOKEN_PER_100K,
        }
    }
}

impl PrefillCostModel {
    pub fn new(per_token: f64, per_token_per_100k: f64) -> Self {
        Self {
            per_token: per_token.max(0.0),
            per_token_per_100k: per_token_per_100k.max(0.0),
        }
    }

    /// Estimated seconds to recompute token interval `[start_pos, end_pos)`.
    #[inline]
    pub fn seconds(&self, start_pos: usize, end_pos: usize) -> f64 {
        if end_pos <= start_pos {
            return 0.0;
        }
        let a = start_pos as f64;
        let b = end_pos as f64;
        (b - a) * self.per_token + self.per_token_per_100k * (b * b - a * a) / 2e5
    }
}

/// Fixed deterministic seeds for cross-rank and cross-island identical block hashes.
const HASH_SEED_K0: u64 = 0x517c_c1b7_2722_0a95;
const HASH_SEED_K1: u64 = 0x9e37_79b9_7f4a_7c15;
const HASH_SEED_K2: u64 = 0xbf58_476d_1ce4_e5b9;
const HASH_SEED_K3: u64 = 0x94d0_49bb_1331_11eb;

static BLOCK_HASH_STATE: std::sync::OnceLock<RandomState> = std::sync::OnceLock::new();

#[inline]
fn block_hash_state() -> &'static RandomState {
    BLOCK_HASH_STATE.get_or_init(|| {
        RandomState::with_seeds(HASH_SEED_K0, HASH_SEED_K1, HASH_SEED_K2, HASH_SEED_K3)
    })
}

#[inline]
fn hash_one_block(
    parent_hash: Option<BlockHash>,
    tokens: &[u32],
    mm_salt: &[[u8; 32]],
) -> BlockHash {
    let mut h = block_hash_state().build_hasher();
    match parent_hash {
        Some(p) => {
            h.write_u8(1);
            h.write_u64(p);
        }
        None => {
            h.write_u8(0);
        }
    }
    h.write_usize(tokens.len());
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding bytes and `tokens` is valid for `tokens.len() * 4` bytes.
        let byte_slice = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), std::mem::size_of_val(tokens))
        };
        h.write(byte_slice);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = [0u8; 64];
        for chunk in tokens.chunks(16) {
            let mut off = 0usize;
            for &t in chunk {
                buf[off..off + 4].copy_from_slice(&t.to_le_bytes());
                off += 4;
            }
            h.write(&buf[..off]);
        }
    }
    h.write_usize(mm_salt.len());
    for digest in mm_salt {
        h.write(digest);
    }
    h.finish()
}

/// Incrementally compute the next chained `BlockHash` in O(page_size) time.
///
/// Injects `mm_block_hashes` ONLY on the root block (`parent_hash.is_none()`);
/// descendant blocks hash an empty salt slice so incremental hashing matches
/// `compute_block_hashes` bit-for-bit.
#[inline]
pub fn compute_next_block_hash(
    parent_hash: Option<BlockHash>,
    block_tokens: &[u32],
    mm_block_hashes: &[[u8; 32]],
) -> BlockHash {
    let salt = if parent_hash.is_none() {
        mm_block_hashes
    } else {
        &[]
    };
    hash_one_block(parent_hash, block_tokens, salt)
}

/// Map multimodal image content digests onto the logical block index where each
/// image's visual tokens start.
///
/// Falls back to placing all digests on block `0` when `vision_token_positions`
/// and `tokens_per_image` do not align 1:1 with `mm_block_hashes`, preserving
/// strict backward compatibility with legacy callers.
pub fn build_mm_block_salts(
    vision_token_positions: &[u32],
    tokens_per_image: &[u32],
    mm_block_hashes: &[[u8; 32]],
    page_size: u32,
) -> Vec<(usize, [u8; 32])> {
    if mm_block_hashes.is_empty() {
        return Vec::new();
    }
    let ps = page_size.max(1) as usize;
    let total_img_tokens: usize = tokens_per_image.iter().map(|&n| n as usize).sum();
    let aligned = tokens_per_image.len() == mm_block_hashes.len()
        && tokens_per_image.iter().all(|&n| n > 0)
        && total_img_tokens == vision_token_positions.len();
    if !aligned {
        return mm_block_hashes.iter().map(|&h| (0, h)).collect();
    }
    let mut salts = Vec::with_capacity(mm_block_hashes.len());
    let mut cursor = 0usize;
    for (&count, &digest) in tokens_per_image.iter().zip(mm_block_hashes.iter()) {
        let first_pos = vision_token_positions[cursor] as usize;
        salts.push((first_pos / ps, digest));
        cursor += count as usize;
    }
    salts
}

/// Incrementally compute the next chained `BlockHash` with position-aware
/// multimodal salts. Only digests assigned to `block_idx` are folded into this
/// block; earlier text-only blocks stay completely unsalted so appending an image
/// later in a long conversation preserves the entire text prefix cache.
#[inline]
pub fn compute_next_block_hash_at(
    parent_hash: Option<BlockHash>,
    block_idx: usize,
    block_tokens: &[u32],
    mm_block_salts: &[(usize, [u8; 32])],
) -> BlockHash {
    if mm_block_salts.is_empty() {
        return hash_one_block(parent_hash, block_tokens, &[]);
    }
    let mut stack = [[0u8; 32]; 4];
    let mut count = 0usize;
    let mut overflow: Option<Vec<[u8; 32]>> = None;
    for &(blk, digest) in mm_block_salts {
        if blk == block_idx {
            if let Some(ref mut v) = overflow {
                v.push(digest);
            } else if count < stack.len() {
                stack[count] = digest;
                count += 1;
            } else {
                let mut v = Vec::with_capacity(stack.len() + 4);
                v.extend_from_slice(&stack);
                v.push(digest);
                overflow = Some(v);
            }
        }
    }
    if let Some(ref v) = overflow {
        hash_one_block(parent_hash, block_tokens, v)
    } else {
        hash_one_block(parent_hash, block_tokens, &stack[..count])
    }
}

/// Compute chained `BlockHash`es for all full pages of `page_size` tokens,
/// injecting each multimodal image digest at its exact logical block index.
pub fn compute_block_hashes_with_mm_salts(
    token_ids: &[u32],
    page_size: u32,
    mm_block_salts: &[(usize, [u8; 32])],
) -> Vec<BlockHash> {
    let ps = page_size.max(1) as usize;
    let num_full_blocks = token_ids.len() / ps;
    let mut hashes = Vec::with_capacity(num_full_blocks);
    let mut parent: Option<BlockHash> = None;
    if mm_block_salts.is_empty() {
        for blk in 0..num_full_blocks {
            let start = blk * ps;
            let h = hash_one_block(parent, &token_ids[start..start + ps], &[]);
            hashes.push(h);
            parent = Some(h);
        }
        return hashes;
    }

    let is_sorted = mm_block_salts.windows(2).all(|w| w[0].0 <= w[1].0);
    let sorted_owned: Option<Vec<(usize, [u8; 32])>> = if is_sorted {
        None
    } else {
        let mut v = mm_block_salts.to_vec();
        v.sort_by_key(|&(blk, _)| blk);
        Some(v)
    };
    let salts: &[(usize, [u8; 32])] = sorted_owned.as_deref().unwrap_or(mm_block_salts);
    let mut cursor = 0usize;
    let mut stack = [[0u8; 32]; 4];

    for blk in 0..num_full_blocks {
        while cursor < salts.len() && salts[cursor].0 < blk {
            cursor += 1;
        }
        let mut count = 0usize;
        let mut overflow: Option<Vec<[u8; 32]>> = None;
        while cursor < salts.len() && salts[cursor].0 == blk {
            let digest = salts[cursor].1;
            if let Some(ref mut v) = overflow {
                v.push(digest);
            } else if count < stack.len() {
                stack[count] = digest;
                count += 1;
            } else {
                let mut v = Vec::with_capacity(stack.len() + 4);
                v.extend_from_slice(&stack);
                v.push(digest);
                overflow = Some(v);
            }
            cursor += 1;
        }
        let start = blk * ps;
        let slice = &token_ids[start..start + ps];
        let h = if let Some(ref v) = overflow {
            hash_one_block(parent, slice, v)
        } else {
            hash_one_block(parent, slice, &stack[..count])
        };
        hashes.push(h);
        parent = Some(h);
    }
    hashes
}

/// Compute chained `BlockHash`es for all full pages of `page_size` tokens,
/// salted with any multimodal image content digests (`mm_block_hashes`).
pub fn compute_block_hashes(
    token_ids: &[u32],
    page_size: u32,
    mm_block_hashes: &[[u8; 32]],
) -> Vec<BlockHash> {
    let ps = page_size.max(1) as usize;
    let num_full_blocks = token_ids.len() / ps;
    let mut hashes = Vec::with_capacity(num_full_blocks);
    let mut parent: Option<BlockHash> = None;
    for blk in 0..num_full_blocks {
        let start = blk * ps;
        let slice = &token_ids[start..start + ps];
        // Inject multimodal image hashes on the root block so all descendant blocks inherit the salt.
        let h = compute_next_block_hash(parent, slice, mm_block_hashes);
        hashes.push(h);
        parent = Some(h);
    }
    hashes
}

/// Role of a node inside `RadixPrefixCache` for multi-agent fork protection and Pool 3 recycling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrefixNodeRole {
    /// Linearly extended unpinned parent node; recycled before `Endpoint` / `Periodic` nodes.
    Superseded,
    /// Active branch tip, fork junction, or shared endpoint.
    #[default]
    Endpoint,
    /// Periodic checkpoint anchor protected by the 12.5% reserve quota when Pool 3 cap >= 64.
    Periodic,
}

#[derive(Debug, Clone)]
pub struct RadixNode {
    pub hash: BlockHash,
    pub parent: Option<BlockHash>,
    pub children: Vec<BlockHash>,
    pub block_id: Option<i32>,
    /// Changes on GPU page replacement, independently of LRU touches.
    pub page_generation: u64,
    pub in_cpu_offload: bool,
    pub ref_count: u32,
    pub checkpoint_slot: Option<i32>,
    /// Pool 1A SWA-2048 L1 GPU checkpoint slot (`0..pool1a_swa_ckpt_slots`) bound on Muse nodes.
    pub swa_ckpt_slot: Option<u32>,
    /// Optional L2 Host RAM slab slot handle when a Muse SWA checkpoint is spilled to Host RAM.
    pub swa_l2_host_slot: Option<usize>,
    pub depth: u32,
    pub recompute_cost: f64,
    pub access_count: u64,
    pub last_access_tick: u64,
    pub last_access_secs: f64,
    pub gds_priority: f64,
    /// Multi-agent checkpoint/fork role (`Superseded`, `Endpoint`, `Periodic`).
    pub role: PrefixNodeRole,
    /// `true` once 2+ distinct children branch from this node OR concurrent pin hits occur.
    pub is_fork: bool,
    /// Number of state anchors (GPU Pool 3 L1 checkpoint + pinned L2/external state anchors).
    pub state_count: u32,
    /// Conversation turn epoch used by `session_soft_protect_turns`.
    pub turn_epoch: u64,
    /// Cumulative concurrent-pin / fork hit counter used in `1.0 + (hits as f64).ln()` weighting.
    pub fork_hits: u64,
    gpu_child_count: u32,
    leaf_protected: bool,
}

#[derive(Debug, Clone, Copy)]
struct OrderedGdsPriority(f64);

impl PartialEq for OrderedGdsPriority {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for OrderedGdsPriority {}

impl PartialOrd for OrderedGdsPriority {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedGdsPriority {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let a = if self.0 == 0.0 { 0.0 } else { self.0 };
        let b = if other.0 == 0.0 { 0.0 } else { other.0 };
        a.total_cmp(&b)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct EvictLeafKey {
    /// `0` = idle/expired leaf (evicted first), `1` = active suffix leaf within `leaf_idle_seconds` (evicted last).
    tier: u8,
    /// `0` = orphan (`state_count == 0`, evicted FIRST under Orphan-First!), `1` = anchored.
    anchored: u8,
    /// `0` = `Superseded` (recycled first), `1` = `Endpoint` / `Periodic`.
    role_rank: u8,
    gds_priority: OrderedGdsPriority,
    last_access_tick: u64,
    hash: BlockHash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LeafExpiryKey {
    last_access_secs: OrderedGdsPriority,
    hash: BlockHash,
}

#[inline]
fn role_evict_rank(role: PrefixNodeRole) -> u8 {
    match role {
        PrefixNodeRole::Superseded => 0,
        PrefixNodeRole::Endpoint | PrefixNodeRole::Periodic => 1,
    }
}

#[inline]
fn is_node_evictable_leaf(node: &RadixNode) -> bool {
    node.block_id.is_some() && node.ref_count == 0 && node.gpu_child_count == 0
}

#[inline]
fn is_timestamp_protected(
    leaf_idle_seconds: Option<f64>,
    last_access_secs: f64,
    now_secs: f64,
) -> bool {
    match leaf_idle_seconds {
        Some(idle) if idle > 0.0 => (now_secs - last_access_secs) < idle,
        _ => false,
    }
}

#[inline]
fn make_evict_leaf_key(node: &RadixNode) -> EvictLeafKey {
    EvictLeafKey {
        tier: u8::from(node.leaf_protected),
        anchored: u8::from(node.state_count > 0),
        role_rank: role_evict_rank(node.role),
        gds_priority: OrderedGdsPriority(node.gds_priority),
        last_access_tick: node.last_access_tick,
        hash: node.hash,
    }
}

#[inline]
fn make_leaf_expiry_key(node: &RadixNode) -> LeafExpiryKey {
    LeafExpiryKey {
        last_access_secs: OrderedGdsPriority(node.last_access_secs),
        hash: node.hash,
    }
}

#[inline]
fn remove_leaf_from_sets(
    evictable_leaves: &mut BTreeSet<EvictLeafKey>,
    protected_leaf_expiries: &mut BTreeSet<LeafExpiryKey>,
    node: &RadixNode,
) {
    evictable_leaves.remove(&make_evict_leaf_key(node));
    if node.leaf_protected {
        protected_leaf_expiries.remove(&make_leaf_expiry_key(node));
    }
}

#[inline]
fn insert_leaf_into_sets(
    evictable_leaves: &mut BTreeSet<EvictLeafKey>,
    protected_leaf_expiries: &mut BTreeSet<LeafExpiryKey>,
    node: &mut RadixNode,
    leaf_idle_seconds: Option<f64>,
    now_secs: f64,
) {
    node.leaf_protected =
        is_timestamp_protected(leaf_idle_seconds, node.last_access_secs, now_secs);
    evictable_leaves.insert(make_evict_leaf_key(node));
    if node.leaf_protected {
        protected_leaf_expiries.insert(make_leaf_expiry_key(node));
    }
}

#[derive(Debug, Clone, Default)]
pub struct PrefixMatch {
    pub gpu_block_ids: Vec<i32>,
    pub gpu_hashes: Vec<BlockHash>,
    pub cpu_offload_hashes: Vec<BlockHash>,
    pub matched_gpu_blocks: usize,
    pub matched_cpu_blocks: usize,
    /// Deepest `(block_index, checkpoint_slot)` bound along the matched prefix.
    pub best_checkpoint: Option<(usize, i32)>,
    /// Block hash corresponding to `best_checkpoint`.
    pub best_checkpoint_hash: Option<BlockHash>,
    /// Deepest `(block_index, swa_ckpt_slot)` bound along the matched prefix (Muse Pool 1A).
    pub best_swa_checkpoint: Option<(usize, u32)>,
    /// Block hash corresponding to `best_swa_checkpoint`.
    pub best_swa_checkpoint_hash: Option<BlockHash>,
}

#[derive(Debug, Clone)]
pub struct EvictedBlock {
    pub hash: BlockHash,
    pub block_id: i32,
    pub checkpoint_slot: Option<i32>,
    pub swa_ckpt_slot: Option<u32>,
    pub recompute_cost: f64,
    pub gds_priority: f64,
    pub depth: u32,
    pub was_protected_leaf: bool,
}

#[derive(Debug, Clone, Default)]
pub struct DFlashWindowMatch {
    pub window_start_block: usize,
    pub window_blocks: usize,
    pub hit_blocks: usize,
    pub matched_hashes: Vec<BlockHash>,
    pub gpu_block_ids: Vec<i32>,
    pub cpu_offload_hashes: Vec<BlockHash>,
    pub checkpoint_block_index: Option<usize>,
    pub checkpoint_hash: Option<BlockHash>,
    pub checkpoint_slot: Option<i32>,
}

/// Unified Radix Prefix Tree with GDS cost-aware + Leaf-Last + `leaf_idle_seconds` GPU eviction.
#[derive(Debug)]
pub struct RadixPrefixCache {
    nodes: AHashMap<BlockHash, RadixNode>,
    evictable_leaves: BTreeSet<EvictLeafKey>,
    protected_leaf_expiries: BTreeSet<LeafExpiryKey>,
    tick: u64,
    gds_clock: f64,
    epoch: Instant,
    manual_now_secs: Option<f64>,
    leaf_idle_seconds: Option<f64>,
    cost_model: PrefillCostModel,
    leaf_demotions: u64,
    gpu_resident_count: usize,
    evictable_gpu_count: usize,
    cpu_offloaded_count: usize,
}

impl Default for RadixPrefixCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixCache {
    pub fn new() -> Self {
        Self::with_leaf_idle_seconds(Some(DEFAULT_LEAF_IDLE_SECONDS))
    }

    pub fn with_leaf_idle_seconds(leaf_idle_seconds: Option<f64>) -> Self {
        let sanitized = leaf_idle_seconds.filter(|v| v.is_finite() && *v >= 0.0);
        Self {
            nodes: AHashMap::new(),
            evictable_leaves: BTreeSet::new(),
            protected_leaf_expiries: BTreeSet::new(),
            tick: 0,
            gds_clock: 0.0,
            epoch: Instant::now(),
            manual_now_secs: None,
            leaf_idle_seconds: sanitized,
            cost_model: PrefillCostModel::default(),
            leaf_demotions: 0,
            gpu_resident_count: 0,
            evictable_gpu_count: 0,
            cpu_offloaded_count: 0,
        }
    }

    pub fn leaf_idle_seconds(&self) -> Option<f64> {
        self.leaf_idle_seconds
    }

    /// Update `leaf_idle_seconds` and re-tier currently evictable leaves cleanly.
    pub fn set_leaf_idle_seconds(&mut self, leaf_idle_seconds: Option<f64>) {
        self.leaf_idle_seconds = leaf_idle_seconds.filter(|v| v.is_finite() && *v >= 0.0);
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let leaf_hashes: Vec<BlockHash> = self.evictable_leaves.iter().map(|k| k.hash).collect();
        self.evictable_leaves.clear();
        self.protected_leaf_expiries.clear();
        for h in leaf_hashes {
            if let Some(node) = self.nodes.get_mut(&h) {
                if is_node_evictable_leaf(node) {
                    insert_leaf_into_sets(
                        &mut self.evictable_leaves,
                        &mut self.protected_leaf_expiries,
                        node,
                        idle,
                        now_secs,
                    );
                } else {
                    node.leaf_protected = false;
                }
            }
        }
    }

    pub fn cost_model(&self) -> PrefillCostModel {
        self.cost_model
    }

    pub fn set_cost_model(&mut self, model: PrefillCostModel) {
        self.cost_model = model;
    }

    /// Compute scaled GDS recompute cost for block `block_index` of `page_size` tokens.
    pub fn compute_block_recompute_cost(&self, block_index: usize, page_size: usize) -> f64 {
        let start = block_index * page_size;
        let end = start + page_size;
        // Normalize against single-block base cost so GDS priority stays well-scaled (>= 1.0).
        let base = self.cost_model.seconds(0, page_size).max(1e-9);
        (self.cost_model.seconds(start, end) / base).max(0.1)
    }

    /// Current monotonic clock in seconds (uses deterministic manual clock when set in tests).
    #[inline]
    pub fn now_secs(&self) -> f64 {
        self.manual_now_secs
            .unwrap_or_else(|| self.epoch.elapsed().as_secs_f64())
    }

    /// Override monotonic clock to a deterministic timestamp (for testing `leaf_idle_seconds`).
    pub fn set_manual_clock_secs(&mut self, secs: f64) {
        self.manual_now_secs = Some(secs);
    }

    /// Advance the deterministic manual clock by `delta_secs` (initializing from current time if unset).
    pub fn advance_manual_clock_secs(&mut self, delta_secs: f64) {
        let cur = self.now_secs();
        self.manual_now_secs = Some(cur + delta_secs);
    }

    pub fn leaf_demotions(&self) -> u64 {
        self.leaf_demotions
    }

    /// Returns `true` iff `hash` is currently an active suffix leaf protected by `leaf_idle_seconds`.
    pub fn is_protected_leaf(&self, hash: BlockHash) -> bool {
        let now_secs = self.now_secs();
        self.nodes.get(&hash).is_some_and(|n| {
            is_node_evictable_leaf(n)
                && is_timestamp_protected(self.leaf_idle_seconds, n.last_access_secs, now_secs)
        })
    }

    fn demote_idle_leaves(&mut self, now_secs: f64) {
        let Some(idle_secs) = self.leaf_idle_seconds else {
            return;
        };
        if idle_secs <= 0.0 {
            return;
        }
        let cutoff = now_secs - idle_secs;
        while let Some(&first) = self.protected_leaf_expiries.first() {
            if first.last_access_secs.0 > cutoff {
                break;
            }
            self.protected_leaf_expiries.pop_first();
            if let Some(node) = self.nodes.get_mut(&first.hash) {
                if !is_node_evictable_leaf(node) || !node.leaf_protected {
                    continue;
                }
                self.evictable_leaves.remove(&make_evict_leaf_key(node));
                node.leaf_protected = false;
                self.evictable_leaves.insert(make_evict_leaf_key(node));
                self.leaf_demotions += 1;
            }
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn gpu_resident_count(&self) -> usize {
        self.gpu_resident_count
    }

    /// Count of GPU-resident blocks currently unpinned (`ref_count == 0`) and eligible for eviction.
    #[inline]
    pub fn evictable_gpu_block_count(&self) -> usize {
        self.evictable_gpu_count
    }

    pub fn cpu_offloaded_count(&self) -> usize {
        self.cpu_offloaded_count
    }

    pub fn gds_clock(&self) -> f64 {
        self.gds_clock
    }

    pub fn get(&self, hash: BlockHash) -> Option<&RadixNode> {
        self.nodes.get(&hash)
    }

    /// Insert or update a GPU-resident block in the Radix trie and touch its GDS priority.
    pub fn insert_or_touch(
        &mut self,
        parent: Option<BlockHash>,
        hash: BlockHash,
        block_id: i32,
        recompute_cost: f64,
        checkpoint_slot: Option<i32>,
    ) {
        self.tick += 1;
        let now = self.tick;
        let now_secs = self.now_secs();
        let clock = self.gds_clock;
        let idle = self.leaf_idle_seconds;

        let safe_parent = parent.filter(|&p| p != hash);
        let parent_depth = safe_parent
            .and_then(|p| self.nodes.get(&p).map(|n| n.depth))
            .unwrap_or(0);
        let depth = parent_depth + 1;

        let (was_gpu_resident, attached_parent) = if let Some(node) = self.nodes.get_mut(&hash) {
            let was_leaf = is_node_evictable_leaf(node);
            if was_leaf {
                remove_leaf_from_sets(
                    &mut self.evictable_leaves,
                    &mut self.protected_leaf_expiries,
                    node,
                );
            }
            let was_gpu = node.block_id.is_some();

            if node.block_id != Some(block_id) {
                node.page_generation = now;
            }
            node.block_id = Some(block_id);
            if node.parent.is_none() {
                node.parent = safe_parent;
            }
            let effective_parent = node.parent;
            if let Some(ckpt) = checkpoint_slot {
                let had_ckpt = node.checkpoint_slot.is_some();
                node.checkpoint_slot = Some(ckpt);
                if !had_ckpt {
                    node.state_count = node.state_count.saturating_add(1);
                }
            }
            node.recompute_cost = node.recompute_cost.max(recompute_cost.max(0.1));
            node.access_count += 1;
            node.last_access_tick = now;
            node.last_access_secs = now_secs;
            let hits = node.access_count.max(node.fork_hits).max(1);
            node.gds_priority = compute_gds_priority(
                clock,
                node.recompute_cost,
                hits,
                node.checkpoint_slot.is_some() || node.swa_ckpt_slot.is_some(),
                node.is_fork,
            );

            if !was_gpu {
                self.gpu_resident_count += 1;
                if node.ref_count == 0 {
                    self.evictable_gpu_count += 1;
                }
            }
            if is_node_evictable_leaf(node) {
                insert_leaf_into_sets(
                    &mut self.evictable_leaves,
                    &mut self.protected_leaf_expiries,
                    node,
                    idle,
                    now_secs,
                );
            } else {
                node.leaf_protected = false;
            }
            (was_gpu, effective_parent)
        } else {
            let cost = recompute_cost.max(0.1);
            let prio = compute_gds_priority(clock, cost, 1, checkpoint_slot.is_some(), false);
            let mut new_node = RadixNode {
                hash,
                parent: safe_parent,
                children: Vec::new(),
                block_id: Some(block_id),
                page_generation: now,
                in_cpu_offload: false,
                ref_count: 0,
                checkpoint_slot,
                swa_ckpt_slot: None,
                swa_l2_host_slot: None,
                depth,
                recompute_cost: cost,
                access_count: 1,
                last_access_tick: now,
                last_access_secs: now_secs,
                gds_priority: prio,
                role: PrefixNodeRole::Endpoint,
                is_fork: false,
                state_count: u32::from(checkpoint_slot.is_some()),
                turn_epoch: 0,
                fork_hits: 0,
                gpu_child_count: 0,
                leaf_protected: false,
            };
            insert_leaf_into_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                &mut new_node,
                idle,
                now_secs,
            );
            self.nodes.insert(hash, new_node);
            self.gpu_resident_count += 1;
            self.evictable_gpu_count += 1;
            (false, safe_parent)
        };

        if let Some(parent_hash) = attached_parent {
            if let Some(p_node) = self.nodes.get_mut(&parent_hash) {
                let added_child = if !p_node.children.contains(&hash) {
                    p_node.children.push(hash);
                    true
                } else {
                    false
                };
                if added_child || !was_gpu_resident {
                    if is_node_evictable_leaf(p_node) {
                        remove_leaf_from_sets(
                            &mut self.evictable_leaves,
                            &mut self.protected_leaf_expiries,
                            p_node,
                        );
                        p_node.leaf_protected = false;
                    }
                    p_node.gpu_child_count = p_node.gpu_child_count.saturating_add(1);
                }
                if added_child {
                    let distinct_children = p_node.children.len();
                    if distinct_children == 1 {
                        // First linear extension: demote unpinned non-fork, non-Periodic parent to Superseded.
                        if p_node.ref_count == 0
                            && !p_node.is_fork
                            && p_node.role != PrefixNodeRole::Periodic
                        {
                            p_node.role = PrefixNodeRole::Superseded;
                        }
                    } else if distinct_children >= 2 {
                        // 2nd+ distinct child: promote shared junction to `is_fork = true, Endpoint`
                        // with logarithmic fork weighting `1.0 + (hits as f64).ln()`.
                        p_node.is_fork = true;
                        p_node.role = PrefixNodeRole::Endpoint;
                        let hits = p_node.access_count.max(p_node.fork_hits).max(1);
                        p_node.gds_priority = compute_gds_priority(
                            clock,
                            p_node.recompute_cost,
                            hits,
                            p_node.checkpoint_slot.is_some() || p_node.swa_ckpt_slot.is_some(),
                            true,
                        );
                    }
                }
            }
        }
    }

    /// Update the `PrefixNodeRole` of `hash` while keeping `evictable_leaves` synchronized.
    pub fn set_node_role(&mut self, hash: BlockHash, role: PrefixNodeRole) -> bool {
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let Some(node) = self.nodes.get_mut(&hash) else {
            return false;
        };
        let was_leaf = is_node_evictable_leaf(node);
        if was_leaf {
            remove_leaf_from_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
            );
        }
        node.role = role;
        if was_leaf {
            insert_leaf_into_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
                idle,
                now_secs,
            );
        }
        true
    }

    /// Mark `hash` as a `Periodic` anchor checkpoint.
    pub fn mark_node_periodic(&mut self, hash: BlockHash) -> bool {
        self.set_node_role(hash, PrefixNodeRole::Periodic)
    }

    /// Query the `PrefixNodeRole` of `hash`.
    pub fn node_role(&self, hash: BlockHash) -> Option<PrefixNodeRole> {
        self.nodes.get(&hash).map(|n| n.role)
    }

    /// Returns `true` iff `hash` is currently promoted as a fork junction.
    pub fn is_fork_node(&self, hash: BlockHash) -> bool {
        self.nodes.get(&hash).is_some_and(|n| n.is_fork)
    }

    /// Update `turn_epoch` on `hash` for `session_soft_protect_turns` tracking.
    pub fn set_node_turn_epoch(&mut self, hash: BlockHash, turn_epoch: u64) -> bool {
        let Some(node) = self.nodes.get_mut(&hash) else {
            return false;
        };
        node.turn_epoch = turn_epoch;
        true
    }

    /// Set the explicit `state_count` (Orphan-First anchor count) on `hash`.
    pub fn set_state_count(&mut self, hash: BlockHash, state_count: u32) -> bool {
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let Some(node) = self.nodes.get_mut(&hash) else {
            return false;
        };
        let was_leaf = is_node_evictable_leaf(node);
        if was_leaf {
            remove_leaf_from_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
            );
        }
        node.state_count = state_count;
        if was_leaf {
            insert_leaf_into_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
                idle,
                now_secs,
            );
        }
        true
    }

    /// Increment `state_count` (e.g. when a state anchor is persisted to L2).
    pub fn increment_state_count(&mut self, hash: BlockHash) -> Option<u32> {
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let node = self.nodes.get_mut(&hash)?;
        let was_leaf = is_node_evictable_leaf(node);
        if was_leaf {
            remove_leaf_from_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
            );
        }
        node.state_count = node.state_count.saturating_add(1);
        let updated = node.state_count;
        if was_leaf {
            insert_leaf_into_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
                idle,
                now_secs,
            );
        }
        Some(updated)
    }

    /// Decrement `state_count` (e.g. when an unmirrored cold L2 entry is evicted).
    pub fn decrement_state_count(&mut self, hash: BlockHash) -> Option<u32> {
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let node = self.nodes.get_mut(&hash)?;
        let was_leaf = is_node_evictable_leaf(node);
        if was_leaf {
            remove_leaf_from_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
            );
        }
        node.state_count = node.state_count.saturating_sub(1);
        let updated = node.state_count;
        if was_leaf {
            insert_leaf_into_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
                idle,
                now_secs,
            );
        }
        Some(updated)
    }

    /// Atomically bind a GDN/PLE mid-prefill checkpoint slot to an existing prefix node.
    pub fn bind_checkpoint(&mut self, hash: BlockHash, checkpoint_slot: i32) -> bool {
        let clock = self.gds_clock;
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        if let Some(node) = self.nodes.get_mut(&hash) {
            let was_leaf = is_node_evictable_leaf(node);
            if was_leaf {
                remove_leaf_from_sets(
                    &mut self.evictable_leaves,
                    &mut self.protected_leaf_expiries,
                    node,
                );
            }
            let had_ckpt = node.checkpoint_slot.is_some();
            node.checkpoint_slot = Some(checkpoint_slot);
            if !had_ckpt {
                node.state_count = node.state_count.saturating_add(1);
            }
            let hits = node.access_count.max(node.fork_hits).max(1);
            node.gds_priority = compute_gds_priority(
                clock,
                node.recompute_cost,
                hits,
                true,
                node.is_fork,
            );
            if was_leaf {
                insert_leaf_into_sets(
                    &mut self.evictable_leaves,
                    &mut self.protected_leaf_expiries,
                    node,
                    idle,
                    now_secs,
                );
            }
            true
        } else {
            false
        }
    }

    /// Detach a Pool 3 checkpoint slot from an existing prefix node (recomputing GDS priority).
    pub fn clear_checkpoint(&mut self, hash: BlockHash) -> Option<i32> {
        let clock = self.gds_clock;
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let node = self.nodes.get_mut(&hash)?;
        let prev = node.checkpoint_slot.take()?;
        let was_leaf = is_node_evictable_leaf(node);
        if was_leaf {
            remove_leaf_from_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
            );
        }
        node.state_count = node.state_count.saturating_sub(1);
        let hits = node.access_count.max(node.fork_hits).max(1);
        node.gds_priority = compute_gds_priority(
            clock,
            node.recompute_cost,
            hits,
            node.swa_ckpt_slot.is_some(),
            node.is_fork,
        );
        if was_leaf {
            insert_leaf_into_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
                idle,
                now_secs,
            );
        }
        Some(prev)
    }

    /// Atomically bind a Muse Pool 1A SWA-2048 GPU checkpoint slot to an existing prefix node.
    pub fn bind_swa_checkpoint(&mut self, hash: BlockHash, swa_ckpt_slot: u32) -> bool {
        let clock = self.gds_clock;
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        if let Some(node) = self.nodes.get_mut(&hash) {
            let was_leaf = is_node_evictable_leaf(node);
            if was_leaf {
                remove_leaf_from_sets(
                    &mut self.evictable_leaves,
                    &mut self.protected_leaf_expiries,
                    node,
                );
            }
            let had_swa = node.swa_ckpt_slot.is_some();
            node.swa_ckpt_slot = Some(swa_ckpt_slot);
            if !had_swa {
                node.state_count = node.state_count.saturating_add(1);
            }
            let hits = node.access_count.max(node.fork_hits).max(1);
            node.gds_priority = compute_gds_priority(
                clock,
                node.recompute_cost,
                hits,
                true,
                node.is_fork,
            );
            if was_leaf {
                insert_leaf_into_sets(
                    &mut self.evictable_leaves,
                    &mut self.protected_leaf_expiries,
                    node,
                    idle,
                    now_secs,
                );
            }
            true
        } else {
            false
        }
    }

    /// Register restored L2 Host / L3 V5 SSD / Peer P2P prefix blocks back into `RadixPrefixCache`
    /// (fixing the L3-restore Radix bypass bug so subsequent turns hit L1 GPU directly!).
    ///
    /// Returns the atomic `page_generation` token assigned to each restored block (matching
    /// `block_hashes[i] -> gpu_block_ids[i]`), optionally marking `in_cpu_offload` (`L1HotMirrored`)
    /// and binding a restored `checkpoint_slot` on the final block.
    pub fn inject_restored_blocks(
        &mut self,
        block_hashes: &[BlockHash],
        gpu_block_ids: &[i32],
        page_size: usize,
        mark_in_cpu_offload: bool,
        final_checkpoint_slot: Option<i32>,
    ) -> Vec<u64> {
        let count = block_hashes.len().min(gpu_block_ids.len());
        let mut generations = Vec::with_capacity(count);
        let mut parent: Option<BlockHash> = None;
        for i in 0..count {
            let h = block_hashes[i];
            let bid = gpu_block_ids[i];
            let cost = self.compute_block_recompute_cost(i, page_size.max(1));
            let ckpt = if i + 1 == count {
                final_checkpoint_slot
            } else {
                None
            };
            self.insert_or_touch(parent, h, bid, cost, ckpt);
            if mark_in_cpu_offload {
                self.mark_cpu_offloaded(h, true);
            }
            let gen = self.nodes.get(&h).map_or(0, |n| n.page_generation);
            generations.push(gen);
            parent = Some(h);
        }
        generations
    }

    /// Atomic generation check (PR #54/#57): returns `true` iff every `(hash, expected_block_id,
    /// expected_generation)` tuple is still resident in GPU L1 with the exact matching generation.
    pub fn verify_block_generations(&self, checks: &[(BlockHash, i32, u64)]) -> bool {
        checks.iter().all(|&(h, bid, gen)| {
            self.nodes.get(&h).is_some_and(|n| {
                n.block_id == Some(bid) && (gen == 0 || n.page_generation == gen)
            })
        })
    }

    /// Detach a Muse Pool 1A SWA-2048 GPU checkpoint slot from an existing prefix node.
    pub fn clear_swa_checkpoint(&mut self, hash: BlockHash) -> Option<u32> {
        let clock = self.gds_clock;
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let node = self.nodes.get_mut(&hash)?;
        let prev = node.swa_ckpt_slot.take()?;
        let was_leaf = is_node_evictable_leaf(node);
        if was_leaf {
            remove_leaf_from_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
            );
        }
        node.state_count = node.state_count.saturating_sub(1);
        let hits = node.access_count.max(node.fork_hits).max(1);
        node.gds_priority = compute_gds_priority(
            clock,
            node.recompute_cost,
            hits,
            node.checkpoint_slot.is_some(),
            node.is_fork,
        );
        if was_leaf {
            insert_leaf_into_sets(
                &mut self.evictable_leaves,
                &mut self.protected_leaf_expiries,
                node,
                idle,
                now_secs,
            );
        }
        Some(prev)
    }

    /// Record or clear the L2 Host RAM slab slot handle for a Muse Pool 1A SWA checkpoint.
    pub fn set_swa_l2_host_slot(&mut self, hash: BlockHash, l2_slot: Option<usize>) -> bool {
        let Some(node) = self.nodes.get_mut(&hash) else {
            return false;
        };
        node.swa_l2_host_slot = l2_slot;
        true
    }

    /// Select the lowest-priority unpinned Muse Pool 1A SWA checkpointed node among `candidates`
    /// using the shared GDS + Leaf-Last + `leaf_idle_seconds` eviction order.
    pub fn select_swa_checkpoint_eviction_victim<I>(
        &mut self,
        candidates: I,
    ) -> Option<(BlockHash, u32)>
    where
        I: IntoIterator<Item = BlockHash>,
    {
        let now_secs = self.now_secs();
        self.demote_idle_leaves(now_secs);
        let idle = self.leaf_idle_seconds;
        let mut best: Option<((u8, u8, OrderedGdsPriority, u64, BlockHash), u32)> = None;
        for h in candidates {
            let Some(node) = self.nodes.get(&h) else {
                continue;
            };
            let Some(slot) = node.swa_ckpt_slot else {
                continue;
            };
            if node.ref_count > 0 {
                continue;
            }
            let is_leaf = node.gpu_child_count == 0;
            let protected = is_leaf && is_timestamp_protected(idle, node.last_access_secs, now_secs);
            let protect_bucket = if node.role == PrefixNodeRole::Superseded {
                0
            } else if node.is_fork {
                2
            } else {
                1
            };
            let rank = (
                u8::from(protected),
                protect_bucket,
                OrderedGdsPriority(node.gds_priority),
                node.last_access_tick,
                h,
            );
            if best.map_or(true, |(b_rank, _)| rank < b_rank) {
                best = Some((rank, slot));
            }
        }
        best.map(|(k, slot)| (k.4, slot))
    }

    /// Select the lowest-priority unpinned checkpointed node among `candidates` using the exact
    /// shared GDS + Leaf-Last + `leaf_idle_seconds` eviction order.
    pub fn select_checkpoint_eviction_victim<I>(
        &mut self,
        candidates: I,
    ) -> Option<(BlockHash, i32)>
    where
        I: IntoIterator<Item = BlockHash>,
    {
        self.select_checkpoint_eviction_victim_with_policy(candidates, 0, None)
    }

    /// Policy-aware checkpoint eviction selector honoring:
    /// - `periodic_quota`: protects `Periodic` checkpoints once their count is `<= periodic_quota`
    ///   (12.5% floor when Pool 3 capacity >= 64)
    /// - `soft_protect_min_turn`: softly protects latest turn(s) hot in L1 when L2 tier is enabled
    /// - `Superseded` nodes recycled first, fork junctions weighted by `1.0 + (hits as f64).ln()`
    pub fn select_checkpoint_eviction_victim_with_policy<I>(
        &mut self,
        candidates: I,
        periodic_quota: usize,
        soft_protect_min_turn: Option<u64>,
    ) -> Option<(BlockHash, i32)>
    where
        I: IntoIterator<Item = BlockHash>,
    {
        let now_secs = self.now_secs();
        self.demote_idle_leaves(now_secs);
        let idle = self.leaf_idle_seconds;

        let cand_list: Vec<BlockHash> = candidates.into_iter().collect();
        let periodic_count = if periodic_quota > 0 {
            cand_list
                .iter()
                .filter(|&&h| {
                    self.nodes
                        .get(&h)
                        .is_some_and(|n| n.role == PrefixNodeRole::Periodic)
                })
                .count()
        } else {
            0
        };
        let preserve_periodic = periodic_quota > 0 && periodic_count <= periodic_quota;

        let mut best: Option<((u8, u8, u8, OrderedGdsPriority, u64, BlockHash), i32)> = None;
        for h in cand_list {
            let Some(node) = self.nodes.get(&h) else {
                continue;
            };
            let Some(slot) = node.checkpoint_slot else {
                continue;
            };
            if node.ref_count > 0 {
                continue;
            }
            let is_leaf = node.gpu_child_count == 0;
            let protected = is_leaf && is_timestamp_protected(idle, node.last_access_secs, now_secs);
            let periodic_reserve = u8::from(preserve_periodic && node.role == PrefixNodeRole::Periodic);
            let protect_bucket = if node.role == PrefixNodeRole::Superseded {
                0
            } else if node.is_fork
                || soft_protect_min_turn.is_some_and(|min_t| node.turn_epoch >= min_t)
            {
                2
            } else {
                1
            };
            let rank = (
                periodic_reserve,
                u8::from(protected),
                protect_bucket,
                OrderedGdsPriority(node.gds_priority),
                node.last_access_tick,
                h,
            );
            if best.map_or(true, |(b_rank, _)| rank < b_rank) {
                best = Some((rank, slot));
            }
        }
        best.map(|(k, slot)| (k.5, slot))
    }

    /// Match the longest contiguous GPU prefix plus any immediately following CPU-offloaded suffix.
    pub fn match_prefix(&mut self, block_hashes: &[BlockHash]) -> PrefixMatch {
        self.tick += 1;
        let now = self.tick;
        let now_secs = self.now_secs();
        let clock = self.gds_clock;
        let idle = self.leaf_idle_seconds;

        let mut out = PrefixMatch::default();
        let mut gpu_chain_open = true;

        for (idx, &h) in block_hashes.iter().enumerate() {
            let Some(node) = self.nodes.get_mut(&h) else {
                break;
            };
            if gpu_chain_open {
                if let Some(bid) = node.block_id {
                    let was_leaf = is_node_evictable_leaf(node);
                    if was_leaf {
                        remove_leaf_from_sets(
                            &mut self.evictable_leaves,
                            &mut self.protected_leaf_expiries,
                            node,
                        );
                    }
                    node.access_count += 1;
                    node.last_access_tick = now;
                    node.last_access_secs = now_secs;
                    let hits = node.access_count.max(node.fork_hits).max(1);
                    node.gds_priority = compute_gds_priority(
                        clock,
                        node.recompute_cost,
                        hits,
                        node.checkpoint_slot.is_some() || node.swa_ckpt_slot.is_some(),
                        node.is_fork,
                    );
                    if was_leaf {
                        insert_leaf_into_sets(
                            &mut self.evictable_leaves,
                            &mut self.protected_leaf_expiries,
                            node,
                            idle,
                            now_secs,
                        );
                    }
                    out.gpu_block_ids.push(bid);
                    out.gpu_hashes.push(h);
                    out.matched_gpu_blocks += 1;
                    if let Some(ckpt) = node.checkpoint_slot {
                        out.best_checkpoint = Some((idx, ckpt));
                        out.best_checkpoint_hash = Some(h);
                    }
                    if let Some(swa_ckpt) = node.swa_ckpt_slot {
                        out.best_swa_checkpoint = Some((idx, swa_ckpt));
                        out.best_swa_checkpoint_hash = Some(h);
                    }
                    continue;
                }
                gpu_chain_open = false;
            }

            if node.in_cpu_offload {
                let was_leaf = is_node_evictable_leaf(node);
                if was_leaf {
                    remove_leaf_from_sets(
                        &mut self.evictable_leaves,
                        &mut self.protected_leaf_expiries,
                        node,
                    );
                }
                node.access_count += 1;
                node.last_access_tick = now;
                node.last_access_secs = now_secs;
                let hits = node.access_count.max(node.fork_hits).max(1);
                node.gds_priority = compute_gds_priority(
                    clock,
                    node.recompute_cost,
                    hits,
                    node.checkpoint_slot.is_some() || node.swa_ckpt_slot.is_some(),
                    node.is_fork,
                );
                if was_leaf {
                    insert_leaf_into_sets(
                        &mut self.evictable_leaves,
                        &mut self.protected_leaf_expiries,
                        node,
                        idle,
                        now_secs,
                    );
                }
                out.cpu_offload_hashes.push(h);
                out.matched_cpu_blocks += 1;
                if let Some(ckpt) = node.checkpoint_slot {
                    out.best_checkpoint = Some((idx, ckpt));
                    out.best_checkpoint_hash = Some(h);
                }
                if let Some(swa_ckpt) = node.swa_ckpt_slot {
                    out.best_swa_checkpoint = Some((idx, swa_ckpt));
                    out.best_swa_checkpoint_hash = Some(h);
                }
            } else {
                break;
            }
        }
        out
    }

    /// Pin a sequence's prefix chain so active blocks cannot be evicted from GPU.
    /// Concurrent pin hits (`ref_count >= 1`) promote the shared junction to
    /// `is_fork = true, Endpoint` with logarithmic fork weighting `1.0 + (hits as f64).ln()`.
    pub fn pin_chain(&mut self, hashes: &[BlockHash]) {
        let clock = self.gds_clock;
        for &h in hashes {
            if let Some(node) = self.nodes.get_mut(&h) {
                if node.ref_count == 0 && node.block_id.is_some() {
                    self.evictable_gpu_count = self.evictable_gpu_count.saturating_sub(1);
                    if node.gpu_child_count == 0 {
                        remove_leaf_from_sets(
                            &mut self.evictable_leaves,
                            &mut self.protected_leaf_expiries,
                            node,
                        );
                        node.leaf_protected = false;
                    }
                }
                let was_pinned = node.ref_count >= 1;
                node.ref_count = node.ref_count.saturating_add(1);
                if was_pinned {
                    node.is_fork = true;
                    node.role = PrefixNodeRole::Endpoint;
                    node.fork_hits = node.fork_hits.saturating_add(1).max(node.ref_count as u64);
                    let hits = node.access_count.max(node.fork_hits).max(1);
                    node.gds_priority = compute_gds_priority(
                        clock,
                        node.recompute_cost,
                        hits,
                        node.checkpoint_slot.is_some() || node.swa_ckpt_slot.is_some(),
                        true,
                    );
                }
            }
        }
    }

    /// Unpin a sequence's prefix chain when finished or preempted.
    pub fn unpin_chain(&mut self, hashes: &[BlockHash]) {
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        for &h in hashes {
            if let Some(node) = self.nodes.get_mut(&h) {
                let was_pinned = node.ref_count > 0;
                node.ref_count = node.ref_count.saturating_sub(1);
                if was_pinned && node.ref_count == 0 && node.block_id.is_some() {
                    node.last_access_secs = now_secs;
                    self.evictable_gpu_count += 1;
                    if node.gpu_child_count == 0 {
                        insert_leaf_into_sets(
                            &mut self.evictable_leaves,
                            &mut self.protected_leaf_expiries,
                            node,
                            idle,
                            now_secs,
                        );
                    }
                }
            }
        }
    }

    /// Mark whether `hash` currently has a copy in `CpuKvOffloadStore`.
    pub fn mark_cpu_offloaded(&mut self, hash: BlockHash, present: bool) {
        if let Some(node) = self.nodes.get_mut(&hash) {
            if node.in_cpu_offload != present {
                node.in_cpu_offload = present;
                if present {
                    self.cpu_offloaded_count += 1;
                } else {
                    self.cpu_offloaded_count = self.cpu_offloaded_count.saturating_sub(1);
                }
            }
        }
        if !present {
            self.prune_if_dead(hash);
        }
    }

    /// Detach a specific GPU block (e.g. during preemption offload) without destroying the trie node.
    pub fn detach_gpu_block(&mut self, hash: BlockHash) -> Option<i32> {
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        let (bid, parent) = {
            let node = self.nodes.get_mut(&hash)?;
            if is_node_evictable_leaf(node) {
                remove_leaf_from_sets(
                    &mut self.evictable_leaves,
                    &mut self.protected_leaf_expiries,
                    node,
                );
                node.leaf_protected = false;
            }
            let bid = node.block_id.take()?;
            if node.ref_count == 0 {
                self.evictable_gpu_count = self.evictable_gpu_count.saturating_sub(1);
            }
            (bid, node.parent)
        };
        self.gpu_resident_count = self.gpu_resident_count.saturating_sub(1);
        if let Some(p_hash) = parent {
            if let Some(p_node) = self.nodes.get_mut(&p_hash) {
                p_node.gpu_child_count = p_node.gpu_child_count.saturating_sub(1);
                if is_node_evictable_leaf(p_node) {
                    insert_leaf_into_sets(
                        &mut self.evictable_leaves,
                        &mut self.protected_leaf_expiries,
                        p_node,
                        idle,
                        now_secs,
                    );
                }
            }
        }
        Some(bid)
    }

    /// Returns `true` iff `hash` is currently an unpinned GPU-resident leaf
    /// (zero active pins AND zero GPU-resident children).
    #[inline]
    pub fn is_evictable_gpu_leaf(&self, hash: BlockHash) -> bool {
        self.nodes.get(&hash).is_some_and(is_node_evictable_leaf)
    }

    /// GDS Cost-Aware + Leaf-Last + `leaf_idle_seconds` eviction (PR #16) in O(log N):
    /// 1. Preserves shared interior prefix nodes (`gpu_child_count > 0` never evicted before children).
    /// 2. Demotes leaves idle >= `leaf_idle_seconds` to Tier 0; evicts all Tier-0 idle leaves before
    ///    touching any Tier-1 active protected suffix leaf.
    /// 3. Within the active tier, chooses the leaf with the lowest GDS priority `H(node)`.
    pub fn evict_one_gpu_block(&mut self) -> Option<EvictedBlock> {
        let now_secs = self.now_secs();
        let idle = self.leaf_idle_seconds;
        self.demote_idle_leaves(now_secs);

        let key = self.evictable_leaves.pop_first()?;
        let (
            block_id,
            checkpoint_slot,
            swa_ckpt_slot,
            recompute_cost,
            gds_priority,
            depth,
            parent,
        ) = {
            let node = self.nodes.get_mut(&key.hash)?;
            if node.leaf_protected {
                self.protected_leaf_expiries
                    .remove(&make_leaf_expiry_key(node));
                node.leaf_protected = false;
            }
            let block_id = node.block_id.take()?;
            let checkpoint_slot = node.checkpoint_slot.take();
            if checkpoint_slot.is_some() {
                node.state_count = node.state_count.saturating_sub(1);
            }
            let swa_ckpt_slot = node.swa_ckpt_slot.take();
            if swa_ckpt_slot.is_some() {
                node.state_count = node.state_count.saturating_sub(1);
            }
            (
                block_id,
                checkpoint_slot,
                swa_ckpt_slot,
                node.recompute_cost,
                node.gds_priority,
                node.depth,
                node.parent,
            )
        };

        self.gpu_resident_count = self.gpu_resident_count.saturating_sub(1);
        self.evictable_gpu_count = self.evictable_gpu_count.saturating_sub(1);
        if gds_priority > self.gds_clock {
            self.gds_clock = gds_priority;
        }

        if let Some(p_hash) = parent {
            if let Some(p_node) = self.nodes.get_mut(&p_hash) {
                p_node.gpu_child_count = p_node.gpu_child_count.saturating_sub(1);
                if is_node_evictable_leaf(p_node) {
                    insert_leaf_into_sets(
                        &mut self.evictable_leaves,
                        &mut self.protected_leaf_expiries,
                        p_node,
                        idle,
                        now_secs,
                    );
                }
            }
        }

        Some(EvictedBlock {
            hash: key.hash,
            block_id,
            checkpoint_slot,
            swa_ckpt_slot,
            recompute_cost,
            gds_priority,
            depth,
            was_protected_leaf: key.tier == 1,
        })
    }

    /// Evict and prune all currently unpinned GPU-resident blocks in exact GDS Leaf-Last order
    /// in O(N log N) time, shrinking `nodes` if emptied after a large burst.
    pub fn evict_all_unpinned_gpu_blocks(&mut self) -> Vec<EvictedBlock> {
        let mut evicted = Vec::with_capacity(self.evictable_gpu_count);
        while let Some(item) = self.evict_one_gpu_block() {
            self.prune_if_dead(item.hash);
            evicted.push(item);
        }
        if self.nodes.is_empty() && self.nodes.capacity() > 1024 {
            self.nodes.shrink_to_fit();
        }
        evicted
    }

    /// Prune a node (and any newly dead ancestors iteratively) if it holds neither a GPU block,
    /// nor CPU offload, nor any L1/L2 state anchor (`state_count == 0`), nor children.
    pub fn prune_if_dead(&mut self, mut hash: BlockHash) {
        loop {
            let can_prune = self.nodes.get(&hash).is_some_and(|n| {
                n.block_id.is_none()
                    && !n.in_cpu_offload
                    && n.state_count == 0
                    && n.children.is_empty()
                    && n.ref_count == 0
            });
            if !can_prune {
                break;
            }
            let Some(removed) = self.nodes.remove(&hash) else {
                break;
            };
            let Some(p) = removed.parent else {
                break;
            };
            if let Some(parent_node) = self.nodes.get_mut(&p) {
                if let Some(pos) = parent_node.children.iter().position(|&c| c == hash) {
                    parent_node.children.swap_remove(pos);
                }
            }
            hash = p;
        }
    }

    /// DFlash2 / DSpark sliding-window prefix lookup matching v0.1.8 `_dflash_window_lookup`:
    /// blocks before `first_required_block` are unbacked nulls and skipped; scans forward
    /// contiguously from `first_required_block` across GPU-resident blocks and any immediately
    /// following CPU-offloaded suffix until the first miss.
    pub fn dflash_window_lookup_from(
        &self,
        block_hashes: &[BlockHash],
        start_block_idx: usize,
        first_required_block: usize,
    ) -> DFlashWindowMatch {
        if block_hashes.is_empty() {
            return DFlashWindowMatch::default();
        }
        let rel_start = first_required_block.saturating_sub(start_block_idx);
        if rel_start >= block_hashes.len() {
            return DFlashWindowMatch {
                window_start_block: start_block_idx + block_hashes.len(),
                window_blocks: 0,
                hit_blocks: 0,
                matched_hashes: Vec::new(),
                gpu_block_ids: Vec::new(),
                cpu_offload_hashes: Vec::new(),
                checkpoint_block_index: None,
                checkpoint_hash: None,
                checkpoint_slot: None,
            };
        }
        let slice = &block_hashes[rel_start..];
        let mut matched_hashes = Vec::new();
        let mut gpu_block_ids = Vec::new();
        let mut cpu_offload_hashes = Vec::new();
        let mut checkpoint_block_index = None;
        let mut checkpoint_hash = None;
        let mut checkpoint_slot = None;
        let mut gpu_chain_open = true;

        for (offset, &h) in slice.iter().enumerate() {
            let Some(node) = self.nodes.get(&h) else {
                break;
            };
            let abs_idx = start_block_idx + rel_start + offset;
            if gpu_chain_open {
                if let Some(bid) = node.block_id {
                    matched_hashes.push(h);
                    gpu_block_ids.push(bid);
                    if let Some(ckpt) = node.checkpoint_slot {
                        checkpoint_block_index = Some(abs_idx);
                        checkpoint_hash = Some(h);
                        checkpoint_slot = Some(ckpt);
                    }
                    continue;
                }
                gpu_chain_open = false;
            }
            if node.in_cpu_offload {
                matched_hashes.push(h);
                cpu_offload_hashes.push(h);
                if let Some(ckpt) = node.checkpoint_slot {
                    checkpoint_block_index = Some(abs_idx);
                    checkpoint_hash = Some(h);
                    checkpoint_slot = Some(ckpt);
                }
            } else {
                break;
            }
        }
        DFlashWindowMatch {
            window_start_block: start_block_idx + rel_start,
            window_blocks: slice.len(),
            hit_blocks: matched_hashes.len(),
            matched_hashes,
            gpu_block_ids,
            cpu_offload_hashes,
            checkpoint_block_index,
            checkpoint_hash,
            checkpoint_slot,
        }
    }

    /// DFlash2 / DSpark sliding-window prefix lookup over the trailing `window_blocks` blocks.
    pub fn dflash_window_lookup(
        &self,
        block_hashes: &[BlockHash],
        window_blocks: usize,
    ) -> DFlashWindowMatch {
        if block_hashes.is_empty() || window_blocks == 0 {
            return DFlashWindowMatch::default();
        }
        let first_required = block_hashes.len().saturating_sub(window_blocks);
        self.dflash_window_lookup_from(block_hashes, 0, first_required)
    }
}

#[inline]
fn compute_gds_priority(
    gds_clock: f64,
    recompute_cost: f64,
    access_count: u64,
    has_checkpoint: bool,
    is_fork: bool,
) -> f64 {
    let ckpt_bonus = if has_checkpoint { 1.5 } else { 1.0 };
    let freq_bonus = 1.0 + (access_count as f64).ln_1p();
    let fork_bonus = if is_fork {
        1.0 + (access_count.max(1) as f64).ln()
    } else {
        1.0
    };
    gds_clock + recompute_cost * ckpt_bonus * freq_bonus * fork_bonus
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn assert_radix_invariants(cache: &RadixPrefixCache) {
        let mut gpu_count = 0usize;
        let mut evictable_count = 0usize;
        let mut expected_leaves = BTreeSet::new();
        let mut expected_expiries = BTreeSet::new();

        for (&hash, node) in &cache.nodes {
            assert_eq!(node.hash, hash);
            let actual_gpu_children = node
                .children
                .iter()
                .filter(|ch| cache.nodes.get(ch).and_then(|c| c.block_id).is_some())
                .count() as u32;
            assert_eq!(
                node.gpu_child_count, actual_gpu_children,
                "gpu_child_count mismatch at node {hash}"
            );
            assert!(
                node.state_count
                    >= u32::from(node.checkpoint_slot.is_some())
                        + u32::from(node.swa_ckpt_slot.is_some()),
                "state_count below checkpoint anchor at node {hash}"
            );
            if node.block_id.is_some() {
                gpu_count += 1;
                if node.ref_count == 0 {
                    evictable_count += 1;
                    if actual_gpu_children == 0 {
                        expected_leaves.insert(make_evict_leaf_key(node));
                        if node.leaf_protected {
                            expected_expiries.insert(make_leaf_expiry_key(node));
                        }
                    } else {
                        assert!(!node.leaf_protected, "interior node {hash} must not be leaf_protected");
                    }
                } else {
                    assert!(!node.leaf_protected, "pinned node {hash} must not be leaf_protected");
                }
            } else {
                assert!(!node.leaf_protected, "detached node {hash} must not be leaf_protected");
            }
        }

        assert_eq!(cache.gpu_resident_count, gpu_count);
        assert_eq!(cache.evictable_gpu_count, evictable_count);
        assert_eq!(cache.evictable_leaves, expected_leaves);
        assert_eq!(cache.protected_leaf_expiries, expected_expiries);
    }

    fn brute_force_next_victim(cache: &RadixPrefixCache) -> Option<BlockHash> {
        let mut best: Option<EvictLeafKey> = None;

        for (&hash, node) in &cache.nodes {
            if node.block_id.is_none() || node.ref_count > 0 {
                continue;
            }
            let has_gpu_child = node
                .children
                .iter()
                .any(|ch| cache.nodes.get(ch).and_then(|c| c.block_id).is_some());
            if has_gpu_child {
                continue;
            }
            let key = make_evict_leaf_key(node);
            if best.map_or(true, |b| key < b) {
                best = Some(key);
            }
            let _ = hash;
        }
        best.map(|k| k.hash)
    }

    #[test]
    fn chain_10000_eviction_matches_leaf_last_and_is_fast() {
        const N: usize = 10_000;
        let mut cache = RadixPrefixCache::new();
        let mut hashes = Vec::with_capacity(N);
        let mut parent = None;
        for i in 0..N {
            let h = (i as u64) + 1;
            cache.insert_or_touch(parent, h, i as i32, (i + 1) as f64, None);
            hashes.push(h);
            parent = Some(h);
        }

        assert_radix_invariants(&cache);
        assert_eq!(cache.evictable_gpu_block_count(), N);
        assert_eq!(cache.evictable_leaves.len(), 1);

        let start = Instant::now();
        let evicted = cache.evict_all_unpinned_gpu_blocks();
        let elapsed = start.elapsed();

        assert_eq!(evicted.len(), N);
        for (k, item) in evicted.iter().enumerate() {
            let expected_idx = N - 1 - k;
            assert_eq!(item.hash, hashes[expected_idx]);
            assert_eq!(item.block_id, expected_idx as i32);
        }
        assert_eq!(cache.node_count(), 0);
        assert_eq!(cache.gpu_resident_count(), 0);
        assert_eq!(cache.evictable_gpu_block_count(), 0);
        assert_radix_invariants(&cache);
        assert!(
            elapsed < Duration::from_millis(50),
            "10,000-node Leaf-Last eviction took {elapsed:?} (expected < 50 ms)"
        );
    }

    #[test]
    fn mixed_branching_trie_maintains_leaf_set_and_gds_order_invariants() {
        let mut cache = RadixPrefixCache::new();
        // Root 1 -> Interior 2 -> {Branch 3 -> Leaf 5, Branch 4 -> Leaf 6}, Root 1 -> Leaf 7.
        // Also Root 10 -> Leaf 11 (equal cost/priority tie-breaking test).
        cache.insert_or_touch(None, 1, 0, 1.0, None);
        cache.insert_or_touch(Some(1), 2, 1, 2.0, None);
        cache.insert_or_touch(Some(2), 3, 2, 3.0, None);
        cache.insert_or_touch(Some(3), 5, 3, 1.5, None);
        cache.insert_or_touch(Some(2), 4, 4, 3.0, None);
        cache.insert_or_touch(Some(4), 6, 5, 8.0, None);
        cache.insert_or_touch(Some(1), 7, 6, 1.5, None);
        cache.insert_or_touch(None, 10, 7, 1.5, None);
        cache.insert_or_touch(Some(10), 11, 8, 1.5, None);
        assert_radix_invariants(&cache);
        assert_eq!(cache.evictable_gpu_block_count(), 9);
        assert_eq!(cache.evictable_leaves.len(), 4);

        // Mutate priority/tick of existing leaf and interior nodes.
        cache.insert_or_touch(Some(3), 5, 3, 4.0, None);
        assert_radix_invariants(&cache);
        assert!(cache.bind_checkpoint(7, 2));
        assert_radix_invariants(&cache);
        let m = cache.match_prefix(&[1, 2, 4, 6]);
        assert_eq!(m.matched_gpu_blocks, 4);
        assert_radix_invariants(&cache);

        // Pin chain [1, 2, 3, 5] twice to verify ref_count transitions (0->1->2->1->0).
        cache.pin_chain(&[1, 2, 3, 5]);
        cache.pin_chain(&[1, 2, 3, 5]);
        assert_eq!(cache.evictable_gpu_block_count(), 5);
        assert_radix_invariants(&cache);

        // Detach leaf 11 (CPU offload path) -> parent 10 becomes an evictable leaf!
        assert_eq!(cache.detach_gpu_block(11), Some(8));
        cache.mark_cpu_offloaded(11, true);
        assert!(cache.is_evictable_gpu_leaf(10));
        assert_eq!(cache.evictable_gpu_block_count(), 4);
        assert_radix_invariants(&cache);

        // Re-insert detached node 11 without passing parent -> parent 10 loses leaf status!
        cache.insert_or_touch(None, 11, 8, 1.5, None);
        assert!(!cache.is_evictable_gpu_leaf(10));
        assert_eq!(cache.evictable_gpu_block_count(), 5);
        assert_radix_invariants(&cache);

        // Evict all currently unpinned blocks and compare every step against brute-force scan.
        while let Some(expected) = brute_force_next_victim(&cache) {
            let evicted = cache.evict_one_gpu_block().unwrap();
            assert_eq!(evicted.hash, expected);
            cache.prune_if_dead(evicted.hash);
            assert_radix_invariants(&cache);
        }
        assert!(cache.evict_one_gpu_block().is_none());
        assert_eq!(cache.gpu_resident_count(), 4);
        assert_eq!(cache.evictable_gpu_block_count(), 0);

        // Clearing CPU offload flag on detached-and-evicted leaf 11 prunes both 11 and ancestor 10.
        cache.mark_cpu_offloaded(11, false);
        assert!(cache.get(11).is_none());
        assert!(cache.get(10).is_none());
        assert_eq!(cache.cpu_offloaded_count(), 0);
        assert_radix_invariants(&cache);

        // First unpin leaves nodes pinned at ref_count == 1.
        cache.unpin_chain(&[1, 2, 3, 5]);
        assert_eq!(cache.evictable_gpu_block_count(), 0);
        assert_radix_invariants(&cache);

        // Second unpin releases all 4 blocks; verify brute-force order matches to empty.
        cache.unpin_chain(&[1, 2, 3, 5]);
        assert_eq!(cache.evictable_gpu_block_count(), 4);
        assert_radix_invariants(&cache);
        while let Some(expected) = brute_force_next_victim(&cache) {
            let evicted = cache.evict_one_gpu_block().unwrap();
            assert_eq!(evicted.hash, expected);
            cache.mark_cpu_offloaded(evicted.hash, false);
            assert_radix_invariants(&cache);
        }
        assert_eq!(cache.node_count(), 0);
        assert_eq!(cache.gpu_resident_count(), 0);
        assert_eq!(cache.evictable_gpu_block_count(), 0);
        assert_eq!(cache.cpu_offloaded_count(), 0);
    }

    #[test]
    fn evict_all_preserves_pinned_chain_and_ancestors() {
        let mut cache = RadixPrefixCache::new();
        cache.insert_or_touch(None, 1, 0, 1.0, None);
        cache.insert_or_touch(Some(1), 2, 1, 1.0, None);
        cache.insert_or_touch(Some(2), 3, 2, 1.0, None);
        cache.insert_or_touch(Some(2), 4, 3, 1.0, None);
        cache.pin_chain(&[1, 2, 3]);
        assert_radix_invariants(&cache);

        let evicted = cache.evict_all_unpinned_gpu_blocks();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].hash, 4);
        assert_eq!(cache.gpu_resident_count(), 3);
        assert_eq!(cache.evictable_gpu_block_count(), 0);
        assert_eq!(cache.node_count(), 3);
        assert_radix_invariants(&cache);
    }

    #[test]
    fn match_prefix_updates_evictable_leaf_key_for_cpu_offloaded_gpu_leaf() {
        let mut cache = RadixPrefixCache::new();
        // Ancestor 1 detached (CPU-only); descendant 2 is both CPU-offloaded and an unpinned GPU leaf.
        cache.insert_or_touch(None, 1, 0, 1.0, None);
        cache.insert_or_touch(Some(1), 2, 1, 1.0, None);
        cache.mark_cpu_offloaded(1, true);
        cache.mark_cpu_offloaded(2, true);
        assert_eq!(cache.detach_gpu_block(1), Some(0));
        assert_radix_invariants(&cache);
        assert!(cache.is_evictable_gpu_leaf(2));

        // Traversing node 2 via the `in_cpu_offload` branch mutates `last_access_tick` and must
        // refresh its key in `evictable_leaves`.
        let m = cache.match_prefix(&[1, 2]);
        assert_eq!(m.matched_gpu_blocks, 0);
        assert_eq!(m.matched_cpu_blocks, 2);
        assert_eq!(m.cpu_offload_hashes, vec![1, 2]);
        assert_radix_invariants(&cache);

        // Pinning node 2 must remove its refreshed key so no stale ghost key can evict it.
        cache.pin_chain(&[2]);
        assert_eq!(cache.evictable_gpu_block_count(), 0);
        assert_radix_invariants(&cache);
        assert!(cache.evict_all_unpinned_gpu_blocks().is_empty());
        assert_eq!(cache.gpu_resident_count(), 1);
        assert_radix_invariants(&cache);

        // Unpinning restores evictability and allows evicting GPU block 2 cleanly.
        cache.unpin_chain(&[2]);
        assert_eq!(cache.evictable_gpu_block_count(), 1);
        assert_radix_invariants(&cache);
        let evicted = cache.evict_all_unpinned_gpu_blocks();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].hash, 2);
        assert_eq!(cache.gpu_resident_count(), 0);
        assert_eq!(cache.evictable_gpu_block_count(), 0);
        assert_eq!(cache.cpu_offloaded_count(), 2);
        assert_radix_invariants(&cache);
    }

    #[test]
    fn leaf_idle_seconds_protects_active_suffix_leaf_and_evicts_expired_branch_first() {
        let mut cache = RadixPrefixCache::with_leaf_idle_seconds(Some(60.0));
        cache.set_manual_clock_secs(0.0);

        // Stale branch at t=0: Root(1) -> StaleMid(2) -> StaleLeaf(3, very high cost=100 + ckpt 0).
        cache.insert_or_touch(None, 1, 0, 1.0, None);
        cache.insert_or_touch(Some(1), 2, 1, 50.0, None);
        cache.insert_or_touch(Some(2), 3, 2, 100.0, Some(0));

        // Active branch at t=50: Root(1) -> ActiveLeaf(4, cheap cost=1.0 + ckpt 1).
        cache.set_manual_clock_secs(50.0);
        cache.insert_or_touch(Some(1), 4, 3, 1.0, Some(1));
        assert_radix_invariants(&cache);

        // At t=55: both leaves are within 60s window (active protected).
        cache.set_manual_clock_secs(55.0);
        assert!(cache.is_protected_leaf(3));
        assert!(cache.is_protected_leaf(4));

        // Advance to t=70: StaleLeaf(3) is idle 70s >= 60s (Tier 0), ActiveLeaf(4) is idle 20s < 60s (Tier 1).
        cache.set_manual_clock_secs(70.0);
        assert!(!cache.is_protected_leaf(3));
        assert!(cache.is_protected_leaf(4));

        // Checkpoint eviction selector MUST also pick expired StaleLeaf(3) over active ActiveLeaf(4).
        let ckpt_victim = cache.select_checkpoint_eviction_victim([3u64, 4u64]);
        assert_eq!(ckpt_victim, Some((3, 0)));

        // Eviction 1: StaleLeaf(3) MUST evict BEFORE cheap ActiveLeaf(4)!
        let ev1 = cache.evict_one_gpu_block().unwrap();
        assert_eq!(ev1.hash, 3);
        assert!(!ev1.was_protected_leaf);
        assert!(cache.leaf_demotions() >= 1);
        assert_radix_invariants(&cache);

        // Eviction 2: StaleMid(2) became a leaf with last_access_secs=0 (idle 70s >= 60s -> Tier 0),
        // so it ALSO evicts before protected ActiveLeaf(4)!
        let ev2 = cache.evict_one_gpu_block().unwrap();
        assert_eq!(ev2.hash, 2);
        assert!(!ev2.was_protected_leaf);
        assert_radix_invariants(&cache);

        // Eviction 3: Now only Tier-1 ActiveLeaf(4) remains -> evicts cleanly as protected fallback.
        let ev3 = cache.evict_one_gpu_block().unwrap();
        assert_eq!(ev3.hash, 4);
        assert!(ev3.was_protected_leaf);
        assert_radix_invariants(&cache);

        // Eviction 4: Finally Root(1).
        let ev4 = cache.evict_one_gpu_block().unwrap();
        assert_eq!(ev4.hash, 1);
        assert_radix_invariants(&cache);
    }

    #[test]
    fn dflash_window_lookup_from_skips_unbacked_prefix_and_stops_at_first_miss() {
        let mut cache = RadixPrefixCache::new();
        // Blocks 0, 1 are NOT cached (unbacked prefix outside DFlash window).
        // Blocks 2, 3 are GPU-resident (block 3 has ckpt 5); block 4 is CPU-offloaded; block 5 missing; block 6 GPU.
        let hashes = [10u64, 11, 12, 13, 14, 15, 16];
        cache.insert_or_touch(None, hashes[2], 20, 1.0, None);
        cache.insert_or_touch(Some(hashes[2]), hashes[3], 21, 2.0, Some(5));
        cache.insert_or_touch(Some(hashes[3]), hashes[4], 22, 3.0, None);
        cache.detach_gpu_block(hashes[4]);
        cache.mark_cpu_offloaded(hashes[4], true);
        cache.insert_or_touch(None, hashes[6], 23, 1.0, None);

        let win = cache.dflash_window_lookup_from(&hashes, 0, 2);
        assert_eq!(win.window_start_block, 2);
        assert_eq!(win.window_blocks, 5);
        assert_eq!(win.hit_blocks, 3); // contiguous blocks 2, 3 (GPU) + 4 (CPU); stops at miss block 5!
        assert_eq!(win.gpu_block_ids, vec![20, 21]);
        assert_eq!(win.cpu_offload_hashes, vec![hashes[4]]);
        assert_eq!(win.checkpoint_block_index, Some(3));
        assert_eq!(win.checkpoint_hash, Some(hashes[3]));
        assert_eq!(win.checkpoint_slot, Some(5));
    }

    #[test]
    fn multi_agent_fork_promotion_superseded_demotion_and_orphan_first() {
        let mut cache = RadixPrefixCache::with_leaf_idle_seconds(None);
        // Linear chain: 1 -> 2 -> 3 (unpinned parents 1 and 2 become Superseded on first extension).
        cache.insert_or_touch(None, 1, 0, 1.0, Some(0));
        cache.insert_or_touch(Some(1), 2, 1, 1.0, Some(1));
        assert_eq!(cache.node_role(1), Some(PrefixNodeRole::Superseded));
        cache.insert_or_touch(Some(2), 3, 2, 1.0, Some(2));
        assert_eq!(cache.node_role(2), Some(PrefixNodeRole::Superseded));
        assert_eq!(cache.node_role(3), Some(PrefixNodeRole::Endpoint));

        // Second distinct child at node 2 promotes 2 to `is_fork = true, Endpoint` with ln(hits) weight!
        let prio_before_fork = cache.get(2).unwrap().gds_priority;
        cache.insert_or_touch(Some(2), 4, 3, 1.0, Some(3));
        assert!(cache.is_fork_node(2));
        assert_eq!(cache.node_role(2), Some(PrefixNodeRole::Endpoint));
        // Concurrent pin hit on node 1 promotes it to fork too and boosts gds_priority!
        let p1_before = cache.get(1).unwrap().gds_priority;
        cache.pin_chain(&[1]);
        cache.pin_chain(&[1]);
        assert!(cache.is_fork_node(1));
        assert_eq!(cache.node_role(1), Some(PrefixNodeRole::Endpoint));
        assert!(cache.get(1).unwrap().gds_priority > p1_before);
        cache.unpin_chain(&[1]);
        cache.unpin_chain(&[1]);
        assert!(cache.get(2).unwrap().gds_priority >= prio_before_fork);

        // Orphan-First: expensive orphan leaf 5 (`state_count == 0`) MUST evict BEFORE cheap
        // anchored leaves 3 & 4 (`state_count == 1`).
        cache.insert_or_touch(Some(2), 5, 4, 999.0, None);
        assert_eq!(cache.get(5).unwrap().state_count, 0);
        let ev_orphan = cache.evict_one_gpu_block().unwrap();
        assert_eq!(ev_orphan.hash, 5);
        assert_radix_invariants(&cache);

        // Periodic reserve quota protects Periodic checkpoint when total periodic <= quota.
        cache.mark_node_periodic(3);
        let victim = cache.select_checkpoint_eviction_victim_with_policy([3u64, 4u64], 1, None);
        assert_eq!(victim, Some((4, 3)));
    }

    #[test]
    fn position_aware_mm_block_salts_preserve_earlier_text_prefix_blocks() {
        let tokens: Vec<u32> = (1..=64).collect(); // 4 blocks @ page_size=16
        let text_only = compute_block_hashes(&tokens, 16, &[]);

        // Image inserted starting at token 34 -> block 2 (tokens 32..48).
        let digest_a = [0xAAu8; 32];
        let digest_b = [0xBBu8; 32];
        let salts_a = build_mm_block_salts(&[34, 35, 36], &[3], &[digest_a], 16);
        let salts_b = build_mm_block_salts(&[34, 35, 36], &[3], &[digest_b], 16);
        assert_eq!(salts_a, vec![(2, digest_a)]);

        let hashes_a = compute_block_hashes_with_mm_salts(&tokens, 16, &salts_a);
        let hashes_b = compute_block_hashes_with_mm_salts(&tokens, 16, &salts_b);
        assert_eq!(hashes_a.len(), 4);

        // Blocks 0 & 1 MUST remain identical to pure text prefix (zero Block 0 cache poisoning!).
        assert_eq!(hashes_a[0], text_only[0]);
        assert_eq!(hashes_a[1], text_only[1]);
        assert_eq!(hashes_b[0], text_only[0]);
        assert_eq!(hashes_b[1], text_only[1]);

        // Block 2 (image block) and Block 3 (chained descendant) MUST differ by image digest.
        assert_ne!(hashes_a[2], text_only[2]);
        assert_ne!(hashes_a[2], hashes_b[2]);
        assert_ne!(hashes_a[3], hashes_b[3]);

        // Incremental `compute_next_block_hash_at` matches batch hashing bit-for-bit,
        // including >4 digests on the same block (overflow path) and unsorted salts.
        let many_salts = vec![
            (2, [5u8; 32]),
            (1, [1u8; 32]),
            (1, [2u8; 32]),
            (1, [3u8; 32]),
            (1, [4u8; 32]),
            (1, [6u8; 32]),
        ];
        let batch_many = compute_block_hashes_with_mm_salts(&tokens, 16, &many_salts);
        let mut parent = None;
        for blk in 0..4 {
            let h = compute_next_block_hash_at(
                parent,
                blk,
                &tokens[blk * 16..(blk + 1) * 16],
                &many_salts,
            );
            assert_eq!(h, batch_many[blk]);
            parent = Some(h);
        }

        // Unaligned legacy metadata falls back to block 0 salts matching `compute_block_hashes`.
        let fallback_salts = build_mm_block_salts(&[], &[], &[digest_a], 16);
        assert_eq!(fallback_salts, vec![(0, digest_a)]);
        assert_eq!(
            compute_block_hashes_with_mm_salts(&tokens, 16, &fallback_salts),
            compute_block_hashes(&tokens, 16, &[digest_a])
        );
    }

    #[test]
    fn page_generation_tracks_gpu_page_replacement_independently_of_lru_touches() {
        let mut cache = RadixPrefixCache::with_leaf_idle_seconds(None);
        let h1: BlockHash = 0x1001;
        let h2: BlockHash = 0x1002;

        // New GPU node initializes `page_generation == last_access_tick` (> 0).
        cache.insert_or_touch(None, h1, 10, 1.0, None);
        let g1_initial = cache.get(h1).unwrap().page_generation;
        let t1_initial = cache.get(h1).unwrap().last_access_tick;
        assert!(g1_initial > 0);
        assert_eq!(g1_initial, t1_initial);

        // Touching the same GPU block_id updates LRU tick & access_count, NOT page_generation.
        cache.insert_or_touch(None, h1, 10, 1.0, None);
        let node = cache.get(h1).unwrap();
        assert_eq!(node.page_generation, g1_initial);
        assert!(node.last_access_tick > t1_initial);
        assert_eq!(node.access_count, 2);

        // match_prefix / pin_chain / unpin_chain LRU touches MUST NOT change page_generation.
        let _ = cache.match_prefix(&[h1]);
        cache.pin_chain(&[h1]);
        cache.unpin_chain(&[h1]);
        assert_eq!(cache.get(h1).unwrap().page_generation, g1_initial);

        // Replacing with a different GPU block_id MUST advance page_generation.
        cache.insert_or_touch(None, h1, 11, 1.0, None);
        let g1_replaced = cache.get(h1).unwrap().page_generation;
        assert!(g1_replaced > g1_initial);

        // Evicting to CPU-only (`block_id = None`) then re-inserting even the SAME block_id
        // MUST advance page_generation because the GPU page was replaced.
        cache.mark_cpu_offloaded(h1, true);
        let ev = cache.evict_one_gpu_block().unwrap();
        assert_eq!(ev.hash, h1);
        assert!(cache.get(h1).unwrap().block_id.is_none());
        cache.insert_or_touch(None, h1, 11, 1.0, None);
        let g1_reloaded = cache.get(h1).unwrap().page_generation;
        assert!(g1_reloaded > g1_replaced);

        // Distinct sibling gets its own newer generation.
        cache.insert_or_touch(Some(h1), h2, 12, 1.0, None);
        assert!(cache.get(h2).unwrap().page_generation > g1_reloaded);
        assert_radix_invariants(&cache);
    }
}
