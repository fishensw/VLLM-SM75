//! Architecture-agnostic `MmBlockExtraKey` v2 (overlapping multi-block multimodal prefix hashing
//! across Qwen4, Qwen3.8, and Muse-Glimmer) and canonical `KvIdentityFingerprint` (PR #48 +
//! beta11 Pool-2 isolation, explicitly excluding `dp` so DP1 <-> DP2 share L2 Host & L3 V5 SSD!).

use crate::disk_v5::sha256_hex;
use crate::radix::{compute_next_block_hash, BlockHash};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sm75_core::{KvCacheDType, ModelArch, Sm75Config, SpecMode};

/// Current canonical multimodal block hashing version (`2` = per-block overlapping extra keys).
pub const MEDIA_HASH_VERSION_V2: u32 = 2;

/// Modality discriminator folded into `MmBlockExtraKey` v2 digests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MediaKind {
    Image = 1,
    Video = 2,
    Audio = 3,
}

/// One multimodal item placed in a prompt's token stream (`[start_token .. start_token + token_len)`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MmMediaSpan {
    /// Content SHA-256 digest of the raw media payload (image pixels / video frames / audio).
    pub media_hash: [u8; 32],
    pub kind: MediaKind,
    /// First token position occupied by this media item inside `prompt_token_ids`.
    pub start_token: u32,
    /// Number of visual/audio placeholder tokens occupied by this media item.
    pub token_len: u32,
    /// Optional content digest of auxiliary encoder sidecars (e.g., Qwen4/Qwen3.8 DeepStack embeds).
    pub deepstack_digest: Option<[u8; 32]>,
}

/// Architecture-agnostic per-block overlapping multimodal descriptor (PR #54 core generalized to
/// Qwen4, Qwen3.8, and Muse-Glimmer).
///
/// Captures the exact overlap of a media item with logical block `block_idx`, guaranteeing:
/// 1. Pure-text blocks strictly BEFORE the first media span receive ZERO extra keys (late image
///    edits NEVER invalidate shared earlier text prefix blocks!).
/// 2. Every block overlapped by a multi-block image/video carries its exact `(media_hash, kind,
///    block_local_start, block_local_len, media_rel_offset, deepstack_digest)` slice so mid-image
///    splits or partial edits NEVER collide.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MmBlockExtraKey {
    pub block_idx: usize,
    pub media_hash: [u8; 32],
    pub kind: MediaKind,
    /// Start offset within this logical block (`0..page_size`).
    pub block_local_start: u16,
    /// Number of overlapping tokens within this logical block (`1..=page_size`).
    pub block_local_len: u16,
    /// Offset within the originating media item (`0..span.token_len`).
    pub media_rel_offset: u32,
    /// Optional DeepStack / visual sidecar digest.
    pub deepstack_digest: Option<[u8; 32]>,
}

impl MmBlockExtraKey {
    /// Compute deterministic 32-byte domain-separated digest for this overlapping block media slice.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"sm75:mm:v2:");
        h.update([self.kind as u8]);
        h.update((self.block_idx as u64).to_le_bytes());
        h.update(self.block_local_start.to_le_bytes());
        h.update(self.block_local_len.to_le_bytes());
        h.update(self.media_rel_offset.to_le_bytes());
        h.update(self.media_hash);
        if let Some(ref ds) = self.deepstack_digest {
            h.update([1u8]);
            h.update(ds);
        } else {
            h.update([0u8]);
        }
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        arr
    }
}

/// Expand ordered multimodal spans into per-block overlapping [`MmBlockExtraKey`] entries
/// sorted canonically by `(block_idx, block_local_start, media_rel_offset)`.
pub fn build_mm_block_extra_keys_v2(
    spans: &[MmMediaSpan],
    page_size: u32,
) -> Vec<MmBlockExtraKey> {
    if spans.is_empty() || page_size == 0 {
        return Vec::new();
    }
    let ps = page_size as u64;
    let mut out = Vec::new();
    for span in spans {
        if span.token_len == 0 {
            continue;
        }
        let span_start = span.start_token as u64;
        let span_end = span_start.saturating_add(span.token_len as u64);
        let first_blk = span_start / ps;
        let last_blk = (span_end - 1) / ps;
        for blk in first_blk..=last_blk {
            let blk_start = blk * ps;
            let blk_end = blk_start + ps;
            let ov_start = span_start.max(blk_start);
            let ov_end = span_end.min(blk_end);
            if ov_end <= ov_start {
                continue;
            }
            out.push(MmBlockExtraKey {
                block_idx: blk as usize,
                media_hash: span.media_hash,
                kind: span.kind,
                block_local_start: (ov_start - blk_start) as u16,
                block_local_len: (ov_end - ov_start) as u16,
                media_rel_offset: (ov_start - span_start) as u32,
                deepstack_digest: span.deepstack_digest,
            });
        }
    }
    out.sort_by_key(|k| (k.block_idx, k.block_local_start, k.media_rel_offset));
    out
}

/// Convenience converter from legacy `(vision_token_positions, tokens_per_image, mm_block_hashes)`
/// arrays into canonical [`MmMediaSpan`] entries.
pub fn spans_from_vision_positions(
    vision_token_positions: &[u32],
    tokens_per_image: &[u32],
    mm_block_hashes: &[[u8; 32]],
    kind: MediaKind,
) -> Vec<MmMediaSpan> {
    if mm_block_hashes.is_empty() {
        return Vec::new();
    }
    let total_img_tokens: usize = tokens_per_image.iter().map(|&n| n as usize).sum();
    let aligned = tokens_per_image.len() == mm_block_hashes.len()
        && tokens_per_image.iter().all(|&n| n > 0)
        && total_img_tokens == vision_token_positions.len();
    if !aligned {
        // Fallback: anchor unaligned legacy digests at token 0 with length 1 (matches v1 root salt).
        return mm_block_hashes
            .iter()
            .map(|&h| MmMediaSpan {
                media_hash: h,
                kind,
                start_token: 0,
                token_len: 1,
                deepstack_digest: None,
            })
            .collect();
    }
    let mut spans = Vec::with_capacity(mm_block_hashes.len());
    let mut cursor = 0usize;
    for (&count, &digest) in tokens_per_image.iter().zip(mm_block_hashes.iter()) {
        let start = vision_token_positions[cursor];
        let mut max_pos = start;
        for &p in &vision_token_positions[cursor..cursor + (count as usize)] {
            if p > max_pos {
                max_pos = p;
            }
        }
        let span_len = (max_pos.saturating_sub(start)).saturating_add(1).max(count);
        spans.push(MmMediaSpan {
            media_hash: digest,
            kind,
            start_token: start,
            token_len: span_len,
            deepstack_digest: None,
        });
        cursor += count as usize;
    }
    spans
}

/// Convert [`MmBlockExtraKey`] v2 entries into `(block_idx, [u8; 32])` salts directly consumable by
/// `radix::compute_block_hashes_with_mm_salts` and `radix::compute_next_block_hash_at`.
pub fn mm_extra_keys_to_block_salts(extra_keys: &[MmBlockExtraKey]) -> Vec<(usize, [u8; 32])> {
    extra_keys
        .iter()
        .map(|k| (k.block_idx, k.digest()))
        .collect()
}

/// Compute chained prefix block hashes using universal `MmBlockExtraKey` v2 overlapping media keys.
///
/// For pure-text prefixes (empty `spans` or blocks strictly preceding all media spans), hashes match
/// `radix::compute_block_hashes(tokens, page_size, &[])` bit-for-bit!
pub fn compute_block_hashes_v2(
    token_ids: &[u32],
    page_size: u32,
    spans: &[MmMediaSpan],
) -> Vec<BlockHash> {
    if page_size == 0 {
        return Vec::new();
    }
    if spans.is_empty() {
        let ps = page_size as usize;
        let full_blocks = token_ids.len() / ps;
        let mut hashes = Vec::with_capacity(full_blocks);
        let mut parent: Option<BlockHash> = None;
        for blk in 0..full_blocks {
            let h = compute_next_block_hash(parent, &token_ids[blk * ps..(blk + 1) * ps], &[]);
            hashes.push(h);
            parent = Some(h);
        }
        return hashes;
    }
    let extra_keys = build_mm_block_extra_keys_v2(spans, page_size);
    let salts = mm_extra_keys_to_block_salts(&extra_keys);
    crate::radix::compute_block_hashes_with_mm_salts(token_ids, page_size, &salts)
}

/// Canonical persistent & cross-DP KV cache identity fingerprint (PR #48 + beta11 Pool-2 isolation).
///
/// Explicitly **EXCLUDES `dp`** (`topology.dp`) so `DP=1` and `DP=2` islands share ONE unified
/// L2 Host RAM pool and ONE L3 V5 NVMe SSD prefix store without key fragmentation, while strictly
/// isolating different checkpoint revisions, precision modes, quantization sidecars, and Pool-2 layouts!
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvIdentityFingerprint {
    /// Content SHA-256 of checkpoint config/weight-index revision (prevents stale KV across fine-tunes).
    pub checkpoint_rev_sha256: String,
    pub arch: ModelArch,
    pub tp: u32,
    pub ep: u32,
    pub dcp: u32,
    pub kv_dtype: KvCacheDType,
    /// Pool-2 compressed-K layout tag (`"fp16"` | `"int8_soa132"` | `"none"`).
    pub pool2_dtype: String,
    pub dense_quant: String,
    pub lm_head_quant: String,
    pub prefill_ar_dtype: String,
    pub moe_prefill_accum: String,
    pub moe_top_k: u32,
    pub spec_mode: String,
    /// Draft checkpoint revision digest when speculative decoding sidecars are active (empty if Off).
    pub draft_rev_sha256: String,
    /// Muse SWA ring capacity (`2064` on Muse, `0` on Qwen4/Qwen3.8).
    pub swa_ring_cap: u32,
    /// Multimodal block hashing contract version (`MEDIA_HASH_VERSION_V2 == 2`).
    pub media_hash_version: u32,
}

impl KvIdentityFingerprint {
    /// Build a canonical [`KvIdentityFingerprint`] directly from [`Sm75Config`] plus explicit
    /// checkpoint/draft revision digests (never hashing `config.topology.dp`!).
    pub fn from_config(
        cfg: &Sm75Config,
        checkpoint_rev_sha256: impl Into<String>,
        draft_rev_sha256: impl Into<String>,
    ) -> Self {
        let pool2_dtype = if cfg.arch == ModelArch::Qwen4Moe35BA3B {
            cfg.effective_qsa_indexer_dtype().manifest_tag().to_string()
        } else {
            "none".to_string()
        };
        let spec_mode = match &cfg.spec_mode {
            SpecMode::Off => "off".to_string(),
            SpecMode::Mtp { num_spec_tokens } => format!("mtp:{num_spec_tokens}"),
            SpecMode::DFlash2 {
                num_spec_tokens,
                block_size,
                ..
            } => format!("dflash2:{num_spec_tokens}:{block_size}"),
            SpecMode::DSpark {
                num_spec_tokens, ..
            } => format!("dspark:{num_spec_tokens}"),
        };
        let swa_ring_cap = if cfg.arch == ModelArch::MuseGlimmer15_30B {
            sm75_core::MUSE_SWA_RING_CAP as u32
        } else {
            0
        };
        Self {
            checkpoint_rev_sha256: checkpoint_rev_sha256.into(),
            arch: cfg.arch,
            tp: cfg.topology.tp,
            ep: cfg.topology.ep,
            dcp: cfg.topology.dcp,
            kv_dtype: cfg.kv_dtype,
            pool2_dtype,
            dense_quant: format!("{:?}", cfg.dense_quant),
            lm_head_quant: format!("{:?}", cfg.lm_head_quant),
            prefill_ar_dtype: format!("{:?}", cfg.effective_prefill_ar_dtype()),
            moe_prefill_accum: format!("{:?}", cfg.effective_moe_prefill_accum()),
            moe_top_k: cfg.effective_moe_top_k(),
            spec_mode,
            draft_rev_sha256: draft_rev_sha256.into(),
            swa_ring_cap,
            media_hash_version: MEDIA_HASH_VERSION_V2,
        }
    }

    /// Canonical 64-hex SHA-256 identity string suitable for V5 SSD `identity` & manifests.
    pub fn to_sha256_hex(&self) -> String {
        let canonical = format!(
            "sm75:kv_id:v2|rev={}|arch={:?}|tp={}|ep={}|dcp={}|kv={:?}|p2={}|dq={}|lmq={}|ar={}|moe_acc={}|topk={}|spec={}|drev={}|swa={}|mmv={}",
            self.checkpoint_rev_sha256,
            self.arch,
            self.tp,
            self.ep,
            self.dcp,
            self.kv_dtype,
            self.pool2_dtype,
            self.dense_quant,
            self.lm_head_quant,
            self.prefill_ar_dtype,
            self.moe_prefill_accum,
            self.moe_top_k,
            self.spec_mode,
            self.draft_rev_sha256,
            self.swa_ring_cap,
            self.media_hash_version,
        );
        sha256_hex(canonical.as_bytes())
    }

    /// Compact 64-bit domain key for O(1) L2 Host Slab namespace scoping (`(identity_u64, block_hash)`).
    pub fn to_u64_key(&self) -> u64 {
        let hex = self.to_sha256_hex();
        u64::from_str_radix(&hex[..16], 16).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::config::PrecisionMode;
    use sm75_core::{ParallelTopology, QuantScheme};

    #[test]
    fn mm_extra_key_v2_preserves_early_text_blocks_and_isolates_mid_image_edits() {
        let tokens: Vec<u32> = (1..=128u32).collect(); // 4 blocks of 32 tokens
        let pure_text = compute_block_hashes_v2(&tokens, 32, &[]);
        assert_eq!(pure_text.len(), 4);

        // Place an image spanning tokens [40..100) -> overlaps blocks 1, 2, and 3 (NOT block 0!).
        let img_a = [0xAAu8; 32];
        let img_b = [0xBBu8; 32];
        let span_a = vec![MmMediaSpan {
            media_hash: img_a,
            kind: MediaKind::Image,
            start_token: 40,
            token_len: 60,
            deepstack_digest: Some([0x11u8; 32]),
        }];
        let span_b = vec![MmMediaSpan {
            media_hash: img_b,
            kind: MediaKind::Image,
            start_token: 40,
            token_len: 60,
            deepstack_digest: Some([0x11u8; 32]),
        }];

        let keys_a = build_mm_block_extra_keys_v2(&span_a, 32);
        assert_eq!(keys_a.len(), 3);
        assert_eq!((keys_a[0].block_idx, keys_a[0].block_local_start, keys_a[0].block_local_len, keys_a[0].media_rel_offset), (1, 8, 24, 0));
        assert_eq!((keys_a[1].block_idx, keys_a[1].block_local_start, keys_a[1].block_local_len, keys_a[1].media_rel_offset), (2, 0, 32, 24));
        assert_eq!((keys_a[2].block_idx, keys_a[2].block_local_start, keys_a[2].block_local_len, keys_a[2].media_rel_offset), (3, 0, 4, 56));

        let hashes_a = compute_block_hashes_v2(&tokens, 32, &span_a);
        let hashes_b = compute_block_hashes_v2(&tokens, 32, &span_b);

        // Block 0 (pure text before image) MUST match bit-for-bit across pure_text, img_a, img_b!
        assert_eq!(hashes_a[0], pure_text[0]);
        assert_eq!(hashes_b[0], pure_text[0]);
        // Blocks 1..3 MUST diverge between img_a and img_b!
        assert_ne!(hashes_a[1], hashes_b[1]);
        assert_ne!(hashes_a[2], hashes_b[2]);
        assert_ne!(hashes_a[3], hashes_b[3]);

        // Mutating ONLY deepstack_digest MUST also isolate block 1..3 while keeping block 0!
        let mut span_ds = span_a.clone();
        span_ds[0].deepstack_digest = Some([0x22u8; 32]);
        let hashes_ds = compute_block_hashes_v2(&tokens, 32, &span_ds);
        assert_eq!(hashes_ds[0], hashes_a[0]);
        assert_ne!(hashes_ds[1], hashes_a[1]);
    }

    #[test]
    fn kv_identity_fingerprint_shares_across_dp_and_isolates_revision_precision_pool2() {
        let mut cfg_dp1 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Fp8,
            kv_dtype: KvCacheDType::Fp8,
            precision_mode: PrecisionMode::Fp16Quality,
            topology: ParallelTopology {
                tp: 4,
                dp: 1,
                ep: 4,
                dcp: 2,
            },
            ..Default::default()
        };
        cfg_dp1.normalize_and_validate().unwrap();

        let mut cfg_dp2 = cfg_dp1.clone();
        cfg_dp2.topology.dp = 2;

        let fp_dp1 = KvIdentityFingerprint::from_config(&cfg_dp1, "rev_aaa", "");
        let fp_dp2 = KvIdentityFingerprint::from_config(&cfg_dp2, "rev_aaa", "");
        // DP=1 and DP=2 MUST share exact identical KV identity!
        assert_eq!(fp_dp1.to_sha256_hex(), fp_dp2.to_sha256_hex());
        assert_eq!(fp_dp1.to_u64_key(), fp_dp2.to_u64_key());

        // Checkpoint revision change -> distinct identity!
        let fp_rev2 = KvIdentityFingerprint::from_config(&cfg_dp1, "rev_bbb", "");
        assert_ne!(fp_dp1.to_sha256_hex(), fp_rev2.to_sha256_hex());

        // Precision mode change (fp16_quality -> int8_speed) -> distinct identity!
        let mut cfg_i8 = cfg_dp1.clone();
        cfg_i8.precision_mode = PrecisionMode::Int8Speed;
        cfg_i8.normalize_and_validate().unwrap();
        let fp_i8 = KvIdentityFingerprint::from_config(&cfg_i8, "rev_aaa", "");
        assert_ne!(fp_dp1.to_sha256_hex(), fp_i8.to_sha256_hex());
        assert_eq!(fp_i8.pool2_dtype, "int8_soa132");

        // Top-K change -> distinct identity!
        let mut cfg_k4 = cfg_dp1.clone();
        cfg_k4.moe_top_k = Some(4);
        let fp_k4 = KvIdentityFingerprint::from_config(&cfg_k4, "rev_aaa", "");
        assert_ne!(fp_dp1.to_sha256_hex(), fp_k4.to_sha256_hex());
    }
}
