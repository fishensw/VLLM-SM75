//! CPU-only planning for packed Qwen4 prefill. Inputs are borrowed for this call.
//! The returned plan owns its offsets. The runner owns staging, streams and device buffers.

/// One contiguous microbatch slice inside a 2- or 3-microbatch overlapped Prefill pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PrefillMicrobatchSpec {
    pub(super) tok_start: usize,
    pub(super) tok_len: usize,
    pub(super) seq_start: usize,
    pub(super) seq_count: usize,
    /// Local cumulative sequence lengths (`len == seq_count + 1`) when a packed multi-sequence
    /// batch is split at arbitrary token boundaries (`is_seq_split == false && seq_count >= 1`).
    pub(super) local_cu_seqlens: Vec<i32>,
    /// Per-local-sequence flag: `true` if this microbatch starts mid-sequence (continuation of a
    /// sequence already partially processed by an earlier microbatch in the same step).
    pub(super) seq_is_continuation: Vec<bool>,
    pub(super) mid_ckpt_rel: Vec<i32>,
    pub(super) mid_ckpt_slot: Vec<i32>,
}

/// Deterministic 3-microbatch (when `prefer_3mb && total_tokens >= 1536`, unlocking Single-Stream
/// HC-SP with 64-aligned `t0, t1` preserving GDN WY chunking + Pool-3 mid-chunk checkpoints +
/// `tp in {2,4,8}` alignment!) or 2-microbatch (Full-Token AR fallback) Prefill split.
/// Supports both sequence-boundary splits and arbitrary 64-aligned token-boundary balanced splits
/// across heterogeneous multi-sequence packed batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PrefillPingPongPlan {
    pub(super) is_seq_split: bool,
    pub(super) mbs: Vec<PrefillMicrobatchSpec>,
}

/// Helper: build arbitrary token-boundary microbatches `spans = [(tok_start, tok_len), ...]`
/// across a packed multi-sequence batch `h_cu_seqlens`, ensuring every mid-chunk Pool3 checkpoint
/// lands strictly inside a single microbatch with valid relative offset.
fn build_multi_seq_token_boundary_plan(
    spans: &[(usize, usize)],
    num_seqs: usize,
    h_cu_seqlens: &[i32],
    h_mid_ckpt_rel_offsets: &[i32],
    h_mid_ckpt_slots: &[i32],
) -> Option<PrefillPingPongPlan> {
    if spans.len() < 2 || h_cu_seqlens.len() < num_seqs + 1 {
        return None;
    }
    let mut mbs = Vec::with_capacity(spans.len());
    for &(mb_s, mb_len) in spans {
        if mb_len == 0 {
            return None;
        }
        let mb_e = mb_s + mb_len;
        let mut first_seq: Option<usize> = None;
        let mut last_seq = 0usize;
        let mut local_cu = vec![0i32];
        let mut seq_is_cont = Vec::new();
        let mut mid_rel = Vec::new();
        let mut mid_slot = Vec::new();
        for s in 0..num_seqs {
            let ss = h_cu_seqlens[s] as usize;
            let se = h_cu_seqlens[s + 1] as usize;
            let ov_s = ss.max(mb_s);
            let ov_e = se.min(mb_e);
            if ov_e <= ov_s {
                continue;
            }
            if first_seq.is_none() {
                first_seq = Some(s);
            }
            last_seq = s;
            let cur_len = (ov_e - ov_s) as i32;
            let prev_cu = *local_cu.last().unwrap();
            local_cu.push(prev_cu + cur_len);
            let is_cont = ov_s > ss;
            seq_is_cont.push(is_cont);

            let rel = h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
            let cslot = h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
            if rel > 0 && cslot >= 0 {
                let ckpt_global = ss + (rel as usize);
                if ckpt_global == mb_s || ckpt_global == mb_e {
                    // Never land a mid-chunk Pool3 checkpoint directly on an MB boundary.
                    return None;
                }
                if ckpt_global > ov_s && ckpt_global < ov_e {
                    let local_rel = (ckpt_global - ov_s) as i32;
                    // Preserve GDN WY chunk64 alignment when mid-chunk checkpoint is active.
                    if (rel % 64) == 0 && (local_rel % 64) != 0 {
                        return None;
                    }
                    mid_rel.push(local_rel);
                    mid_slot.push(cslot);
                } else {
                    mid_rel.push(-1);
                    mid_slot.push(-1);
                }
            } else {
                mid_rel.push(-1);
                mid_slot.push(-1);
            }
        }
        let seq_start = first_seq?;
        let seq_count = last_seq - seq_start + 1;
        if *local_cu.last().unwrap() as usize != mb_len || local_cu.len() != seq_count + 1 {
            return None;
        }
        mbs.push(PrefillMicrobatchSpec {
            tok_start: mb_s,
            tok_len: mb_len,
            seq_start,
            seq_count,
            local_cu_seqlens: local_cu,
            seq_is_continuation: seq_is_cont,
            mid_ckpt_rel: mid_rel,
            mid_ckpt_slot: mid_slot,
        });
    }
    Some(PrefillPingPongPlan {
        is_seq_split: false,
        mbs,
    })
}

pub(super) fn plan_prefill_pingpong_split(
    total_tokens: usize,
    num_seqs: usize,
    tp: usize,
    prefer_3mb: bool,
    h_cu_seqlens: &[i32],
    h_mid_ckpt_rel_offsets: &[i32],
    h_mid_ckpt_slots: &[i32],
) -> Option<PrefillPingPongPlan> {
    if total_tokens < 1024 || num_seqs == 0 {
        return None;
    }
    let tp_align = tp.max(1);
    if num_seqs == 1 {
        let rel = h_mid_ckpt_rel_offsets.first().copied().unwrap_or(-1);
        let cslot = h_mid_ckpt_slots.first().copied().unwrap_or(-1);
        let has_valid_ckpt = rel > 0 && cslot >= 0 && (rel as usize) < total_tokens;

        // 3-Microbatch 64-aligned split (`total_tokens >= 1536` & `prefer_3mb`):
        // aligns `t0` & `t1` to 64 (multiple of `kBT=64` GDN WY chunk AND `tp in {2,4,8}`),
        // nudging `t0` or `t1` by +/-64 if `rel` lands exactly on a split boundary so
        // `0 < local_rel < tok_len` and `local_rel % 64 == 0` strictly hold!
        if prefer_3mb && total_tokens >= 1536 {
            let mut t0 = ((total_tokens / 3) & !63usize).max(64);
            let mut t1 = (((total_tokens.saturating_sub(t0)) / 2) & !63usize).max(64);
            let mut t2 = total_tokens.saturating_sub(t0 + t1);
            if has_valid_ckpt {
                let rel_u = rel as usize;
                if rel_u == t0 {
                    if t1 >= 256 + 64 {
                        t0 += 64;
                        t1 -= 64;
                    } else if t0 >= 256 + 64 {
                        t0 -= 64;
                        t1 += 64;
                    }
                }
                if rel_u == t0 + t1 {
                    if t2 >= 256 + 64 {
                        t1 += 64;
                        t2 -= 64;
                    } else if t1 >= 256 + 64 {
                        t1 -= 64;
                        t2 += 64;
                    }
                }
            }
            if t0 >= 256
                && t1 >= 256
                && t2 >= 256
                && t0 % tp_align == 0
                && t1 % tp_align == 0
                && (!has_valid_ckpt || ((rel as usize) != t0 && (rel as usize) != t0 + t1))
            {
                let spans = [(0usize, t0), (t0, t1), (t0 + t1, t2)];
                let mbs = spans
                    .into_iter()
                    .enumerate()
                    .map(|(idx, (tok_start, tok_len))| {
                        let (mid_ckpt_rel, mid_ckpt_slot) = if has_valid_ckpt
                            && (rel as usize) > tok_start
                            && (rel as usize) < tok_start + tok_len
                        {
                            (vec![rel - (tok_start as i32)], vec![cslot])
                        } else {
                            (vec![-1], vec![-1])
                        };
                        PrefillMicrobatchSpec {
                            tok_start,
                            tok_len,
                            seq_start: 0,
                            seq_count: 1,
                            local_cu_seqlens: vec![0, tok_len as i32],
                            seq_is_continuation: vec![idx > 0],
                            mid_ckpt_rel,
                            mid_ckpt_slot,
                        }
                    })
                    .collect();
                return Some(PrefillPingPongPlan {
                    is_seq_split: false,
                    mbs,
                });
            }
        }

        // 2-Microbatch 64-aligned split (`SM75_PREFILL_HC_SP=0`, `T in 1024..1536`, or MTP4).
        let mut t_a = ((total_tokens / 2) & !63usize).max(64);
        if has_valid_ckpt && (rel as usize) == t_a {
            if t_a + 64 + 256 <= total_tokens {
                t_a += 64;
            } else if t_a >= 64 + 256 {
                t_a -= 64;
            } else {
                return None;
            }
        }
        let t_b = total_tokens.saturating_sub(t_a);
        if t_a < 256 || t_b < 256 {
            return None;
        }
        let (rel_a, slot_a, rel_b, slot_b) = if has_valid_ckpt {
            if (rel as usize) < t_a {
                (vec![rel], vec![cslot], vec![-1], vec![-1])
            } else {
                (vec![-1], vec![-1], vec![rel - (t_a as i32)], vec![cslot])
            }
        } else {
            (vec![-1], vec![-1], vec![-1], vec![-1])
        };
        return Some(PrefillPingPongPlan {
            is_seq_split: false,
            mbs: vec![
                PrefillMicrobatchSpec {
                    tok_start: 0,
                    tok_len: t_a,
                    seq_start: 0,
                    seq_count: 1,
                    local_cu_seqlens: vec![0, t_a as i32],
                    seq_is_continuation: vec![false],
                    mid_ckpt_rel: rel_a,
                    mid_ckpt_slot: slot_a,
                },
                PrefillMicrobatchSpec {
                    tok_start: t_a,
                    tok_len: t_b,
                    seq_start: 0,
                    seq_count: 1,
                    local_cu_seqlens: vec![0, t_b as i32],
                    seq_is_continuation: vec![true],
                    mid_ckpt_rel: rel_b,
                    mid_ckpt_slot: slot_b,
                },
            ],
        });
    }

    // Multi-sequence: prefer a `tp`-aligned 3-way sequence split when `prefer_3mb && num_seqs >= 3`
    // and reasonably balanced (`max_mb <= 55%` of total tokens) so 3-MB HC-SP runs directly on `C=4`.
    if prefer_3mb && total_tokens >= 1536 && num_seqs >= 3 {
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_max = usize::MAX;
        for s1 in 1..num_seqs.saturating_sub(1) {
            let l0 = h_cu_seqlens[s1] as usize;
            if l0 < 256 || (l0 % tp_align) != 0 {
                continue;
            }
            for s2 in (s1 + 1)..num_seqs {
                let l1 = (h_cu_seqlens[s2] as usize).saturating_sub(l0);
                let l2 = total_tokens.saturating_sub(h_cu_seqlens[s2] as usize);
                if l1 < 256 || l2 < 256 || (l1 % tp_align) != 0 {
                    continue;
                }
                let mx = l0.max(l1).max(l2);
                if mx < best_max {
                    best_max = mx;
                    best_pair = Some((s1, s2));
                }
            }
        }
        if let Some((s1, s2)) = best_pair {
            if best_max * 100 <= total_tokens * 55 {
                let ranges = [(0usize, s1), (s1, s2), (s2, num_seqs)];
                let mbs = ranges
                    .into_iter()
                    .map(|(sa, sb)| {
                        let tok_start = h_cu_seqlens[sa] as usize;
                        let tok_end = h_cu_seqlens[sb] as usize;
                        let local_cu: Vec<i32> = h_cu_seqlens[sa..=sb]
                            .iter()
                            .map(|&c| c - (tok_start as i32))
                            .collect();
                        PrefillMicrobatchSpec {
                            tok_start,
                            tok_len: tok_end.saturating_sub(tok_start),
                            seq_start: sa,
                            seq_count: sb - sa,
                            local_cu_seqlens: local_cu,
                            seq_is_continuation: vec![false; sb - sa],
                            mid_ckpt_rel: h_mid_ckpt_rel_offsets
                                .get(sa..sb)
                                .unwrap_or(&[])
                                .to_vec(),
                            mid_ckpt_slot: h_mid_ckpt_slots.get(sa..sb).unwrap_or(&[]).to_vec(),
                        }
                    })
                    .collect();
                return Some(PrefillPingPongPlan {
                    is_seq_split: true,
                    mbs,
                });
            }
        }
    }

    // Balanced 2-way sequence split when sequences divide cleanly within 60/40 balance.
    let mut best_s = 0usize;
    let mut best_diff = usize::MAX;
    let half = total_tokens / 2;
    for s in 1..num_seqs {
        let ta = h_cu_seqlens[s] as usize;
        let diff = ta.abs_diff(half);
        if diff < best_diff {
            best_diff = diff;
            best_s = s;
        }
    }
    if best_s > 0 && best_s < num_seqs {
        let t_a = h_cu_seqlens[best_s] as usize;
        let t_b = total_tokens.saturating_sub(t_a);
        if t_a >= 256 && t_b >= 256 && t_a.max(t_b) * 10 <= total_tokens * 6 {
            let cu_a: Vec<i32> = h_cu_seqlens[0..=best_s].to_vec();
            let cu_b: Vec<i32> = h_cu_seqlens[best_s..=num_seqs]
                .iter()
                .map(|&c| c - (t_a as i32))
                .collect();
            let mbs = vec![
                PrefillMicrobatchSpec {
                    tok_start: 0,
                    tok_len: t_a,
                    seq_start: 0,
                    seq_count: best_s,
                    local_cu_seqlens: cu_a,
                    seq_is_continuation: vec![false; best_s],
                    mid_ckpt_rel: h_mid_ckpt_rel_offsets.get(..best_s).unwrap_or(&[]).to_vec(),
                    mid_ckpt_slot: h_mid_ckpt_slots.get(..best_s).unwrap_or(&[]).to_vec(),
                },
                PrefillMicrobatchSpec {
                    tok_start: t_a,
                    tok_len: t_b,
                    seq_start: best_s,
                    seq_count: num_seqs - best_s,
                    local_cu_seqlens: cu_b,
                    seq_is_continuation: vec![false; num_seqs - best_s],
                    mid_ckpt_rel: h_mid_ckpt_rel_offsets
                        .get(best_s..num_seqs)
                        .unwrap_or(&[])
                        .to_vec(),
                    mid_ckpt_slot: h_mid_ckpt_slots
                        .get(best_s..num_seqs)
                        .unwrap_or(&[])
                        .to_vec(),
                },
            ];
            return Some(PrefillPingPongPlan {
                is_seq_split: true,
                mbs,
            });
        }
    }

    // Contract C-106: Arbitrary 64-aligned token-boundary balanced split for heterogeneous
    // multi-sequence packed batches (e.g., 1 long 10K prompt + short prompts) so ping-pong
    // & 3-MB SP4-HC stay balanced even when no clean sequence-boundary cut exists!
    if prefer_3mb && total_tokens >= 1536 {
        let t0 = ((total_tokens / 3) & !63usize).max(64);
        let t1 = (((total_tokens.saturating_sub(t0)) / 2) & !63usize).max(64);
        let t2 = total_tokens.saturating_sub(t0 + t1);
        if t0 >= 256 && t1 >= 256 && t2 >= 256 && t0 % tp_align == 0 && t1 % tp_align == 0 {
            if let Some(plan) = build_multi_seq_token_boundary_plan(
                &[(0, t0), (t0, t1), (t0 + t1, t2)],
                num_seqs,
                h_cu_seqlens,
                h_mid_ckpt_rel_offsets,
                h_mid_ckpt_slots,
            ) {
                return Some(plan);
            }
        }
    }
    let t_a = ((total_tokens / 2) & !63usize).max(64);
    let t_b = total_tokens.saturating_sub(t_a);
    if t_a >= 256 && t_b >= 256 {
        if let Some(plan) = build_multi_seq_token_boundary_plan(
            &[(0, t_a), (t_a, t_b)],
            num_seqs,
            h_cu_seqlens,
            h_mid_ckpt_rel_offsets,
            h_mid_ckpt_slots,
        ) {
            return Some(plan);
        }
    }
    None
}
