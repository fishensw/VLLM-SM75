//! Cross-rank TP synchronization state and collective host barriers.

use std::sync::{Arc, Barrier, Mutex};

/// Per-rank UVA device addresses exchanged within a DCP group (`dcp_size = 2` on TP4, `4` on TP8).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DcpPeerEntry {
    pub out_bufs: [usize; 2],
    pub lse_bufs: [usize; 2],
    pub q_bufs: [usize; 2],
    pub flag_ptr: usize,
}

/// Shared in-process multi-GPU synchronization state across TP worker threads
/// (1-process N-GPU architecture): handles startup UVA P2P/DCP pointer table exchange,
/// microsecond-latency TP vocab-sharded argmax / top-K logit reduction, FP32 vector sum
/// (for DFlash2 rank-sharded codebooks), and Rank-0 PLE buffer broadcast.
pub struct TpSyncState {
    world_size: usize,
    p2p_barrier: Barrier,
    p2p_addrs: Mutex<Vec<(u64, u64)>>,
    dcp_barrier: Barrier,
    dcp_entries: Mutex<Vec<DcpPeerEntry>>,
    dcp_ready_slots: Mutex<Vec<bool>>,
    reduce_barrier_in: Barrier,
    reduce_barrier_out: Barrier,
    barrier_ok_slots: Mutex<Vec<bool>>,
    argmax_slots: Mutex<Vec<Vec<(i32, f32)>>>,
    topk_slots: Mutex<Vec<Vec<Vec<(i32, f32)>>>>,
    argmax_batch_slots: Mutex<Vec<Vec<(u32, f32)>>>,
    topk_batch_slots: Mutex<Vec<(Vec<u32>, Vec<f32>)>>,
    lse_batch_slots: Mutex<Vec<(Vec<f32>, Vec<f32>)>>,
    f32_sum_slots: Mutex<Vec<Vec<f32>>>,
    ple_broadcast_buf: Mutex<Vec<u16>>,
}

impl std::fmt::Debug for TpSyncState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpSyncState")
            .field("world_size", &self.world_size)
            .finish()
    }
}

impl TpSyncState {
    pub fn new(world_size: usize) -> Arc<Self> {
        let ws = world_size.max(1);
        Arc::new(Self {
            world_size: ws,
            p2p_barrier: Barrier::new(ws),
            p2p_addrs: Mutex::new(vec![(0u64, 0u64); ws]),
            dcp_barrier: Barrier::new(ws),
            dcp_entries: Mutex::new(vec![DcpPeerEntry::default(); ws]),
            dcp_ready_slots: Mutex::new(vec![false; ws]),
            reduce_barrier_in: Barrier::new(ws),
            reduce_barrier_out: Barrier::new(ws),
            barrier_ok_slots: Mutex::new(vec![false; ws]),
            argmax_slots: Mutex::new(vec![Vec::new(); ws]),
            topk_slots: Mutex::new(vec![Vec::new(); ws]),
            argmax_batch_slots: Mutex::new(vec![Vec::new(); ws]),
            topk_batch_slots: Mutex::new(vec![(Vec::new(), Vec::new()); ws]),
            lse_batch_slots: Mutex::new(vec![(Vec::new(), Vec::new()); ws]),
            f32_sum_slots: Mutex::new(vec![Vec::new(); ws]),
            ple_broadcast_buf: Mutex::new(Vec::new()),
        })
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Exchange `(local_staging_uva, local_flags_uva)` across all `world_size` GPU worker threads.
    pub fn register_and_exchange_p2p(
        &self,
        rank: usize,
        staging_addr: u64,
        flag_addr: u64,
    ) -> (Vec<u64>, Vec<u64>) {
        {
            let mut addrs = self.p2p_addrs.lock().expect("TpSyncState p2p_addrs poisoned");
            if rank < addrs.len() {
                addrs[rank] = (staging_addr, flag_addr);
            }
        }
        self.p2p_barrier.wait();
        let (bufs, flags) = {
            let addrs = self.p2p_addrs.lock().expect("TpSyncState p2p_addrs poisoned");
            let bufs = addrs.iter().map(|&(b, _)| b).collect();
            let flags = addrs.iter().map(|&(_, f)| f).collect();
            (bufs, flags)
        };
        self.p2p_barrier.wait();
        (bufs, flags)
    }

    /// Exchange `DcpPeerEntry` across the rank's DCP group `[group_start..group_start + dcp_size]`.
    pub fn exchange_dcp_peers(
        &self,
        rank: u32,
        dcp_size: usize,
        entry: DcpPeerEntry,
    ) -> Vec<DcpPeerEntry> {
        let dcp = dcp_size.max(1).min(self.world_size);
        let r = rank as usize;
        if self.world_size <= 1 || dcp <= 1 {
            return vec![entry];
        }
        {
            let mut entries = self
                .dcp_entries
                .lock()
                .expect("TpSyncState dcp_entries poisoned");
            if r < entries.len() {
                entries[r] = entry;
            }
        }
        self.dcp_barrier.wait();
        let group = {
            let entries = self
                .dcp_entries
                .lock()
                .expect("TpSyncState dcp_entries poisoned");
            let group_start = (r / dcp) * dcp;
            let group_end = (group_start + dcp).min(entries.len());
            entries[group_start..group_end].to_vec()
        };
        self.dcp_barrier.wait();
        group
    }

    /// Exchange intra-PIX DCP readiness flags within each `[group_start..group_start + dcp_size]`
    /// group across all TP ranks (G03 dual-RC intra-PIX DCP decoupling).
    pub fn exchange_intra_pix_dcp_ready(
        &self,
        rank: u32,
        dcp_size: usize,
        local_ready: bool,
    ) -> bool {
        let dcp = dcp_size.max(1).min(self.world_size);
        let r = rank as usize;
        if self.world_size <= 1 || dcp <= 1 {
            return local_ready;
        }
        {
            let mut slots = self
                .dcp_ready_slots
                .lock()
                .expect("TpSyncState dcp_ready_slots poisoned");
            if r < slots.len() {
                slots[r] = local_ready;
            }
        }
        self.dcp_barrier.wait();
        let group_ok = {
            let slots = self
                .dcp_ready_slots
                .lock()
                .expect("TpSyncState dcp_ready_slots poisoned");
            let group_start = (r / dcp) * dcp;
            let group_end = (group_start + dcp).min(slots.len());
            slots[group_start..group_end].iter().all(|&ok| ok)
        };
        self.dcp_barrier.wait();
        group_ok
    }

    /// Lockstep all-rank boolean reduction barrier (#2032 / G07): waits for every TP rank,
    /// returning `true` iff every rank reported `local_ok == true`. Used to bracket every
    /// CUDA Graph capture (`stream.synchronize()` -> barrier 1 -> capture -> barrier 2).
    pub fn barrier_all_ok(&self, rank: u32, local_ok: bool) -> bool {
        if self.world_size <= 1 {
            return local_ok;
        }
        let r = rank as usize;
        {
            let mut slots = self
                .barrier_ok_slots
                .lock()
                .expect("TpSyncState barrier_ok_slots poisoned");
            if r < slots.len() {
                slots[r] = local_ok;
            }
        }
        self.reduce_barrier_in.wait();
        let all_ok = {
            let slots = self
                .barrier_ok_slots
                .lock()
                .expect("TpSyncState barrier_ok_slots poisoned");
            slots.iter().all(|&ok| ok)
        };
        self.reduce_barrier_out.wait();
        all_ok
    }

    /// Reduce per-rank vocab-sharded argmax `(global_token_id, max_logit)` across all TP ranks
    /// using only 8 bytes per sequence and zero NCCL / zero 248K AllGather.
    pub fn reduce_vocab_argmax(
        &self,
        rank: usize,
        local_ids: &[i32],
        local_vals: &[f32],
    ) -> Vec<(i32, f32)> {
        let batch = local_ids.len().min(local_vals.len());
        if self.world_size <= 1 {
            return (0..batch).map(|i| (local_ids[i], local_vals[i])).collect();
        }
        {
            let mut slots = self
                .argmax_slots
                .lock()
                .expect("TpSyncState argmax_slots poisoned");
            if rank < slots.len() {
                slots[rank] = (0..batch).map(|i| (local_ids[i], local_vals[i])).collect();
            }
        }
        self.reduce_barrier_in.wait();
        let result = {
            let slots = self
                .argmax_slots
                .lock()
                .expect("TpSyncState argmax_slots poisoned");
            let mut best = vec![(0i32, f32::NEG_INFINITY); batch];
            for r_pairs in slots.iter() {
                for (b, &(tok_id, val)) in r_pairs.iter().enumerate().take(batch) {
                    let (cur_id, cur_val) = best[b];
                    let better = if val.is_nan() {
                        false
                    } else if cur_val.is_nan() || val > cur_val {
                        true
                    } else if val == cur_val {
                        tok_id < cur_id
                    } else {
                        false
                    };
                    if better {
                        best[b] = (tok_id, val);
                    }
                }
            }
            best
        };
        self.reduce_barrier_out.wait();
        result
    }

    /// Reduce a full batch of vocab-sharded argmax rows (e.g. `B * (K + 1)` speculative verify rows)
    /// across all TP ranks in a single barrier pair, returning global winning `u32` token IDs.
    pub fn reduce_vocab_argmax_batch(
        &self,
        rank: u32,
        local_ids: &[u32],
        local_vals: &[f32],
    ) -> Vec<u32> {
        let batch = local_ids.len().min(local_vals.len());
        if self.world_size <= 1 {
            return local_ids[..batch].to_vec();
        }
        let r = rank as usize;
        {
            let mut slots = self
                .argmax_batch_slots
                .lock()
                .expect("TpSyncState argmax_batch_slots poisoned");
            if r < slots.len() {
                let slot = &mut slots[r];
                slot.clear();
                slot.reserve(batch);
                for i in 0..batch {
                    slot.push((local_ids[i], local_vals[i]));
                }
            }
        }
        self.reduce_barrier_in.wait();
        let winners = {
            let slots = self
                .argmax_batch_slots
                .lock()
                .expect("TpSyncState argmax_batch_slots poisoned");
            let mut best = vec![(u32::MAX, f32::NEG_INFINITY); batch];
            for r_pairs in slots.iter() {
                for (b, &(tok_id, val)) in r_pairs.iter().enumerate().take(batch) {
                    let (cur_id, cur_val) = best[b];
                    let better = if val.is_nan() {
                        false
                    } else if cur_val.is_nan() || val > cur_val {
                        true
                    } else if val == cur_val {
                        tok_id < cur_id
                    } else {
                        false
                    };
                    if better {
                        best[b] = (tok_id, val);
                    }
                }
            }
            best.into_iter()
                .map(|(id, _)| if id == u32::MAX { 0 } else { id })
                .collect()
        };
        self.reduce_barrier_out.wait();
        winners
    }

    /// Gather per-rank top-K `(global_token_id, logit)` candidates across all TP ranks for
    /// temperature / top-p / top-k sampling.
    pub fn reduce_vocab_topk(
        &self,
        rank: usize,
        local_cands: Vec<Vec<(i32, f32)>>,
    ) -> Vec<Vec<(i32, f32)>> {
        let batch = local_cands.len();
        if self.world_size <= 1 {
            return local_cands;
        }
        {
            let mut slots = self
                .topk_slots
                .lock()
                .expect("TpSyncState topk_slots poisoned");
            if rank < slots.len() {
                slots[rank] = local_cands;
            }
        }
        self.reduce_barrier_in.wait();
        let merged = {
            let slots = self
                .topk_slots
                .lock()
                .expect("TpSyncState topk_slots poisoned");
            let mut out: Vec<Vec<(i32, f32)>> = (0..batch).map(|_| Vec::new()).collect();
            for r_batch in slots.iter() {
                for (b, cands) in r_batch.iter().enumerate().take(batch) {
                    out[b].extend_from_slice(cands);
                }
            }
            out
        };
        self.reduce_barrier_out.wait();
        merged
    }

    /// Merge flat `[num_rows * k_local]` per-rank top-K vocab candidates across all TP ranks into
    /// exact global descending `[num_rows * top_k]` `(ids, vals)` in a single barrier pair.
    pub fn merge_vocab_topk_batch(
        &self,
        rank: u32,
        local_ids: &[u32],
        local_vals: &[f32],
        num_rows: usize,
        top_k: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        if num_rows == 0 || top_k == 0 {
            return (Vec::new(), Vec::new());
        }
        let local_len = local_ids.len().min(local_vals.len());
        let k_in = local_len / num_rows;

        if self.world_size <= 1 {
            let mut out_ids = vec![0u32; num_rows * top_k];
            let mut out_vals = vec![f32::NEG_INFINITY; num_rows * top_k];
            let mut row_cands: Vec<(u32, f32)> = Vec::with_capacity(k_in);
            for row in 0..num_rows {
                row_cands.clear();
                let base = row * k_in;
                for j in 0..k_in {
                    let v = local_vals[base + j];
                    row_cands.push((local_ids[base + j], if v.is_nan() { f32::NEG_INFINITY } else { v }));
                }
                row_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let dst = row * top_k;
                for (j, &(id, v)) in row_cands.iter().take(top_k).enumerate() {
                    out_ids[dst + j] = id;
                    out_vals[dst + j] = v;
                }
            }
            return (out_ids, out_vals);
        }

        let r = rank as usize;
        {
            let mut slots = self
                .topk_batch_slots
                .lock()
                .expect("TpSyncState topk_batch_slots poisoned");
            if r < slots.len() {
                slots[r].0.clear();
                slots[r].0.extend_from_slice(&local_ids[..num_rows * k_in]);
                slots[r].1.clear();
                slots[r].1.extend_from_slice(&local_vals[..num_rows * k_in]);
            }
        }
        self.reduce_barrier_in.wait();
        let (out_ids, out_vals) = {
            let slots = self
                .topk_batch_slots
                .lock()
                .expect("TpSyncState topk_batch_slots poisoned");
            let mut out_ids = vec![0u32; num_rows * top_k];
            let mut out_vals = vec![f32::NEG_INFINITY; num_rows * top_k];
            let mut row_cands: Vec<(u32, f32)> = Vec::with_capacity(self.world_size * k_in.max(top_k));
            for row in 0..num_rows {
                row_cands.clear();
                for (r_ids, r_vals) in slots.iter() {
                    let rk = r_ids.len().min(r_vals.len()) / num_rows;
                    let base = row * rk;
                    for j in 0..rk {
                        let v = r_vals[base + j];
                        row_cands.push((
                            r_ids[base + j],
                            if v.is_nan() { f32::NEG_INFINITY } else { v },
                        ));
                    }
                }
                if top_k < row_cands.len() {
                    row_cands.select_nth_unstable_by(top_k, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    row_cands.truncate(top_k);
                }
                row_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let dst = row * top_k;
                for (j, &(id, v)) in row_cands.iter().take(top_k).enumerate() {
                    out_ids[dst + j] = id;
                    out_vals[dst + j] = v;
                }
            }
            (out_ids, out_vals)
        };
        self.reduce_barrier_out.wait();
        (out_ids, out_vals)
    }

    /// Reduce per-rank `(local_max, local_sum_exp)` across all TP ranks into exact global
    /// full-vocabulary `log_sum_exp` (`log_Z[row]`) for mathematically exact OpenAI `logprobs`.
    pub fn reduce_vocab_lse_batch(
        &self,
        rank: u32,
        local_max: &[f32],
        local_sum_exp: &[f32],
    ) -> Vec<f32> {
        let num_rows = local_max.len().min(local_sum_exp.len());
        if num_rows == 0 {
            return Vec::new();
        }
        if self.world_size <= 1 {
            return (0..num_rows)
                .map(|r| {
                    let m = local_max[r];
                    let s = local_sum_exp[r];
                    if m == f32::INFINITY {
                        f32::INFINITY
                    } else if m.is_finite() && s.is_finite() && s > 0.0 {
                        m + s.ln()
                    } else {
                        0.0f32
                    }
                })
                .collect();
        }
        let r = rank as usize;
        {
            let mut slots = self
                .lse_batch_slots
                .lock()
                .expect("TpSyncState lse_batch_slots poisoned");
            if r < slots.len() {
                slots[r].0.clear();
                slots[r].0.extend_from_slice(&local_max[..num_rows]);
                slots[r].1.clear();
                slots[r].1.extend_from_slice(&local_sum_exp[..num_rows]);
            }
        }
        self.reduce_barrier_in.wait();
        let out = {
            let slots = self
                .lse_batch_slots
                .lock()
                .expect("TpSyncState lse_batch_slots poisoned");
            let mut global_max = vec![f32::NEG_INFINITY; num_rows];
            for (r_max, _) in slots.iter() {
                for row in 0..num_rows.min(r_max.len()) {
                    let m = r_max[row];
                    if !m.is_nan() && m > global_max[row] {
                        global_max[row] = m;
                    }
                }
            }
            let mut global_sum = vec![0.0f64; num_rows];
            for (r_max, r_sum) in slots.iter() {
                for row in 0..num_rows.min(r_max.len()).min(r_sum.len()) {
                    let m = r_max[row];
                    let s = r_sum[row];
                    if global_max[row].is_finite() && m.is_finite() && s.is_finite() && s > 0.0 {
                        global_sum[row] += (s as f64) * ((m - global_max[row]) as f64).exp();
                    }
                }
            }
            (0..num_rows)
                .map(|row| {
                    if global_max[row] == f32::INFINITY {
                        f32::INFINITY
                    } else if global_max[row].is_finite() && global_sum[row] > 0.0 {
                        global_max[row] + (global_sum[row].ln() as f32)
                    } else {
                        0.0f32
                    }
                })
                .collect()
        };
        self.reduce_barrier_out.wait();
        out
    }

    /// Elementwise FP32 sum across all TP ranks in a single barrier pair
    /// (used for DFlash2 rank-sharded transition-bias partial sums).
    pub fn sum_f32_slice(&self, rank: u32, local_vals: &[f32]) -> Vec<f32> {
        let len = local_vals.len();
        if self.world_size <= 1 || len == 0 {
            return local_vals.to_vec();
        }
        let r = rank as usize;
        {
            let mut slots = self
                .f32_sum_slots
                .lock()
                .expect("TpSyncState f32_sum_slots poisoned");
            if r < slots.len() {
                slots[r].clear();
                slots[r].extend_from_slice(local_vals);
            }
        }
        self.reduce_barrier_in.wait();
        let summed = {
            let slots = self
                .f32_sum_slots
                .lock()
                .expect("TpSyncState f32_sum_slots poisoned");
            let mut acc = vec![0.0f32; len];
            for r_vals in slots.iter() {
                for (dst, &v) in acc.iter_mut().zip(r_vals.iter()) {
                    *dst += v;
                }
            }
            acc
        };
        self.reduce_barrier_out.wait();
        summed
    }

    /// Broadcast Rank-0's gathered PLE FP16 buffer to all TP ranks in a single barrier pair,
    /// eliminating `TP×` duplicate CPU N-gram lookups and page faults.
    pub fn broadcast_ple_buffer(&self, rank: u32, local_buf: Option<&[u16]>, out_buf: &mut Vec<u16>) {
        if self.world_size <= 1 {
            if let Some(src) = local_buf {
                out_buf.clear();
                out_buf.extend_from_slice(src);
            }
            return;
        }
        if rank == 0 {
            let mut shared = self
                .ple_broadcast_buf
                .lock()
                .expect("TpSyncState ple_broadcast_buf poisoned");
            shared.clear();
            if let Some(src) = local_buf {
                shared.extend_from_slice(src);
                out_buf.clear();
                out_buf.extend_from_slice(src);
            }
        }
        self.reduce_barrier_in.wait();
        if rank != 0 {
            let shared = self
                .ple_broadcast_buf
                .lock()
                .expect("TpSyncState ple_broadcast_buf poisoned");
            out_buf.clear();
            out_buf.extend_from_slice(&shared);
        }
        self.reduce_barrier_out.wait();
    }
}

