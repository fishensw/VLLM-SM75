//! Deterministic MockCpu reference `MuseGlimmerModel` and comprehensive unit test suite
//! for `Muse-Glimmer-1.5-30B-NVFP4` (including PR #23 SWA boundary transfer, B7-N7
//! `allocated_swa_ckpt_slots`, and Drift D2 / D7 / D8 / D9 / D10 regressions).

use crate::context::{
    mock_layer_aux_hidden, mock_predict_next_token, splitmix64, LayerExecRecord,
    ModelExecutionContext, StepExecTrace,
};
use crate::models::muse::config::{MuseRuntimeMeta, MUSE_DFLASH2_TARGET_LAYERS};
use sm75_core::{
    ForwardOutput, KvPoolKind, ModelArch, ModelForward, ModelGeometry, Pool3OpKind, Result,
    Sm75Error, StepPlan, VisionEncoder, MAX_MUSE_SWA_RING_SLOTS, MUSE_SWA_RING_CAP,
};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Deterministic 52-layer mock/CPU reference `ModelForward` for `Muse-Glimmer-1.5-30B-NVFP4`
/// (used by `build_model` for scheduler, Pool 1A SWA ring, PR #23 SWA boundary transfer,
/// DFlash-2 tap, and zero-NCCL decode tests).
pub struct MuseGlimmerModel {
    ctx: ModelExecutionContext,
    geom: ModelGeometry,
    meta: MuseRuntimeMeta,
    last_trace: StepExecTrace,
    last_aux_hidden: HashMap<u32, [f32; 8]>,
    swa_ring_pos: HashMap<usize, u32>,
    swa_ckpt_l1: HashMap<usize, (u64, u32, u32)>,
    swa_ckpt_l2: HashMap<u64, (u32, u32)>,
    allocated_swa_ckpt_slots: usize,
    max_swa_host_spill_slots: usize,
}

impl std::fmt::Debug for MuseGlimmerModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuseGlimmerModel")
            .field("rank", &self.ctx.rank)
            .field("layers", &self.meta.num_layers)
            .field("swa_layers", &self.meta.swa_layer_count())
            .field("global_layers", &self.meta.global_layer_count())
            .field("allocated_swa_ckpt_slots", &self.allocated_swa_ckpt_slots)
            .finish()
    }
}

impl MuseGlimmerModel {
    pub fn new(ctx: ModelExecutionContext) -> Result<Self> {
        if ctx.config.arch != ModelArch::MuseGlimmer15_30B {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseGlimmerModel requires ModelArch::MuseGlimmer15_30B, got {:?}",
                ctx.config.arch
            )));
        }
        let geom = ModelGeometry::muse_glimmer_1_5_30b();
        let meta = MuseRuntimeMeta::default();
        let prefix_on = ctx
            .config
            .effective_tuning
            .as_ref()
            .map(|e| e.enable_prefix_caching)
            .unwrap_or(ctx.config.enable_prefix_caching);
        let allocated_swa_ckpt_slots = if prefix_on {
            (ctx.config.max_num_seqs as usize).clamp(1, 16)
        } else {
            0
        };
        let max_swa_host_spill_slots =
            if prefix_on && ctx.config.cpu_kv_offload_gib > 0.0 {
                16
            } else {
                0
            };
        Ok(Self {
            ctx,
            geom,
            meta,
            last_trace: StepExecTrace::default(),
            last_aux_hidden: HashMap::new(),
            swa_ring_pos: HashMap::new(),
            swa_ckpt_l1: HashMap::new(),
            swa_ckpt_l2: HashMap::new(),
            allocated_swa_ckpt_slots,
            max_swa_host_spill_slots,
        })
    }

    /// B7-N7 handoff contract: mock/test parity accessor for GPU SWA checkpoint slot capacity.
    #[inline]
    pub fn allocated_swa_ckpt_slots(&self) -> usize {
        self.allocated_swa_ckpt_slots
    }

    #[inline]
    pub fn last_trace(&self) -> &StepExecTrace {
        &self.last_trace
    }

    #[inline]
    pub fn last_aux_hidden_states(&self) -> &HashMap<u32, [f32; 8]> {
        &self.last_aux_hidden
    }

    #[inline]
    pub fn swa_ring_pos_for_slot(&self, slot: usize) -> Option<u32> {
        self.swa_ring_pos.get(&slot).copied()
    }
}

impl ModelForward for MuseGlimmerModel {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "MuseGlimmerModel::forward_step called with empty StepPlan".to_string(),
            ));
        }
        self.ctx.arena.reset();
        let total_tokens = plan
            .sequences
            .iter()
            .map(|s| s.token_ids.len())
            .sum::<usize>()
            .max(1);
        let swa_pool_ptr = self.ctx.kv_pools.ptr_for(KvPoolKind::SwaRing);
        let global_pool_ptr = self.ctx.kv_pools.ptr_for(KvPoolKind::MainAttention);
        let _ = (swa_pool_ptr, global_pool_ptr);

        let mut trace = StepExecTrace {
            step_id: plan.step_id,
            total_tokens: total_tokens as u32,
            is_pure_decode: plan.is_pure_decode,
            used_real_aot_kernels: self.ctx.can_dispatch_real_aot(),
            used_mrope_3d: false,
            ..Default::default()
        };
        let mut aux_hidden = HashMap::new();
        let mut state_salt = 0x4D55_5345_0052_0001u64;

        let max_slots = (self.ctx.config.max_num_seqs as usize)
            .clamp(1, MAX_MUSE_SWA_RING_SLOTS as usize);
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let swa_slot = if seq.swa_ring_slot >= 0 {
                seq.swa_ring_slot as usize
            } else if let Some(&m) = self.ctx.swa_ring_slots.get(s_idx).filter(|&&v| v >= 0) {
                m as usize
            } else {
                s_idx
            };
            if swa_slot >= max_slots {
                return Err(Sm75Error::InvalidConfig(format!(
                    "MuseGlimmerModel SWA ring slot {swa_slot} out of bounds for max_slots={max_slots} (seq_id={})",
                    seq.seq_id
                )));
            }
            self.swa_ring_pos
                .insert(swa_slot, seq.context_len % MUSE_SWA_RING_CAP);
            state_salt = splitmix64(state_salt ^ seq.seq_id ^ ((swa_slot as u64) << 8));
        }

        for l in 0..self.meta.num_layers {
            let l_u32 = l as u32;
            let is_global = self.meta.is_global_layer(l);
            let tapped = MUSE_DFLASH2_TARGET_LAYERS.contains(&l_u32);
            if tapped {
                let first_tok = plan.sequences[0].token_ids.last().copied().unwrap_or(0);
                aux_hidden.insert(l_u32, mock_layer_aux_hidden(l_u32, first_tok, state_salt));
                trace.aux_tapped_layers.push(l_u32);
            }

            let (used_p2p, used_nccl) = self.ctx.collective_allreduce_residual_norm(
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                total_tokens as i64,
                self.meta.hidden_size as i32,
                self.meta.post_norm_eps,
                plan.is_pure_decode,
            )?;
            if used_p2p {
                trace.p2p_allreduce_calls += 1;
            }
            if used_nccl {
                trace.nccl_allreduce_calls += 1;
            }
            trace.attn_layers_executed += 1;
            trace.layer_records.push(LayerExecRecord {
                layer_idx: l_u32,
                is_attention: true,
                ran_hc_sp_prefill: false,
                ran_ple_engram: false,
                ran_deepstack_inject: false,
                ran_gdn_chunked: false,
                ran_gdn_recurrent: false,
                ran_qsa_pipeline: false,
                ran_flash_attn_causal: is_global,
                ran_dcp_lse_reduce: false,
                ran_moe_watch_your_norms: false,
                ran_dense_mlp: true,
                used_p2p_allreduce: used_p2p,
                used_nccl_allreduce: used_nccl,
                tapped_aux_hidden: tapped,
            });
        }

        let mut next_token_ids = Vec::with_capacity(plan.sequences.len());
        let mut target_probs = Vec::with_capacity(plan.sequences.len());
        let mut emitted_tokens = Vec::with_capacity(plan.sequences.len());
        for seq in &plan.sequences {
            let last_tok = seq.token_ids.last().copied().unwrap_or(0);
            let (tok, prob) = mock_predict_next_token(
                ModelArch::MuseGlimmer15_30B,
                last_tok,
                seq.context_len,
                state_salt,
                self.meta.vocab_size as u32,
                &seq.sampling,
            );
            next_token_ids.push(tok);
            target_probs.push(prob);
            emitted_tokens.push(vec![tok]);
        }

        self.last_trace = trace;
        self.last_aux_hidden = aux_hidden;

        Ok(ForwardOutput {
            next_token_ids,
            target_probs,
            aux_hidden_layer_ids: MUSE_DFLASH2_TARGET_LAYERS.to_vec(),
            emitted_tokens,
            accepted_drafts: vec![0; plan.sequences.len()],
            committed_slot_idx: vec![0; plan.sequences.len()],
            next_drafts: vec![Vec::new(); plan.sequences.len()],
            emitted_logprobs: vec![Vec::new(); plan.sequences.len()],
        })
    }

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        let mut executed = 0usize;
        for op in ops {
            match *op {
                Pool3OpKind::Save {
                    block_hash,
                    gdn_state_slot: swa_ring_slot,
                    ckpt_slot,
                    token_offset,
                    ..
                } => {
                    if swa_ring_slot >= 0 && ckpt_slot >= 0 {
                        let ring_pos = self
                            .swa_ring_pos
                            .get(&(swa_ring_slot as usize))
                            .copied()
                            .unwrap_or(token_offset % MUSE_SWA_RING_CAP);
                        self.swa_ckpt_l1
                            .insert(ckpt_slot as usize, (block_hash, token_offset, ring_pos));
                        executed += 1;
                    }
                }
                Pool3OpKind::Restore {
                    block_hash,
                    gdn_state_slot: swa_ring_slot,
                    ple_state_slot,
                    ckpt_slot,
                    token_offset: explicit_offset,
                    from_host_payload,
                    ..
                } => {
                    if ckpt_slot >= 0 {
                        let token_offset = if explicit_offset > 0 {
                            explicit_offset
                        } else if ple_state_slot > 0 {
                            ple_state_slot as u32
                        } else {
                            0
                        };
                        let cslot = ckpt_slot as usize;
                        let mut entry = self.swa_ckpt_l1.get(&cslot).copied();
                        if from_host_payload
                            && entry.is_none_or(|(bh, off, _)| {
                                bh != block_hash || (token_offset != 0 && off != token_offset)
                            })
                        {
                            if let Some(&(off, pos)) = self.swa_ckpt_l2.get(&block_hash) {
                                if token_offset == 0 || off == token_offset {
                                    self.swa_ckpt_l1.insert(cslot, (block_hash, off, pos));
                                    entry = Some((block_hash, off, pos));
                                }
                            }
                        }
                        if let Some((_, off, pos)) = entry {
                            if token_offset == 0 || off == token_offset {
                                if swa_ring_slot >= 0 {
                                    self.swa_ring_pos.insert(swa_ring_slot as usize, pos);
                                }
                                executed += 1;
                            }
                        }
                    }
                }
                Pool3OpKind::Evict {
                    block_hash,
                    ckpt_slot,
                } => {
                    if ckpt_slot >= 0 {
                        if let Some((stored_hash, off, pos)) =
                            self.swa_ckpt_l1.remove(&(ckpt_slot as usize))
                        {
                            if self.max_swa_host_spill_slots > 0 {
                                let key = if block_hash != 0 {
                                    block_hash
                                } else {
                                    stored_hash
                                };
                                self.swa_ckpt_l2.insert(key, (off, pos));
                                executed += 1;
                            }
                        }
                    }
                }
            }
        }
        Ok(executed)
    }

    /// Mock PR #23 SWA boundary snapshot save/restore (`[tokens_u64, ring_pos_u32, rank_u32]`)
    /// matching `MuseGlimmerGpuRunner::transfer_swa_boundary` semantics for CPU/scheduler tests.
    fn transfer_swa_boundary(
        &mut self,
        slot: i32,
        tokens: usize,
        payload: &OnceLock<Vec<u8>>,
        save: bool,
    ) -> Result<bool> {
        let max_slots = (self.ctx.config.max_num_seqs as usize)
            .clamp(1, MAX_MUSE_SWA_RING_SLOTS as usize);
        if slot < 0 || slot as usize >= max_slots || tokens == 0 {
            return Ok(false);
        }
        let slot_u = slot as usize;
        if save {
            if payload.get().is_some() {
                return Ok(false);
            }
            let ring_pos = self
                .swa_ring_pos
                .get(&slot_u)
                .copied()
                .unwrap_or((tokens as u32) % MUSE_SWA_RING_CAP);
            let mut bytes = Vec::with_capacity(16);
            bytes.extend_from_slice(&(tokens as u64).to_le_bytes());
            bytes.extend_from_slice(&ring_pos.to_le_bytes());
            bytes.extend_from_slice(&self.ctx.rank.to_le_bytes());
            Ok(payload.set(bytes).is_ok())
        } else {
            let Some(data) = payload.get().filter(|d| d.len() == 16) else {
                return Ok(false);
            };
            let saved_tokens = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
            let saved_pos = u32::from_le_bytes(data[8..12].try_into().unwrap());
            let saved_rank = u32::from_le_bytes(data[12..16].try_into().unwrap());
            if saved_tokens != tokens || saved_rank != self.ctx.rank {
                return Ok(false);
            }
            self.swa_ring_pos.insert(slot_u, saved_pos);
            Ok(true)
        }
    }
}

/* ========================================================================= */
/* Unit Tests (Sharding, PackMeta, 7 Math Invariants, PR #23, Drifts D2-D10) */
/* ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::gemm::muse_humming_nvfp4_launch_policy;
    use crate::common::graph_io::{
        compute_block_table_upload_span, encode_muse_graph_bucket_key,
        select_decode_graph_ctx_tier, upload_block_table_row_delta, VerMetaSlab,
    };
    use crate::common::pack_io::{
        compute_model_pack_abi_u32, deserialize_json_with_null_f32_recovery,
        serialize_json_finite, PackLayoutFlags,
    };
    use crate::common::sampling::{
        build_token_logprob_entry_from_slice, BoundedPenaltyTracker, MIN_FINITE_LOGPROB,
    };
    use crate::common::vision_mrope::{
        collect_vision_scatter_ops, scatter_vision_embeds_bounded, vision_stage_chunk_rows,
        VISION_STAGE_MAX_BYTES,
    };
    use crate::common::weights::{
        f32_add_unit_offset_to_f16, f32_plain_to_f16, fuse_nvfp4_multi_scales,
    };
    use crate::context::KvPoolAddrs;
    use crate::models::muse::adaptive_spec::MuseAdaptiveDraftController;
    use crate::models::muse::config::{
        build_muse_prefill_subchunks, compute_muse_layer_workspace_bytes,
        compute_muse_max_prefill_chunk_tokens, compute_muse_multiseq_pingpong_split,
        compute_muse_prefill_pingpong_split, compute_muse_tp_shard_layout,
        muse_f32_to_fp8_e4m3fn, muse_fa2_verify_decode_splits, muse_global_kv_row_bytes,
        muse_p2p_postnorm_flags, muse_pack_fa2_decode_splits, muse_softcap_f32,
        muse_uniform_verify_m_from_lens, muse_verify_token_seq_len,
        resolve_muse_prefill_arena_bytes, resolve_muse_radix_slots_with_env, MUSE_ARENA_AUTO_MAX_BYTES,
        MUSE_ARENA_AUTO_MIN_BYTES, MUSE_DECODE_GRAPH_BUCKETS, MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
        MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS, MUSE_HEAD_DIM, MUSE_HIDDEN_SIZE,
        MUSE_MAX_DECODE_GRAPH_TOKENS, MUSE_MAX_PENALTY_TOKENS, MUSE_NUM_KV_HEADS,
        MUSE_NUM_SWA_LAYERS, MUSE_P2P_FUSED_MAX_ROWS, MUSE_PAGE_SIZE, MUSE_SWA_WINDOW,
        MUSE_VISION_STAGE_MAX_BYTES, MUSE_VOCAB_SIZE,
    };
    use crate::models::muse::forward::MuseGlimmerGpuRunner;
    use crate::models::muse::pack::{muse_pack_layout_flags, MuseGlimmerPackMeta};
    use crate::models::muse::ssd_v5::{
        build_muse_v5_checkpoint_manifest, muse_v5_contiguous_block_runs,
        muse_v5_export_request_id, muse_v5_group_identity, muse_v5_replica_group,
        resolve_muse_v5_identity_and_key, MuseV5SwaRingSnapshotMeta, MUSE_V5_BLOCKS_PER_BLOB,
    };
    use crate::models::muse::weights::{MuseSwaCheckpointBank, MuseSwaRingPool};
    use crate::spec::{MuseRollbackPlan, MuseSeqRollbackSpec};
    use sm75_aot_sys::types::sm75_fa2_d128_decode_scratch_bytes_56sm;
    use sm75_core::{
        KvCacheDType, ParallelTopology, QuantScheme, SamplingParams, SequenceStep, Sm75Config,
        VisionBatch,
    };
    use sm75_cuda::p2p::{
        select_prefill_fp16_ar_route_v2, P2pDmaMode, PrefillCollectiveRoute,
    };
    use sm75_cuda::{CudaRuntime, PinnedBuffer, StaticArena, DEFAULT_MOCK_T10_MEM_BYTES};
    use sm75_kvcache::{
        sha256_hex, AdmitOutcome, BlobRef, TicketId, V5DiskPrefixStore, V5WriteCoordinator,
    };
    use sm75_loader::{f16_bits_to_f32, fp8_e4m3fn_to_f32};
    use sm75_vision::{
        MuseVisionConfig, MuseVisionMode, MuseVisionTransformer, MAX_VISION_IMAGES,
    };
    use std::ffi::c_void;
    use std::sync::Arc;

    fn assert_send_sync_model<T: ModelForward + Send + Sync>() {}

    #[test]
    fn muse_glimmer_runners_satisfy_model_forward_send_sync() {
        assert_send_sync_model::<MuseGlimmerGpuRunner>();
        assert_send_sync_model::<MuseGlimmerModel>();
    }

    #[test]
    fn muse_swa_checkpoint_bank_save_spill_l2_promote_and_restore_bit_exact() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let num_swa_layers = 2usize;
        let swa_ring_cap = 16usize;
        let swa_row_bytes = 32usize;
        let max_swa_slots = 2usize;
        let seq_bytes = swa_ring_cap * swa_row_bytes;

        let mut k_rings = Vec::with_capacity(num_swa_layers);
        let mut v_rings = Vec::with_capacity(num_swa_layers);
        for _ in 0..num_swa_layers {
            k_rings.push(rt.alloc_device(max_swa_slots * seq_bytes).unwrap());
            v_rings.push(rt.alloc_device(max_swa_slots * seq_bytes).unwrap());
        }
        let pat_k0: Vec<u8> = (0..seq_bytes).map(|i| ((i * 3 + 7) & 0xFF) as u8).collect();
        let pat_v0: Vec<u8> = (0..seq_bytes).map(|i| ((i * 5 + 11) & 0xFF) as u8).collect();
        let pat_k1: Vec<u8> = (0..seq_bytes).map(|i| ((i * 7 + 19) & 0xFF) as u8).collect();
        let pat_v1: Vec<u8> = (0..seq_bytes).map(|i| ((i * 11 + 23) & 0xFF) as u8).collect();
        unsafe {
            rt.memcpy_h2d_async(k_rings[0].raw_mut_ptr(), &pat_k0, &stream)
                .unwrap();
            rt.memcpy_h2d_async(v_rings[0].raw_mut_ptr(), &pat_v0, &stream)
                .unwrap();
            rt.memcpy_h2d_async(k_rings[1].raw_mut_ptr(), &pat_k1, &stream)
                .unwrap();
            rt.memcpy_h2d_async(v_rings[1].raw_mut_ptr(), &pat_v1, &stream)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let swa_pool = MuseSwaRingPool::Owned { k_rings, v_rings };

        // Bank with 2 GPU slots and 2 L2 HostStateSlab slots (`0 B` pinned at startup).
        let mut bank = MuseSwaCheckpointBank::new(num_swa_layers, swa_ring_cap, swa_row_bytes, 2, 2);
        assert_eq!(bank.host_pinned_bytes(), 0);

        // 1. Save swa_ring_slot 0 -> GPU ckpt_slot 0 at offset 48.
        assert!(bank
            .save_from_swa_pool(&rt, &stream, &swa_pool, max_swa_slots, 0, 0, 48, 0xCAFE_0048)
            .unwrap());
        assert!(bank.has_committed(0, 48));
        assert!(!bank.has_committed(0, 64));

        // 2. Evict GPU ckpt_slot 0 -> spills D2H into lazy-pinned HostStateSlab.
        assert!(bank
            .spill_slot_to_host(&rt, &stream, Some(0xCAFE_0048), 0)
            .unwrap());
        assert!(!bank.has_committed(0, 48));
        assert!(bank.has_host_spill(0xCAFE_0048));
        assert!(bank.host_pinned_bytes() > 0);

        // 3. Promote from L2 Host -> GPU ckpt_slot 1 -> restore D2D into live swa_ring_slot 1.
        assert!(bank
            .restore_to_swa_pool(
                &rt,
                &stream,
                &swa_pool,
                max_swa_slots,
                1,
                1,
                48,
                0xCAFE_0048,
                true,
            )
            .unwrap());
        stream.synchronize().unwrap();

        // 4. Verify bit-exact K/V bytes in live swa_ring_slot 1 across all SWA layers.
        let (k0_ptr, v0_ptr) = swa_pool.layer_ptrs(0);
        let (k1_ptr, v1_ptr) = swa_pool.layer_ptrs(1);
        let mut got_k0 = vec![0u8; seq_bytes];
        let mut got_v0 = vec![0u8; seq_bytes];
        let mut got_k1 = vec![0u8; seq_bytes];
        let mut got_v1 = vec![0u8; seq_bytes];
        unsafe {
            rt.memcpy_d2h_async(
                &mut got_k0,
                (k0_ptr as *const u8).add(seq_bytes) as *const c_void,
                &stream,
            )
            .unwrap();
            rt.memcpy_d2h_async(
                &mut got_v0,
                (v0_ptr as *const u8).add(seq_bytes) as *const c_void,
                &stream,
            )
            .unwrap();
            rt.memcpy_d2h_async(
                &mut got_k1,
                (k1_ptr as *const u8).add(seq_bytes) as *const c_void,
                &stream,
            )
            .unwrap();
            rt.memcpy_d2h_async(
                &mut got_v1,
                (v1_ptr as *const u8).add(seq_bytes) as *const c_void,
                &stream,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(got_k0, pat_k0);
        assert_eq!(got_v0, pat_v0);
        assert_eq!(got_k1, pat_k1);
        assert_eq!(got_v1, pat_v1);

        // 5. Bank with `max_host_spill_slots == 0` returns `Ok(false)` on spill (fail-closed).
        let mut no_l2 = MuseSwaCheckpointBank::new(num_swa_layers, swa_ring_cap, swa_row_bytes, 1, 0);
        assert!(no_l2
            .save_from_swa_pool(&rt, &stream, &swa_pool, max_swa_slots, 0, 0, 48, 0xBEEF)
            .unwrap());
        assert!(!no_l2
            .spill_slot_to_host(&rt, &stream, Some(0xBEEF), 0)
            .unwrap());
        assert_eq!(no_l2.host_spill_len(), 0);
    }

    #[test]
    fn muse_pr23_transfer_swa_boundary_and_radix_slots_config_precedence() {
        // 1. PR #23 typed `config.muse_radix_slots` precedence over `SM75_MUSE_RADIX_SLOTS` env.
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            enable_prefix_caching: true,
            max_num_seqs: 4,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, None), 0);
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, Some("4")), 4);
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, Some("99")), 16);
        cfg.muse_radix_slots = 6;
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, Some("2")), 6);
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, None), 6);

        // 2. B7-N7 handoff: `MuseGlimmerModel::allocated_swa_ckpt_slots(&self) -> usize`
        //    and PR #23 `ModelForward::transfer_swa_boundary` save/restore roundtrip.
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let ctx = ModelExecutionContext::new(cfg.clone(), 0, 0, Arc::clone(&rt), None).unwrap();
        let mut model = MuseGlimmerModel::new(ctx).unwrap();
        assert_eq!(model.allocated_swa_ckpt_slots(), 4);

        let step = StepPlan {
            step_id: 1,
            sequences: vec![SequenceStep {
                seq_id: 10,
                token_ids: vec![11, 12, 13],
                context_len: 4096,
                is_prefill: true,
                swa_ring_slot: 0,
                ..Default::default()
            }],
            total_tokens: 3,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        model.forward_step(&step).unwrap();
        let expected_pos = 4096 % MUSE_SWA_RING_CAP;
        assert_eq!(model.swa_ring_pos_for_slot(0), Some(expected_pos));

        let payload = OnceLock::new();
        assert!(model
            .transfer_swa_boundary(0, 4096, &payload, true)
            .unwrap());
        assert!(payload.get().is_some());
        // Duplicate save on an already populated OnceLock returns Ok(false).
        assert!(!model
            .transfer_swa_boundary(0, 4096, &payload, true)
            .unwrap());
        // Invalid slot or zero tokens returns Ok(false).
        assert!(!model
            .transfer_swa_boundary(-1, 4096, &payload, false)
            .unwrap());
        assert!(!model
            .transfer_swa_boundary(0, 0, &payload, false)
            .unwrap());
        // Restore into a fresh slot 1 restores the exact saved SWA ring position.
        assert!(model
            .transfer_swa_boundary(1, 4096, &payload, false)
            .unwrap());
        assert_eq!(model.swa_ring_pos_for_slot(1), Some(expected_pos));
        // Mismatched token length is rejected cleanly.
        assert!(!model
            .transfer_swa_boundary(1, 8192, &payload, false)
            .unwrap());
    }

    #[test]
    fn muse_d2_finite_logprobs_and_d7_d8_graph_io_contracts() {
        // Drift D2: strictly finite clamped logprobs (NEVER `f32::NEG_INFINITY` or JSON `null`!).
        let entry = build_token_logprob_entry_from_slice(
            777,
            &[10, 20, 30],
            &[f32::NEG_INFINITY, f32::NAN, 1.5],
            f32::NAN,
            3,
        );
        assert!(entry.logprob.is_finite());
        assert!(entry.logprob >= MIN_FINITE_LOGPROB && entry.logprob <= 0.0);
        for &(_, lp) in &entry.top_logprobs {
            assert!(lp.is_finite());
            assert!(lp >= MIN_FINITE_LOGPROB && lp <= 0.0);
        }
        let json = serde_json::to_string(&entry).unwrap();
        assert!(!json.contains("null"), "finite logprob JSON must not contain null: {json}");

        // Drift D7: `VerMetaSlab` + incremental `upload_block_table_row_delta` (0 B unchanged, 4 B append).
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut slab = VerMetaSlab::allocate(&rt, &stream, 64, 16).unwrap();
        let lay = slab.layout;
        slab.write_host_slice(lay.off_token_ids, &[101i32, 102i32]);
        unsafe {
            slab.upload_async(&rt, &stream, false).unwrap();
        }
        let max_bt = 8usize;
        let d_bt = rt.alloc_device(2 * max_bt * 4).unwrap();
        let mut h_bt = PinnedBuffer::new(Arc::clone(&rt), 2 * max_bt * 4).unwrap();
        let mut bt_lens = vec![0usize; 2];
        unsafe {
            assert_eq!(
                upload_block_table_row_delta(&rt, &stream, &d_bt, &mut h_bt, &mut bt_lens, 0, max_bt, &[5, 6])
                    .unwrap(),
                2
            );
            // Unchanged -> 0 words copied!
            assert_eq!(
                upload_block_table_row_delta(&rt, &stream, &d_bt, &mut h_bt, &mut bt_lens, 0, max_bt, &[5, 6])
                    .unwrap(),
                0
            );
            // Single page append -> 1 word (4 B) copied!
            assert_eq!(
                upload_block_table_row_delta(
                    &rt,
                    &stream,
                    &d_bt,
                    &mut h_bt,
                    &mut bt_lens,
                    0,
                    max_bt,
                    &[5, 6, 7]
                )
                .unwrap(),
                1
            );
            // Mid-table swap -> full 3-word re-upload!
            assert_eq!(
                upload_block_table_row_delta(
                    &rt,
                    &stream,
                    &d_bt,
                    &mut h_bt,
                    &mut bt_lens,
                    0,
                    max_bt,
                    &[5, 99, 7]
                )
                .unwrap(),
                3
            );
        }
        assert_eq!(
            compute_block_table_upload_span(&[5, 99, 7], &[5, 99, 7, -1], 3, 3),
            (3, 3)
        );

        // Drift D8: full 8-tier decode graph buckets covering beyond 4096 up to 1M.
        assert_eq!(select_decode_graph_ctx_tier(256, 1_048_576), Some((0, 256)));
        assert_eq!(select_decode_graph_ctx_tier(4096, 1_048_576), Some((2, 4096)));
        assert_eq!(select_decode_graph_ctx_tier(16_384, 1_048_576), Some((3, 16_384)));
        assert_eq!(select_decode_graph_ctx_tier(65_536, 1_048_576), Some((4, 65_536)));
        assert_eq!(select_decode_graph_ctx_tier(262_144, 1_048_576), Some((6, 262_144)));
        assert_eq!(
            select_decode_graph_ctx_tier(1_048_576, 1_048_576),
            Some((7, 1_048_576))
        );
        let k_t2 = encode_muse_graph_bucket_key(1, 1, 1, 1, false, false, 2);
        let k_t4 = encode_muse_graph_bucket_key(1, 1, 1, 1, false, false, 4);
        let k_t7 = encode_muse_graph_bucket_key(1, 1, 1, 1, false, false, 7);
        assert_ne!(k_t2, k_t4);
        assert_ne!(k_t4, k_t7);
    }

    #[test]
    fn muse_tp1_2_4_8_sharding_kv_replica_group_and_lm_head_64_align_exact() {
        let s1 = compute_muse_tp_shard_layout(0, 1, MUSE_VOCAB_SIZE).unwrap();
        assert_eq!(s1.q_local, 32);
        assert_eq!(s1.kv_local, 2);
        assert_eq!(s1.kv_replica_group, 1);
        assert_eq!(s1.kv_head_idx, 0);
        assert_eq!(s1.qkv_gate_dim_local, 8704);
        assert_eq!(s1.gate_offset, 4608);
        assert_eq!(s1.inter_local, 19968);
        assert_eq!(s1.gate_up_dim_local, 39936);
        assert_eq!(
            (s1.vocab_offset, s1.vocab_local, s1.vocab_end),
            (0, 202_048, 202_048)
        );

        let tp2_vocabs: Vec<usize> = (0..2)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 2, MUSE_VOCAB_SIZE).unwrap();
                assert_eq!(
                    (s.q_local, s.kv_local, s.kv_replica_group, s.kv_head_idx),
                    (16, 1, 1, r)
                );
                assert_eq!(
                    (
                        s.qkv_gate_dim_local,
                        s.gate_offset,
                        s.inter_local,
                        s.gate_up_dim_local
                    ),
                    (4352, 2304, 9984, 19968)
                );
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(tp2_vocabs, vec![101_056, 100_992]);
        assert_eq!(tp2_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        let tp4_vocabs: Vec<usize> = (0..4)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 4, MUSE_VOCAB_SIZE).unwrap();
                let topo = ParallelTopology {
                    tp: 4,
                    ep: 1,
                    dcp: 1,
                    dp: 1,
                };
                assert_eq!(s.kv_replica_group, topo.kv_head_replica_group(2) as usize);
                assert_eq!(s.kv_local, topo.local_kv_heads(2) as usize);
                assert_eq!(s.kv_head_idx, r / 2);
                assert_eq!(
                    (s.q_local, s.kv_local, s.qkv_gate_dim_local, s.gate_offset),
                    (8, 1, 2304, 1280)
                );
                assert_eq!((s.inter_local, s.gate_up_dim_local), (4992, 9984));
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(tp4_vocabs, vec![50_560, 50_496, 50_496, 50_496]);
        assert_eq!(tp4_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        let tp8_vocabs: Vec<usize> = (0..8)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 8, MUSE_VOCAB_SIZE).unwrap();
                let topo = ParallelTopology {
                    tp: 8,
                    ep: 1,
                    dcp: 1,
                    dp: 1,
                };
                assert_eq!(s.kv_replica_group, topo.kv_head_replica_group(2) as usize);
                assert_eq!(s.kv_local, topo.local_kv_heads(2) as usize);
                assert_eq!(s.kv_head_idx, r / 4);
                assert_eq!(
                    (s.q_local, s.kv_local, s.qkv_gate_dim_local, s.gate_offset),
                    (4, 1, 1280, 768)
                );
                assert_eq!((s.inter_local, s.gate_up_dim_local), (2496, 4992));
                assert_eq!(s.inter_local % 64, 0);
                assert_eq!(s.inter_local % 128, 64);
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(
            tp8_vocabs,
            vec![25_280, 25_280, 25_280, 25_280, 25_280, 25_216, 25_216, 25_216]
        );
        assert_eq!(tp8_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        assert!(compute_muse_tp_shard_layout(0, 3, MUSE_VOCAB_SIZE).is_err());
        assert!(compute_muse_tp_shard_layout(4, 4, MUSE_VOCAB_SIZE).is_err());
    }

    #[test]
    fn muse_pack_meta_serde_roundtrip() {
        let meta = MuseRuntimeMeta::default();
        let shard = compute_muse_tp_shard_layout(1, 4, MUSE_VOCAB_SIZE).unwrap();
        let pack_meta = MuseGlimmerPackMeta::from_runtime(&meta, &shard, true, 0.015_625);
        let json = serialize_json_finite(&pack_meta).unwrap();
        let text = std::str::from_utf8(&json).unwrap();
        assert!(!text.contains("null"));
        let decoded: MuseGlimmerPackMeta =
            deserialize_json_with_null_f32_recovery(&json).unwrap();
        assert_eq!(decoded, pack_meta);
        assert_eq!(decoded.num_layers, 52);
        assert_eq!(decoded.swa_layer_count, 39);
        assert_eq!(decoded.global_layer_count, 13);
        assert_eq!(decoded.qkv_gate_dim_local, 2304);
        assert_eq!(decoded.vocab_local, 50_496);
        assert!(decoded.embed_is_nvfp4);
        assert!((decoded.post_norm_eps - 1e-8).abs() < 1e-12);

        // Drift D10: `PackLayoutFlags` roundtrip & finite `PackQuantSummary`.
        let flags = muse_pack_layout_flags();
        let abi_word = compute_model_pack_abi_u32(flags);
        assert_eq!(PackLayoutFlags::from_abi_u32(abi_word), flags);
        let qsum = pack_meta.quant_summary();
        assert!(qsum.min_sqnr_db.is_finite());
        assert_eq!(qsum.quantized_tensors, 0);
    }

    #[test]
    fn muse_seven_hidden_mathematical_invariants_verified() {
        let meta = MuseRuntimeMeta::default();
        let geom = ModelGeometry::muse_glimmer_1_5_30b();

        assert!(meta.has_embed_norm);
        assert!(geom.has_embed_norm);
        assert!((meta.rms_norm_eps - 1e-5).abs() < 1e-12);
        assert_eq!(MUSE_DFLASH2_TARGET_LAYERS, [1, 13, 25, 37, 49]);
        assert!(meta.use_gemma_layer_norm_offset);
        assert!(geom.use_gemma_layer_norm_offset);
        assert!((meta.post_norm_eps - 1e-8).abs() < 1e-12);
        assert!((geom.post_norm_eps - 1e-8).abs() < 1e-12);

        let raw_w = [-0.5f32, 0.0, 0.25];
        let gemma_f16: Vec<f32> = f32_add_unit_offset_to_f16(&raw_w)
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let plain_f16: Vec<f32> = f32_plain_to_f16(&raw_w)
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        assert_eq!(gemma_f16, vec![0.5, 1.0, 1.25]);
        assert_eq!(plain_f16, vec![-0.5, 0.0, 0.25]);

        let s_q = [muse_f32_to_fp8_e4m3fn(4.0)];
        let s_k = [muse_f32_to_fp8_e4m3fn(8.0)];
        let s_v = [muse_f32_to_fp8_e4m3fn(2.0)];
        let s_g = [muse_f32_to_fp8_e4m3fn(16.0)];
        let (fused, s2_f) =
            fuse_nvfp4_multi_scales(&[(&s_q, 0.25), (&s_k, 0.5), (&s_v, 1.0), (&s_g, 0.125)]);
        assert!((s2_f - 1.0).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(fused[0]) * s2_f - 1.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[1]) * s2_f - 4.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[2]) * s2_f - 2.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[3]) * s2_f - 2.0).abs() < 1e-4);

        assert_eq!(meta.num_layers, 52);
        assert_eq!(meta.swa_layer_count(), 39);
        assert_eq!(meta.global_layer_count(), 13);
        assert!((meta.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((meta.rope_theta - 500_000.0).abs() < 1e-3);
        for l in 0..52 {
            if l % 4 == 3 {
                assert!(meta.is_global_layer(l));
                assert!(!meta.layer_apply_rope(l));
                assert_eq!(meta.layer_window_left(l), -1);
            } else {
                assert!(meta.is_swa_layer(l));
                assert!(meta.layer_apply_rope(l));
                assert_eq!(meta.layer_window_left(l), 2047);
            }
        }

        assert!(meta.has_attn_gate);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Fp16, 128), 256);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Fp8, 128), 128);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Nvfp4, 128), 72);

        assert!((meta.output_multiplier - 0.196_116_135_138_184_04).abs() < 1e-7);
        assert!((meta.final_logit_softcapping - 20.0).abs() < 1e-6);
        let y0 = muse_softcap_f32(0.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_small = muse_softcap_f32(10.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_big = muse_softcap_f32(1000.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_neg = muse_softcap_f32(-1000.0, meta.output_multiplier, meta.final_logit_softcapping);
        assert!(y0.abs() < 1e-7);
        assert!(y_small > y0 && y_big > y_small);
        assert!((y_big - 20.0).abs() < 1e-3);
        assert!((y_neg + 20.0).abs() < 1e-3);
    }

    #[test]
    fn muse_mock_model_runs_52_layers_with_swa_ring_and_dflash2_taps() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            topology: ParallelTopology {
                tp: 4,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let mut comms = rt.init_nccl_comms(&[0, 1, 2, 3]).unwrap();
        let pools = KvPoolAddrs {
            main_attention: 0x1000,
            swa_ring: 0x2000,
            ..Default::default()
        };
        assert_eq!(pools.ptr_for(KvPoolKind::SwaRing) as usize, 0x2000);

        let ctx = ModelExecutionContext::new(cfg, 0, 0, Arc::clone(&rt), None)
            .unwrap()
            .with_kv_pools(pools)
            .with_swa_ring_slots(vec![0, 1])
            .with_nccl_comm(comms.remove(0));
        let mut model = MuseGlimmerModel::new(ctx).unwrap();

        let decode_plan = StepPlan {
            step_id: 7,
            sequences: vec![SequenceStep {
                seq_id: 42,
                token_ids: vec![1234],
                context_len: 128,
                is_prefill: false,
                block_table: vec![0, 1, 2, 3, 4, 5, 6, 7],
                slot_mapping: vec![127],
                swa_ring_slot: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 16,
                    ..Default::default()
                },
                ..Default::default()
            }],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let out = model.forward_step(&decode_plan).unwrap();
        assert_eq!(out.next_token_ids.len(), 1);
        assert_eq!(out.aux_hidden_layer_ids, MUSE_DFLASH2_TARGET_LAYERS);

        let tr = model.last_trace();
        assert_eq!(tr.layer_records.len(), 52);
        assert_eq!(tr.attn_layers_executed, 52);
        assert_eq!(tr.aux_tapped_layers, MUSE_DFLASH2_TARGET_LAYERS);
        assert_eq!(tr.p2p_allreduce_calls, 52);
        assert_eq!(tr.nccl_allreduce_calls, 0);
        let global_cnt = tr
            .layer_records
            .iter()
            .filter(|r| r.ran_flash_attn_causal)
            .count();
        assert_eq!(global_cnt, 13);

        let mut oob_plan = decode_plan.clone();
        oob_plan.sequences[0].swa_ring_slot = MAX_MUSE_SWA_RING_SLOTS as i32;
        assert!(model.forward_step(&oob_plan).is_err());
    }

    #[test]
    fn muse_prefill_arena_dynamic_sizing_and_slab_reuse_prevent_oom() {
        let mib = 1024 * 1024usize;
        let min_kv_floor = 512 * mib;
        for tp in [1usize, 2, 4, 8] {
            let shard = compute_muse_tp_shard_layout(0, tp, MUSE_VOCAB_SIZE).unwrap();
            let auto_bytes = resolve_muse_prefill_arena_bytes(
                MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
                &shard,
                8 * 1024 * mib,
                min_kv_floor,
                Some("auto"),
            );
            assert!(
                auto_bytes >= MUSE_ARENA_AUTO_MIN_BYTES && auto_bytes <= MUSE_ARENA_AUTO_MAX_BYTES,
                "TP={tp} auto arena {auto_bytes} must lie in [256 MiB, 384 MiB]"
            );
            let peak_2048 = compute_muse_layer_workspace_bytes(2048, &shard, MUSE_HIDDEN_SIZE);
            assert!(auto_bytes > peak_2048);
            let max_chunk =
                compute_muse_max_prefill_chunk_tokens(auto_bytes, &shard, MUSE_HIDDEN_SIZE);
            assert_eq!(max_chunk, 2048);
            let explicit = resolve_muse_prefill_arena_bytes(
                2048,
                &shard,
                8 * 1024 * mib,
                min_kv_floor,
                Some("320"),
            );
            assert_eq!(explicit, 320 * mib);
            let tight = resolve_muse_prefill_arena_bytes(
                2048,
                &shard,
                700 * mib,
                min_kv_floor,
                Some("512"),
            );
            assert_eq!(tight, 188 * mib);
        }
    }

    #[test]
    fn muse_swa_ring_cap_2064_wrap_safety_and_prefill_subchunking() {
        let meta = MuseRuntimeMeta::default();
        assert_eq!(MUSE_SWA_RING_CAP, 2064);
        assert_eq!(MAX_MUSE_SWA_RING_SLOTS, 64);
        assert_eq!(meta.swa_ring_cap, 2064);
        assert_eq!(meta.layer_window_left(0), 2047);

        let tp4 = compute_muse_tp_shard_layout(0, 4, MUSE_VOCAB_SIZE).unwrap();
        let slot_bytes =
            MUSE_NUM_SWA_LAYERS * 2 * meta.swa_ring_cap * tp4.kv_local * MUSE_HEAD_DIM * 2;
        assert_eq!(slot_bytes, 41_213_952);

        assert!(meta.is_swa_ring_write_wrap_safe(0, 2048));
        assert!(meta.is_swa_ring_write_wrap_safe(2048, 1));
        assert!(meta.is_swa_ring_write_wrap_safe(2048, 16));
        assert!(meta.is_swa_ring_write_wrap_safe(65_536, 16));
        assert!(!meta.is_swa_ring_write_wrap_safe(2048, 2048));

        let big_plan = StepPlan {
            step_id: 99,
            sequences: vec![SequenceStep {
                seq_id: 1,
                token_ids: (0..5000u32).collect(),
                context_len: 5000,
                is_prefill: true,
                is_final_prefill_chunk: true,
                swa_ring_slot: 0,
                ..Default::default()
            }],
            total_tokens: 5000,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let chunks = build_muse_prefill_subchunks(&big_plan, 2048, 2048);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].0.sequences[0].token_ids.len(), 2048);
        assert_eq!(chunks[0].0.sequences[0].context_len, 2048);
        assert!(!chunks[0].0.sequences[0].is_final_prefill_chunk);
        assert_eq!(chunks[1].0.sequences[0].token_ids.len(), 2048);
        assert_eq!(chunks[1].0.sequences[0].context_len, 4096);
        assert!(!chunks[1].0.sequences[0].is_final_prefill_chunk);
        assert_eq!(chunks[2].0.sequences[0].token_ids.len(), 904);
        assert_eq!(chunks[2].0.sequences[0].context_len, 5000);
        assert!(chunks[2].0.sequences[0].is_final_prefill_chunk);
    }

    #[test]
    fn muse_p2p_dma_mode_alignment_and_copy_engine_route() {
        assert_eq!(
            crate::context::env_enable_p2p_dma(),
            P2pDmaMode::from_env().is_enabled_or_auto()
        );
        let non_switch = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            false,
            true,
            true,
            2,
            true,
            true,
            true,
            false,
        );
        assert_eq!(non_switch, PrefillCollectiveRoute::HostPinnedPipe);

        let switch_mesh = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            true,
            true,
            true,
            2,
            true,
            true,
            true,
            false,
        );
        assert_eq!(switch_mesh, PrefillCollectiveRoute::Tp4DirectRsPush4);

        let copy_dma = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            false,
            false,
            false,
            2,
            false,
            false,
            false,
            true,
        );
        assert_eq!(copy_dma, PrefillCollectiveRoute::CopyEngineDma);

        let disabled = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Disabled,
            4,
            6656 * 32,
            true,
            true,
            true,
            2,
            true,
            true,
            true,
            true,
        );
        assert_eq!(disabled, PrefillCollectiveRoute::NcclFp16);
    }

    #[test]
    fn muse_humming_nvfp4_stream_k_decode_and_bm64_prefill_policy() {
        for m in [1usize, 2, 4, 8, 16] {
            for n in [1280usize, 2048, 2304, 2560, 3072, 3584, 4352, 6656, 9984, 50560] {
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 56, true, false), (0, 16));
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 56, false, false), (0, 16));
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 40, true, false), (0, 16));
            }
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 2304, 56, true, true), (1, 0));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, true), (1, 0));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, false, true), (0, 16));
        }
        for m in [17usize, 24, 32, 33, 64, 128, 512, 2048] {
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 2304, 56, true, false), (0, 64));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, false), (0, 64));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, true), (0, 64));
        }
    }

    #[test]
    fn muse_gate3_p2p_bit2_flags_verify_split_kv_and_pingpong_split_invariants() {
        let tp4_needed_bytes = 2 * 4 * MUSE_P2P_FUSED_MAX_ROWS * MUSE_HIDDEN_SIZE * 2;
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            3
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 16, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            3
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes - 2),
            1
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 17, MUSE_HIDDEN_SIZE, tp4_needed_bytes * 4),
            1
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 1, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes * 4),
            1
        );
        assert_eq!(
            muse_p2p_postnorm_flags(false, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            2
        );
        assert_eq!(
            muse_p2p_postnorm_flags(false, 4, 17, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            0
        );

        assert_eq!(MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS, 1792);
        assert_eq!(MUSE_DECODE_GRAPH_BUCKETS, [1, 2, 3, 4, 8, 16]);
        assert_eq!(muse_fa2_verify_decode_splits(1, 56, false), 56);
        assert_eq!(muse_fa2_verify_decode_splits(1, 56, true), 112);
        assert_eq!(muse_fa2_verify_decode_splits(2, 56, false), 28);
        assert_eq!(muse_fa2_verify_decode_splits(2, 56, true), 56);
        assert_eq!(muse_fa2_verify_decode_splits(4, 56, false), 14);
        assert_eq!(muse_fa2_verify_decode_splits(4, 56, true), 28);
        assert_eq!(muse_fa2_verify_decode_splits(8, 56, false), 7);
        assert_eq!(muse_fa2_verify_decode_splits(8, 56, true), 14);
        assert_eq!(muse_fa2_verify_decode_splits(16, 56, false), 4);
        assert_eq!(muse_fa2_verify_decode_splits(16, 56, true), 7);
        assert_eq!(muse_fa2_verify_decode_splits(32, 56, false), 2);
        assert_eq!(muse_fa2_verify_decode_splits(32, 56, true), 4);
        assert_eq!(muse_fa2_verify_decode_splits(64, 56, false), 2);
        assert_eq!(muse_fa2_verify_decode_splits(64, 56, true), 2);
        assert_eq!(muse_fa2_verify_decode_splits(1, 40, false), 40);
        assert_eq!(muse_fa2_verify_decode_splits(1, 40, true), 80);
        assert_eq!(muse_fa2_verify_decode_splits(4, 40, false), 10);
        assert_eq!(muse_fa2_verify_decode_splits(1, 68, false), 68);
        assert_eq!(muse_fa2_verify_decode_splits(1, 68, true), 128);
        assert_eq!(muse_fa2_verify_decode_splits(4, 68, false), 17);

        for num_sms in [40u32, 56, 68] {
            for q_local in [4usize, 8, 16, 32] {
                let graph_scratch_cap = sm75_fa2_d128_decode_scratch_bytes_56sm(
                    MUSE_MAX_DECODE_GRAPH_TOKENS,
                    q_local,
                    28,
                );
                for long_ctx in [false, true] {
                    for t in 1..=MUSE_MAX_DECODE_GRAPH_TOKENS {
                        let s = muse_fa2_verify_decode_splits(t, num_sms, long_ctx) as usize;
                        assert!(t * s >= num_sms as usize);
                        assert!(t * s <= MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS);
                        assert!(
                            sm75_fa2_d128_decode_scratch_bytes_56sm(t, q_local, s)
                                <= graph_scratch_cap
                        );
                    }
                }
            }
        }
        assert_eq!(muse_pack_fa2_decode_splits(56, 0), 56);
        assert_eq!(muse_pack_fa2_decode_splits(112, 1), 112);
        assert_eq!(muse_pack_fa2_decode_splits(112, 2), 112 | (2 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(112, 16), 112 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(128, 16), 128 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(200, 16), 128 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(28, 17), 28);
        assert_eq!(muse_uniform_verify_m_from_lens(&[]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[1, 1, 1, 1]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[16]), 16);
        assert_eq!(muse_uniform_verify_m_from_lens(&[16, 16, 16, 16]), 16);
        assert_eq!(muse_uniform_verify_m_from_lens(&[8, 8, 4, 8]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[17, 17]), 0);
        assert_eq!(muse_verify_token_seq_len(0), 1);
        assert_eq!(muse_verify_token_seq_len(8191), 8192);
        assert_eq!(muse_verify_token_seq_len(131_071), 131_072);

        let hp_cap = 4096 * MUSE_HIDDEN_SIZE;
        assert_eq!(
            compute_muse_prefill_pingpong_split(511, MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(512, MUSE_HIDDEN_SIZE, hp_cap),
            Some((256, 256))
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(1024, MUSE_HIDDEN_SIZE, hp_cap),
            Some((512, 512))
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(2048, MUSE_HIDDEN_SIZE, hp_cap),
            Some((1024, 1024))
        );
        let (ta, tb) =
            compute_muse_prefill_pingpong_split(1500, MUSE_HIDDEN_SIZE, hp_cap).unwrap();
        assert_eq!(ta + tb, 1500);
        assert_eq!(ta % 64, 0);
        assert!(ta >= 128 && tb >= 128);
        assert_eq!(
            compute_muse_prefill_pingpong_split(2048, MUSE_HIDDEN_SIZE, 1023 * MUSE_HIDDEN_SIZE),
            None
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[512, 512, 512, 512], MUSE_HIDDEN_SIZE, hp_cap),
            Some((2, 1024, 1024, 512, 512))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[256, 256], MUSE_HIDDEN_SIZE, hp_cap),
            Some((1, 256, 256, 256, 256))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[128, 384, 512], MUSE_HIDDEN_SIZE, hp_cap),
            Some((2, 512, 512, 384, 512))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[64, 64, 64, 64], MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[512], MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(
                &[1024, 1024, 1024, 1024],
                MUSE_HIDDEN_SIZE,
                2047 * MUSE_HIDDEN_SIZE
            ),
            None
        );
    }

    #[test]
    fn muse_dflash2_rollback_plan_adaptive_buckets_and_graph_key_disambiguation() {
        let rb = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 3,
                pre_verify_len: 4096,
                verify_width: 16,
                accepted_drafts: 5,
                remaining_output_budget: None,
                verify_row_offset: 0,
            },
            MUSE_PAGE_SIZE as u32,
            MUSE_SWA_WINDOW as u32,
            MUSE_SWA_RING_CAP,
        )
        .unwrap();
        assert_eq!(rb.keep, 6);
        assert_eq!(rb.discard, 10);
        assert_eq!(rb.committed_len, 4102);
        assert!(rb.swa_ring.wrap_safe);
        assert_eq!(rb.swa_ring.new_ring_cursor, 4102 % MUSE_SWA_RING_CAP);

        let mut ctrl = MuseAdaptiveDraftController::new(true, 15, 16);
        let d1 = ctrl.select_decision(&[1], true, 15, |vw| vw <= 64);
        assert_eq!(d1.draft_width, 15);
        let d8 = ctrl.select_decision(&[1, 2, 3, 4, 5, 6, 7, 8], true, 15, |vw| 8 * vw <= 64);
        assert_eq!(d8.draft_width, 7);
        let d16 = ctrl.select_decision(
            &(1..=16u64).collect::<Vec<_>>(),
            true,
            15,
            |vw| 16 * vw <= 64,
        );
        assert_eq!(d16.draft_width, 3);

        // Drift D8: CUDA Graph bucket key disambiguates `max_q_len`, `extract_k`, AND all 8 `ctx_tier`s.
        let k_a = encode_muse_graph_bucket_key(6, 2, 3, 1, true, false, 0);
        let k_b = encode_muse_graph_bucket_key(6, 2, 5, 1, true, false, 0);
        let k_c = encode_muse_graph_bucket_key(6, 2, 3, 32, true, true, 0);
        let k_d = encode_muse_graph_bucket_key(6, 2, 3, 64, true, true, 0);
        let k_e = encode_muse_graph_bucket_key(6, 2, 3, 1, true, false, 4);
        let k_f = encode_muse_graph_bucket_key(6, 2, 3, 1, true, false, 7);
        assert_ne!(k_a, k_b);
        assert_ne!(k_c, k_d);
        assert_ne!(k_a, k_c);
        assert_ne!(k_a, k_e);
        assert_ne!(k_e, k_f);
    }

    #[test]
    fn muse_v5_ssd_leader_only_tp4_manifest_and_dual_pool_swa_ring_roundtrip() {
        use sm75_core::config::SsdPrefixCacheConfig;

        let g0_r0 = muse_v5_replica_group(0, 4, MUSE_NUM_KV_HEADS as u32);
        let g0_r1 = muse_v5_replica_group(1, 4, MUSE_NUM_KV_HEADS as u32);
        let g1_r2 = muse_v5_replica_group(2, 4, MUSE_NUM_KV_HEADS as u32);
        let g1_r3 = muse_v5_replica_group(3, 4, MUSE_NUM_KV_HEADS as u32);
        assert!(g0_r0.is_leader && g0_r0.dedup_active && g0_r0.group_id == 0);
        assert!(!g0_r1.is_leader && g0_r1.leader_rank == 0 && g0_r1.group_id == 0);
        assert!(g1_r2.is_leader && g1_r2.dedup_active && g1_r2.group_id == 1);
        assert!(!g1_r3.is_leader && g1_r3.leader_rank == 2 && g1_r3.group_id == 1);

        let id_g0_r0 = muse_v5_group_identity("prompt_abc", g0_r0);
        let id_g0_r1 = muse_v5_group_identity("prompt_abc", g0_r1);
        let id_g1_r2 = muse_v5_group_identity("prompt_abc", g1_r2);
        assert_eq!(id_g0_r0, id_g0_r1);
        assert_ne!(id_g0_r0, id_g1_r2);
        assert_eq!(id_g0_r0.len(), 64);

        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            MUSE_NUM_SWA_LAYERS,
            MUSE_SWA_RING_CAP as usize,
            1,
            MUSE_HEAD_DIM,
        );
        assert_eq!(swa_meta.row_bytes(), 256);
        assert_eq!(swa_meta.active_rows_for_context(512), 512);
        assert_eq!(swa_meta.active_rows_for_context(8192), 2064);
        assert_eq!(swa_meta.full_ring_snapshot_bytes(), 39 * 2 * 2064 * 256);

        assert!(muse_v5_contiguous_block_runs(&[]).is_empty());
        let contig_64: Vec<i32> = (10..74).collect();
        assert_eq!(muse_v5_contiguous_block_runs(&contig_64), vec![(0, 10, 64)]);
        assert_eq!(
            muse_v5_contiguous_block_runs(&[5, 6, 7, 20, 21, 9, 10]),
            vec![(0, 5, 3), (3, 20, 2), (5, 9, 2)]
        );

        let dir = std::env::temp_dir().join(format!(
            "sm75_muse_v5_ssd_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let ssd_cfg = SsdPrefixCacheConfig {
            ssd_cache_dir: Some(dir.to_string_lossy().to_string()),
            ssd_cache_max_gb: 1,
            ssd_cache_direct_io: false,
            ..Default::default()
        };
        let store = V5DiskPrefixStore::open_shared(&dir, &ssd_cfg).unwrap();
        let coord = Arc::new(
            V5WriteCoordinator::new(Some(Arc::clone(&store)), &ssd_cfg, 64 << 20).unwrap(),
        );

        let syn_layers = 2usize;
        let syn_one_block = 64usize;
        let syn_block_bytes = syn_layers * 2 * syn_one_block;
        let pack_super_blob = |n_blks: usize, seed: u8| -> Vec<u8> {
            let mut out = vec![0u8; n_blks * syn_block_bytes];
            let half = n_blks * syn_one_block;
            let mut cur = 0usize;
            for l in 0..syn_layers {
                for kv in 0..2usize {
                    for b in 0..n_blks {
                        let off = cur + b * syn_one_block;
                        let val = seed
                            .wrapping_add((l as u8).wrapping_mul(31))
                            .wrapping_add((kv as u8).wrapping_mul(7))
                            .wrapping_add(b as u8);
                        out[off..off + syn_one_block].fill(val);
                    }
                    cur += half;
                }
            }
            out
        };
        let sb0 = pack_super_blob(MUSE_V5_BLOCKS_PER_BLOB, 0x11);
        let sb1 = pack_super_blob(3, 0x80);
        let swa_snap = vec![0x55u8; 8192];
        let r0 = BlobRef::from_payload(&sb0);
        let r1 = BlobRef::from_payload(&sb1);
        let r_swa = BlobRef::from_payload(&swa_snap);
        assert_eq!(sb0.len() / syn_block_bytes, 64);
        assert_eq!(sb1.len() / syn_block_bytes, 3);

        let m_non_leader = build_muse_v5_checkpoint_manifest(
            "prompt_abc",
            g0_r1,
            67 * MUSE_PAGE_SIZE as u32,
            KvCacheDType::Fp8,
            true,
            vec![r0.clone(), r1.clone()],
            Some(r_swa.clone()),
        );
        assert!(m_non_leader.should_skip_non_leader());
        let skip_out = store.commit_sync(0, m_non_leader, &[]).unwrap();
        assert!(skip_out.skipped_non_leader);
        assert_eq!(store.live_checkpoints(), 0);

        let ctx_len_67 = 67 * MUSE_PAGE_SIZE as u32;
        let m_leader = build_muse_v5_checkpoint_manifest(
            "prompt_abc",
            g0_r0,
            ctx_len_67,
            KvCacheDType::Fp8,
            true,
            vec![r0.clone(), r1.clone()],
            Some(r_swa.clone()),
        );
        assert!(!m_leader.should_skip_non_leader());
        let ckpt_key = m_leader.key.clone();
        let ckpt_id = m_leader.identity.clone();
        let wid = store.begin_writer();
        let staged = vec![
            (r0.sha256.clone(), sb0.clone()),
            (r1.sha256.clone(), sb1.clone()),
            (r_swa.sha256.clone(), swa_snap.clone()),
        ];
        let commit_out = store.commit_sync(wid, m_leader, &staged).unwrap();
        assert!(!commit_out.skipped_non_leader);
        assert!(commit_out.used_slot.is_some());
        assert_eq!(store.live_checkpoints(), 1);
        store.release_writer(wid);

        let restored = MuseGlimmerGpuRunner::read_muse_v5_payload_direct(
            &store,
            &coord,
            &ckpt_key,
            &id_g0_r1,
        )
        .unwrap()
        .expect("leader-written super-blob checkpoint must be restorable by sibling replica rank");
        assert_eq!(restored.pool1b_leases.len(), 2);
        assert_eq!(restored.pool1b_leases[0].as_slice(), sb0.as_slice());
        assert_eq!(restored.pool1b_leases[1].as_slice(), sb1.as_slice());
        let restored_total_blocks: usize = restored
            .pool1b_leases
            .iter()
            .map(|b| b.logical_len() / syn_block_bytes)
            .sum();
        assert_eq!(restored_total_blocks, 67);
        assert_eq!(
            restored.pool1a_swa_lease.as_ref().map(|l| l.as_slice()),
            Some(swa_snap.as_slice())
        );
        assert_eq!(restored.swa_ring_pos, ctx_len_67 as u64);
        assert_eq!(coord.metrics().snapshot().hit_tokens_total, 0);
        assert!(coord.metrics().snapshot().restore_bytes_total > 0);

        let tiny_coord = V5WriteCoordinator::new(None, &ssd_cfg, 1024).unwrap();
        let (admit, _) = tiny_coord.try_admit(
            TicketId {
                request_id: 9,
                sequence: 1,
            },
            &ckpt_id,
            4096,
            "oversized",
        );
        assert_eq!(admit, AdmitOutcome::CapacityUnavailable);

        let raw_id = sha256_hex(b"island_identity_0");
        let raw_ck = sha256_hex(b"island_ckpt_42");
        let req_r0 = muse_v5_export_request_id(0, &raw_id, &raw_ck, 32_768);
        let req_r2 = muse_v5_export_request_id(2, &raw_id, &raw_ck, 32_768);
        assert_ne!(req_r0, req_r2);
        assert!(req_r0 >= 1 && req_r2 >= 1);
        assert_eq!(
            req_r0,
            muse_v5_export_request_id(0, &raw_id, &raw_ck, 32_768)
        );
        assert_ne!(
            req_r0,
            muse_v5_export_request_id(0, &raw_id, &raw_ck, 65_536)
        );
        assert_eq!(
            resolve_muse_v5_identity_and_key(
                &raw_id,
                Some(&raw_ck),
                g0_r0,
                4096,
                KvCacheDType::Fp8,
                false
            ),
            (raw_id.clone(), raw_ck.clone())
        );
        assert_eq!(
            resolve_muse_v5_identity_and_key(
                &raw_id,
                Some(&raw_ck),
                g0_r1,
                4096,
                KvCacheDType::Fp8,
                true
            ),
            (raw_id.clone(), raw_ck.clone())
        );
        let (g1_id_r2, g1_ck_r2) = resolve_muse_v5_identity_and_key(
            &raw_id,
            Some(&raw_ck),
            g1_r2,
            4096,
            KvCacheDType::Fp8,
            false,
        );
        let (g1_id_r3, g1_ck_r3) = resolve_muse_v5_identity_and_key(
            &raw_id,
            Some(&raw_ck),
            g1_r3,
            4096,
            KvCacheDType::Fp8,
            true,
        );
        assert_eq!(
            (g1_id_r2.as_str(), g1_ck_r2.as_str()),
            (g1_id_r3.as_str(), g1_ck_r3.as_str())
        );
        assert_ne!(g1_id_r2, raw_id);
        assert_ne!(g1_ck_r2, raw_ck);
        assert_eq!(g1_ck_r2.len(), 64);

        let hashed = coord
            .hash_pack_ordered(
                TicketId {
                    request_id: 77,
                    sequence: 1,
                },
                vec![sb0.clone(), sb1.clone(), swa_snap.clone()],
            )
            .unwrap();
        assert_eq!(hashed.len(), 3);
        assert_eq!(hashed[0].digest(), r0.sha256);
        assert_eq!(hashed[1].digest(), r1.sha256);
        assert_eq!(hashed[2].digest(), r_swa.sha256);

        drop(coord);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_bounded_penalty_tracker_is_deterministic_past_1024_unique_tokens() {
        let mut tracker = BoundedPenaltyTracker::new(MUSE_MAX_PENALTY_TOKENS);
        for tok in 0u32..1500u32 {
            tracker.insert(tok);
        }
        assert_eq!(tracker.len(), MUSE_MAX_PENALTY_TOKENS);
        assert!(!tracker.contains(&0));
        assert!(!tracker.contains(&475));
        assert!(tracker.contains(&476));
        tracker.insert(42);
        assert_eq!(tracker.len(), MUSE_MAX_PENALTY_TOKENS);
        assert!(tracker.contains(&42));
        assert!(!tracker.contains(&476));
        let rec_a = tracker.recent_tokens_u32();
        let rec_b = tracker.recent_tokens_u32();
        assert_eq!(rec_a, rec_b);
        assert_eq!(rec_a.len(), MUSE_MAX_PENALTY_TOKENS);
        assert_eq!(rec_a[0], 42);
        assert_eq!(rec_a[1], 1499);
        tracker.clear();
        assert!(tracker.is_empty());
    }

    #[test]
    fn muse_c203_bounded_32mib_vision_scatter_max_images_and_chunked_prefill() {
        let h = MUSE_HIDDEN_SIZE;
        let row_bytes = h * 2;
        assert_eq!(row_bytes, 13_312);
        assert_eq!(MUSE_VISION_STAGE_MAX_BYTES, VISION_STAGE_MAX_BYTES);
        let chunk_rows = vision_stage_chunk_rows(row_bytes, 0, 256 * 1024 * 1024);
        assert_eq!(chunk_rows, 2520);
        let stage_bytes = chunk_rows * row_bytes;
        assert!(stage_bytes <= MUSE_VISION_STAGE_MAX_BYTES);
        assert!(((stage_bytes + 255) & !255) <= MUSE_VISION_STAGE_MAX_BYTES);
        let slices_for_128k = 128_000usize.div_ceil(chunk_rows);
        assert_eq!(slices_for_128k, 51);

        let tight_avail = 4 * 1024 * 1024;
        let tight_rows = vision_stage_chunk_rows(row_bytes, 0, tight_avail);
        assert!(((tight_rows * row_bytes + 255) & !255) <= tight_avail);

        let vit_64 = MuseVisionTransformer::new(
            MuseVisionConfig::muse_glimmer_1_5_default(),
            MuseVisionMode::Ephemeral,
        )
        .unwrap()
        .with_max_images(64u32.clamp(1, MAX_VISION_IMAGES))
        .unwrap();
        assert_eq!(vit_64.max_images_per_prompt(), 64);
        let vit_128 = MuseVisionTransformer::new(
            MuseVisionConfig::muse_glimmer_1_5_default(),
            MuseVisionMode::Ephemeral,
        )
        .unwrap()
        .with_max_images(256u32.clamp(1, MAX_VISION_IMAGES))
        .unwrap();
        assert_eq!(vit_128.max_images_per_prompt(), MAX_VISION_IMAGES);
        assert_eq!(0u32.clamp(1, MAX_VISION_IMAGES), 1);

        let total_toks = 5000usize;
        let vis_pos: Vec<u32> = (10..110).chain(2040..2060).collect();
        let mut vis_embeds = vec![0u16; vis_pos.len() * h];
        for r in 0..vis_pos.len() {
            vis_embeds[r * h] = (r + 1) as u16;
        }
        let multi_chunk_plan = StepPlan {
            step_id: 101,
            sequences: vec![SequenceStep {
                seq_id: 3,
                token_ids: (0..total_toks as u32).collect(),
                context_len: total_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: true,
                swa_ring_slot: 0,
                vision_token_positions: vis_pos.clone(),
                ..Default::default()
            }],
            total_tokens: total_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(VisionBatch {
                num_images: 2,
                tokens_per_image: vec![100, 20],
                grid_thw: vec![[1, 10, 10], [1, 4, 5]],
                patch_embeds_f16: vis_embeds,
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: [Vec::new(), Vec::new(), Vec::new()],
                mrope_position_delta: 0,
                mm_block_hashes: Vec::new(),
            }),
        };
        let chunks = build_muse_prefill_subchunks(&multi_chunk_plan, 2048, 2048);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions.len(), 108);
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions[0], 10);
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions[107], 2047);
        assert_eq!(
            chunks[0].0.vision.as_ref().unwrap().patch_embeds_f16.len(),
            108 * h
        );
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions.len(), 12);
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions[0], 0);
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions[11], 11);
        assert_eq!(
            chunks[1].0.vision.as_ref().unwrap().patch_embeds_f16[0],
            109u16
        );
        assert!(chunks[2].0.sequences[0].vision_token_positions.is_empty());
        assert!(chunks[2].0.vision.is_none());
        assert!(collect_vision_scatter_ops(&chunks[2].0, &[0, 904], 904).is_empty());

        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let scatter_toks = 3100usize;
        let mut arena = StaticArena::new(&rt, 96 * 1024 * 1024).unwrap();
        let d_residual = arena.alloc(scatter_toks * row_bytes).unwrap();
        unsafe {
            rt.memset_zero_async(d_residual.as_mut_ptr(), scatter_toks * row_bytes, &stream)
                .unwrap();
        }
        let n_vis = 3000usize;
        let mut positions = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            let p = if i < 1500 { 8 + i } else { 32 + i };
            positions.push(p as u32);
        }
        let mut patch_embeds_f16 = vec![0u16; n_vis * h];
        for r in 0..n_vis {
            let tag = ((r + 17) & 0xFFFF) as u16;
            patch_embeds_f16[r * h] = tag;
            patch_embeds_f16[r * h + h - 1] = tag ^ 0xA5A5;
        }
        let scatter_plan = StepPlan {
            step_id: 102,
            sequences: vec![SequenceStep {
                seq_id: 5,
                token_ids: vec![1; scatter_toks],
                context_len: scatter_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: false,
                swa_ring_slot: 0,
                vision_token_positions: positions.clone(),
                ..Default::default()
            }],
            total_tokens: scatter_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let ops = collect_vision_scatter_ops(&scatter_plan, &[0, scatter_toks as i32], scatter_toks);
        assert_eq!(ops.len(), n_vis);
        let used_before = arena.used_bytes();
        unsafe {
            scatter_vision_embeds_bounded(
                &rt,
                &stream,
                &mut arena,
                d_residual.as_mut_ptr(),
                &patch_embeds_f16,
                &ops,
                h,
            )
            .unwrap();
        }
        assert_eq!(arena.used_bytes(), used_before);
        assert!(arena.peak_used_bytes() - used_before <= MUSE_VISION_STAGE_MAX_BYTES);

        let mut host_res = vec![0u16; scatter_toks * h];
        unsafe {
            rt.memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut host_res),
                d_residual.as_ptr(),
                &stream,
            )
            .unwrap();
        }
        assert_eq!(host_res[0], 0);
        assert_eq!(host_res[1515 * h], 0);
        for check_r in [0usize, 1499, 1500, 2519, 2520, 2999] {
            let dst = positions[check_r] as usize;
            let tag = ((check_r + 17) & 0xFFFF) as u16;
            assert_eq!(host_res[dst * h], tag);
            assert_eq!(host_res[dst * h + h - 1], tag ^ 0xA5A5);
        }
    }
}
