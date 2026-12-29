//! Island-owned immutable Muse ring snapshots. No device addresses survive a
//! command. The scheduler thread serializes lookup, restoration and eviction.
use super::{ActiveReqMeta, WorkerPool};
use sm75_core::{SeqId, SequenceStep};
use sm75_kvcache::KvCacheManager;
use sm75_scheduler::ContinuousBatchScheduler;
use std::{
    collections::VecDeque,
    sync::{Arc, OnceLock},
};

type Planes = Arc<[OnceLock<Vec<u8>>]>;
struct Boundary {
    hash: u64,
    keys: Vec<u64>,
    generations: Vec<u64>,
    payload: Planes,
}

struct PendingRestore {
    hash: u64,
    keys: Vec<u64>,
    generations: Vec<u64>,
    payload: Planes,
}

pub(super) struct Rings {
    capacity: usize,
    entries: VecDeque<Boundary>,
    pending: Option<PendingRestore>,
}

fn resident_generation(kv: &KvCacheManager, hash: u64) -> Option<u64> {
    let node = kv.radix().get(hash)?;
    if node.block_id.is_some() {
        return Some(node.page_generation);
    }
    (node.in_cpu_offload
        && kv
            .offload()
            .is_some_and(|offload| offload.is_committed(hash)))
    .then_some(node.page_generation)
}

fn ready(payload: &Planes, ranks: usize) -> bool {
    let Some(bytes) = payload.first().and_then(OnceLock::get).map(Vec::len) else {
        return false;
    };
    bytes > 0
        && payload.len() == ranks
        && payload
            .iter()
            .all(|v| v.get().is_some_and(|p| p.len() == bytes))
}

impl Rings {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
            pending: None,
        }
    }

    fn publish(&mut self, entry: Boundary, ranks: usize) {
        if self.capacity == 0
            || entry.keys.len() != entry.generations.len()
            || !ready(&entry.payload, ranks)
        {
            return;
        }
        self.entries.retain(|v| v.hash != entry.hash);
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    fn find_best_entry(
        &self,
        hashes: &[u64],
        generation: impl Fn(u64) -> Option<u64>,
    ) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let n = e.generations.len();
                n > 0
                    && hashes.get(n - 1) == Some(&e.hash)
                    && e.keys
                        .iter()
                        .zip(&e.generations)
                        .all(|(&h, &g)| generation(h) == Some(g))
            })
            .max_by_key(|(_, e)| e.generations.len())
            .map(|(i, _)| i)
    }

    #[cfg(test)]
    fn lookup(
        &mut self,
        hashes: &[u64],
        generation: impl Fn(u64) -> Option<u64>,
    ) -> Option<(Vec<u64>, Planes)> {
        let i = self.find_best_entry(hashes, generation)?;
        let entry = self.entries.remove(i)?;
        let hit = (entry.keys.clone(), entry.payload.clone());
        self.entries.push_back(entry);
        Some(hit)
    }

    /// Two-phase atomic SWA restore, phase 1: select the longest boundary whose
    /// full prefix chain is either GPU-resident or committed in `CpuKvOffloadStore`
    /// with matching `page_generation`, without touching any SWA ring slot.
    pub(super) fn prepare(
        &mut self,
        kv: &KvCacheManager,
        can_restore_meta: bool,
        hashes: &mut [u64],
    ) -> usize {
        self.pending = None;
        if !can_restore_meta {
            return 0;
        }
        let Some(i) = self.find_best_entry(hashes, |h| resident_generation(kv, h)) else {
            return 0;
        };
        let entry = &self.entries[i];
        let pages = entry.keys.len();
        if pages == 0 || pages > hashes.len() {
            return 0;
        }
        hashes[..pages].copy_from_slice(&entry.keys);
        self.pending = Some(PendingRestore {
            hash: entry.hash,
            keys: entry.keys.clone(),
            generations: entry.generations.clone(),
            payload: entry.payload.clone(),
        });
        pages
    }

    /// Update the matching boundary's stored `page_generation` values after CPU
    /// promotion allocates new GPU blocks, and promote the entry to MRU.
    fn bind_promoted_generations(&mut self, kv: &KvCacheManager, pending: &PendingRestore) {
        let Some(i) = self.entries.iter().position(|e| {
            e.hash == pending.hash
                && e.keys == pending.keys
                && e.generations == pending.generations
        }) else {
            return;
        };
        let Some(mut entry) = self.entries.remove(i) else {
            return;
        };
        for (&h, gen) in entry.keys.iter().zip(entry.generations.iter_mut()) {
            if let Some(node) = kv.radix().get(h) {
                if node.block_id.is_some() {
                    *gen = node.page_generation;
                }
            }
        }
        self.entries.push_back(entry);
    }

    /// Two-phase atomic SWA restore, phase 2: run only after `KvCacheManager`
    /// has promoted the exact `matched_hashes` chain to GPU. Allocates and
    /// restores the SWA ring, binds promoted generations, or fails closed.
    pub(super) fn commit(
        &mut self,
        workers: &WorkerPool,
        kv: &mut KvCacheManager,
        seq_id: SeqId,
        meta: Option<&mut ActiveReqMeta>,
        matched_hashes: &[u64],
    ) -> bool {
        let Some(pending) = self.pending.take() else {
            return false;
        };
        if pending.keys != matched_hashes {
            return false;
        }
        let Some(meta) = meta.filter(|m| m.swa_ring_slot.is_none()) else {
            return false;
        };
        let pages = pending.keys.len();
        let tokens = pages * kv.logical_page_size() as usize;
        let Ok(slot) = kv.alloc_swa_ring_slot() else {
            return false;
        };
        let result = workers.swa_boundary(seq_id, slot, tokens, pending.payload.clone(), false);
        if matches!(result, Ok(true)) && kv.advance_swa_ring_pos(slot, tokens as u64).is_ok() {
            meta.swa_ring_slot = Some(slot);
            self.bind_promoted_generations(kv, &pending);
            tracing::info!(seq_id, tokens, "Muse Radix SWA restored");
            true
        } else {
            kv.free_swa_ring_slot(slot);
            tracing::warn!(
                seq_id,
                tokens,
                ?result,
                "Muse SWA restore missed; recomputing"
            );
            false
        }
    }

    fn identity<'a>(
        kv: &KvCacheManager,
        scheduler: &'a ContinuousBatchScheduler,
        seq: &SequenceStep,
    ) -> Option<(u64, &'a [u64], Vec<u64>)> {
        let tokens = seq.context_len as usize;
        let page = kv.logical_page_size() as usize;
        let (hashes, prompt, media) = scheduler.swa_boundary(seq.seq_id, tokens)?;
        if tokens != prompt.len().saturating_sub(1) / page * page && tokens % 8192 != 0 {
            return None;
        }
        // The logical digest must remain independent of private branch keys.
        let logical =
            sm75_kvcache::compute_block_hashes_with_extra(&prompt[..tokens], page as u32, media);
        let hash = *logical.last()?;
        if hashes.len() != logical.len() {
            return None;
        }
        if hashes.len() > seq.block_table.len() {
            return None;
        }
        // A duplicate computed on private pages must never replace the ring
        // associated with a different, canonical Radix generation.
        let generations: Option<Vec<_>> = hashes
            .iter()
            .zip(&seq.block_table)
            .map(|(&h, &bid)| {
                let node = kv.radix().get(h)?;
                (node.block_id == Some(bid)).then_some(node.page_generation)
            })
            .collect();
        Some((hash, hashes, generations?))
    }

    pub(super) fn capture(
        &mut self,
        workers: &WorkerPool,
        kv: &KvCacheManager,
        scheduler: &ContinuousBatchScheduler,
        seq: &SequenceStep,
    ) {
        let tokens = seq.context_len as usize;
        let page = kv.logical_page_size() as usize;
        if !seq.is_prefill
            || seq.is_final_prefill_chunk
            || tokens == 0
            || tokens % page != 0
            || kv.swa_ring_pos(seq.swa_ring_slot) != Some(tokens as u64)
        {
            return;
        }
        let Some((hash, hashes, generations)) = Self::identity(kv, scheduler, seq) else {
            return;
        };
        if self
            .entries
            .iter()
            .any(|v| v.hash == hash && v.generations == generations)
        {
            return;
        }
        let ranks = workers.world_size();
        let payload: Planes = (0..ranks).map(|_| OnceLock::new()).collect();
        match workers.swa_boundary(seq.seq_id, seq.swa_ring_slot, tokens, payload.clone(), true) {
            Ok(true) if ready(&payload, ranks) => {
                self.publish(
                    Boundary {
                        hash,
                        keys: hashes.to_vec(),
                        generations,
                        payload,
                    },
                    ranks,
                );
                tracing::info!(
                    tokens,
                    ranks,
                    entries = self.entries.len(),
                    "Muse Radix SWA published"
                );
            }
            result => tracing::warn!(tokens, ?result, "Muse SWA snapshot not published"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn entry(hash: u64, generations: &[u64], n: usize) -> Boundary {
        Boundary {
            hash,
            keys: generations.iter().map(|g| g / 10).collect(),
            generations: generations.to_vec(),
            payload: (0..n).map(|_| OnceLock::from(vec![1])).collect(),
        }
    }
    #[test]
    fn all_ranks_generation_and_lru_leases() {
        let mut r = Rings::new(2);
        r.publish(entry(1, &[10], 1), 2);
        assert!(r.entries.is_empty());
        let bad = entry(1, &[10], 2);
        let partial: Planes = vec![OnceLock::from(vec![1]), OnceLock::new()].into();
        r.publish(
            Boundary {
                payload: partial,
                ..bad
            },
            2,
        );
        assert!(r.entries.is_empty());
        r.publish(entry(1, &[10], 2), 2);
        r.publish(entry(2, &[10, 20], 2), 2);
        let get = |h| Some(h * 10);
        assert_eq!(r.lookup(&[1, 2, 9], get).unwrap().0.len(), 2);
        assert!(r.lookup(&[1, 2], |_| Some(11)).is_none());
        let (_, lease) = r.lookup(&[1, 9], get).unwrap();
        r.publish(entry(3, &[30], 2), 2);
        assert_eq!(r.lookup(&[1, 2], get).unwrap().0.len(), 1);
        r.publish(entry(4, &[40], 2), 2);
        r.publish(entry(5, &[50], 2), 2);
        assert!(r.lookup(&[1], get).is_none());
        assert!(ready(&lease, 2));
        assert_eq!(Arc::strong_count(&lease), 1);
    }

    #[test]
    fn muse_shared_template_branches_restore_their_own_pages() {
        use sm75_core::{
            KvCacheDType, ModelArch, ParallelTopology, QuantScheme, SamplingParams, Sm75Config,
            SpecMode,
        };
        use sm75_kvcache::{
            compute_auto_capacity, estimate_available_kv_bytes_per_rank, DEFAULT_PAGE_SIZE,
        };
        use sm75_scheduler::{IncomingRequest, SeqStepOutcome};
        for cap in [1, 4] {
            let arch = ModelArch::MuseGlimmer15_30B;
            let mut cfg = Sm75Config {
                arch,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Fp8,
                topology: ParallelTopology::auto_for_gpus(4, arch, false),
                max_model_len: 16384,
                max_num_seqs: 2,
                max_num_batched_tokens: 1536,
                spec_mode: SpecMode::Off,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 << 30);
            let mut kv = KvCacheManager::new(
                compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap(),
                None,
            );
            let page = kv.logical_page_size() as usize;
            let mut sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(true);
            let mut rings = Rings::new(cap);
            let mut originals = Vec::new();
            for (turn, (len, branch, warm)) in [
                (2341, 1, false),
                (2341, 1, true),
                (2097, 2, false),
                (2097, 2, true),
                (2341, 1, cap == 4),
                (2047, 3, false),
                (2047, 3, true),
                (2048, 4, false),
                (2048, 4, true),
                (2049, 5, false),
                (2049, 5, true),
                (9821, 6, false),
                (9821, 6, true),
            ]
            .into_iter()
            .enumerate()
            {
                // Hold a live reader of A while B publishes, including the cap=1 eviction.
                let reader = (turn == 2).then(|| kv.match_and_restore_prefix(&originals).unwrap());
                let mut prompt = vec![7; len];
                prompt[128] = branch;
                prompt[len - 1] = turn as u32;
                let id = sched
                    .add_request(IncomingRequest {
                        request_id: turn.to_string(),
                        prompt_token_ids: prompt.clone(),
                        sampling: SamplingParams {
                            max_tokens: 1,
                            ..Default::default()
                        },
                        mm_block_hashes: vec![],
                        vision: None,
                        vision_token_positions: vec![],
                    })
                    .unwrap();
                let boundary = (len - 1) / page * page;
                let mut pos = if warm { boundary } else { 0 };
                let mut published = Vec::new();
                loop {
                    let out = sched
                        .schedule_with_swa(
                            &mut kv,
                            0,
                            Some(&mut |kv, _, logical| {
                                let Some((keys, _)) =
                                    rings.lookup(logical, |h| resident_generation(kv, h))
                                else {
                                    return 0;
                                };
                                logical[..keys.len()].copy_from_slice(&keys);
                                keys.len()
                            }),
                        )
                        .unwrap();
                    let step = &out.plan.sequences[0];
                    let end = step.context_len as usize;
                    assert_eq!((turn, end - step.token_ids.len()), (turn, pos));
                    assert_eq!(step.token_ids, prompt[pos..end]);
                    pos = end;
                    sched.commit_step_outputs(
                        &mut kv,
                        &[SeqStepOutcome {
                            seq_id: id,
                            new_token_ids: if end == len { vec![42] } else { vec![] },
                            ..Default::default()
                        }],
                    );
                    if end == len {
                        break;
                    }
                    if let Some((hash, keys, generations)) = Rings::identity(&kv, &sched, step) {
                        if turn == 0 {
                            originals = keys.to_vec();
                        }
                        if turn == 2 {
                            assert_ne!(originals[0], keys[0]);
                        }
                        assert!(keys
                            .iter()
                            .all(|&k| kv.radix().get(k).unwrap().ref_count == 1));
                        published.push(end);
                        rings.publish(
                            Boundary {
                                hash,
                                keys: keys.to_vec(),
                                generations,
                                payload: entry(hash, &[], 4).payload,
                            },
                            4,
                        );
                    }
                }
                if !warm {
                    assert_eq!(published.last(), Some(&boundary));
                    if len > 8192 {
                        assert!(published.contains(&8192));
                    }
                }
                if let Some(reader) = reader {
                    assert_eq!(reader.matched_hashes, originals);
                    for (&h, &bid) in originals.iter().zip(&reader.block_ids) {
                        let node = kv.radix().get(h).unwrap();
                        assert_eq!((node.block_id, node.ref_count), (Some(bid), 1));
                    }
                    kv.release_sequence_blocks(&reader.matched_hashes, &reader.block_ids);
                }
                assert!(originals
                    .iter()
                    .all(|&k| kv.radix().get(k).unwrap().ref_count == 0));
            }
        }
    }

    #[test]
    fn muse_media_boundary_resumes_inside_frame_then_schedules_dflash_verify() {
        use sm75_core::{
            KvCacheDType, ModelArch, ParallelTopology, QuantScheme, SamplingParams, Sm75Config,
            SpecMode, VisionBatch,
        };
        use sm75_kvcache::{
            compute_auto_capacity, estimate_available_kv_bytes_per_rank, DEFAULT_PAGE_SIZE,
        };
        use sm75_scheduler::{IncomingRequest, SeqStepOutcome};
        let arch = ModelArch::MuseGlimmer15_30B;
        let mut cfg = Sm75Config {
            arch,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(4, arch, false),
            max_model_len: 8192,
            max_num_seqs: 2,
            max_num_batched_tokens: 2048,
            spec_mode: SpecMode::DFlash2 {
                draft_model_path: "mock".into(),
                num_spec_tokens: 7,
                block_size: 8,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 << 30);
        let mut kv = KvCacheManager::new(
            compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap(),
            None,
        );
        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_prefix_caching_enabled(true)
            .with_spec_enabled(true);
        let mut rings = Rings::new(4);
        for (turn, (media, hit)) in [(1u8, 0usize), (2, 0), (1, 2048), (2, 2048)]
            .into_iter()
            .enumerate()
        {
            let hashes = vec![[media; 32]];
            let mut prompt = vec![3; 2053];
            prompt[2052] = turn as u32;
            let id = sched
                .add_request(IncomingRequest {
                    request_id: turn.to_string(),
                    prompt_token_ids: prompt,
                    sampling: SamplingParams {
                        max_tokens: 16,
                        ..Default::default()
                    },
                    mm_block_hashes: hashes.clone(),
                    vision_token_positions: vec![2046, 2047, 2048, 2049],
                    vision: Some(VisionBatch {
                        num_images: 1,
                        tokens_per_image: vec![4],
                        grid_thw: vec![[1, 4, 4]],
                        patch_embeds_f16: (0..8).collect(),
                        deepstack_embeds: vec![],
                        mrope_pos_ids: std::array::from_fn(|_| vec![0, 1, 2, 3]),
                        mrope_position_delta: 0,
                        mm_block_hashes: hashes,
                    }),
                })
                .unwrap();
            let mut pos = hit;
            loop {
                let out = sched
                    .schedule_with_swa(
                        &mut kv,
                        0,
                        Some(&mut |kv, _, logical| {
                            let Some((keys, _)) =
                                rings.lookup(logical, |h| resident_generation(kv, h))
                            else {
                                return 0;
                            };
                            logical[..keys.len()].copy_from_slice(&keys);
                            keys.len()
                        }),
                    )
                    .unwrap();
                let step = &out.plan.sequences[0];
                assert_eq!(step.context_len as usize - step.token_ids.len(), pos);
                let end = step.context_len as usize;
                let vision = out.plan.vision.as_ref().unwrap();
                assert_eq!(
                    vision.patch_embeds_f16,
                    if pos == 0 {
                        vec![0, 1, 2, 3]
                    } else {
                        vec![4, 5, 6, 7]
                    }
                );
                assert_eq!(
                    step.vision_token_positions,
                    if pos == 0 {
                        vec![2046, 2047]
                    } else {
                        vec![0, 1]
                    }
                );
                let done = end == 2053;
                sched.commit_step_outputs(
                    &mut kv,
                    &[SeqStepOutcome {
                        seq_id: id,
                        new_token_ids: if done { vec![42] } else { vec![] },
                        next_draft_tokens: if done { vec![17; 7] } else { vec![] },
                        ..Default::default()
                    }],
                );
                if done {
                    break;
                }
                let (hash, keys, generations) = Rings::identity(&kv, &sched, step).unwrap();
                rings.publish(
                    Boundary {
                        hash,
                        keys: keys.to_vec(),
                        generations,
                        payload: entry(hash, &[], 4).payload,
                    },
                    4,
                );
                pos = end;
            }
            let verify = sched.schedule_at_ms(&mut kv, 1).unwrap();
            let step = &verify.plan.sequences[0];
            assert!(!step.is_prefill);
            assert_eq!(step.draft_token_ids, vec![17; 7]);
            assert_eq!(step.context_len, 2053 + 8);
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id,
                    new_token_ids: vec![17, 18],
                    committed_slot_idx: 1,
                    finish_reason_override: Some("stop".into()),
                    ..Default::default()
                }],
            );
        }
    }

    #[test]
    fn late_image_hits_pure_text_prefix_and_same_image_suffix() {
        use sm75_core::{
            KvCacheDType, ModelArch, ParallelTopology, QuantScheme, SamplingParams, Sm75Config,
            VisionBatch,
        };
        use sm75_kvcache::{
            compute_auto_capacity, estimate_available_kv_bytes_per_rank, DEFAULT_PAGE_SIZE,
        };
        use sm75_scheduler::{IncomingRequest, SeqStepOutcome};

        let arch = ModelArch::MuseGlimmer15_30B;
        let mut cfg = Sm75Config {
            arch,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(4, arch, false),
            max_model_len: 8192,
            max_num_seqs: 2,
            max_num_batched_tokens: 64,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 << 30);
        let mut kv = KvCacheManager::new(
            compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap(),
            None,
        );
        let mut sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(true);
        let mut rings = Rings::new(4);

        // Turn 0: pure-text prefix (4 full pages + 1 tail) -> miss (0), publishes boundary at 64.
        // Turn 1: identical pure-text prefix + 4 pages ending with image A at [120, 124) -> hits 64, publishes 128.
        // Turn 2: identical pure-text prefix + image B at [120, 124) -> hits 64, misses image page 128.
        // Turn 3: identical prefix + image A + new suffix tokens -> boundary after image A hits 128.
        for (turn, (media, prompt_len, expected_hit)) in [
            (None, 65usize, 0usize),
            (Some(1u8), 136usize, 64usize),
            (Some(2u8), 136usize, 64usize),
            (Some(1u8), 144usize, 128usize),
        ]
        .into_iter()
        .enumerate()
        {
            let mut prompt: Vec<u32> = (0..prompt_len as u32).map(|i| i + 10).collect();
            let (mm_block_hashes, vision_token_positions, vision) = if let Some(m) = media {
                for p in 120..124 {
                    prompt[p] = 999;
                }
                if turn == 3 {
                    prompt[135] = 777;
                }
                let hashes = vec![[m; 32]];
                (
                    hashes.clone(),
                    vec![120, 121, 122, 123],
                    Some(VisionBatch {
                        num_images: 1,
                        tokens_per_image: vec![4],
                        grid_thw: vec![[1, 4, 4]],
                        patch_embeds_f16: (0..8).map(|x| x + m as u16 * 100).collect(),
                        deepstack_embeds: vec![],
                        mrope_pos_ids: std::array::from_fn(|_| vec![0, 1, 2, 3]),
                        mrope_position_delta: 0,
                        mm_block_hashes: hashes,
                    }),
                )
            } else {
                (vec![], vec![], None)
            };
            let id = sched
                .add_request(IncomingRequest {
                    request_id: format!("late-mm-{turn}"),
                    prompt_token_ids: prompt,
                    sampling: SamplingParams {
                        max_tokens: 4,
                        ..Default::default()
                    },
                    mm_block_hashes,
                    vision_token_positions,
                    vision,
                })
                .unwrap();
            let mut pos = expected_hit;
            loop {
                let out = sched
                    .schedule_with_swa(
                        &mut kv,
                        0,
                        Some(&mut |kv, _, logical| {
                            let Some((keys, _)) =
                                rings.lookup(logical, |h| resident_generation(kv, h))
                            else {
                                return 0;
                            };
                            logical[..keys.len()].copy_from_slice(&keys);
                            keys.len()
                        }),
                    )
                    .unwrap();
                let step = &out.plan.sequences[0];
                assert_eq!(
                    step.context_len as usize - step.token_ids.len(),
                    pos,
                    "turn {turn} expected hit/cursor {pos}"
                );
                let end = step.context_len as usize;
                let done = end == prompt_len;
                sched.commit_step_outputs(
                    &mut kv,
                    &[SeqStepOutcome {
                        seq_id: id,
                        new_token_ids: if done { vec![42] } else { vec![] },
                        finish_reason_override: if done { Some("stop".into()) } else { None },
                        ..Default::default()
                    }],
                );
                if done {
                    break;
                }
                if let Some((hash, keys, generations)) = Rings::identity(&kv, &sched, step) {
                    rings.publish(
                        Boundary {
                            hash,
                            keys: keys.to_vec(),
                            generations,
                            payload: entry(hash, &[], 4).payload,
                        },
                        4,
                    );
                }
                pos = end;
            }
        }
    }

    fn test_muse_cpu_offload_env(
        cpu_slots: usize,
    ) -> (
        KvCacheManager,
        ContinuousBatchScheduler,
        Arc<sm75_core::EngineMetrics>,
        usize,
        usize,
    ) {
        use sm75_core::{
            EngineMetrics, KvCacheDType, ModelArch, ParallelTopology, QuantScheme, Sm75Config,
            SpecMode,
        };
        use sm75_kvcache::{
            compute_auto_capacity, estimate_available_kv_bytes_per_rank, CpuKvOffloadStore,
            DEFAULT_PAGE_SIZE,
        };
        let arch = ModelArch::MuseGlimmer15_30B;
        let mut cfg = Sm75Config {
            arch,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(4, arch, false),
            max_model_len: 16384,
            max_num_seqs: 2,
            max_num_batched_tokens: 1536,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 << 30);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let page_bytes = plan.layout.decoupled_page_bytes as usize;
        let page = (plan.page_size * plan.dcp_size) as usize;
        let offload = CpuKvOffloadStore::new_mock_cpu(cpu_slots * page_bytes, page_bytes).unwrap();
        let metrics = Arc::new(EngineMetrics::default());
        let mut kv = KvCacheManager::new(plan, Some(offload));
        kv.attach_metrics(metrics.clone());
        let sched = ContinuousBatchScheduler::new(cfg).with_prefix_caching_enabled(true);
        (kv, sched, metrics, page, page_bytes)
    }

    #[test]
    fn muse_cpu_offload_promotes_and_rebinds_generation() {
        use sm75_core::SamplingParams;
        use sm75_scheduler::{IncomingRequest, SeqStepOutcome};

        let (mut kv, mut sched, metrics, page, page_bytes) = test_muse_cpu_offload_env(32);
        let mut rings = Rings::new(4);
        let len = page * 2 + 5;
        let boundary = page * 2;
        let mut prompt = vec![11u32; len];
        prompt[len - 1] = 99;

        // 1. Cold prefill and publish boundary.
        let id0 = sched
            .add_request(IncomingRequest {
                request_id: "cold".into(),
                prompt_token_ids: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![],
                vision: None,
                vision_token_positions: vec![],
            })
            .unwrap();
        let mut published_keys = Vec::new();
        let mut original_gens = Vec::new();
        let mut original_payloads = Vec::new();
        struct MockSwa<'a> {
            rings: &'a mut Rings,
            slot: Option<i32>,
            page: usize,
            allow_commit: bool,
        }
        impl sm75_scheduler::SwaRestore for MockSwa<'_> {
            fn prepare(
                &mut self,
                kv: &KvCacheManager,
                _seq_id: SeqId,
                hashes: &mut [u64],
            ) -> usize {
                self.rings.prepare(kv, self.slot.is_none(), hashes)
            }

            fn commit(
                &mut self,
                kv: &mut KvCacheManager,
                _seq_id: SeqId,
                matched_hashes: &[u64],
            ) -> bool {
                if !self.allow_commit {
                    return false;
                }
                let Some(pending) = self.rings.pending.take() else {
                    return false;
                };
                assert_eq!(pending.keys, matched_hashes);
                let Ok(slot) = kv.alloc_swa_ring_slot() else {
                    return false;
                };
                if kv
                    .advance_swa_ring_pos(slot, (matched_hashes.len() * self.page) as u64)
                    .is_err()
                {
                    kv.free_swa_ring_slot(slot);
                    return false;
                }
                self.slot = Some(slot);
                self.rings.bind_promoted_generations(kv, &pending);
                true
            }
        }

        loop {
            let mut hook = MockSwa {
                rings: &mut rings,
                slot: None,
                page,
                allow_commit: false,
            };
            let out = sched
                .schedule_with_swa_atomic(&mut kv, 0, &mut hook)
                .unwrap();
            let step = &out.plan.sequences[0];
            let end = step.context_len as usize;
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id0,
                    new_token_ids: if end == len { vec![42] } else { vec![] },
                    ..Default::default()
                }],
            );
            if end == len {
                break;
            }
            if let Some((hash, keys, gens)) = Rings::identity(&kv, &sched, step) {
                if end == boundary {
                    published_keys = keys.to_vec();
                    original_gens = gens.clone();
                    original_payloads.clear();
                    for &h in &published_keys {
                        let bid = kv.radix().get(h).unwrap().block_id.unwrap();
                        let mut pattern = vec![0u8; page_bytes];
                        kv.allocator().read_kv_block_payload(bid, &mut pattern).unwrap();
                        original_payloads.push(pattern);
                    }
                    rings.publish(
                        Boundary {
                            hash,
                            keys: published_keys.clone(),
                            generations: gens,
                            payload: entry(hash, &[], 4).payload,
                        },
                        4,
                    );
                }
            }
        }
        assert_eq!(published_keys.len(), 2);

        // 2. GPU-resident hit: cpu_restored_blocks and cpu_kv_restored_bytes_total stay 0.
        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "gpu-hit".into(),
                prompt_token_ids: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![],
                vision: None,
                vision_token_positions: vec![],
            })
            .unwrap();
        let mut hook = MockSwa {
            rings: &mut rings,
            slot: None,
            page,
            allow_commit: true,
        };
        let out_gpu = sched
            .schedule_with_swa_atomic(&mut kv, 1, &mut hook)
            .unwrap();
        let gpu_swa_slot = hook.slot.take().unwrap();
        assert_eq!(out_gpu.cpu_restored_blocks, 0);
        assert_eq!(out_gpu.prefix_hit_tokens, boundary as u64);
        assert_eq!(
            metrics
                .cpu_kv_restored_bytes_total
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        kv.free_swa_ring_slot(gpu_swa_slot);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );

        // 3. Evict all unpinned GPU blocks to CpuKvOffloadStore.
        let evicted = kv.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();
        assert!(evicted >= 2);
        for &h in &published_keys {
            let node = kv.radix().get(h).unwrap();
            assert_eq!(node.block_id, None);
            assert!(node.in_cpu_offload);
            assert!(kv.offload().unwrap().is_committed(h));
        }

        // 4. Re-request promotes from CPU to GPU and restores SWA ring atomically.
        let id2 = sched
            .add_request(IncomingRequest {
                request_id: "cpu-hit".into(),
                prompt_token_ids: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![],
                vision: None,
                vision_token_positions: vec![],
            })
            .unwrap();
        let mut hook = MockSwa {
            rings: &mut rings,
            slot: None,
            page,
            allow_commit: true,
        };
        let out_cpu = sched
            .schedule_with_swa_atomic(&mut kv, 2, &mut hook)
            .unwrap();
        let mut cpu_swa_slot = hook.slot.take();
        let expected_bytes = (published_keys.len() * page_bytes) as u64;
        assert_eq!(out_cpu.cpu_restored_blocks, 2);
        assert_eq!(out_cpu.prefix_hit_tokens, boundary as u64);
        assert_eq!(kv.offload().unwrap().cpu_to_gpu_bytes(), expected_bytes);
        assert_eq!(
            metrics
                .cpu_kv_restored_bytes_total
                .load(std::sync::atomic::Ordering::Relaxed),
            expected_bytes
        );
        let slot = cpu_swa_slot.unwrap();
        assert_eq!(kv.swa_ring_pos(slot), Some(boundary as u64));

        // Verify CPU offload retained the exact original block payloads and generations rebound.
        let mut rebound_gens = Vec::new();
        for (idx, &h) in published_keys.iter().enumerate() {
            let node = kv.radix().get(h).unwrap();
            let _bid = node.block_id.expect("promoted block must be GPU-resident");
            let mut stored = vec![0u8; page_bytes];
            assert!(kv.offload().unwrap().restore_block_bytes(h, &mut stored).unwrap());
            assert_eq!(stored, original_payloads[idx]);
            assert_ne!(node.page_generation, original_gens[idx]);
            rebound_gens.push(node.page_generation);
        }
        assert_eq!(rings.entries.back().unwrap().generations, rebound_gens);

        kv.free_swa_ring_slot(cpu_swa_slot.take().unwrap());
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id2,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );

        // 5. Subsequent request hits newly promoted GPU blocks without another CPU restore.
        let id3 = sched
            .add_request(IncomingRequest {
                request_id: "post-promote-gpu-hit".into(),
                prompt_token_ids: prompt,
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![],
                vision: None,
                vision_token_positions: vec![],
            })
            .unwrap();
        let mut hook = MockSwa {
            rings: &mut rings,
            slot: None,
            page,
            allow_commit: true,
        };
        let out_post = sched
            .schedule_with_swa_atomic(&mut kv, 3, &mut hook)
            .unwrap();
        let post_swa_slot = hook.slot.take().unwrap();
        assert_eq!(out_post.cpu_restored_blocks, 0);
        assert_eq!(out_post.prefix_hit_tokens, boundary as u64);
        assert_eq!(
            metrics
                .cpu_kv_restored_bytes_total
                .load(std::sync::atomic::Ordering::Relaxed),
            expected_bytes
        );
        kv.free_swa_ring_slot(post_swa_slot);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id3,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );
    }

    #[test]
    fn muse_cpu_offload_missing_or_failed_commit_fails_closed() {
        use sm75_core::SamplingParams;
        use sm75_scheduler::{IncomingRequest, SeqStepOutcome};

        let (mut kv, mut sched, _metrics, page, _page_bytes) = test_muse_cpu_offload_env(32);
        let mut rings = Rings::new(4);
        let len = page * 2 + 3;
        let boundary = page * 2;
        let prompt = vec![17u32; len];

        let id0 = sched
            .add_request(IncomingRequest {
                request_id: "seed".into(),
                prompt_token_ids: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![],
                vision: None,
                vision_token_positions: vec![],
            })
            .unwrap();
        let mut published_keys = Vec::new();
        struct FailCommitSwa<'a> {
            rings: &'a mut Rings,
            enabled: bool,
        }
        impl sm75_scheduler::SwaRestore for FailCommitSwa<'_> {
            fn prepare(
                &mut self,
                kv: &KvCacheManager,
                _seq_id: SeqId,
                hashes: &mut [u64],
            ) -> usize {
                self.rings.prepare(kv, self.enabled, hashes)
            }

            fn commit(
                &mut self,
                _kv: &mut KvCacheManager,
                _seq_id: SeqId,
                _matched_hashes: &[u64],
            ) -> bool {
                false
            }
        }

        loop {
            let mut hook = FailCommitSwa {
                rings: &mut rings,
                enabled: false,
            };
            let out = sched
                .schedule_with_swa_atomic(&mut kv, 0, &mut hook)
                .unwrap();
            let step = &out.plan.sequences[0];
            let end = step.context_len as usize;
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id0,
                    new_token_ids: if end == len { vec![7] } else { vec![] },
                    ..Default::default()
                }],
            );
            if end == len {
                break;
            }
            if end == boundary {
                let (hash, keys, gens) = Rings::identity(&kv, &sched, step).unwrap();
                published_keys = keys.to_vec();
                rings.publish(
                    Boundary {
                        hash,
                        keys: published_keys.clone(),
                        generations: gens,
                        payload: entry(hash, &[], 4).payload,
                    },
                    4,
                );
            }
        }
        kv.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();
        let free_swa_before = kv.allocator().free_swa_ring_slot_count();

        // Case A: Commit fails after CPU promotion -> promoted blocks released, zero SWA slots leaked.
        let id1 = sched
            .add_request(IncomingRequest {
                request_id: "commit-fail".into(),
                prompt_token_ids: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes: vec![],
                vision: None,
                vision_token_positions: vec![],
            })
            .unwrap();
        let mut fail_hook = FailCommitSwa {
            rings: &mut rings,
            enabled: true,
        };
        let out_fail = sched
            .schedule_with_swa_atomic(&mut kv, 1, &mut fail_hook)
            .unwrap();
        assert_eq!(out_fail.prefix_hit_tokens, 0);
        assert_eq!(out_fail.cpu_restored_blocks, 0);
        assert_eq!(kv.allocator().free_swa_ring_slot_count(), free_swa_before);
        assert!(published_keys
            .iter()
            .all(|&h| kv.radix().get(h).unwrap().ref_count == 0));
        // Finish the cold prefill sequence cleanly.
        loop {
            let mut cold_hook = FailCommitSwa {
                rings: &mut rings,
                enabled: false,
            };
            let out = sched
                .schedule_with_swa_atomic(&mut kv, 1, &mut cold_hook)
                .unwrap();
            let end = out.plan.sequences[0].context_len as usize;
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: if end == len { vec![7] } else { vec![] },
                    ..Default::default()
                }],
            );
            if end == len {
                break;
            }
        }

        // Case B: Evict from GPU and remove one CPU block -> prepare rejects, cold recompute.
        kv.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();
        assert!(kv.offload().unwrap().remove(published_keys[1]));
        let mut hashes = published_keys.clone();
        assert_eq!(rings.prepare(&kv, true, &mut hashes), 0);
        assert_eq!(kv.allocator().free_swa_ring_slot_count(), free_swa_before);
        assert!(published_keys
            .iter()
            .all(|&h| kv.radix().get(h).unwrap().ref_count == 0));
    }

    #[test]
    fn muse_cpu_offload_rejects_generation_mismatch() {
        let (mut kv, _sched, _metrics, _page, page_bytes) = test_muse_cpu_offload_env(8);
        let h0 = 0x1001u64;
        let h1 = 0x1002u64;
        let b0 = kv.allocate_block_with_eviction().unwrap();
        let b1 = kv.allocate_block_with_eviction().unwrap();
        kv.allocator_mut()
            .write_kv_block_payload(b0, &vec![1u8; page_bytes])
            .unwrap();
        kv.allocator_mut()
            .write_kv_block_payload(b1, &vec![2u8; page_bytes])
            .unwrap();
        kv.register_computed_blocks(&[h0, h1], &[b0, b1], 0, 1.0, None);
        let g0 = kv.radix().get(h0).unwrap().page_generation;
        let g1 = kv.radix().get(h1).unwrap().page_generation;
        kv.release_sequence_blocks(&[h0, h1], &[b0, b1]);
        kv.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();

        let mut rings = Rings::new(4);
        rings.publish(
            Boundary {
                hash: h1,
                keys: vec![h0, h1],
                generations: vec![g0, g1],
                payload: entry(h1, &[], 4).payload,
            },
            4,
        );

        // Sanity: matches while evicted to CPU with intact generation.
        assert_eq!(resident_generation(&kv, h0), Some(g0));
        assert_eq!(resident_generation(&kv, h1), Some(g1));

        // Mutate h1 with a new GPU block -> bumps page_generation -> rejected cleanly.
        let b_new = kv.allocate_block_with_eviction().unwrap();
        kv.radix_mut().insert_or_touch(Some(h0), h1, b_new, 1.0, None);
        assert_ne!(kv.radix().get(h1).unwrap().page_generation, g1);
        let mut hashes = vec![h0, h1];
        assert_eq!(rings.prepare(&kv, true, &mut hashes), 0);
    }

    #[test]
    fn unified_late_image_cpu_offload_and_boundary_snapshot_round_trip() {
        use sm75_core::{SamplingParams, VisionBatch};
        use sm75_kvcache::{
            MuseBoundaryFingerprint, MuseBoundarySnapshot, MUSE_MEDIA_HASH_VERSION,
        };
        use sm75_scheduler::{IncomingRequest, SeqStepOutcome};

        assert_eq!(MUSE_MEDIA_HASH_VERSION, 2);

        let (mut kv, mut sched, metrics, page, page_bytes) = test_muse_cpu_offload_env(32);
        let cfg = sched.config().clone();
        let tp = cfg.topology.tp as usize;
        let mut rings = Rings::new(4);

        let make_req = |request_id: &str, prompt_len: usize, media: Option<u8>, extra_flip: bool| {
            let mut prompt: Vec<u32> = (0..prompt_len as u32).map(|i| i + 10).collect();
            let (mm_block_hashes, vision_token_positions, vision) = if let Some(m) = media {
                for p in 120..124 {
                    prompt[p] = 999;
                }
                if extra_flip {
                    prompt[135] = 777;
                }
                let hashes = vec![[m; 32]];
                (
                    hashes.clone(),
                    vec![120, 121, 122, 123],
                    Some(VisionBatch {
                        num_images: 1,
                        tokens_per_image: vec![4],
                        grid_thw: vec![[1, 4, 4]],
                        patch_embeds_f16: (0..8).map(|x| x + m as u16 * 100).collect(),
                        deepstack_embeds: vec![],
                        mrope_pos_ids: std::array::from_fn(|_| vec![0, 1, 2, 3]),
                        mrope_position_delta: 0,
                        mm_block_hashes: hashes,
                    }),
                )
            } else {
                (vec![], vec![], None)
            };
            IncomingRequest {
                request_id: request_id.into(),
                prompt_token_ids: prompt,
                sampling: SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                mm_block_hashes,
                vision_token_positions,
                vision,
            }
        };

        struct MockSwa<'a> {
            rings: &'a mut Rings,
            slot: Option<i32>,
            page: usize,
            allow_commit: bool,
        }
        impl sm75_scheduler::SwaRestore for MockSwa<'_> {
            fn prepare(
                &mut self,
                kv: &KvCacheManager,
                _seq_id: SeqId,
                hashes: &mut [u64],
            ) -> usize {
                self.rings.prepare(kv, self.slot.is_none(), hashes)
            }

            fn commit(
                &mut self,
                kv: &mut KvCacheManager,
                _seq_id: SeqId,
                matched_hashes: &[u64],
            ) -> bool {
                if !self.allow_commit {
                    return false;
                }
                let Some(pending) = self.rings.pending.take() else {
                    return false;
                };
                assert_eq!(pending.keys, matched_hashes);
                let Ok(slot) = kv.alloc_swa_ring_slot() else {
                    return false;
                };
                if kv
                    .advance_swa_ring_pos(slot, (matched_hashes.len() * self.page) as u64)
                    .is_err()
                {
                    kv.free_swa_ring_slot(slot);
                    return false;
                }
                self.slot = Some(slot);
                self.rings.bind_promoted_generations(kv, &pending);
                true
            }
        }

        // Turn 0: pure-text prefix (4 full pages + 1 tail) -> miss, publishes boundary at page*4 (64).
        let text_len = page * 4 + 1;
        let id0 = sched
            .add_request(make_req("u-text", text_len, None, false))
            .unwrap();
        let mut published_text = false;
        loop {
            let mut hook = MockSwa {
                rings: &mut rings,
                slot: None,
                page,
                allow_commit: false,
            };
            let out0 = sched
                .schedule_with_swa_atomic(&mut kv, 0, &mut hook)
                .unwrap();
            let step0 = &out0.plan.sequences[0];
            let end = step0.context_len as usize;
            let done = end == text_len;
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id0,
                    new_token_ids: if done { vec![42] } else { vec![] },
                    ..Default::default()
                }],
            );
            if done {
                break;
            }
            if let Some((text_hash, text_keys, text_gens)) = Rings::identity(&kv, &sched, step0) {
                assert_eq!(text_keys.len(), 4);
                rings.publish(
                    Boundary {
                        hash: text_hash,
                        keys: text_keys.to_vec(),
                        generations: text_gens,
                        payload: entry(text_hash, &[], tp).payload,
                    },
                    4,
                );
                published_text = true;
            }
        }
        assert!(published_text, "expected pure-text boundary at page*4");

        // Turn 1: identical pure-text prefix + late image A -> hits 64, publishes boundary at 128.
        let mm_len = page * 8 + 8; // 136 tokens, image A at [120, 124)
        let id1 = sched
            .add_request(make_req("u-img-a", mm_len, Some(1u8), false))
            .unwrap();
        let mut slot1 = None;
        let mut img_a_captured = None;
        loop {
            let mut hook = MockSwa {
                rings: &mut rings,
                slot: slot1,
                page,
                allow_commit: true,
            };
            let out1 = sched
                .schedule_with_swa_atomic(&mut kv, 1, &mut hook)
                .unwrap();
            if slot1.is_none() {
                assert_eq!(out1.prefix_hit_tokens, (page * 4) as u64);
            }
            slot1 = hook.slot;
            let step1 = &out1.plan.sequences[0];
            let end = step1.context_len as usize;
            let done = end == mm_len;
            sched.commit_step_outputs(
                &mut kv,
                &[SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: if done { vec![42] } else { vec![] },
                    ..Default::default()
                }],
            );
            if done {
                break;
            }
            if let Some((hash, keys, gens)) = Rings::identity(&kv, &sched, step1) {
                if end == page * 8 {
                    let keys_vec = keys.to_vec();
                    let payload = entry(hash, &[], tp).payload;
                    let plane_bytes: Vec<Vec<u8>> = (0..tp)
                        .map(|r| vec![(r as u8) ^ 0xA5; 64])
                        .collect();
                    for (cell, data) in payload.iter().zip(plane_bytes.iter()) {
                        let _ = cell.set(data.clone());
                    }
                    let orig_blocks: Vec<Vec<u8>> = keys_vec
                        .iter()
                        .map(|&h| {
                            let bid = kv.radix().get(h).unwrap().block_id.unwrap();
                            let mut buf = vec![0u8; page_bytes];
                            kv.allocator().read_kv_block_payload(bid, &mut buf).unwrap();
                            buf
                        })
                        .collect();
                    rings.publish(
                        Boundary {
                            hash,
                            keys: keys_vec.clone(),
                            generations: gens,
                            payload,
                        },
                        4,
                    );
                    img_a_captured = Some((hash, keys_vec, plane_bytes, orig_blocks));
                }
            }
        }
        kv.free_swa_ring_slot(slot1.unwrap());
        let (img_a_hash, img_a_keys, img_a_plane_bytes, original_payloads) =
            img_a_captured.expect("expected boundary at page*8");
        assert_eq!(img_a_keys.len(), 8);

        // Persist & reload the boundary via MuseBoundarySnapshot using v2 media hash version.
        let fp = MuseBoundaryFingerprint::from_config(&cfg, "rev-1", "", MUSE_MEDIA_HASH_VERSION);
        assert_eq!(fp.media_hash_version, 2);
        let plane_refs: Vec<&[u8]> = img_a_plane_bytes.iter().map(|v| v.as_slice()).collect();
        let snap = MuseBoundarySnapshot::build(
            fp.clone(),
            img_a_hash,
            img_a_keys.clone(),
            (img_a_keys.len() * page) as u64,
            &plane_refs,
        )
        .unwrap();
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_muse_unified_test_{}_{}",
            std::process::id(),
            img_a_hash
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        snap.persist_to_dir(&tmp_dir, &plane_refs).unwrap();

        let (reloaded_snap, reloaded_planes) =
            MuseBoundarySnapshot::load_from_dir(&tmp_dir, img_a_hash, &fp).unwrap();
        assert_eq!(reloaded_snap.logical_hash, img_a_hash);
        assert_eq!(reloaded_snap.keys, img_a_keys);
        assert_eq!(reloaded_planes, img_a_plane_bytes);

        // Mismatched legacy v1 media hash version must fail closed.
        let stale_fp = MuseBoundaryFingerprint::from_config(&cfg, "rev-1", "", 1);
        assert!(MuseBoundarySnapshot::load_from_dir(&tmp_dir, img_a_hash, &stale_fp).is_err());
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Evict all unpinned GPU blocks (including Turn 1's boundary) to CPU offload.
        let evicted = kv.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();
        assert!(evicted >= img_a_keys.len());
        for &h in &img_a_keys {
            let node = kv.radix().get(h).unwrap();
            assert_eq!(node.block_id, None, "expected block evicted from GPU");
            assert!(node.in_cpu_offload, "expected block marked in CPU offload");
            assert!(
                kv.offload().unwrap().is_committed(h),
                "expected block committed in CPU offload"
            );
        }

        // Replace published boundary payload with the reloaded snapshot planes before restoring.
        let img_a_gens_saved = rings
            .entries
            .iter()
            .find(|b| b.hash == img_a_hash)
            .unwrap()
            .generations
            .clone();
        let reloaded_arc: Arc<[OnceLock<Vec<u8>>]> = reloaded_planes
            .into_iter()
            .map(|p| {
                let cell = std::sync::OnceLock::new();
                let _ = cell.set(p);
                cell
            })
            .collect::<Vec<_>>()
            .into();
        rings.publish(
            Boundary {
                hash: img_a_hash,
                keys: reloaded_snap.keys,
                generations: img_a_gens_saved,
                payload: reloaded_arc,
            },
            4,
        );

        // Turn 2: same prefix + image A + flipped tail suffix -> CPU promote + SWA restore hits 128.
        let id2 = sched
            .add_request(make_req("u-img-a-cpu", page * 9, Some(1u8), true))
            .unwrap();
        let mut hook = MockSwa {
            rings: &mut rings,
            slot: None,
            page,
            allow_commit: true,
        };
        let out2 = sched
            .schedule_with_swa_atomic(&mut kv, 2, &mut hook)
            .unwrap();
        let slot2 = hook.slot.take().unwrap();
        assert_eq!(out2.prefix_hit_tokens, (page * 8) as u64);
        assert_eq!(out2.cpu_restored_blocks, 8);
        assert_eq!(
            metrics
                .cpu_kv_restored_bytes_total
                .load(std::sync::atomic::Ordering::Relaxed),
            (8 * page_bytes) as u64
        );
        assert_eq!(kv.swa_ring_pos(slot2), Some((page * 8) as u64));
        for (idx, &h) in img_a_keys.iter().enumerate() {
            let node = kv.radix().get(h).unwrap();
            let _bid = node.block_id.expect("promoted block must be GPU-resident");
            let mut stored = vec![0u8; page_bytes];
            assert!(kv.offload().unwrap().restore_block_bytes(h, &mut stored).unwrap());
            assert_eq!(stored, original_payloads[idx]);
        }
        kv.free_swa_ring_slot(slot2);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id2,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );

        // Turn 3: same pure-text prefix + image B must miss image A's boundary (128) and
        // fail closed (0) against the pre-promotion generation recorded on the earlier
        // pure-text boundary (64), proving generation rebinding stays scoped to the
        // promoted boundary.
        let _id3 = sched
            .add_request(make_req("u-img-b", mm_len, Some(2u8), false))
            .unwrap();
        let mut hook = MockSwa {
            rings: &mut rings,
            slot: None,
            page,
            allow_commit: true,
        };
        let out3 = sched
            .schedule_with_swa_atomic(&mut kv, 3, &mut hook)
            .unwrap();
        assert_eq!(out3.prefix_hit_tokens, 0);
        if let Some(s) = hook.slot.take() {
            kv.free_swa_ring_slot(s);
        }
    }
}
