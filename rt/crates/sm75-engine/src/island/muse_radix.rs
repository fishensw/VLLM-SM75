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

pub(super) struct Rings {
    capacity: usize,
    entries: VecDeque<Boundary>,
}

fn resident_generation(kv: &KvCacheManager, hash: u64) -> Option<u64> {
    let node = kv.radix().get(hash)?;
    node.block_id.map(|_| node.page_generation)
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

    fn lookup(
        &mut self,
        hashes: &[u64],
        generation: impl Fn(u64) -> Option<u64>,
    ) -> Option<(Vec<u64>, Planes)> {
        let i = self
            .entries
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
            .max_by_key(|(_, e)| e.generations.len())?
            .0;
        let entry = self.entries.remove(i)?;
        let hit = (entry.keys.clone(), entry.payload.clone());
        self.entries.push_back(entry);
        Some(hit)
    }

    pub(super) fn restore(
        &mut self,
        workers: &WorkerPool,
        kv: &mut KvCacheManager,
        seq_id: SeqId,
        meta: Option<&mut ActiveReqMeta>,
        hashes: &mut [u64],
    ) -> usize {
        let Some(meta) = meta.filter(|m| m.swa_ring_slot.is_none()) else {
            return 0;
        };
        let Some((keys, payload)) = self.lookup(hashes, |h| resident_generation(kv, h)) else {
            return 0;
        };
        let pages = keys.len();
        let tokens = pages * kv.logical_page_size() as usize;
        let Ok(slot) = kv.alloc_swa_ring_slot() else {
            return 0;
        };
        let result = workers.swa_boundary(seq_id, slot, tokens, payload, false);
        if matches!(result, Ok(true)) && kv.advance_swa_ring_pos(slot, tokens as u64).is_ok() {
            hashes[..pages].copy_from_slice(&keys);
            meta.swa_ring_slot = Some(slot);
            tracing::info!(seq_id, tokens, "Muse Radix SWA restored");
            pages
        } else {
            kv.free_swa_ring_slot(slot);
            tracing::warn!(
                seq_id,
                tokens,
                ?result,
                "Muse SWA restore missed; recomputing"
            );
            0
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
}
