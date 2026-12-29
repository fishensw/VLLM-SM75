//! MTP4 weight structs and checkpoint loading helpers.

use super::supergraph::Mtp4SuperGraphState;
use super::{
    Qwen4MtpGpuDrafter, MTP_DEFAULT_PAGES_PER_SEQ, MTP_HC_COUNT, MTP_HC_HIDDEN, MTP_HC_LOWRANK,
    MTP_HIDDEN_SIZE, MTP_MAX_KV_BYTES_PER_RANK, MTP_QSA_HEAD_DIM, MTP_QSA_PAGE_SIZE,
};
use crate::spec_gpu::{
    decode_cols_f16, decode_raw_slice_f16, decode_rows_f16, load_full_f16, upload_f16,
};
use sm75_core::{ModelArch, Result, Sm75Config, Sm75Error};
use sm75_cuda::{CudaBackend, CudaRuntime, DeviceBuffer};
use sm75_loader::RealCheckpointInspector;
use std::path::Path;
use std::sync::Arc;

pub(super) struct MtpHcBlockWeights {
    pub(super) hc_norm: DeviceBuffer,    // FP16 [hc_H]
    pub(super) w_down_inj: DeviceBuffer, // FP16 [lowrank + hc_count, hc_H] or [lowrank, hc_H]
    pub(super) w_up: DeviceBuffer,       // FP16 [hc_H, lowrank]
    pub(super) has_inject: bool,
}

impl MtpHcBlockWeights {
    pub(super) fn vram_bytes(&self) -> u64 {
        (self.hc_norm.len() + self.w_down_inj.len() + self.w_up.len()) as u64
    }
}

pub(super) struct MtpQsaWeights {
    pub(super) q_proj: DeviceBuffer, // FP16 [q_h * 512, H]
    pub(super) k_proj: DeviceBuffer, // FP16 [kv_h * 256, H]
    pub(super) v_proj: DeviceBuffer, // FP16 [kv_h * 256, H]
    pub(super) q_norm: DeviceBuffer, // FP16 [256]
    pub(super) k_norm: DeviceBuffer, // FP16 [256]
    pub(super) o_proj: DeviceBuffer, // FP16 [H, q_h * 256]
    pub(super) has_indexer_in_ckpt: bool,
}

impl MtpQsaWeights {
    pub(super) fn vram_bytes(&self) -> u64 {
        (self.q_proj.len()
            + self.k_proj.len()
            + self.v_proj.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.o_proj.len()) as u64
    }
}

pub(super) struct MtpMoeWeights {
    pub(super) router_gate: DeviceBuffer,  // FP16 [num_experts, H]
    pub(super) experts_w13: DeviceBuffer,  // FP16 [num_local_experts, 2 * local_inter, H]
    pub(super) experts_w2: DeviceBuffer,   // FP16 [num_local_experts, H, local_inter]
    pub(super) shared_w13: DeviceBuffer,   // FP16 [2 * shared_inter_local, H]
    pub(super) shared_w2: DeviceBuffer,    // FP16 [H, shared_inter_local]
    pub(super) shared_gate: DeviceBuffer,  // FP16 [1, H]
    pub(super) num_experts: usize,
    pub(super) expert_start: usize,
    pub(super) num_local_experts: usize,
    pub(super) local_inter: usize,
    pub(super) shared_inter_local: usize,
}

impl MtpMoeWeights {
    pub(super) fn vram_bytes(&self) -> u64 {
        (self.router_gate.len()
            + self.experts_w13.len()
            + self.experts_w2.len()
            + self.shared_w13.len()
            + self.shared_w2.len()
            + self.shared_gate.len()) as u64
    }
}

pub(super) fn load_norm_expanded_f16(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
    hidden_size: usize,
    hc_count: usize,
) -> Result<DeviceBuffer> {
    let (vals, _) = inspector.read_tensor_as_f16(name)?;
    let hc_hidden = hidden_size * hc_count;
    if vals.len() == hc_hidden {
        upload_f16(runtime, &vals)
    } else if vals.len() == hidden_size {
        let mut rep = Vec::with_capacity(hc_hidden);
        for _ in 0..hc_count {
            rep.extend_from_slice(&vals);
        }
        upload_f16(runtime, &rep)
    } else {
        Err(Sm75Error::Loader(format!(
            "MTP norm '{name}' expected len {hc_hidden} or {hidden_size}, got {}",
            vals.len()
        )))
    }
}

pub(super) fn load_mtp_hc_block(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    hidden_size: usize,
    hc_count: usize,
    hc_lowrank: usize,
    has_inject: bool,
) -> Result<MtpHcBlockWeights> {
    let hc_norm = load_norm_expanded_f16(
        inspector,
        runtime,
        &format!("{prefix}.hc_norm.weight"),
        hidden_size,
        hc_count,
    )?;
    let (mut w_down, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}.input_mix_weight_down.weight"),
        &[(0, hc_lowrank)],
    )?;
    if has_inject {
        let (w_inj, _, _) = decode_rows_f16(
            inspector,
            &format!("{prefix}.block_inject_weight.weight"),
            &[(0, hc_count)],
        )?;
        w_down.extend_from_slice(&w_inj);
    }
    let w_down_inj = upload_f16(runtime, &w_down)?;
    let (w_up, _) = load_full_f16(
        inspector,
        runtime,
        &format!("{prefix}.input_mix_weight_up.weight"),
    )?;
    Ok(MtpHcBlockWeights {
        hc_norm,
        w_down_inj,
        w_up,
        has_inject,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_mtp_qsa(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    q_h: usize,
    kv_rank: usize,
    kv_h: usize,
) -> Result<MtpQsaWeights> {
    let q_rows = q_h * (2 * MTP_QSA_HEAD_DIM);
    let (q_f16, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}q_proj.weight"),
        &[(rank * q_rows, (rank + 1) * q_rows)],
    )?;
    let q_proj = upload_f16(runtime, &q_f16)?;

    let kv_rows = kv_h * MTP_QSA_HEAD_DIM;
    let kv_range = [(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)];
    let (k_f16, _, _) = decode_rows_f16(inspector, &format!("{prefix}k_proj.weight"), &kv_range)?;
    let k_proj = upload_f16(runtime, &k_f16)?;
    let (v_f16, _, _) = decode_rows_f16(inspector, &format!("{prefix}v_proj.weight"), &kv_range)?;
    let v_proj = upload_f16(runtime, &v_f16)?;

    let (q_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}q_norm.weight"))?;
    let (k_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}k_norm.weight"))?;

    let o_cols = q_h * MTP_QSA_HEAD_DIM;
    let (o_f16, _, _) = decode_cols_f16(
        inspector,
        &format!("{prefix}o_proj.weight"),
        rank * o_cols,
        (rank + 1) * o_cols,
    )?;
    let o_proj = upload_f16(runtime, &o_f16)?;

    let has_indexer_in_ckpt = inspector
        .resolve_first_present(&[
            &format!("{prefix}indexer.index_qk_proj.weight"),
            &format!("{prefix}index_qk_proj.weight"),
        ])
        .is_some();

    Ok(MtpQsaWeights {
        q_proj,
        k_proj,
        v_proj,
        q_norm,
        k_norm,
        o_proj,
        has_indexer_in_ckpt,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_mtp_moe(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    hidden_size: usize,
    tp: usize,
    ep: usize,
    rank: usize,
) -> Result<MtpMoeWeights> {
    let (router_gate, router_shape) =
        load_full_f16(inspector, runtime, &format!("{prefix}gate.weight"))?;
    if router_shape.len() != 2 || router_shape[1] != hidden_size {
        return Err(Sm75Error::Loader(format!(
            "MTP router gate '{prefix}gate.weight' expected [E, {hidden_size}], got {:?}",
            router_shape
        )));
    }
    let num_experts = router_shape[0];
    if num_experts == 0 || num_experts % ep != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "MTP num_experts={num_experts} not divisible by ep={ep}"
        )));
    }
    let num_local_experts = num_experts / ep;
    let ep_rank = rank % ep;
    let expert_start = ep_rank * num_local_experts;
    let tp_within_ep = tp / ep;
    let tp_sub_rank = rank / ep;

    // Shared expert (`shared_expert.{gate_proj, up_proj, down_proj}.weight` or fused `gate_up_proj.weight`).
    let shared_down_name = format!("{prefix}shared_expert.down_proj.weight");
    let shared_down_meta = inspector.tensor_meta(&shared_down_name).ok_or_else(|| {
        Sm75Error::Loader(format!("missing MTP tensor '{shared_down_name}'"))
    })?;
    if shared_down_meta.shape.len() != 2 {
        return Err(Sm75Error::Loader(format!(
            "MTP '{shared_down_name}' expected 2D, got {:?}",
            shared_down_meta.shape
        )));
    }
    let shared_inter_full = shared_down_meta.shape[1];
    if shared_inter_full == 0 || shared_inter_full % tp != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "MTP shared_inter_full={shared_inter_full} not divisible by tp={tp}"
        )));
    }
    let shared_inter_local = shared_inter_full / tp;
    let shared_inter_start = rank * shared_inter_local;

    let sg_name = format!("{prefix}shared_expert.gate_proj.weight");
    let su_name = format!("{prefix}shared_expert.up_proj.weight");
    let sgu_name = format!("{prefix}shared_expert.gate_up_proj.weight");
    let shared_w13 = if inspector.has_tensor(&sg_name) && inspector.has_tensor(&su_name) {
        let (mut w, _, _) = decode_rows_f16(
            inspector,
            &sg_name,
            &[(shared_inter_start, shared_inter_start + shared_inter_local)],
        )?;
        let (u, _, _) = decode_rows_f16(
            inspector,
            &su_name,
            &[(shared_inter_start, shared_inter_start + shared_inter_local)],
        )?;
        w.extend_from_slice(&u);
        upload_f16(runtime, &w)?
    } else if inspector.has_tensor(&sgu_name) {
        let (w, _, _) = decode_rows_f16(
            inspector,
            &sgu_name,
            &[
                (shared_inter_start, shared_inter_start + shared_inter_local),
                (
                    shared_inter_full + shared_inter_start,
                    shared_inter_full + shared_inter_start + shared_inter_local,
                ),
            ],
        )?;
        upload_f16(runtime, &w)?
    } else {
        return Err(Sm75Error::Loader(format!(
            "missing MTP shared_expert gate_proj/up_proj under '{prefix}'"
        )));
    };

    let (sd_f16, _, _) = decode_cols_f16(
        inspector,
        &shared_down_name,
        shared_inter_start,
        shared_inter_start + shared_inter_local,
    )?;
    let shared_w2 = upload_f16(runtime, &sd_f16)?;
    let (shared_gate, _) = load_full_f16(
        inspector,
        runtime,
        &format!("{prefix}shared_expert_gate.weight"),
    )?;

    // Routed experts: primary fused 3D checkpoint format (`experts.gate_up_proj` [256, 1024, 2048]
    // & `experts.down_proj` [256, 2048, 512]) with per-expert 2D fallback!
    let fused_gu_name = inspector.resolve_first_present(&[
        &format!("{prefix}experts.gate_up_proj"),
        &format!("{prefix}experts.gate_up_proj.weight"),
        &format!("{prefix}experts.w13_weight"),
    ]);
    let fused_down_name = inspector.resolve_first_present(&[
        &format!("{prefix}experts.down_proj"),
        &format!("{prefix}experts.down_proj.weight"),
        &format!("{prefix}experts.w2_weight"),
    ]);

    let (experts_w13, experts_w2, local_inter) =
        if let (Some(gu_name), Some(dn_name)) = (fused_gu_name, fused_down_name) {
            let (gu_raw, gu_meta) = inspector.read_tensor_bytes(&gu_name)?;
            let (dn_raw, dn_meta) = inspector.read_tensor_bytes(&dn_name)?;
            if gu_meta.shape.len() != 3 || dn_meta.shape.len() != 3 {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused experts expected 3D tensors, got gu={:?}, down={:?}",
                    gu_meta.shape, dn_meta.shape
                )));
            }
            if gu_meta.shape[0] != num_experts || dn_meta.shape[0] != num_experts {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused experts E mismatch: router={num_experts}, gu={}, down={}",
                    gu_meta.shape[0], dn_meta.shape[0]
                )));
            }

            // Detect `[E, 2*inter, H]` vs transposed `[E, H, 2*inter]`.
            let (gu_transposed, full_inter) = if gu_meta.shape[2] == hidden_size {
                (false, gu_meta.shape[1] / 2)
            } else if gu_meta.shape[1] == hidden_size {
                (true, gu_meta.shape[2] / 2)
            } else {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused '{gu_name}' shape {:?} incompatible with hidden_size={hidden_size}",
                    gu_meta.shape
                )));
            };
            let dn_transposed = if dn_meta.shape[1] == hidden_size && dn_meta.shape[2] == full_inter
            {
                false
            } else if dn_meta.shape[2] == hidden_size && dn_meta.shape[1] == full_inter {
                true
            } else {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused '{dn_name}' shape {:?} incompatible with H={hidden_size}, inter={full_inter}",
                    dn_meta.shape
                )));
            };

            if full_inter == 0 || full_inter % tp_within_ep != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "MTP expert full_inter={full_inter} not divisible by tp_within_ep={tp_within_ep}"
                )));
            }
            let local_inter = full_inter / tp_within_ep;
            let inter_start = tp_sub_rank * local_inter;

            let gu_elem_bytes = gu_meta.dtype.element_bytes();
            let dn_elem_bytes = dn_meta.dtype.element_bytes();
            let gu_expert_elems = (2 * full_inter) * hidden_size;
            let dn_expert_elems = hidden_size * full_inter;

            let mut w13_all = Vec::with_capacity(num_local_experts * 2 * local_inter * hidden_size);
            let mut w2_all = Vec::with_capacity(num_local_experts * hidden_size * local_inter);

            for local_e in 0..num_local_experts {
                let global_e = expert_start + local_e;
                let gu_off = global_e * gu_expert_elems * gu_elem_bytes;
                let gu_end = gu_off + gu_expert_elems * gu_elem_bytes;
                let gu_full_f16 = decode_raw_slice_f16(
                    &gu_raw[gu_off..gu_end],
                    gu_meta.dtype,
                    gu_expert_elems,
                    &gu_name,
                )?;

                if !gu_transposed {
                    // Layout `[2 * full_inter, H]`: rows `[0..full_inter]` = gate, `[full_inter..]` = up.
                    if inter_start == 0 && local_inter == full_inter {
                        w13_all.extend_from_slice(&gu_full_f16);
                    } else {
                        let g0 = inter_start * hidden_size;
                        let g1 = (inter_start + local_inter) * hidden_size;
                        let u0 = (full_inter + inter_start) * hidden_size;
                        let u1 = (full_inter + inter_start + local_inter) * hidden_size;
                        w13_all.extend_from_slice(&gu_full_f16[g0..g1]);
                        w13_all.extend_from_slice(&gu_full_f16[u0..u1]);
                    }
                } else {
                    // Transposed `[H, 2 * full_inter]` -> convert to row-major `[2 * local_inter, H]`.
                    let cols = 2 * full_inter;
                    for r in inter_start..(inter_start + local_inter) {
                        for k in 0..hidden_size {
                            w13_all.push(gu_full_f16[k * cols + r]);
                        }
                    }
                    for r in (full_inter + inter_start)..(full_inter + inter_start + local_inter) {
                        for k in 0..hidden_size {
                            w13_all.push(gu_full_f16[k * cols + r]);
                        }
                    }
                }

                let dn_off = global_e * dn_expert_elems * dn_elem_bytes;
                let dn_end = dn_off + dn_expert_elems * dn_elem_bytes;
                let dn_full_f16 = decode_raw_slice_f16(
                    &dn_raw[dn_off..dn_end],
                    dn_meta.dtype,
                    dn_expert_elems,
                    &dn_name,
                )?;

                if !dn_transposed {
                    // Layout `[H, full_inter]`.
                    if inter_start == 0 && local_inter == full_inter {
                        w2_all.extend_from_slice(&dn_full_f16);
                    } else {
                        for row in 0..hidden_size {
                            let base = row * full_inter;
                            w2_all.extend_from_slice(
                                &dn_full_f16[base + inter_start..base + inter_start + local_inter],
                            );
                        }
                    }
                } else {
                    // Transposed `[full_inter, H]` -> convert to row-major `[H, local_inter]`.
                    for row in 0..hidden_size {
                        for c in inter_start..(inter_start + local_inter) {
                            w2_all.push(dn_full_f16[c * hidden_size + row]);
                        }
                    }
                }
            }

            (upload_f16(runtime, &w13_all)?, upload_f16(runtime, &w2_all)?, local_inter)
        } else {
            // Per-expert 2D fallback (`experts.{e}.{gate_proj, up_proj, down_proj}.weight`).
            let probe_name = format!("{prefix}experts.{expert_start}.down_proj.weight");
            let probe_meta = inspector.tensor_meta(&probe_name).ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing MTP routed experts (neither fused '{prefix}experts.gate_up_proj' nor '{probe_name}')"
                ))
            })?;
            let full_inter = probe_meta.shape[1];
            if full_inter == 0 || full_inter % tp_within_ep != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "MTP expert full_inter={full_inter} not divisible by tp_within_ep={tp_within_ep}"
                )));
            }
            let local_inter = full_inter / tp_within_ep;
            let inter_start = tp_sub_rank * local_inter;
            let mut w13_all = Vec::with_capacity(num_local_experts * 2 * local_inter * hidden_size);
            let mut w2_all = Vec::with_capacity(num_local_experts * hidden_size * local_inter);
            for local_e in 0..num_local_experts {
                let global_e = expert_start + local_e;
                let ep_p = format!("{prefix}experts.{global_e}.");
                let (g, _, _) = decode_rows_f16(
                    inspector,
                    &format!("{ep_p}gate_proj.weight"),
                    &[(inter_start, inter_start + local_inter)],
                )?;
                let (u, _, _) = decode_rows_f16(
                    inspector,
                    &format!("{ep_p}up_proj.weight"),
                    &[(inter_start, inter_start + local_inter)],
                )?;
                w13_all.extend_from_slice(&g);
                w13_all.extend_from_slice(&u);
                let (d, _, _) = decode_cols_f16(
                    inspector,
                    &format!("{ep_p}down_proj.weight"),
                    inter_start,
                    inter_start + local_inter,
                )?;
                w2_all.extend_from_slice(&d);
            }
            (upload_f16(runtime, &w13_all)?, upload_f16(runtime, &w2_all)?, local_inter)
        };

    Ok(MtpMoeWeights {
        router_gate,
        experts_w13,
        experts_w2,
        shared_w13,
        shared_w2,
        shared_gate,
        num_experts,
        expert_start,
        num_local_experts,
        local_inter,
        shared_inter_local,
    })
}

impl Qwen4MtpGpuDrafter {
    /// Load all real native MTP4 (`mtp.*`) BF16 -> FP16 tensors from `config.model_path` and
    /// allocate a compact 1-layer paged FP16 QSA KV buffer (`< 64 MiB/rank`).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        config: &Sm75Config,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        match config.arch {
            ModelArch::Qwen4Moe35BA3B | ModelArch::Qwen38Dense27B => {}
            ModelArch::MuseGlimmer15_30B => {
                return Err(Sm75Error::InvalidConfig(
                    "Muse-Glimmer-1.5-30B has no built-in MTP head; please use DFlash-2 (SpecMode::DFlash2 with meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)".to_string(),
                ));
            }
        }
        let model_path = config.model_path.trim();
        if model_path.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "MTP4 requires non-empty config.model_path".to_string(),
            ));
        }

        runtime.set_device(device_id)?;
        let inspector = RealCheckpointInspector::open(Path::new(model_path))?;
        let det = inspector.detect_model_arch();

        // Detect MTP prefix (`"mtp."`, `"model.mtp."`, `"model.language_model.mtp."`, ...).
        let mut prefix_candidates: Vec<String> = Vec::new();
        if let Some(ref mp) = det.mtp_prefix {
            prefix_candidates.push(mp.clone());
        }
        for p in [
            "mtp.",
            "model.mtp.",
            "model.language_model.mtp.",
            "language_model.mtp.",
        ] {
            if !prefix_candidates.iter().any(|x| x == p) {
                prefix_candidates.push(p.to_string());
            }
        }
        let mtp_prefix = prefix_candidates
            .into_iter()
            .find(|p| inspector.has_tensor(&format!("{p}fc_embedding.weight")))
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "no native MTP weights ('mtp.fc_embedding.weight' / 'model.language_model.mtp.fc_embedding.weight') found in '{model_path}'"
                ))
            })?;

        let tp = world_size.max(1) as usize;
        let r = rank as usize;
        let ep = (config.topology.ep.max(1) as usize).min(tp);
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "MTP4 rank={r} >= world_size={tp}"
            )));
        }
        if tp % ep != 0 || 16 % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "unsupported MTP4 sharding tp={tp}, ep={ep}"
            )));
        }

        let qsa_q_heads = 16 / tp;
        let qsa_kv_heads = (2 / tp).max(1);
        let qsa_kv_rank = if tp >= 2 { (r * 2) / tp } else { 0 };

        let hidden_size = MTP_HIDDEN_SIZE;
        let hc_count = MTP_HC_COUNT;
        let hc_hidden = MTP_HC_HIDDEN;
        let hc_lowrank = MTP_HC_LOWRANK;

        // 1. Pre-FC norms & replicated linear projections (`fc_embedding`, `fc_hidden`).
        let (pre_fc_norm_embedding, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}pre_fc_norm_embedding.weight"),
        )?;
        let (fc_embedding, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}fc_embedding.weight"),
        )?;
        let pre_fc_norm_hidden = load_norm_expanded_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}pre_fc_norm_hidden.weight"),
            hidden_size,
            hc_count,
        )?;
        let (fc_hidden, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}fc_hidden.weight"),
        )?;

        // 2. Layer 0 (`mtp.layers.0.*`): HC + QSA + MoE.
        let l0 = format!("{mtp_prefix}layers.0.");
        let attn_hc = load_mtp_hc_block(
            &inspector,
            runtime,
            &format!("{l0}attn_hyper_connection"),
            hidden_size,
            hc_count,
            hc_lowrank,
            true,
        )?;
        let self_attn = load_mtp_qsa(
            &inspector,
            runtime,
            &format!("{l0}self_attn."),
            r,
            qsa_q_heads,
            qsa_kv_rank,
            qsa_kv_heads,
        )?;
        let mlp_hc = load_mtp_hc_block(
            &inspector,
            runtime,
            &format!("{l0}mlp_hyper_connection"),
            hidden_size,
            hc_count,
            hc_lowrank,
            true,
        )?;
        let moe = load_mtp_moe(
            &inspector,
            runtime,
            &format!("{l0}mlp."),
            hidden_size,
            tp,
            ep,
            r,
        )?;

        // 3. Final `mtp.hyper_connection_mixer.*` (`use_combine = false`, drops `block_inject_weight`).
        let final_hc_mixer = load_mtp_hc_block(
            &inspector,
            runtime,
            &format!("{mtp_prefix}hyper_connection_mixer"),
            hidden_size,
            hc_count,
            hc_lowrank,
            false,
        )?;

        // 4. Compact 1-layer paged FP16 QSA KV pool (strictly <= 64 MiB/rank).
        let max_seq_slots = max_num_seqs.max(1);
        let bytes_per_page_kv = 2 * MTP_QSA_PAGE_SIZE * qsa_kv_heads * MTP_QSA_HEAD_DIM * 2;
        let max_pages_total = (MTP_MAX_KV_BYTES_PER_RANK / bytes_per_page_kv).max(max_seq_slots);
        let pages_per_seq = (max_pages_total / max_seq_slots).clamp(1, MTP_DEFAULT_PAGES_PER_SEQ);
        let window_tokens = pages_per_seq * MTP_QSA_PAGE_SIZE;
        let total_kv_blocks = max_seq_slots * pages_per_seq;
        let single_cache_bytes =
            total_kv_blocks * MTP_QSA_PAGE_SIZE * qsa_kv_heads * MTP_QSA_HEAD_DIM * 2;
        let k_cache = runtime.alloc_device(single_cache_bytes)?;
        let v_cache = runtime.alloc_device(single_cache_bytes)?;
        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        if runtime.backend() == CudaBackend::RealCuda {
            let zero_stream = runtime.create_stream()?;
            humming_locks.zero_async(&zero_stream)?;
            zero_stream.synchronize()?;
        }
        let mtp_pending_seam_hidden = runtime.alloc_device(max_seq_slots * hc_hidden * 2)?;
        let eff_spec = (num_spec_tokens as usize).max(1);
        let supergraph = Mtp4SuperGraphState::new(
            runtime,
            max_seq_slots,
            eff_spec,
            hc_hidden,
            hidden_size,
            tp,
        )?;

        let weights_vram_bytes = (pre_fc_norm_embedding.len()
            + fc_embedding.len()
            + pre_fc_norm_hidden.len()
            + fc_hidden.len()
            + k_cache.len()
            + v_cache.len()
            + mtp_pending_seam_hidden.len()) as u64
            + attn_hc.vram_bytes()
            + self_attn.vram_bytes()
            + mlp_hc.vram_bytes()
            + moe.vram_bytes()
            + final_hc_mixer.vram_bytes()
            + supergraph.vram_bytes();
        tracing::info!(
            rank,
            world_size,
            ep,
            device_id,
            mtp_prefix = %mtp_prefix,
            num_spec_tokens = eff_spec,
            moe_expert_start = moe.expert_start,
            moe_local_experts = moe.num_local_experts,
            moe_local_inter = moe.local_inter,
            window_tokens,
            kv_mib = (single_cache_bytes * 2) / (1024 * 1024),
            total_vram_mib = weights_vram_bytes / (1024 * 1024),
            supergraph_enabled = supergraph.enabled,
            "loaded Qwen4MtpGpuDrafter real BF16->FP16 weights & compact paged FP16 QSA KV"
        );

        Ok(Self {
            num_spec_tokens: eff_spec,
            hidden_size,
            hc_count,
            hc_hidden,
            hc_lowrank,
            qsa_q_heads,
            qsa_kv_heads,
            max_seq_slots,
            pages_per_seq,
            window_tokens,
            total_kv_blocks,
            pre_fc_norm_embedding,
            fc_embedding,
            pre_fc_norm_hidden,
            fc_hidden,
            attn_hc,
            self_attn,
            mlp_hc,
            moe,
            final_hc_mixer,
            k_cache,
            v_cache,
            num_sms: 56,
            humming_locks,
            mtp_kv_lens: vec![0u32; max_seq_slots],
            mtp_ring_pos: vec![0u32; max_seq_slots],
            mtp_last_base_len: vec![0u32; max_seq_slots],
            mtp_last_base_ring: vec![0u32; max_seq_slots],
            mtp_has_pending_drafts: vec![false; max_seq_slots],
            mtp_last_pos: vec![0u32; max_seq_slots],
            mtp_prefilled_up_to_pos: vec![0u32; max_seq_slots],
            mtp_pending_seam_hidden,
            mtp_has_pending_seam: vec![false; max_seq_slots],
            mtp_pending_seam_pos: vec![0u32; max_seq_slots],
            supergraph,
            hot_vocab_head: None,
            weights_vram_bytes,
        })
    }
}
