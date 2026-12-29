use super::*;
use crate::spec_gpu::SPEC_DEVICE_CHAIN_MAX_BATCH;
use sm75_core::{LmHeadQuantMode, ModelArch, ParallelTopology, Sm75Config};
use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
use std::collections::BTreeMap;
use std::path::Path;

fn write_synthetic_safetensors(
    path: &Path,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut header_map = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), serde_json::Value::String((*dtype).into()));
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(shape.iter().map(|&s| serde_json::json!(s)).collect()),
        );
        entry.insert("data_offsets".into(), serde_json::json!([start, end]));
        header_map.insert((*name).into(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&data);
    std::fs::write(path, file_bytes).unwrap();
}

#[test]
fn mtp4_loads_all_31_fused_3d_bf16_tensors_and_shards_tp4_ep4() {
    let dir = std::env::temp_dir().join(format!("sm75_mtp4_unit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Keep exact Qwen4 hidden/HC/QSA dims with compact expert count E=8 & inter=16 for fast test.
    let h = MTP_HIDDEN_SIZE;
    let hc_h = MTP_HC_HIDDEN;
    let lr = MTP_HC_LOWRANK;
    let hc_c = MTP_HC_COUNT;
    let num_experts = 8usize;
    let expert_inter = 16usize;
    let shared_inter = 16usize;

    let bf16_zeros = |n: usize| vec![0u8; n * 2];
    let mut t: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

    // 4 top-level pre-fc tensors
    t.insert("mtp.pre_fc_norm_embedding.weight".into(), (vec![h], bf16_zeros(h)));
    t.insert("mtp.fc_embedding.weight".into(), (vec![h, h], bf16_zeros(h * h)));
    t.insert("mtp.pre_fc_norm_hidden.weight".into(), (vec![hc_h], bf16_zeros(hc_h)));
    t.insert("mtp.fc_hidden.weight".into(), (vec![h, h], bf16_zeros(h * h)));

    // 3 final hyper_connection_mixer tensors (no block_inject_weight)
    t.insert("mtp.hyper_connection_mixer.hc_norm.weight".into(), (vec![hc_h], bf16_zeros(hc_h)));
    t.insert(
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        (vec![lr, hc_h], bf16_zeros(lr * hc_h)),
    );
    t.insert(
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
        (vec![hc_h, lr], bf16_zeros(hc_h * lr)),
    );

    // 8 layer-0 HC tensors (attn + mlp)
    for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
        let p = format!("mtp.layers.0.{hc}.");
        t.insert(format!("{p}hc_norm.weight"), (vec![hc_h], bf16_zeros(hc_h)));
        t.insert(
            format!("{p}input_mix_weight_down.weight"),
            (vec![lr, hc_h], bf16_zeros(lr * hc_h)),
        );
        t.insert(
            format!("{p}block_inject_weight.weight"),
            (vec![hc_c, hc_h], bf16_zeros(hc_c * hc_h)),
        );
        t.insert(
            format!("{p}input_mix_weight_up.weight"),
            (vec![hc_h, lr], bf16_zeros(hc_h * lr)),
        );
    }

    // 9 layer-0 QSA + indexer tensors
    let sa = "mtp.layers.0.self_attn.";
    t.insert(format!("{sa}q_proj.weight"), (vec![16 * 512, h], bf16_zeros(16 * 512 * h)));
    t.insert(format!("{sa}k_proj.weight"), (vec![2 * 256, h], bf16_zeros(2 * 256 * h)));
    t.insert(format!("{sa}v_proj.weight"), (vec![2 * 256, h], bf16_zeros(2 * 256 * h)));
    t.insert(format!("{sa}o_proj.weight"), (vec![h, 16 * 256], bf16_zeros(h * 16 * 256)));
    t.insert(format!("{sa}q_norm.weight"), (vec![256], bf16_zeros(256)));
    t.insert(format!("{sa}k_norm.weight"), (vec![256], bf16_zeros(256)));
    t.insert(
        format!("{sa}indexer.index_qk_proj.weight"),
        (vec![5 * 128, h], bf16_zeros(5 * 128 * h)),
    );
    t.insert(format!("{sa}indexer.q_layernorm.weight"), (vec![128], bf16_zeros(128)));
    t.insert(format!("{sa}indexer.k_layernorm.weight"), (vec![128], bf16_zeros(128)));

    // 7 layer-0 MoE + shared expert tensors (total = 31 tensors!)
    let mlp = "mtp.layers.0.mlp.";
    t.insert(
        format!("{mlp}gate.weight"),
        (vec![num_experts, h], bf16_zeros(num_experts * h)),
    );
    t.insert(
        format!("{mlp}shared_expert.gate_proj.weight"),
        (vec![shared_inter, h], bf16_zeros(shared_inter * h)),
    );
    t.insert(
        format!("{mlp}shared_expert.up_proj.weight"),
        (vec![shared_inter, h], bf16_zeros(shared_inter * h)),
    );
    t.insert(
        format!("{mlp}shared_expert.down_proj.weight"),
        (vec![h, shared_inter], bf16_zeros(h * shared_inter)),
    );
    t.insert(format!("{mlp}shared_expert_gate.weight"), (vec![1, h], bf16_zeros(h)));
    t.insert(
        format!("{mlp}experts.gate_up_proj"),
        (
            vec![num_experts, 2 * expert_inter, h],
            bf16_zeros(num_experts * 2 * expert_inter * h),
        ),
    );
    t.insert(
        format!("{mlp}experts.down_proj"),
        (
            vec![num_experts, h, expert_inter],
            bf16_zeros(num_experts * h * expert_inter),
        ),
    );
    assert_eq!(t.len(), 31);

    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t
        .iter()
        .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
        .collect();
    write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

    let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
    let cfg = Sm75Config {
        arch: ModelArch::Qwen4Moe35BA3B,
        model_path: dir.to_string_lossy().to_string(),
        topology: ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        },
        ..Default::default()
    };

    for rank in 0..4u32 {
        let mut m = Qwen4MtpGpuDrafter::load(&cfg, 4, rank, 4, rank as i32, &rt, 4).unwrap();
        assert_eq!(m.num_spec_tokens(), 4);
        assert_eq!(m.qsa_q_heads, 4);
        assert_eq!(m.qsa_kv_heads, 1);
        assert_eq!(m.moe.num_local_experts, 2);
        assert_eq!(m.moe.expert_start, (rank as usize) * 2);
        assert_eq!(m.moe.local_inter, expert_inter);
        assert_eq!(m.moe.shared_inter_local, shared_inter / 4);
        assert!(m.self_attn.has_indexer_in_ckpt);
        assert_eq!(m.window_tokens, 2048);
        assert!(m.k_cache.len() + m.v_cache.len() <= MTP_MAX_KV_BYTES_PER_RANK);
        m.mtp_kv_lens[0] = 17;
        m.reset_seq_slot(0);
        assert_eq!(m.mtp_kv_lens[0], 0);
        assert_eq!(m.mtp_ring_pos[0], 0);
        assert!(!m.mtp_has_pending_seam[0]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mtp4_lm_head_dispatch_routes_w8a16_w8a8_and_fp16() {
    assert_eq!(
        select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::W8A16), 1),
        "w8a16"
    );
    assert_eq!(
        select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::W8A16), 16),
        "w8a16"
    );
    assert_eq!(
        select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::Int8Group128), 4),
        "w8a16"
    );
    assert_eq!(
        select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::Int8Group128), 16),
        "w8a8"
    );
    assert_eq!(select_mtp4_lm_head_dispatch_kind(None, 4), "fp16");
}

#[test]
fn mtp4_rejects_muse_glimmer_arch_with_dflash2_guidance() {
    let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
    let cfg = Sm75Config {
        arch: ModelArch::MuseGlimmer15_30B,
        model_path: "/nonexistent/muse".to_string(),
        ..Default::default()
    };
    let err = Qwen4MtpGpuDrafter::load(&cfg, 4, 0, 1, 0, &rt, 4)
        .expect_err("Muse MTP4 load must fail cleanly");
    let msg = err.to_string();
    assert!(
        msg.contains("Muse-Glimmer-1.5-30B") && msg.contains("DFlash-2"),
        "unexpected error: {msg}"
    );
}

#[test]
fn mtp4_supergraph_shared_workspace_and_b1_to_b4_device_chain() {
    let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
    let mut sg = Mtp4SuperGraphState::new(&rt, 4, 4, MTP_HC_HIDDEN, MTP_HIDDEN_SIZE, 4).unwrap();
    let initial_bytes = sg.vram_bytes();
    assert!(sg.peer_gather_cap_elems >= 4 * 4 * MTP_HIDDEN_SIZE);

    // Recording both MTP3 (`verify_width=4`) and MTP4 (`verify_width=5`) across `B=1..4`
    // reuses the exact same fixed-address workspace with zero extra VRAM allocation.
    for b in 1..=SPEC_DEVICE_CHAIN_MAX_BATCH {
        for &w in &[4usize, 5] {
            sg.record_shared_width(b, w, MTP_HIDDEN_SIZE);
        }
    }
    assert_eq!(sg.shared_records.len(), 8);
    assert_eq!(sg.vram_bytes(), initial_bytes);

    let slots = [0u32, 1, 2, 3];
    let spec = sg
        .device_chain
        .begin_device_draft(4, 4, &slots, 0x2000_0000, true)
        .unwrap();
    assert_eq!(spec.batch_size, 4);
    assert_eq!(spec.verify_width, 5);
    assert!(sg.device_chain.chain_to_verify(4, 5, &slots));
    sg.device_chain.finish_verify_cycle(3);
    assert_eq!(sg.device_chain.chained_steps_total(), 1);
    assert_eq!(sg.device_chain.host_syncs_avoided_total(), 4);
}
