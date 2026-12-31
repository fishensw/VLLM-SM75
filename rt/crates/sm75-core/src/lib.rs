#![recursion_limit = "256"]

pub mod config;
pub mod error;
pub mod hw;
pub mod kv;
pub mod metrics;
pub mod step;
pub mod traits;
pub mod tuning;

pub use config::{
    parse_lm_head_certify_env, parse_vision_env, resolve_auto_kv_offload_gib,
    resolve_pack_cache_quota_bytes, DenseQuantMode, DpKvP2pMode, KvCacheDType, KvOffloadMode,
    LayerAttnKind, LmHeadQuantMode, ModelArch, ModelGeometry, PackCacheQuotaMode,
    ParallelTopology, QuantScheme, Sm75Config, SpecMode, VisionGeometry,
    AUTO_KV_COLLECTIVES_RESERVE_BYTES, AUTO_KV_OS_RESERVE_BYTES,
    DEFAULT_AUTO_PACK_CACHE_MAX_BYTES, DEFAULT_INT8_SQNR_MIN_DB, DEFAULT_LM_HEAD_CERTIFY_QPN4,
    DEFAULT_MUSE_RADIX_SLOTS, DEFAULT_PREFILL_STALL_BUDGET_MS, DEFAULT_PURE_PHASE_INTERLEAVE,
    DEFAULT_VISION_ENABLED, MAX_MUSE_RADIX_SLOTS, MAX_MUSE_SWA_RING_SLOTS, MUSE_SWA_RING_CAP,
};
pub use error::{Result, Sm75Error};
pub use hw::{
    detect_host_ram_gib, estimate_runtime_vram_overhead_bytes, max_dcp_for_tp_raw,
    probe_dev_shm_available_bytes, probe_dev_shm_bytes, read_pci_bdf_numa_node, CgroupMemoryInfo,
    GpuDeviceTopology, HostLimitsInfo, HostTopology, NcclEnvRecommendation, TopologyRecommendation,
};
pub use kv::{KvPoolKind, KvPoolStats};
pub use metrics::{
    EngineMetrics, L2StateMetrics, PackCacheStatus, SpecAccounting, SpecDecodeSnapshot,
    TieredKvMetricsSnapshot,
};
pub use step::{
    DecodedImage, DraftProposal, GrammarMaskHook, KvBlockDmaOp, KvDmaDirection, Pool3OpKind,
    RequestId, SamplingParams, SeqId, SeqSpecMeta, SequenceStep, StepPlan, TokenDelta,
    TokenLogprobEntry, VerifyResult, VisionBatch, DEFAULT_PLE_PAD_TOKEN_ID, PENALTY_PREFIX_CAP,
    QWEN4_PENALTY_CAP,
};
pub use traits::{EngineHandle, ForwardOutput, ModelForward, SpecDrafter, VisionEncoder};
pub use tuning::{
    AutoBool, AutoU32, AutoUsize, CliEmitMode, DebugEnvOverride, DebugOverrides,
    DualFp16ResolvedMode, EffectiveRuntimeConfig, HardwareTopologyProfile, NamedPreset,
    P2pDmaModePolicy, PackCacheMode, ParamSource, PleRamMode, PrefillArRouteMode, ResolvedParam,
    RtTuningConfig, VisionMode, SCHEMA_HASH,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_your_norms_strong_coupling() {
        let mut cfg = Sm75Config::default();
        cfg.moe_top_k = Some(4);
        cfg.moe_norm_calibration = false;
        cfg.normalize_and_validate().unwrap();
        assert!(cfg.moe_norm_calibration, "k=4 != k_train=8 must force token_alpha");

        cfg.moe_top_k = Some(8);
        cfg.moe_norm_calibration = true;
        cfg.normalize_and_validate().unwrap();
        assert!(!cfg.moe_norm_calibration, "k=8 == k_train=8 must disable token_alpha");
    }

    #[test]
    fn free_kv_spec_quant_matrix() {
        for quant in [QuantScheme::Fp8, QuantScheme::Nvfp4Mixed] {
            for kv in [KvCacheDType::Fp16, KvCacheDType::Fp8, KvCacheDType::Nvfp4] {
                for spec in [
                    SpecMode::Off,
                    SpecMode::Mtp { num_spec_tokens: 4 },
                    SpecMode::DFlash2 {
                        draft_model_path: "/tmp/dflash2".into(),
                        num_spec_tokens: 7,
                        block_size: 8,
                    },
                    SpecMode::DSpark {
                        draft_model_path: "/tmp/dspark".into(),
                        num_spec_tokens: 7,
                        block_size: 7,
                        confidence_alpha: 1.0,
                        markov_rank: 256,
                    },
                ] {
                    let mut cfg = Sm75Config {
                        quant,
                        kv_dtype: kv,
                        spec_mode: spec,
                        max_model_len: -1,
                        ..Default::default()
                    };
                    cfg.normalize_and_validate().unwrap();
                }
            }
        }
    }

    #[test]
    fn prometheus_renders_ultra_contract() {
        let m = EngineMetrics::default();
        m.active_spec_k.store(7, std::sync::atomic::Ordering::Relaxed);
        m.record_spec_step(7, 4);
        let text = m.render_prometheus("Qwen4-35B-A3B-NVFP4");
        assert!(text.contains("vllm:num_requests_running"));
        assert!(text.contains("vllm:kv_cache_usage_perc"));
        assert!(text.contains("vllm:spec_decode_num_accepted_tokens_per_pos_total"));
        assert!(text.contains("vllm:cpu_kv_offload_restored_bytes_total"));
    }

    #[test]
    fn sequence_step_and_forward_output_defaults_are_well_formed() {
        let step = SequenceStep::default();
        assert!(step.is_final_prefill_chunk);
        assert_eq!(step.prev_accepted_slot_idx, 0);
        assert_eq!(step.ple_prev2_tokens, [DEFAULT_PLE_PAD_TOKEN_ID; 2]);
        assert!(step.draft_tokens.is_empty());
        assert!(!step.sampling.logprobs);
        assert_eq!(step.sampling.top_logprobs, 0);

        let out = ForwardOutput::default();
        assert!(out.emitted_tokens.is_empty());
        assert!(out.accepted_drafts.is_empty());
        assert!(out.committed_slot_idx.is_empty());
        assert!(out.next_drafts.is_empty());
        assert!(out.emitted_logprobs.is_empty());
    }
}
