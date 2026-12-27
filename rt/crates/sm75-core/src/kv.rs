use serde::{Deserialize, Serialize};

/// Four decoupled typed GPU KV pools eliminating vLLM's 1.49-2.01 GiB/GPU uniform padding waste.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPoolKind {
    /// Main QSA (10L) or Full Attention (16L / 13L Global) KV pages (FP16 / FP8 / NVFP4).
    MainAttention,
    /// QSA MQA Indexer K pages (FP16 [16, 4, 128] = 16 KiB/page instead of padded 36-72 KiB!).
    QsaIndexer,
    /// GDN recurrent slots (30L or 48L conv_state + FP32 ssm_state [Hv/tp, 128, 128]).
    GdnRecurrent,
    /// PLE/Engram dilated conv states + optional DFlash2/DSpark draft KV ring.
    AuxStateAndDraft,
    /// Fixed FP16 sliding-window attention ring buffer (e.g. Muse-Glimmer 39L SWA-2048).
    SwaRing,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvPoolStats {
    pub total_blocks: u64,
    pub used_blocks: u64,
    pub page_size: u32,
    pub gpu_kv_bytes_per_rank: u64,
    pub cpu_kv_bytes: u64,
    pub effective_max_model_len: u32,
    pub total_gpu_kv_tokens: u64,
    pub max_concurrency_ratio: f64,
    pub padding_reclaimed_bytes_per_rank: u64,
    pub prefix_hit_tokens: u64,
    pub prefix_query_tokens: u64,
    pub cpu_to_gpu_bytes: u64,
    pub gpu_to_cpu_bytes: u64,
    pub preemptions: u64,
}

impl KvPoolStats {
    /// Exact vLLM-compatible startup log lines parsed by Ultra console's capacity regex.
    pub fn vllm_compat_startup_lines(&self) -> Vec<String> {
        let gib = self.gpu_kv_bytes_per_rank as f64 / (1024.0 * 1024.0 * 1024.0);
        vec![
            format!("Available KV cache memory: {:.2} GiB", gib),
            format!("GPU KV cache size: {} tokens", self.total_gpu_kv_tokens),
            format!(
                "Maximum concurrency for {} tokens per request: {:.2}x",
                self.effective_max_model_len, self.max_concurrency_ratio
            ),
        ]
    }
}
