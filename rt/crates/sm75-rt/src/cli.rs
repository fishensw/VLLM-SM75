use crate::{audit_ptx, doctor, plan};
use clap::{Args, Parser, Subcommand, ValueEnum};
use sm75_core::config::{
    DenseQuantMode, LmHeadQuantMode, DEFAULT_IMAGE_EMBED_CACHE_MB, DEFAULT_INT8_SQNR_MIN_DB,
    DEFAULT_MAX_AUDIOS_PER_PROMPT, DEFAULT_MAX_VIDEOS_PER_PROMPT,
    DEFAULT_PREFILL_CHUNK_12K_MODE, DEFAULT_SSD_CACHE_INTERVAL_TOKENS, DEFAULT_SSD_CACHE_MAX_GB,
    DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_MAX_FRAMES,
};
use sm75_core::{KvCacheDType, ModelArch, QuantScheme};
use sm75_server::ParserKind;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ArchArg {
    #[value(alias = "qwen4_moe_35b_a3b", alias = "qwen4-35b-a3b")]
    Qwen4,
    #[value(alias = "qwen38_dense_27b", alias = "qwen3.8", alias = "qwen38-27b")]
    Qwen38,
    #[value(
        name = "muse_glimmer",
        alias = "muse-glimmer",
        alias = "muse",
        alias = "muse_glimmer_1_5_30b"
    )]
    MuseGlimmer,
}

impl From<ArchArg> for ModelArch {
    fn from(value: ArchArg) -> Self {
        match value {
            ArchArg::Qwen4 => ModelArch::Qwen4Moe35BA3B,
            ArchArg::Qwen38 => ModelArch::Qwen38Dense27B,
            ArchArg::MuseGlimmer => ModelArch::MuseGlimmer15_30B,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum QuantArg {
    Fp8,
    #[value(alias = "nvfp4_mixed", alias = "nvfp4-mixed")]
    Nvfp4,
}

impl From<QuantArg> for QuantScheme {
    fn from(value: QuantArg) -> Self {
        match value {
            QuantArg::Fp8 => QuantScheme::Fp8,
            QuantArg::Nvfp4 => QuantScheme::Nvfp4Mixed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum DenseQuantArg {
    #[value(name = "int8-group128", alias = "int8_group128", alias = "int8")]
    Int8Group128,
    #[value(name = "w8a16")]
    W8a16,
    #[value(name = "fp16")]
    Fp16,
}

impl From<DenseQuantArg> for DenseQuantMode {
    fn from(value: DenseQuantArg) -> Self {
        match value {
            DenseQuantArg::Int8Group128 => DenseQuantMode::Int8Group128,
            DenseQuantArg::W8a16 => DenseQuantMode::W8A16,
            DenseQuantArg::Fp16 => DenseQuantMode::Fp16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum LmHeadQuantArg {
    #[value(name = "w8a16")]
    W8a16,
    #[value(name = "fp16")]
    Fp16,
    #[value(name = "int8-group128", alias = "int8_group128", alias = "int8")]
    Int8Group128,
}

impl From<LmHeadQuantArg> for LmHeadQuantMode {
    fn from(value: LmHeadQuantArg) -> Self {
        match value {
            LmHeadQuantArg::W8a16 => LmHeadQuantMode::W8A16,
            LmHeadQuantArg::Fp16 => LmHeadQuantMode::Fp16,
            LmHeadQuantArg::Int8Group128 => LmHeadQuantMode::Int8Group128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum KvDTypeArg {
    Fp16,
    Fp8,
    Nvfp4,
}

impl From<KvDTypeArg> for KvCacheDType {
    fn from(value: KvDTypeArg) -> Self {
        match value {
            KvDTypeArg::Fp16 => KvCacheDType::Fp16,
            KvDTypeArg::Fp8 => KvCacheDType::Fp8,
            KvDTypeArg::Nvfp4 => KvCacheDType::Nvfp4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SpecMethodArg {
    #[value(alias = "none")]
    Off,
    Mtp,
    #[value(alias = "dflash")]
    Dflash2,
    Dspark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ParserArg {
    Qwen4,
    #[value(alias = "qwen3_coder", alias = "qwen3-coder")]
    Qwen3Coder,
    #[value(name = "muse_glimmer", alias = "muse-glimmer", alias = "muse")]
    MuseGlimmer,
}

impl From<ParserArg> for ParserKind {
    fn from(value: ParserArg) -> Self {
        match value {
            ParserArg::Qwen4 => ParserKind::Qwen4,
            ParserArg::Qwen3Coder => ParserKind::Qwen3Coder,
            ParserArg::MuseGlimmer => ParserKind::MuseGlimmer,
        }
    }
}

pub(crate) fn resolve_parser_kind(parser: Option<ParserArg>, arch: ModelArch) -> ParserKind {
    match parser {
        Some(p) => p.into(),
        None if arch == ModelArch::MuseGlimmer15_30B => ParserKind::MuseGlimmer,
        None => ParserKind::Qwen4,
    }
}

fn parse_max_model_len(raw: &str) -> std::result::Result<i64, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("auto") || trimmed == "-1" {
        return Ok(-1);
    }
    if let Some(prefix) = trimmed.strip_suffix('K') {
        let n: f64 = prefix
            .parse()
            .map_err(|_| format!("invalid max-model-len '{raw}'"))?;
        return Ok((n * 1024.0).round() as i64);
    }
    if let Some(prefix) = trimmed.strip_suffix('k') {
        let n: f64 = prefix
            .parse()
            .map_err(|_| format!("invalid max-model-len '{raw}'"))?;
        return Ok((n * 1000.0).round() as i64);
    }
    trimmed
        .parse::<i64>()
        .map_err(|_| format!("invalid max-model-len '{raw}': expected integer, -1, or auto"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum VisionArg {
    Auto,
    Off,
}

fn parse_prefill_chunk_12k_mode(raw: &str) -> std::result::Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok("auto".to_string()),
        "1" => Ok("1".to_string()),
        "0" => Ok("0".to_string()),
        _ => Err(format!(
            "invalid --prefill-chunk-12k value '{raw}': expected auto, 1, or 0"
        )),
    }
}

fn parse_spec_adaptive_arg(raw: &str) -> std::result::Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(format!(
            "invalid --spec-adaptive value '{raw}': expected true/false/1/0/on/off"
        )),
    }
}

pub(crate) fn parse_spec_adaptive_from_args(args: &[String]) -> Option<bool> {
    let mut result = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--" {
            break;
        }
        if arg == "--spec-adaptive" {
            result = Some(true);
        } else if let Some(val) = arg.strip_prefix("--spec-adaptive=") {
            if let Ok(parsed) = parse_spec_adaptive_arg(val) {
                result = Some(parsed);
            }
        }
    }
    result
}

pub(crate) fn apply_spec_adaptive_env_before_tokio(args: &[String]) {
    let cli_val = parse_spec_adaptive_from_args(args);
    let val = cli_val.or_else(|| {
        std::env::var("SM75_SPEC_ADAPTIVE")
            .ok()
            .or_else(|| std::env::var("SM75_DFLASH_ADAPTIVE").ok())
            .and_then(|s| parse_spec_adaptive_arg(&s).ok())
    });
    if let Some(enabled) = val {
        let s = if enabled { "1" } else { "0" };
        if cli_val.is_some() || std::env::var_os("SM75_SPEC_ADAPTIVE").is_none() {
            std::env::set_var("SM75_SPEC_ADAPTIVE", s);
        }
        if cli_val.is_some() || std::env::var_os("SM75_DFLASH_ADAPTIVE").is_none() {
            std::env::set_var("SM75_DFLASH_ADAPTIVE", s);
        }
    }
}

pub(crate) fn resolve_vision_enabled(vision_arg: VisionArg, env_vision_enabled: bool) -> bool {
    match vision_arg {
        VisionArg::Off => false,
        VisionArg::Auto => env_vision_enabled,
    }
}

#[derive(Debug, Clone, Args)]
pub(crate) struct PcieThroughputArgs {
    /// Emit compact JSON array `[{"index":0,"rxKBps":...,"txKBps":...}]`.
    #[arg(long, default_value_t = false)]
    pub(crate) json: bool,
}

pub(crate) fn run_pcie_throughput(args: &PcieThroughputArgs) -> ExitCode {
    match sm75_cuda::nvml::sample_all_pcie_throughput() {
        Ok(samples) => {
            if args.json {
                println!("{}", sm75_cuda::nvml::format_pcie_samples_json(&samples));
            } else {
                println!("{:<6} {:>12} {:>12}", "GPU", "RX (KB/s)", "TX (KB/s)");
                for s in &samples {
                    println!("{:<6} {:>12} {:>12}", s.index, s.rx_kbps, s.tx_kbps);
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("sm75-rt pcie-throughput error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Start the HTTP/SSE inference server (default when no subcommand is given).
    Serve,
    /// Read-only live hardware, P2P silicon probe, P8/ECC, and mapped library self-check.
    Doctor(doctor::DoctorArgs),
    /// Zero-GPU read-only pre-launch capacity, vision VRAM delta, and .sm75pack header planner.
    Plan(plan::PlanArgs),
    /// cuobjdump SM75 zero-spill and architecture PTX/SASS auditor.
    #[command(name = "audit-ptx")]
    AuditPtx(audit_ptx::AuditPtxArgs),
    /// P8-safe NVML PCIe RX/TX throughput probe (zero CUDA/model init).
    #[command(name = "pcie-throughput")]
    PcieThroughput(PcieThroughputArgs),
}

/// VLLM-SM75-RT SM75 inference runtime.
#[derive(Debug, Parser)]
#[command(
    name = "sm75-rt",
    version = sm75_core::metrics::SM75_RT_RELEASE_VERSION,
    about = "SM75-RT inference runtime for Qwen4-35B-A3B, Qwen3.8-27B, and Muse-Glimmer-1.5-30B-NVFP4"
)]
pub(crate) struct Cli {
    /// Optional diagnostic/serving subcommand (omitted = default serve / CLI flags mode).
    #[command(subcommand)]
    pub(crate) command: Option<Command>,

    /// Local HuggingFace model checkpoint directory.
    #[arg(long, env = "MODEL", global = true, default_value = "")]
    pub(crate) model: String,

    /// Model identifier exposed in `/v1/models` and `/metrics`.
    #[arg(long, env = "SERVED_MODEL_NAME", global = true)]
    pub(crate) served_model_name: Option<String>,

    /// Target model architecture (`qwen4`, `qwen38`, or `muse_glimmer`); auto-detected from `config.json` if omitted.
    #[arg(long, value_enum, global = true)]
    pub(crate) arch: Option<ArchArg>,

    /// Weight quantization scheme (`fp8` or `nvfp4`); auto-detected from Safetensors checkpoint if omitted.
    #[arg(long, value_enum, global = true)]
    pub(crate) quant: Option<QuantArg>,

    /// Dense projection quantization mode (`int8-group128`, `w8a16`, or `fp16`).
    #[arg(long, value_enum, global = true, default_value_t = DenseQuantArg::Int8Group128)]
    pub(crate) dense_quant: DenseQuantArg,

    /// `lm_head` quantization mode (`w8a16`, `fp16`, or `int8-group128`; strictly defaults to `w8a16`).
    #[arg(long, value_enum, global = true, default_value_t = LmHeadQuantArg::W8a16)]
    pub(crate) lm_head_quant: LmHeadQuantArg,

    /// Minimum per-tensor SQNR (dB) required before INT8 Group128 auto-fallback (default: `35.0`).
    #[arg(long, global = true, default_value_t = DEFAULT_INT8_SQNR_MIN_DB)]
    pub(crate) int8_sqnr_min_db: f32,

    /// Main attention KV cache format (`fp16`, `fp8`, or `nvfp4`).
    #[arg(long, value_enum, global = true, default_value_t = KvDTypeArg::Fp8)]
    pub(crate) kv_cache_dtype: KvDTypeArg,

    /// Context length (`-1` or `auto` fits maximum GPU KV pool across all SpecModes).
    #[arg(
        long,
        global = true,
        default_value = "-1",
        allow_hyphen_values = true,
        value_parser = parse_max_model_len
    )]
    pub(crate) max_model_len: i64,

    /// Maximum concurrent active sequences (`[1, 64]`).
    #[arg(long, global = true, default_value_t = 4)]
    pub(crate) max_num_seqs: u32,

    /// Maximum total tokens scheduled per chunked-prefill batch.
    /// When omitted, resolves to `2048` on Muse-Glimmer, `12288` on Qwen4 TP>=4 when
    /// `--prefill-chunk-12k != 0` and VRAM headroom permits, else `5120`.
    #[arg(long, global = true)]
    pub(crate) max_num_batched_tokens: Option<u32>,

    /// Long-prefill token budget threshold for mixed decode/prefill scheduling.
    #[arg(long, global = true, default_value_t = 1920)]
    pub(crate) long_prefill_token_threshold: u32,

    /// Fraction of per-GPU VRAM allocated to runtime + KV cache (`[0.2, 0.98]`).
    #[arg(long, global = true, default_value_t = 0.90)]
    pub(crate) gpu_memory_utilization: f32,

    /// Host pinned RAM allocated for Tier-2 CPU KV prefix offload (GiB).
    #[arg(long, global = true, default_value_t = 16.0)]
    pub(crate) cpu_kv_offload_gib: f32,

    /// Optional L3 V5 `O_DIRECT` SSD prefix cache directory (`SM75_SSD_CACHE_DIR`).
    #[arg(long, env = "SM75_SSD_CACHE_DIR", global = true)]
    pub(crate) ssd_cache_dir: Option<String>,

    /// Maximum L3 V5 SSD prefix cache disk quota in GiB (default: `256`).
    #[arg(
        long,
        env = "SM75_SSD_CACHE_MAX_GB",
        global = true,
        default_value_t = DEFAULT_SSD_CACHE_MAX_GB
    )]
    pub(crate) ssd_cache_max_gb: u64,

    /// Interval checkpoint spacing in tokens for L3 V5 SSD prefix cache (default: `98304`).
    #[arg(
        long,
        env = "SM75_SSD_CACHE_INTERVAL_TOKENS",
        global = true,
        default_value_t = DEFAULT_SSD_CACHE_INTERVAL_TOKENS
    )]
    pub(crate) ssd_cache_interval_tokens: u32,

    /// Multimodal image embedding cache budget in MiB (default: `2048`, `0` disables).
    #[arg(
        long,
        env = "SM75_IMAGE_EMBED_CACHE_MB",
        global = true,
        default_value_t = DEFAULT_IMAGE_EMBED_CACHE_MB
    )]
    pub(crate) image_embed_cache_mb: usize,

    /// 12K prefill chunking mode (`auto`, `1`, or `0`; Muse-Glimmer remains locked to 2048).
    #[arg(
        long = "prefill-chunk-12k",
        env = "SM75_PREFILL_CHUNK_12K",
        global = true,
        default_value = DEFAULT_PREFILL_CHUNK_12K_MODE,
        value_parser = parse_prefill_chunk_12k_mode
    )]
    pub(crate) prefill_chunk_12k: String,

    /// Active MoE experts per token (Qwen4 `k_train=8`; setting != 8 enables Watch Your Norms calibration).
    #[arg(long, global = true)]
    pub(crate) moe_top_k: Option<u32>,

    /// Speculative decoding method (`off`, `mtp`, `dflash2`, `dspark`).
    #[arg(
        long,
        alias = "speculative-method",
        value_enum,
        global = true,
        default_value_t = SpecMethodArg::Off
    )]
    pub(crate) spec_method: SpecMethodArg,

    /// Local path to DFlash2 / DSpark draft checkpoint.
    #[arg(
        long,
        alias = "speculative-draft-model",
        env = "DRAFT_MODEL",
        global = true
    )]
    pub(crate) draft_model: Option<String>,

    /// Number of speculative draft tokens per verification step.
    #[arg(long, alias = "num-speculative-tokens", global = true)]
    pub(crate) num_spec_tokens: Option<u32>,

    /// Adaptive speculative drafting switch (`--spec-adaptive` or `--spec-adaptive=true|false|1|0`;
    /// falls back to `SM75_SPEC_ADAPTIVE` / `SM75_DFLASH_ADAPTIVE`).
    #[arg(
        long,
        global = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_spec_adaptive_arg
    )]
    pub(crate) spec_adaptive: Option<bool>,

    /// Tensor-parallel degree (`1`, `2`, `4`, or `8`).
    #[arg(long, alias = "tensor-parallel-size", global = true, default_value_t = 4)]
    pub(crate) tp: u32,

    /// Expert-parallel degree (defaults to 4 for Qwen4 TP4, else 1).
    #[arg(long, alias = "expert-parallel-size", global = true)]
    pub(crate) ep: Option<u32>,

    /// Decode context-parallel degree dividing `--tp`.
    #[arg(long, alias = "decode-context-parallel-size", global = true)]
    pub(crate) dcp: Option<u32>,

    /// Data-parallel replica count.
    #[arg(long, alias = "data-parallel-size", global = true, default_value_t = 1)]
    pub(crate) dp: u32,

    /// Vision/ViT encoder mode (`auto` honors `SM75_VISION`, `off` skips GPU 0 ViT load and reclaims ~0.96 GiB).
    #[arg(long, value_enum, global = true, default_value_t = VisionArg::Auto)]
    pub(crate) vision: VisionArg,

    /// Maximum multimodal images accepted per chat prompt (`[1, 128]`).
    #[arg(
        long,
        global = true,
        default_value_t = sm75_core::config::DEFAULT_MAX_IMAGES_PER_PROMPT
    )]
    pub(crate) max_images_per_prompt: u32,

    /// Maximum multimodal videos accepted per prompt (`[0, 8]`; `0` disables video input).
    #[arg(
        long,
        global = true,
        default_value_t = DEFAULT_MAX_VIDEOS_PER_PROMPT
    )]
    pub(crate) max_videos_per_prompt: u32,

    /// Target video frame sampling rate in frames per second (`(0.0, 60.0]`, default: `2.0`).
    #[arg(
        long,
        global = true,
        default_value_t = DEFAULT_VIDEO_FPS
    )]
    pub(crate) video_fps: f32,

    /// Maximum sampled frames per video (`[1, 128]`, default: `32`).
    #[arg(
        long,
        global = true,
        default_value_t = DEFAULT_VIDEO_MAX_FRAMES
    )]
    pub(crate) video_max_frames: u32,

    /// Maximum multimodal audio inputs accepted per prompt (`[0, 8]`, default: `0`).
    #[arg(
        long,
        global = true,
        default_value_t = DEFAULT_MAX_AUDIOS_PER_PROMPT
    )]
    pub(crate) max_audios_per_prompt: u32,

    /// Output reasoning/tool parser dialect (`qwen4`, `qwen3-coder`, or `muse_glimmer`; defaults to arch dialect).
    #[arg(long, value_enum, global = true)]
    pub(crate) parser: Option<ParserArg>,

    /// HTTP bind host.
    #[arg(long, global = true, default_value = "0.0.0.0")]
    pub(crate) host: String,

    /// HTTP bind port.
    #[arg(long, global = true, default_value_t = 8000)]
    pub(crate) port: u16,

    /// Optional API key protecting `/v1/*` (Bearer) and `/monitor/spec_decode` (`x-api-key-hash` / Bearer).
    #[arg(long, env = "VLLM_API_KEY", global = true)]
    pub(crate) api_key: Option<String>,

    /// Validate `Sm75Config`, print Watch Your Norms + capacity summary JSON, and exit 0.
    #[arg(long, global = true, default_value_t = false)]
    pub(crate) check_config: bool,

    /// Enable per-category CUDA Event microsecond layer profiling (zero overhead when off).
    #[arg(long, env = "SM75_PROFILE_LAYERS", global = true, default_value_t = false)]
    pub(crate) profile_layers: bool,

    /// Run HTTP/SSE server backed by deterministic in-process `EchoMockExecutor` (no GPU required).
    #[arg(long, global = true, default_value_t = false)]
    pub(crate) mock_engine: bool,

    /// Inspect a real Safetensors checkpoint directory and run live SM75 GPU kernel verification (< 64 MiB VRAM).
    #[arg(long, value_name = "MODEL_DIR")]
    pub(crate) verify_real_weights: Option<PathBuf>,

    /// CUDA device index used with `--verify-real-weights` (default: 0).
    #[arg(long, default_value_t = 0)]
    pub(crate) device: i32,

    /// Optional output path to write structured JSON verification report from `--verify-real-weights`.
    #[arg(long, value_name = "PATH")]
    pub(crate) verify_output_json: Option<PathBuf>,

    /// Boot the real multi-GPU engine on a Safetensors checkpoint, run coherent greedy generation
    /// + optional Prefill/Decode throughput benchmarks, verify P8 idle parking, and print JSON.
    #[arg(long, value_name = "MODEL_DIR")]
    pub(crate) bench_real_model: Option<PathBuf>,

    /// Prompt text used for the coherent generation test in `--bench-real-model`.
    #[arg(
        long,
        default_value = "Explain in three clear sentences why tensor parallelism speeds up large language model inference."
    )]
    pub(crate) prompt: String,

    /// Maximum new tokens to generate in `--bench-real-model` (default: 64).
    #[arg(long, default_value_t = 64)]
    pub(crate) max_new_tokens: u32,

    /// Optional comma-separated prompt token lengths for Prefill/Decode throughput sweeps (e.g. `512,2048,4096`).
    #[arg(long, value_name = "CSV")]
    pub(crate) prompt_lens: Option<String>,

    /// Concurrent sequences per throughput benchmark sweep in `--bench-real-model` (default: 1).
    #[arg(long, default_value_t = 1)]
    pub(crate) concurrency: u32,

    /// Optional comma-separated concurrency levels for `--bench-real-model` (e.g. `1,4`), overriding `--concurrency`.
    #[arg(long, value_name = "CSV")]
    pub(crate) concurrency_list: Option<String>,

    /// Enable `<think>` reasoning block in `--bench-real-model` prompt template.
    #[arg(long, default_value_t = false)]
    pub(crate) enable_thinking: bool,

    /// Optional output path to write structured JSON benchmark report from `--bench-real-model`.
    #[arg(long, value_name = "PATH")]
    pub(crate) bench_output_json: Option<PathBuf>,
}

