use serde::{Deserialize, Serialize};
use sm75_core::{ModelArch, SpecDecodeSnapshot};
use sm75_tokenizer::ToolDefinition;
use std::path::Path;

/// Model-backed default sampling parameters loaded from `generation_config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefaultGenerationParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub repetition_penalty: f32,
}

impl DefaultGenerationParams {
    /// Architecture-specific fallback defaults when `generation_config.json` is absent or invalid.
    pub fn fallback_for_arch(arch: ModelArch) -> Self {
        match arch {
            ModelArch::Qwen4Moe35BA3B => Self {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                repetition_penalty: 1.0,
            },
            _ => Self {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                repetition_penalty: 1.0,
            },
        }
    }

    /// Load default sampling parameters from `<model_path>/generation_config.json`,
    /// falling back per-field to `fallback_for_arch(arch)` when missing or invalid.
    pub fn from_model_dir(model_path: &Path, arch: ModelArch) -> Self {
        let mut params = Self::fallback_for_arch(arch);
        if model_path.as_os_str().is_empty() {
            return params;
        }
        let cfg_path = model_path.join("generation_config.json");
        let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
            return params;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return params;
        };
        let Some(obj) = val.as_object() else {
            return params;
        };
        if let Some(t) = obj
            .get("temperature")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            params.temperature = t;
        }
        if let Some(p) = obj
            .get("top_p")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        {
            params.top_p = p;
        }
        if let Some(k) = obj
            .get("top_k")
            .and_then(serde_json::Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v >= -1)
        {
            params.top_k = k;
        }
        if let Some(rp) = obj
            .get("repetition_penalty")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            params.repetition_penalty = rp;
        }
        params
    }
}

/// Resolve effective `max_tokens` without imposing a hardcoded 4096 cap when omitted.
/// Returns `Err` when `prompt_tokens >= max_model_len` so endpoints reject with HTTP 400.
pub(crate) fn try_resolve_effective_max_tokens(
    requested: Option<u32>,
    max_model_len: u32,
    prompt_tokens: u32,
) -> std::result::Result<u32, String> {
    if prompt_tokens >= max_model_len {
        return Err(format!(
            "prompt length ({prompt_tokens} tokens) exceeds or equals max_model_len ({max_model_len})"
        ));
    }
    Ok(match requested {
        Some(m) => m.max(1),
        None => max_model_len - prompt_tokens,
    })
}

/// Resolve effective `max_tokens` without imposing a hardcoded 4096 cap when omitted.
pub(crate) fn resolve_effective_max_tokens(
    requested: Option<u32>,
    max_model_len: u32,
    prompt_tokens: u32,
) -> u32 {
    try_resolve_effective_max_tokens(requested, max_model_len, prompt_tokens).unwrap_or(1)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub engine_runtime: String,
    pub ready: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_islands: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub healthy_dp_islands: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_to_cpu_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_to_gpu_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cache_hits_total: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cache_queries_total: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCard {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    pub max_model_len: u32,
    pub engine_runtime: String,
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_images_per_prompt: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_islands: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_method: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<ModelCard>,
}

/// Response for `GET /monitor/spec_decode` and `POST /monitor/spec_decode`.
///
/// Flattens `SpecDecodeSnapshot` so both strict `SpecDecodeSnapshot` deserializers
/// and Ultra console's Monitor dashboard (`enabled`, `desired_enabled`, `pending`,
/// `auth_required`) work seamlessly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecDecodeResponse {
    #[serde(flatten)]
    pub snapshot: SpecDecodeSnapshot,
    pub enabled: bool,
    pub desired_enabled: bool,
    pub pending: bool,
    pub auth_required: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpecDecodeToggleRequest {
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorBody {
    pub message: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorResponse {
    pub error: ApiErrorBody,
}

impl ApiErrorResponse {
    pub fn new(r#type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error: ApiErrorBody {
                message: message.into(),
                r#type: r#type.into(),
                code: None,
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSequence {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequence {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopSequence::Single(s) if !s.is_empty() => vec![s],
            StopSequence::Single(_) => Vec::new(),
            StopSequence::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
    #[serde(default)]
    pub continuous_usage_stats: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    #[serde(default)]
    pub thinking_token_budget: Option<u32>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ApiImageUrl {
    Object {
        url: String,
        #[serde(default)]
        #[allow(dead_code)]
        detail: Option<String>,
    },
    Plain(String),
}

impl ApiImageUrl {
    pub fn url(&self) -> &str {
        match self {
            ApiImageUrl::Object { url, .. } => url.as_str(),
            ApiImageUrl::Plain(u) => u.as_str(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ApiContentPart {
    Text { text: String },
    ImageUrl { image_url: ApiImageUrl },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ApiMessageContent {
    Text(String),
    Parts(Vec<ApiContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiToolCall {
    pub id: String,
    pub r#type: String,
    pub function: ApiFunctionCall,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ApiChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<ApiMessageContent>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ApiToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JsonSchemaConfig {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub schema: Option<serde_json::Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        #[serde(default)]
        json_schema: JsonSchemaConfig,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolChoiceFunctionName {
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiToolChoice {
    /// `"auto"`, `"none"`, or `"required"` (also tolerates `"any"`).
    Mode(String),
    /// `{"type": "function", "function": {"name": "..."}}`.
    Function {
        #[serde(default)]
        r#type: Option<String>,
        function: ToolChoiceFunctionName,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ApiChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub tool_choice: Option<OpenAiToolChoice>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub stop: Option<StopSequence>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    #[serde(default)]
    pub thinking_token_budget: Option<u32>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<u32>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
}

impl ChatCompletionRequest {
    pub fn requested_max_tokens(&self) -> Option<u32> {
        self.max_tokens.or(self.max_completion_tokens)
    }

    pub fn effective_max_tokens(&self, max_model_len: u32, prompt_tokens: u32) -> u32 {
        resolve_effective_max_tokens(self.requested_max_tokens(), max_model_len, prompt_tokens)
    }

    pub fn effective_preserve_thinking(&self) -> bool {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.preserve_thinking)
            .or(self.preserve_thinking)
            .unwrap_or(true)
    }

    pub fn effective_enable_thinking(&self) -> bool {
        let effort_off = self.effective_reasoning_effort().is_some_and(|eff| {
            matches!(eff.trim().to_ascii_lowercase().as_str(), "off" | "none")
        });
        if effort_off {
            return false;
        }
        if let Some(kwargs) = &self.chat_template_kwargs {
            if let Some(v) = kwargs.enable_thinking {
                return v;
            }
            if let Some(v) = kwargs.thinking {
                return v;
            }
        }
        true
    }

    pub fn effective_thinking_budget(&self) -> Option<u32> {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.thinking_token_budget)
            .or(self.thinking_token_budget)
    }

    pub fn effective_reasoning_effort(&self) -> Option<String> {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.reasoning_effort.clone())
            .or_else(|| self.reasoning_effort.clone())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageInfo {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessageOut {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ApiToolCall>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTopLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<ChatTopLogprob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatLogprobs {
    pub content: Vec<ChatTokenLogprob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessageOut,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: UsageInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiFunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiToolCallChunk {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    pub function: ApiFunctionCallDelta,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ApiToolCallChunk>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageInfo>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum CompletionPrompt {
    Single(String),
    Multiple(Vec<String>),
}

impl CompletionPrompt {
    pub fn into_string(self) -> String {
        match self {
            CompletionPrompt::Single(s) => s,
            CompletionPrompt::Multiple(v) => v.into_iter().next().unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: CompletionPrompt,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stop: Option<StopSequence>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub text: String,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageInfo>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_enable_thinking_normalizes_reasoning_effort_off_and_none() {
        for raw_json in [
            r#"{"messages":[],"reasoning_effort":"OFF"}"#,
            r#"{"messages":[],"reasoning_effort":" off "}"#,
            r#"{"messages":[],"reasoning_effort":"NONE"}"#,
            r#"{"messages":[],"chat_template_kwargs":{"reasoning_effort":" Off "}}"#,
            r#"{"messages":[],"chat_template_kwargs":{"reasoning_effort":"none"}}"#,
            r#"{"messages":[],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"OFF"}}"#,
        ] {
            let req: ChatCompletionRequest = serde_json::from_str(raw_json).unwrap();
            assert!(
                !req.effective_enable_thinking(),
                "expected thinking disabled for payload: {raw_json}"
            );
        }

        let req_high: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[],"chat_template_kwargs":{"reasoning_effort":"HIGH"}}"#,
        )
        .unwrap();
        assert!(req_high.effective_enable_thinking());
    }

    #[test]
    fn chat_request_parses_response_format_tool_choice_and_parallel_tool_calls() {
        let req_legacy: ChatCompletionRequest = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
        assert!(req_legacy.response_format.is_none());
        assert!(req_legacy.tool_choice.is_none());
        assert!(req_legacy.parallel_tool_calls.is_none());

        let req_json_obj: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[],"response_format":{"type":"json_object"},"tool_choice":"required","parallel_tool_calls":false}"#,
        )
        .unwrap();
        assert!(matches!(
            req_json_obj.response_format,
            Some(ResponseFormat::JsonObject)
        ));
        assert!(matches!(
            req_json_obj.tool_choice,
            Some(OpenAiToolChoice::Mode(ref s)) if s == "required"
        ));
        assert_eq!(req_json_obj.parallel_tool_calls, Some(false));

        let req_schema: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[],"response_format":{"type":"json_schema","json_schema":{"name":"out","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}},"tool_choice":{"type":"function","function":{"name":"get_weather"}},"parallel_tool_calls":true}"#,
        )
        .unwrap();
        match req_schema.response_format {
            Some(ResponseFormat::JsonSchema { json_schema }) => {
                assert_eq!(json_schema.name.as_deref(), Some("out"));
                assert_eq!(json_schema.strict, Some(true));
                assert!(json_schema.schema.is_some());
            }
            other => panic!("unexpected response_format: {other:?}"),
        }
        match req_schema.tool_choice {
            Some(OpenAiToolChoice::Function { r#type, function }) => {
                assert_eq!(r#type.as_deref(), Some("function"));
                assert_eq!(function.name, "get_weather");
            }
            other => panic!("unexpected tool_choice: {other:?}"),
        }
        assert_eq!(req_schema.parallel_tool_calls, Some(true));
    }

    #[test]
    fn default_generation_params_loads_and_falls_back_by_arch() {
        let q4_fallback = DefaultGenerationParams::from_model_dir(
            Path::new(""),
            ModelArch::Qwen4Moe35BA3B,
        );
        assert_eq!(q4_fallback.temperature, 1.0);
        assert_eq!(q4_fallback.top_p, 0.95);
        assert_eq!(q4_fallback.top_k, 20);
        assert_eq!(q4_fallback.repetition_penalty, 1.0);

        let q38_fallback = DefaultGenerationParams::from_model_dir(
            Path::new("/nonexistent/sm75-model-dir"),
            ModelArch::Qwen38Dense27B,
        );
        assert_eq!(q38_fallback.temperature, 0.6);
        assert_eq!(q38_fallback.top_p, 0.95);
        assert_eq!(q38_fallback.top_k, 20);
        assert_eq!(q38_fallback.repetition_penalty, 1.0);

        let dir = std::env::temp_dir().join(format!(
            "sm75_gen_cfg_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"temperature": 0.85, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.05}"#,
        )
        .unwrap();
        let loaded = DefaultGenerationParams::from_model_dir(&dir, ModelArch::Qwen4Moe35BA3B);
        assert_eq!(loaded.temperature, 0.85);
        assert_eq!(loaded.top_p, 0.9);
        assert_eq!(loaded.top_k, 40);
        assert_eq!(loaded.repetition_penalty, 1.05);

        // Invalid fields fall back per-field while valid fields remain applied.
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"temperature": -1.0, "top_p": 1.5, "top_k": -5, "repetition_penalty": 0.0}"#,
        )
        .unwrap();
        let invalid = DefaultGenerationParams::from_model_dir(&dir, ModelArch::Qwen4Moe35BA3B);
        assert_eq!(invalid, q4_fallback);

        // Greedy temperature=0.0 and top_k=-1 (disabled) are valid.
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"temperature": 0.0, "top_k": -1}"#,
        )
        .unwrap();
        let partial = DefaultGenerationParams::from_model_dir(&dir, ModelArch::Qwen38Dense27B);
        assert_eq!(partial.temperature, 0.0);
        assert_eq!(partial.top_p, 0.95);
        assert_eq!(partial.top_k, -1);
        assert_eq!(partial.repetition_penalty, 1.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_effective_max_tokens_unlocks_default_above_4096() {
        assert_eq!(try_resolve_effective_max_tokens(None, 32_768, 512), Ok(32_256));
        assert!(try_resolve_effective_max_tokens(None, 1024, 1024).is_err());
        assert!(try_resolve_effective_max_tokens(Some(16), 1024, 2048).is_err());
        assert_eq!(resolve_effective_max_tokens(None, 32_768, 512), 32_256);
        assert_eq!(resolve_effective_max_tokens(None, 1024, 2048), 1);
        assert_eq!(resolve_effective_max_tokens(Some(0), 32_768, 512), 1);
        assert_eq!(resolve_effective_max_tokens(Some(128), 32_768, 512), 128);

        let req_none: ChatCompletionRequest = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
        assert_eq!(req_none.effective_max_tokens(16_384, 384), 16_000);
        assert!(req_none.effective_preserve_thinking());

        let req_mct: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[],"max_completion_tokens":777,"preserve_thinking":false}"#)
                .unwrap();
        assert_eq!(req_mct.effective_max_tokens(16_384, 384), 777);
        assert!(!req_mct.effective_preserve_thinking());

        let req_kw_override: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[],"preserve_thinking":true,"chat_template_kwargs":{"preserve_thinking":false}}"#,
        )
        .unwrap();
        assert!(!req_kw_override.effective_preserve_thinking());
    }

    #[test]
    fn chat_request_preserves_tool_extra_fields() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [],
                "tools": [{
                    "type": "function",
                    "cache_control": {"type": "ephemeral"},
                    "function": {
                        "name": "read_file",
                        "description": "Read file",
                        "strict": true,
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                    }
                }]
            }"#,
        )
        .unwrap();
        let tools = req.tools.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(
            tools[0].function.extra.get("strict"),
            Some(&serde_json::Value::Bool(true))
        );
        assert_eq!(
            tools[0].extra.get("cache_control"),
            Some(&serde_json::json!({"type": "ephemeral"}))
        );
    }
}
