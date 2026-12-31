//! Native OpenAI `/v1/responses` gateway compatible with OpenAI Agents SDK & Codex.
//!
//! Reuses `ServerState::grammar_compiler`, `adapt_compiled_grammar`, `submit_with_grammar`,
//! `media_pool`/`media_policy` (guarded by `cfg.vision_enabled`), and `ResponsesStore`
//! (LRU+TTL bounded ephemeral store honoring `store: false` and `previous_response_id`).

use crate::executor::{
    adapt_compiled_grammar, handle_submit_error, CancelOnDrop, ExecutionErrorDisposition,
    ExecutionRequest, VideoInputSource, DEFAULT_CAPACITY_RETRY_AFTER_SECS,
};
use crate::grammar::{resolve_request_constraints_for_parser, ToolChoiceSpec};
use crate::openai_stream::{
    recv_delta_with_deadline, sse_response_with_headers, StreamOutcomeTracker, StreamTermination,
    SSE_CHANNEL_CAPACITY,
};
use crate::protocol::{try_resolve_effective_max_tokens, JsonSchemaConfig, ResponseFormat};
use crate::responses_stream::{drive_responses_sse, ResponsesSseStreamCtx};
use crate::routes::{
    capacity_unavailable_response, decode_collected_media,
    encode_chat_prompt_with_response_format, error_response_with_code, is_stripped_control_token,
    merge_parsed_delta, now_unix_secs, prompt_tail_is_muse_content, prompt_tail_opened_think,
    resolved_max_model_len, resolved_request_deadline_for_config,
    toolcall_parser_options_for_config, CollectedMediaItem, DecodedMediaBundle,
    RequestTelemetryObserver, ServerState, AUDIO_UNSUPPORTED_MESSAGE,
    DEFAULT_IMAGE_TOKENS_FALLBACK,
};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sm75_core::{Result, SamplingParams, Sm75Error};
use sm75_tokenizer::{
    ChatEncodingOptions, ChatMessage, ChatToolCall, ContentPart, StreamOutputParser,
    ToolDefinition, ToolFunctionSpec, MAX_IMAGES_PER_PROMPT,
};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use uuid::Uuid;

fn default_empty_object() -> Value {
    json!({})
}

/// Top-level `input` field accepting either a plain string or structured item array.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<Value>),
}

/// OpenAI Responses API `text.format` specification (`text`, `json_object`, `json_schema`).
///
/// Accepts both the flat Responses format (`{"type":"json_schema","name":...,"schema":...}`)
/// and the nested Chat Completions format (`{"type":"json_schema","json_schema":{...}}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesTextFormat {
    pub r#type: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub schema: Option<Value>,
    #[serde(default)]
    pub strict: Option<bool>,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaConfig>,
}

impl ResponsesTextFormat {
    pub fn to_response_format(&self) -> Result<ResponseFormat> {
        match self.r#type.trim().to_ascii_lowercase().as_str() {
            "text" | "" => Ok(ResponseFormat::Text),
            "json_object" => Ok(ResponseFormat::JsonObject),
            "json_schema" => {
                let nested = self.json_schema.clone().unwrap_or_default();
                let cfg = JsonSchemaConfig {
                    name: self.name.clone().or(nested.name),
                    description: self.description.clone().or(nested.description),
                    schema: self.schema.clone().or(nested.schema),
                    strict: self.strict.or(nested.strict),
                };
                Ok(ResponseFormat::JsonSchema { json_schema: cfg })
            }
            other => Err(Sm75Error::InvalidConfig(format!(
                "unsupported text.format.type '{other}'; expected text, json_object, or json_schema"
            ))),
        }
    }

    fn to_json_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| json!({ "type": "text" }))
    }
}

/// OpenAI Responses API `text` configuration block.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResponsesTextConfig {
    #[serde(default)]
    pub format: Option<ResponsesTextFormat>,
}

/// OpenAI Responses API `reasoning` configuration block.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResponsesReasoningConfig {
    #[serde(default)]
    pub effort: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
}

impl ResponsesReasoningConfig {
    fn resolve(&self) -> (bool, Option<String>) {
        let effort = self
            .effort
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let disabled = effort.as_deref().is_some_and(|e| {
            matches!(e.to_ascii_lowercase().as_str(), "off" | "none")
        });
        (!disabled, effort)
    }
}

/// OpenAI Responses API tool declaration (supports flat Responses format and nested Chat format).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesTool {
    #[serde(default)]
    pub r#type: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
    #[serde(default)]
    pub strict: Option<bool>,
    #[serde(default)]
    pub function: Option<ToolFunctionSpec>,
    #[serde(flatten, default)]
    pub extra: serde_json::Map<String, Value>,
}

impl ResponsesTool {
    fn to_tool_definition(&self) -> Result<ToolDefinition> {
        let ty = self
            .r#type
            .as_deref()
            .map(str::trim)
            .unwrap_or("function");
        if !ty.is_empty() && !ty.eq_ignore_ascii_case("function") {
            return Err(Sm75Error::InvalidConfig(format!(
                "unsupported Responses tool type '{ty}'; only 'function' is supported"
            )));
        }
        let (name, description, parameters, mut fn_extra) = if let Some(func) = &self.function {
            (
                func.name.trim().to_string(),
                func.description.clone().or_else(|| self.description.clone()),
                if func.parameters.is_null() {
                    self.parameters.clone().unwrap_or_else(default_empty_object)
                } else {
                    func.parameters.clone()
                },
                func.extra.clone(),
            )
        } else {
            let n = self
                .name
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .to_string();
            (
                n,
                self.description.clone(),
                self.parameters.clone().unwrap_or_else(default_empty_object),
                serde_json::Map::new(),
            )
        };
        if name.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "Responses function tool name must not be empty".to_string(),
            ));
        }
        if let Some(strict) = self.strict {
            fn_extra
                .entry("strict".to_string())
                .or_insert(Value::Bool(strict));
        }
        let def_extra = if self.function.is_some() {
            self.extra.clone()
        } else {
            for (k, v) in &self.extra {
                fn_extra.entry(k.clone()).or_insert_with(|| v.clone());
            }
            serde_json::Map::new()
        };
        Ok(ToolDefinition {
            r#type: "function".to_string(),
            function: ToolFunctionSpec {
                name,
                description,
                parameters,
                extra: fn_extra,
            },
            extra: def_extra,
        })
    }
}

/// OpenAI Responses API `tool_choice` specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesToolChoice {
    Mode(String),
    Object {
        #[serde(default)]
        r#type: Option<String>,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        function: Option<ResponsesToolChoiceName>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesToolChoiceName {
    pub name: String,
}

impl ResponsesToolChoice {
    pub fn to_tool_choice_spec(&self) -> Result<ToolChoiceSpec> {
        match self {
            Self::Mode(mode) => match mode.trim().to_ascii_lowercase().as_str() {
                "auto" => Ok(ToolChoiceSpec::Auto),
                "none" => Ok(ToolChoiceSpec::None),
                "required" | "any" => Ok(ToolChoiceSpec::Required),
                other => Err(Sm75Error::InvalidConfig(format!(
                    "unsupported Responses tool_choice mode '{other}'; expected auto, none, required, or function object"
                ))),
            },
            Self::Object {
                r#type,
                name,
                function,
            } => {
                if let Some(ty) = r#type.as_deref() {
                    if !ty.trim().is_empty() && !ty.eq_ignore_ascii_case("function") {
                        return Err(Sm75Error::InvalidConfig(format!(
                            "unsupported Responses tool_choice.type '{ty}'; expected 'function'"
                        )));
                    }
                }
                let raw_name = name
                    .as_deref()
                    .or_else(|| function.as_ref().map(|f| f.name.as_str()))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        Sm75Error::InvalidConfig(
                            "Responses tool_choice.name is required when selecting a function"
                                .to_string(),
                        )
                    })?;
                Ok(ToolChoiceSpec::Function(raw_name.to_string()))
            }
        }
    }
}

/// Request schema for `POST /v1/responses`.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub input: Option<ResponsesInput>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<ResponsesTool>>,
    #[serde(default)]
    pub tool_choice: Option<ResponsesToolChoice>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub text: Option<ResponsesTextConfig>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoningConfig>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

/// Shared response metadata used to serialize `created`, `in_progress`, `completed`, and `failed`
/// OpenAI Response objects identically across streaming and non-streaming paths.
#[derive(Debug, Clone)]
pub(crate) struct ResponsesMetadataSnapshot {
    pub id: String,
    pub created_at: u64,
    pub model: String,
    pub instructions: Option<String>,
    pub previous_response_id: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub parallel_tool_calls: bool,
    pub reasoning: Value,
    pub store: bool,
    pub temperature: f32,
    pub text: Value,
    pub tool_choice: Value,
    pub tools: Vec<Value>,
    pub top_p: f32,
    pub metadata: Value,
}

impl ResponsesMetadataSnapshot {
    pub(crate) fn build_response_json(
        &self,
        status: &str,
        output: Vec<Value>,
        usage: Value,
        error: Option<Value>,
        incomplete_details: Value,
    ) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": error.unwrap_or(Value::Null),
            "incomplete_details": incomplete_details,
            "instructions": self.instructions,
            "max_output_tokens": self.max_output_tokens,
            "model": self.model,
            "output": output,
            "parallel_tool_calls": self.parallel_tool_calls,
            "previous_response_id": self.previous_response_id,
            "reasoning": self.reasoning,
            "store": self.store,
            "temperature": self.temperature,
            "text": self.text,
            "tool_choice": self.tool_choice,
            "tools": self.tools,
            "top_p": self.top_p,
            "truncation": "disabled",
            "usage": usage,
            "metadata": self.metadata,
        })
    }
}

pub(crate) fn build_responses_usage(
    input_tokens: u32,
    output_tokens: u32,
    cached_tokens: u32,
) -> Value {
    json!({
        "input_tokens": input_tokens,
        "input_tokens_details": {
            "cached_tokens": cached_tokens,
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {
            "reasoning_tokens": 0,
        },
        "total_tokens": input_tokens.saturating_add(output_tokens),
    })
}

pub(crate) fn build_stored_assistant_message(
    reasoning: String,
    text: String,
    tool_calls: Vec<ChatToolCall>,
) -> ChatMessage {
    let content = if text.is_empty() {
        Vec::new()
    } else {
        vec![ContentPart::Text(text)]
    };
    ChatMessage {
        role: "assistant".to_string(),
        content,
        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
        tool_calls,
        tool_call_id: None,
        name: None,
    }
}

enum ParsedInputPart {
    Text(String),
    ImageSource(String),
    VideoSource {
        source: VideoInputSource,
        fps: Option<f32>,
        max_frames: Option<u32>,
    },
    Audio,
}

fn extract_image_url(val: &Value) -> Result<String> {
    if let Some(s) = val.get("image_url").and_then(Value::as_str) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    if let Some(obj) = val.get("image_url").and_then(Value::as_object) {
        if let Some(s) = obj.get("url").and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_string());
            }
        }
    }
    Err(Sm75Error::InvalidConfig(
        "input_image requires a non-empty image_url string or object".to_string(),
    ))
}

fn extract_frames_array(val: &Value) -> Result<Vec<String>> {
    let Some(arr) = val.as_array() else {
        return Err(Sm75Error::InvalidConfig(
            "video frames must be a JSON array of strings".to_string(),
        ));
    };
    let mut frames = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let s = item.as_str().map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!(
                "video frame[{idx}] must be a non-empty string URL or data URI"
            ))
        })?;
        frames.push(s.to_string());
    }
    Ok(frames)
}

fn extract_video_source_from_value(
    val: &Value,
) -> Result<(VideoInputSource, Option<f32>, Option<u32>)> {
    let outer_fps = val.get("fps").and_then(Value::as_f64).map(|v| v as f32);
    let outer_mf = val
        .get("max_frames")
        .or_else(|| val.get("num_frames"))
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());

    for key in ["video_url", "video", "input_video"] {
        let Some(field) = val.get(key) else {
            continue;
        };
        if let Some(s) = field.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Ok((
                    VideoInputSource::DataUrlOrPath(trimmed.to_string()),
                    outer_fps,
                    outer_mf,
                ));
            }
        } else if field.is_array() {
            let frames = extract_frames_array(field)?;
            return Ok((VideoInputSource::FrameList(frames), outer_fps, outer_mf));
        } else if let Some(obj) = field.as_object() {
            let inner_fps = obj.get("fps").and_then(Value::as_f64).map(|v| v as f32);
            let inner_mf = obj
                .get("max_frames")
                .or_else(|| obj.get("num_frames"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok());
            let eff_fps = outer_fps.or(inner_fps);
            let eff_mf = outer_mf.or(inner_mf);
            if let Some(frames_val) = obj.get("frames") {
                let frames = extract_frames_array(frames_val)?;
                return Ok((VideoInputSource::FrameList(frames), eff_fps, eff_mf));
            }
            if let Some(u) = obj.get("url").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                return Ok((
                    VideoInputSource::DataUrlOrPath(u.to_string()),
                    eff_fps,
                    eff_mf,
                ));
            }
        }
    }

    if let Some(frames_val) = val.get("frames") {
        let frames = extract_frames_array(frames_val)?;
        return Ok((VideoInputSource::FrameList(frames), outer_fps, outer_mf));
    }
    if let Some(u) = val
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok((
            VideoInputSource::DataUrlOrPath(u.to_string()),
            outer_fps,
            outer_mf,
        ));
    }

    Err(Sm75Error::InvalidConfig(
        "input_video requires a non-empty video_url, video, url, or frames field".to_string(),
    ))
}

fn parse_content_parts(content: Option<&Value>, role_label: &str) -> Result<Vec<ParsedInputPart>> {
    let Some(val) = content else {
        return Ok(Vec::new());
    };
    match val {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => Ok(vec![ParsedInputPart::Text(s.clone())]),
        Value::Array(arr) => {
            let mut parts = Vec::with_capacity(arr.len());
            for elem in arr {
                let ty = elem
                    .get("type")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .unwrap_or_default();
                match ty.as_str() {
                    "" | "input_text" | "output_text" | "text" => {
                        let text = elem
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                Sm75Error::InvalidConfig(format!(
                                    "{role_label} text content part must include string 'text'"
                                ))
                            })?;
                        parts.push(ParsedInputPart::Text(text.to_string()));
                    }
                    "input_image" | "image_url" => {
                        parts.push(ParsedInputPart::ImageSource(extract_image_url(elem)?));
                    }
                    "input_video" | "video_url" | "video" => {
                        let (source, fps, max_frames) = extract_video_source_from_value(elem)?;
                        parts.push(ParsedInputPart::VideoSource {
                            source,
                            fps,
                            max_frames,
                        });
                    }
                    "input_audio" | "audio_url" | "audio" => {
                        parts.push(ParsedInputPart::Audio);
                    }
                    "refusal" => {
                        if let Some(r) = elem.get("refusal").and_then(Value::as_str) {
                            parts.push(ParsedInputPart::Text(r.to_string()));
                        }
                    }
                    other => {
                        return Err(Sm75Error::InvalidConfig(format!(
                            "unsupported {role_label} content part type '{other}'"
                        )));
                    }
                }
            }
            Ok(parts)
        }
        other => {
            let s = serde_json::to_string(other)
                .map_err(|e| Sm75Error::InvalidConfig(format!("invalid {role_label} content: {e}")))?;
            Ok(vec![ParsedInputPart::Text(s)])
        }
    }
}

enum ParsedInputTurn {
    Message {
        role: String,
        parts: Vec<ParsedInputPart>,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: Value,
    },
    FunctionCallOutput {
        call_id: String,
        parts: Vec<ParsedInputPart>,
    },
    ReasoningText(String),
}

fn parse_input_turns(
    input: Option<&ResponsesInput>,
) -> Result<(Vec<ParsedInputTurn>, Vec<CollectedMediaItem>, usize)> {
    let mut turns = Vec::new();
    let mut media_items = Vec::new();
    let mut audio_count = 0usize;

    let Some(inp) = input else {
        return Ok((turns, media_items, audio_count));
    };

    match inp {
        ResponsesInput::Text(s) => {
            turns.push(ParsedInputTurn::Message {
                role: "user".to_string(),
                parts: vec![ParsedInputPart::Text(s.clone())],
            });
        }
        ResponsesInput::Items(items) => {
            for (idx, item) in items.iter().enumerate() {
                if let Some(s) = item.as_str() {
                    turns.push(ParsedInputTurn::Message {
                        role: "user".to_string(),
                        parts: vec![ParsedInputPart::Text(s.to_string())],
                    });
                    continue;
                }
                let Some(obj) = item.as_object() else {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "input[{idx}] must be a string or JSON object"
                    )));
                };
                let item_type = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .unwrap_or_else(|| {
                        if obj.contains_key("role") {
                            "message".to_string()
                        } else {
                            String::new()
                        }
                    });
                match item_type.as_str() {
                    "message" => {
                        let raw_role = obj
                            .get("role")
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_ascii_lowercase())
                            .unwrap_or_default();
                        let role = match raw_role.as_str() {
                            "system" | "developer" => "system",
                            "user" => "user",
                            "assistant" => "assistant",
                            other => {
                                return Err(Sm75Error::InvalidConfig(format!(
                                    "input[{idx}] has unsupported message role '{other}'"
                                )));
                            }
                        };
                        let parts = parse_content_parts(obj.get("content"), role)?;
                        for p in &parts {
                            match p {
                                ParsedInputPart::ImageSource(src) => {
                                    if role != "user" {
                                        return Err(Sm75Error::InvalidConfig(format!(
                                            "input[{idx}] input_image is only supported for role='user', got role='{raw_role}'"
                                        )));
                                    }
                                    media_items.push(CollectedMediaItem::Image(src.clone()));
                                }
                                ParsedInputPart::VideoSource {
                                    source,
                                    fps,
                                    max_frames,
                                } => {
                                    if role != "user" {
                                        return Err(Sm75Error::InvalidConfig(format!(
                                            "input[{idx}] input_video is only supported for role='user', got role='{raw_role}'"
                                        )));
                                    }
                                    media_items.push(CollectedMediaItem::Video {
                                        source: source.clone(),
                                        fps: *fps,
                                        max_frames: *max_frames,
                                    });
                                }
                                ParsedInputPart::Audio => {
                                    audio_count += 1;
                                }
                                ParsedInputPart::Text(_) => {}
                            }
                        }
                        turns.push(ParsedInputTurn::Message {
                            role: role.to_string(),
                            parts,
                        });
                    }
                    "function_call" => {
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                Sm75Error::InvalidConfig(format!(
                                    "input[{idx}] function_call requires non-empty call_id"
                                ))
                            })?;
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                Sm75Error::InvalidConfig(format!(
                                    "input[{idx}] function_call requires non-empty name"
                                ))
                            })?;
                        let arguments = match obj.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}))
                            }
                            Some(v) if !v.is_null() => v.clone(),
                            _ => json!({}),
                        };
                        turns.push(ParsedInputTurn::FunctionCall {
                            call_id: call_id.to_string(),
                            name: name.to_string(),
                            arguments,
                        });
                    }
                    "function_call_output" => {
                        let call_id = obj
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                Sm75Error::InvalidConfig(format!(
                                    "input[{idx}] function_call_output requires non-empty call_id"
                                ))
                            })?;
                        let parts = parse_content_parts(obj.get("output"), "function_call_output")?;
                        for p in &parts {
                            match p {
                                ParsedInputPart::ImageSource(src) => {
                                    media_items.push(CollectedMediaItem::Image(src.clone()));
                                }
                                ParsedInputPart::VideoSource { .. } => {
                                    return Err(Sm75Error::InvalidConfig(format!(
                                        "input[{idx}] input_video is not supported in function_call_output; only role='user' messages may include videos"
                                    )));
                                }
                                ParsedInputPart::Audio => {
                                    audio_count += 1;
                                }
                                ParsedInputPart::Text(_) => {}
                            }
                        }
                        turns.push(ParsedInputTurn::FunctionCallOutput {
                            call_id: call_id.to_string(),
                            parts,
                        });
                    }
                    "reasoning" => {
                        let mut pieces = Vec::new();
                        if let Some(arr) = obj.get("summary").and_then(Value::as_array) {
                            for s in arr {
                                if let Some(t) = s.get("text").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        pieces.push(t);
                                    }
                                }
                            }
                        }
                        if !pieces.is_empty() {
                            turns.push(ParsedInputTurn::ReasoningText(pieces.join("\n")));
                        }
                    }
                    other => {
                        return Err(Sm75Error::InvalidConfig(format!(
                            "input[{idx}] has unsupported item type '{other}'"
                        )));
                    }
                }
            }
        }
    }

    Ok((turns, media_items, audio_count))
}

fn materialize_input_messages(
    turns: Vec<ParsedInputTurn>,
    image_token_counts: &[usize],
    video_frame_token_counts: &[Vec<(f32, usize)>],
    default_image_tokens: usize,
) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(turns.len());
    let mut img_idx = 0usize;
    let mut vid_idx = 0usize;
    let mut pending_reasoning: Option<String> = None;

    let mut convert_parts = |parts: Vec<ParsedInputPart>| -> Vec<ContentPart> {
        parts
            .into_iter()
            .map(|p| match p {
                ParsedInputPart::Text(t) => ContentPart::Text(t),
                ParsedInputPart::ImageSource(_) => {
                    let num_visual_tokens = image_token_counts
                        .get(img_idx)
                        .copied()
                        .filter(|&n| n > 0)
                        .unwrap_or(default_image_tokens);
                    img_idx += 1;
                    ContentPart::Image { num_visual_tokens }
                }
                ParsedInputPart::VideoSource { .. } => {
                    let frame_tokens = video_frame_token_counts
                        .get(vid_idx)
                        .cloned()
                        .unwrap_or_default();
                    vid_idx += 1;
                    ContentPart::Video { frame_tokens }
                }
                ParsedInputPart::Audio => ContentPart::Audio {
                    num_audio_tokens: 1,
                },
            })
            .collect()
    };

    for turn in turns {
        match turn {
            ParsedInputTurn::ReasoningText(r) => {
                if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                    match &mut last.reasoning_content {
                        Some(existing) if !existing.is_empty() => {
                            existing.push('\n');
                            existing.push_str(&r);
                        }
                        slot => *slot = Some(r),
                    }
                } else {
                    match &mut pending_reasoning {
                        Some(existing) if !existing.is_empty() => {
                            existing.push('\n');
                            existing.push_str(&r);
                        }
                        slot => *slot = Some(r),
                    }
                }
            }
            ParsedInputTurn::Message { role, parts } => {
                let reasoning_content = if role == "assistant" {
                    pending_reasoning.take()
                } else {
                    None
                };
                out.push(ChatMessage {
                    role,
                    content: convert_parts(parts),
                    reasoning_content,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
            }
            ParsedInputTurn::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                let tc = ChatToolCall {
                    id: Some(call_id),
                    name,
                    arguments,
                };
                if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                    last.tool_calls.push(tc);
                } else {
                    out.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: Vec::new(),
                        reasoning_content: pending_reasoning.take(),
                        tool_calls: vec![tc],
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
            ParsedInputTurn::FunctionCallOutput { call_id, parts } => {
                out.push(ChatMessage {
                    role: "tool".to_string(),
                    content: convert_parts(parts),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(call_id),
                    name: None,
                });
            }
        }
    }

    out
}

fn convert_responses_tools(tools: Option<&[ResponsesTool]>) -> Result<Vec<ToolDefinition>> {
    let Some(list) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        out.push(t.to_tool_definition()?);
    }
    Ok(out)
}

fn map_prepare_error(err: Sm75Error) -> Response {
    match err {
        Sm75Error::CapacityUnavailable(msg) => {
            tracing::warn!(
                error = %msg,
                retry_after_secs = DEFAULT_CAPACITY_RETRY_AFTER_SECS,
                "cache-tier capacity unavailable on /v1/responses; returning HTTP 503"
            );
            capacity_unavailable_response(msg, DEFAULT_CAPACITY_RETRY_AFTER_SECS)
        }
        Sm75Error::Internal(msg) => {
            error_response_with_code(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "server_error", msg)
        }
        other => error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request_error",
            other.to_string(),
        ),
    }
}

/// `POST /v1/responses` — native non-streaming and SSE streaming OpenAI Responses endpoint.
pub async fn create_response_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let cfg = state.executor.config();

    let prev_id = req
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let prior_turns = match &prev_id {
        Some(pid) => match state.responses_store.get_history(pid) {
            Some(turns) => turns,
            None => {
                return error_response_with_code(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "previous_response_not_found",
                    format!("previous_response_id '{pid}' not found or expired"),
                );
            }
        },
        None => Vec::new(),
    };

    if req.input.is_none() && prev_id.is_none() {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_input",
            "input is required when previous_response_id is not set",
        );
    }
    if matches!(&req.input, Some(ResponsesInput::Items(items)) if items.is_empty())
        && prev_id.is_none()
    {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_input",
            "input must not be empty when previous_response_id is not set",
        );
    }

    let (parsed_turns, collected_media, audio_count) = match parse_input_turns(req.input.as_ref()) {
        Ok(triple) => triple,
        Err(e) => return map_prepare_error(e),
    };

    if audio_count > 0 && !state.executor.has_audio_tower() {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "audio_not_supported",
            AUDIO_UNSUPPORTED_MESSAGE,
        );
    }

    let max_images = (cfg.max_images_per_prompt as usize).min(MAX_IMAGES_PER_PROMPT);
    if !collected_media.is_empty() && !cfg.vision_enabled {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "vision_disabled",
            "vision input is disabled on this server (vision_enabled=false)",
        );
    }

    let decoded_media =
        match decode_collected_media(&state, collected_media, audio_count, None, None).await {
            Ok(bundle) => bundle,
            Err(e) => return map_prepare_error(e),
        };
    let DecodedMediaBundle {
        images,
        media,
        mm_block_hashes,
        image_token_counts,
        video_frame_token_counts,
    } = decoded_media;

    let current_msgs = materialize_input_messages(
        parsed_turns,
        &image_token_counts,
        &video_frame_token_counts,
        DEFAULT_IMAGE_TOKENS_FALLBACK,
    );

    let mut history_turns = Vec::with_capacity(prior_turns.len() + current_msgs.len());
    history_turns.extend(prior_turns);
    history_turns.extend(current_msgs);

    let mut prompt_messages = Vec::with_capacity(history_turns.len() + 1);
    let clean_instructions = req
        .instructions
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(sys) = &clean_instructions {
        prompt_messages.push(ChatMessage::system(sys.clone()));
    }
    prompt_messages.extend(history_turns.iter().cloned());

    let tools = match convert_responses_tools(req.tools.as_deref()) {
        Ok(t) => t,
        Err(e) => return map_prepare_error(e),
    };
    let tool_choice = match req.tool_choice.as_ref() {
        Some(tc) => match tc.to_tool_choice_spec() {
            Ok(spec) => spec,
            Err(e) => return map_prepare_error(e),
        },
        None => ToolChoiceSpec::Auto,
    };
    let response_format = match req.text.as_ref().and_then(|t| t.format.as_ref()) {
        Some(fmt) => match fmt.to_response_format() {
            Ok(rf) => Some(rf),
            Err(e) => return map_prepare_error(e),
        },
        None => None,
    };

    let (enable_thinking, reasoning_effort) = match &req.reasoning {
        Some(rc) => rc.resolve(),
        None => (true, None),
    };
    let has_tools = !tools.is_empty() && !matches!(tool_choice, ToolChoiceSpec::None);
    let first_tool_name = match &tool_choice {
        ToolChoiceSpec::Function(name) => Some(name.clone()),
        ToolChoiceSpec::None => None,
        _ => tools.first().map(|t| t.function.name.clone()),
    };

    let enc_opts = ChatEncodingOptions {
        enable_thinking,
        preserve_thinking: true,
        thinking_token_budget: None,
        reasoning_effort,
        add_generation_prompt: true,
        prefill_think_open: false,
        tools: tools.clone(),
        max_images_per_prompt: max_images,
        default_image_tokens: DEFAULT_IMAGE_TOKENS_FALLBACK,
    };
    let response_format_json = if cfg.arch == sm75_core::ModelArch::MuseGlimmer15_30B {
        response_format
            .as_ref()
            .and_then(|rf| serde_json::to_value(rf).ok())
    } else {
        None
    };
    let encoded = match encode_chat_prompt_with_response_format(
        &state,
        cfg.arch,
        prompt_messages,
        enc_opts,
        response_format_json,
    )
    .await
    {
        Ok(e) => e,
        Err(e) => return map_prepare_error(e),
    };
    let prompt_opened_think = prompt_tail_opened_think(&encoded.token_ids, &state.tokenizer);
    let initial_muse_content =
        prompt_tail_is_muse_content(cfg.arch, &encoded.token_ids, &state.tokenizer);

    let prepared_constraints = match resolve_request_constraints_for_parser(
        response_format.as_ref(),
        &tools,
        &tool_choice,
        req.parallel_tool_calls,
        prompt_opened_think,
        state.tokenizer.vocab_size(),
        state.parser_kind,
    ) {
        Ok(p) => p,
        Err(e) => return map_prepare_error(e),
    };

    let compiled_grammar = if prepared_constraints.is_active() {
        let compiled = match state.grammar_compiler.compile_prepared(&prepared_constraints) {
            Ok(c) => c,
            Err(e) => return map_prepare_error(e),
        };
        tracing::debug!(
            grammar = ?prepared_constraints.grammar_spec.as_ref().map(|g| g.kind_name()),
            single_tool_stop = prepared_constraints.single_tool_stop,
            "prepared OpenAI Responses grammar constraints"
        );
        compiled.map(|c| adapt_compiled_grammar(c, Arc::clone(&state.tokenizer)))
    } else {
        None
    };

    let prompt_tokens_est = encoded.token_ids.len() as u32;
    let temperature = req.temperature.unwrap_or(state.default_gen.temperature);
    let top_p = req.top_p.unwrap_or(state.default_gen.top_p);
    let max_tokens = match try_resolve_effective_max_tokens(
        req.max_output_tokens,
        resolved_max_model_len(&state),
        prompt_tokens_est,
    ) {
        Ok(m) => m,
        Err(msg) => {
            return error_response_with_code(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
                msg,
            );
        }
    };
    let sampling = SamplingParams {
        temperature,
        top_p,
        top_k: state.default_gen.top_k,
        min_p: 0.0,
        repetition_penalty: state.default_gen.repetition_penalty,
        max_tokens,
        stop_token_ids: state.tokenizer.special_tokens().default_stop_token_ids(),
        stop_strings: Vec::new(),
        seed: None,
        thinking_token_budget: None,
        logprobs: false,
        top_logprobs: 0,
    };

    let short_id = Uuid::new_v4().simple().to_string();
    let response_id = format!("resp_{}", &short_id[..24]);
    let item_prefix = short_id[..12].to_string();
    let call_prefix = format!("call_{}", &short_id[..8]);
    let model_name = req
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.served_model_name.clone());
    let stream_mode = req.stream.unwrap_or(false);
    let store_enabled = req.store.unwrap_or(true);

    let meta = ResponsesMetadataSnapshot {
        id: response_id.clone(),
        created_at: now_unix_secs(),
        model: model_name,
        instructions: req.instructions,
        previous_response_id: prev_id,
        max_output_tokens: req.max_output_tokens,
        parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
        reasoning: json!({
            "effort": req.reasoning.as_ref().and_then(|r| r.effort.clone()),
            "summary": req.reasoning.as_ref().and_then(|r| r.summary.clone()),
        }),
        store: store_enabled,
        temperature,
        text: json!({
            "format": req
                .text
                .as_ref()
                .and_then(|t| t.format.as_ref())
                .map(ResponsesTextFormat::to_json_value)
                .unwrap_or_else(|| json!({ "type": "text" })),
        }),
        tool_choice: req
            .tool_choice
            .as_ref()
            .and_then(|tc| serde_json::to_value(tc).ok())
            .unwrap_or_else(|| json!("auto")),
        tools: req
            .tools
            .as_ref()
            .map(|list| {
                list.iter()
                    .filter_map(|t| serde_json::to_value(t).ok())
                    .collect()
            })
            .unwrap_or_default(),
        top_p,
        metadata: req.metadata.unwrap_or_else(default_empty_object),
    };

    let exec_req = ExecutionRequest {
        request_id: response_id.clone(),
        prompt_token_ids: encoded.token_ids,
        sampling,
        images,
        media,
        mm_block_hashes,
        vision_token_positions: encoded.vision_token_positions,
        enable_thinking,
        has_tools,
        first_tool_name,
    };

    let submitted_at = Instant::now();
    let mut token_rx = match state
        .executor
        .submit_with_grammar(exec_req, compiled_grammar)
    {
        Ok(rx) => rx,
        Err(e) => match handle_submit_error(&response_id, e) {
            ExecutionErrorDisposition::RetryableCapacity {
                message,
                retry_after_secs,
            } => return capacity_unavailable_response(message, retry_after_secs),
            ExecutionErrorDisposition::InvalidRequest(msg) => {
                return error_response_with_code(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request_error",
                    msg,
                );
            }
            ExecutionErrorDisposition::Internal(msg) => {
                return error_response_with_code(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "server_error",
                    msg,
                );
            }
        },
    };
    let mut telemetry = RequestTelemetryObserver::with_submitted_at(
        state.executor.metrics(),
        submitted_at,
        prompt_tokens_est as u64,
    );

    let deadline = resolved_request_deadline_for_config(cfg);
    let tc_opts = toolcall_parser_options_for_config(cfg);
    if stream_mode {
        let (sse_tx, sse_rx) =
            mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let ctx = ResponsesSseStreamCtx {
            response_id,
            item_prefix,
            call_prefix,
            meta,
            store_enabled,
            history_turns,
            prompt_tokens_est,
            enable_thinking,
            prompt_opened_think,
            initial_muse_content,
            // `responses_stream` gates tool parsing via `!ctx.tools.is_empty()`, so clear when `!has_tools`.
            tools: if has_tools { tools } else { Vec::new() },
            parser_kind: state.parser_kind,
            toolcall_options: tc_opts,
            tokenizer: Arc::clone(&state.tokenizer),
            executor: Arc::clone(&state.executor),
            responses_store: Arc::clone(&state.responses_store),
            deadline,
        };
        tokio::spawn(drive_responses_sse(ctx, token_rx, sse_tx, telemetry));

        let stream = futures::stream::unfold(sse_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        return sse_response_with_headers(Sse::new(stream).keep_alive(KeepAlive::default()));
    }

    // Non-streaming JSON response (RAII guard cancels GPU compute if client disconnects)
    let mut cancel_guard = CancelOnDrop::new(Arc::clone(&state.executor), response_id.clone());
    let sp = state.tokenizer.special_tokens();
    let mut inc = state.tokenizer.streaming_decoder(false);
    let mut parser = StreamOutputParser::new_with_options(state.parser_kind, tools, tc_opts)
        .with_special_tokens(sp)
        .with_thinking_parsing(enable_thinking || prompt_opened_think)
        .with_tool_parsing(has_tools)
        .with_initial_thinking(prompt_opened_think)
        .with_call_id_prefix(call_prefix.clone());
    if initial_muse_content {
        parser = parser.with_initial_muse_content(true);
    }

    let mut reasoning = String::new();
    let mut text = String::new();
    let mut output_items: Vec<Value> = Vec::new();
    let mut recorded_tool_calls: Vec<ChatToolCall> = Vec::new();
    let mut next_item_seq = 0usize;
    let mut prompt_tokens = prompt_tokens_est;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut outcome = StreamOutcomeTracker::new();

    loop {
        let td = match recv_delta_with_deadline(&mut token_rx, deadline).await {
            Ok(Some(td)) => td,
            Ok(None) => break,
            Err(()) => {
                cancel_guard.cancel_now();
                telemetry.abort();
                return error_response_with_code(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "request_timeout",
                    "request exceeded configured SM75_REQUEST_TIMEOUT_SECS timeout",
                );
            }
        };
        telemetry.on_delta(&td);
        if td.prompt_tokens > 0 {
            prompt_tokens = td.prompt_tokens;
        }
        completion_tokens = td.completion_tokens;
        cached_tokens = td.cached_tokens;

        let mut parsed = sm75_tokenizer::ParsedDelta::default();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                let piece = inc.push_token(tid);
                merge_parsed_delta(&mut parsed, parser.push_token(tid, &piece));
            }
        }
        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.push_text(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }

        if let Some(r) = parsed.reasoning_content {
            reasoning.push_str(&r);
        }
        if let Some(c) = parsed.content {
            text.push_str(&c);
        }
        for tc in parsed.tool_calls {
            let call_id = tc
                .id
                .unwrap_or_else(|| format!("{}_{}", call_prefix, tc.index));
            let name = tc.name.unwrap_or_default();
            let args_str = tc.arguments;
            let fc_id = format!("fc_{item_prefix}_{next_item_seq}");
            next_item_seq += 1;
            output_items.push(json!({
                "id": fc_id,
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": args_str,
            }));
            let parsed_args =
                serde_json::from_str::<Value>(&args_str).unwrap_or_else(|_| json!({}));
            recorded_tool_calls.push(ChatToolCall {
                id: Some(call_id),
                name,
                arguments: parsed_args,
            });
        }
        if td.finished {
            break;
        }
    }

    match outcome.finalize() {
        StreamTermination::Finished { .. } => {}
        StreamTermination::Error {
            code,
            err_type,
            message,
        } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return error_response_with_code(
                StatusCode::INTERNAL_SERVER_ERROR,
                err_type,
                code,
                message,
            );
        }
        StreamTermination::Cancelled { message } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return error_response_with_code(
                StatusCode::INTERNAL_SERVER_ERROR,
                "request_cancelled",
                "request_cancelled",
                message,
            );
        }
    }
    cancel_guard.disarm();
    telemetry.finish();

    let mut final_output = Vec::with_capacity(output_items.len() + 2);
    if !reasoning.is_empty() {
        let rs_id = format!("rs_{item_prefix}_{next_item_seq}");
        next_item_seq += 1;
        final_output.push(json!({
            "id": rs_id,
            "type": "reasoning",
            "summary": [{
                "type": "summary_text",
                "text": reasoning,
            }],
        }));
    }
    if !text.is_empty() || output_items.is_empty() {
        let msg_id = format!("msg_{item_prefix}_{next_item_seq}");
        final_output.push(json!({
            "id": msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": [],
            }],
        }));
    }
    final_output.extend(output_items);

    let usage = build_responses_usage(prompt_tokens, completion_tokens, cached_tokens);
    let resp_json = meta.build_response_json("completed", final_output, usage, None, Value::Null);

    if store_enabled {
        history_turns.push(build_stored_assistant_message(
            reasoning,
            text,
            recorded_tool_calls,
        ));
        let _ = state
            .responses_store
            .insert(response_id, resp_json.clone(), history_turns);
    }

    (StatusCode::OK, Json(resp_json)).into_response()
}

/// `GET /v1/responses/{id}` — retrieve a stored response object.
pub async fn get_response_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state.responses_store.get(&id) {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => error_response_with_code(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("response '{id}' not found or expired"),
        ),
    }
}

/// `DELETE /v1/responses/{id}` — delete a stored response object.
pub async fn delete_response_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    if state.responses_store.delete(&id) {
        (
            StatusCode::OK,
            Json(json!({
                "id": id,
                "object": "response.deleted",
                "deleted": true,
            })),
        )
            .into_response()
    } else {
        error_response_with_code(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("response '{id}' not found or expired"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_responses_flat_tools_tool_choice_and_text_format() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "instructions": "Be brief.",
            "input": [
                {"role": "developer", "content": "Follow JSON schema."},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Shanghai\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "{\"temp\":22}"}
            ],
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Lookup weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                },
                "strict": true
            }],
            "tool_choice": {"type": "function", "name": "get_weather"},
            "parallel_tool_calls": false,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "weather_out",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"temp": {"type": "integer"}},
                        "required": ["temp"]
                    }
                }
            },
            "reasoning": {"effort": "none"},
            "max_output_tokens": 256,
            "store": false,
            "metadata": {"trace_id": "abc"}
        }))
        .unwrap();

        let (turns, media_items, audio_count) = parse_input_turns(req.input.as_ref()).unwrap();
        assert!(media_items.is_empty());
        assert_eq!(audio_count, 0);
        let msgs = materialize_input_messages(turns, &[], &[], 64);
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));

        let tools = convert_responses_tools(req.tools.as_deref()).unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "get_weather");
        assert_eq!(
            tools[0].function.extra.get("strict"),
            Some(&Value::Bool(true))
        );
        assert_eq!(
            req.tool_choice.as_ref().unwrap().to_tool_choice_spec().unwrap(),
            ToolChoiceSpec::Function("get_weather".to_string())
        );
        let rf = req.text.as_ref().unwrap().format.as_ref().unwrap().to_response_format().unwrap();
        assert!(matches!(rf, ResponseFormat::JsonSchema { .. }));
        let (enable_thinking, effort) = req.reasoning.as_ref().unwrap().resolve();
        assert!(!enable_thinking);
        assert_eq!(effort.as_deref(), Some("none"));
        assert_eq!(req.store, Some(false));
    }

    #[test]
    fn rejects_unsupported_tool_type_and_bad_text_format() {
        let bad_tool: ResponsesTool =
            serde_json::from_value(json!({"type": "web_search_preview"})).unwrap();
        assert!(bad_tool.to_tool_definition().is_err());

        let bad_fmt: ResponsesTextFormat =
            serde_json::from_value(json!({"type": "xml"})).unwrap();
        assert!(bad_fmt.to_response_format().is_err());
    }

    #[test]
    fn rejects_input_image_outside_user_role() {
        let img_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let img_part = json!({"type": "input_image", "image_url": img_url});

        for role in ["system", "developer", "assistant"] {
            let inp: ResponsesInput = serde_json::from_value(json!([
                {"type": "message", "role": role, "content": [img_part.clone()]}
            ]))
            .unwrap();
            let err = parse_input_turns(Some(&inp)).err().expect("expected role image rejection");
            assert!(
                err.to_string().contains("input_image"),
                "unexpected error for role={role}: {err}"
            );
        }

        let fco_inp: ResponsesInput = serde_json::from_value(json!([
            {"type": "function_call_output", "call_id": "call_1", "output": [img_part.clone()]}
        ]))
        .unwrap();
        let (fco_turns, fco_media, fco_audio) = parse_input_turns(Some(&fco_inp))
            .expect("function_call_output with input_image must succeed");
        assert_eq!(fco_turns.len(), 1);
        assert_eq!(fco_media.len(), 1);
        assert!(matches!(&fco_media[0], CollectedMediaItem::Image(s) if s == img_url));
        assert_eq!(fco_audio, 0);
        let fco_msgs = materialize_input_messages(fco_turns, &[64], &[], 16);
        assert_eq!(fco_msgs.len(), 1);
        assert_eq!(fco_msgs[0].role, "tool");
        assert_eq!(fco_msgs[0].tool_call_id.as_deref(), Some("call_1"));
        assert!(matches!(
            fco_msgs[0].content.as_slice(),
            [ContentPart::Image { num_visual_tokens: 64 }]
        ));

        let img_part_b = json!({"type": "input_image", "image_url": "https://example.com/b.png"});
        let mixed_inp: ResponsesInput = serde_json::from_value(json!([
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "inspect this"},
                img_part.clone()
            ]},
            {"type": "function_call", "call_id": "call_2", "name": "crop", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_2", "output": [
                {"type": "input_text", "text": "cropped result"},
                img_part_b
            ]}
        ]))
        .unwrap();
        let (mixed_turns, mixed_media, mixed_audio) = parse_input_turns(Some(&mixed_inp))
            .expect("mixed user + function_call_output images must succeed");
        assert_eq!(mixed_audio, 0);
        assert_eq!(mixed_media.len(), 2);
        assert!(matches!(&mixed_media[0], CollectedMediaItem::Image(s) if s == img_url));
        assert!(matches!(&mixed_media[1], CollectedMediaItem::Image(s) if s == "https://example.com/b.png"));
        let mixed_msgs = materialize_input_messages(mixed_turns, &[32, 48], &[], 16);
        assert_eq!(mixed_msgs.len(), 3);
        assert_eq!(mixed_msgs[0].role, "user");
        assert!(matches!(
            mixed_msgs[0].content.as_slice(),
            [ContentPart::Text(_), ContentPart::Image { num_visual_tokens: 32 }]
        ));
        assert_eq!(mixed_msgs[2].role, "tool");
        assert!(matches!(
            mixed_msgs[2].content.as_slice(),
            [ContentPart::Text(_), ContentPart::Image { num_visual_tokens: 48 }]
        ));

        let user_inp: ResponsesInput = serde_json::from_value(json!([
            {"type": "message", "role": "user", "content": [img_part]}
        ]))
        .unwrap();
        let (turns, media_items, audio_count) = parse_input_turns(Some(&user_inp)).unwrap();
        assert_eq!(turns.len(), 1);
        assert_eq!(media_items.len(), 1);
        assert_eq!(audio_count, 0);
    }

    #[tokio::test]
    async fn responses_applies_defaults_unlocks_max_output_tokens_and_guards_empty_tools() {
        use crate::executor::{EchoMockExecutor, RequestExecutor};
        use crate::protocol::DefaultGenerationParams;
        use sm75_core::{EngineHandle, EngineMetrics, KvPoolStats, Sm75Config, TokenDelta};
        use sm75_tokenizer::Sm75Tokenizer;
        use std::sync::Mutex;

        struct CaptureExec {
            inner: EchoMockExecutor,
            captured: Mutex<Vec<SamplingParams>>,
        }

        impl EngineHandle for CaptureExec {
            fn config(&self) -> &Sm75Config {
                self.inner.config()
            }
            fn metrics(&self) -> Arc<EngineMetrics> {
                self.inner.metrics()
            }
            fn kv_stats(&self) -> KvPoolStats {
                self.inner.kv_stats()
            }
            fn is_ready(&self) -> bool {
                true
            }
        }

        impl RequestExecutor for CaptureExec {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.captured.lock().unwrap().push(req.sampling.clone());
                self.inner.submit(req)
            }
        }

        let mut cfg = Sm75Config::default();
        cfg.max_model_len = 16_384;
        cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let fake_tool = "<tool_call>\n<function=fake>\n</function>\n</tool_call>";
        let exec = Arc::new(CaptureExec {
            inner: EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output(fake_tool),
            captured: Mutex::new(Vec::new()),
        });
        let custom_gen = DefaultGenerationParams {
            temperature: 0.93,
            top_p: 0.89,
            top_k: 28,
            repetition_penalty: 1.06,
        };
        let state = Arc::new(ServerState::new(exec.clone(), tok).with_default_gen(custom_gen));

        // Nested tool preserves both outer and inner `extra` fields.
        let nested_tool: ResponsesTool = serde_json::from_value(json!({
            "type": "function",
            "cache_control": {"type": "ephemeral"},
            "function": {
                "name": "lookup",
                "parameters": {"type": "object"},
                "strict": true
            }
        }))
        .unwrap();
        let td = nested_tool.to_tool_definition().unwrap();
        assert_eq!(td.function.extra.get("strict"), Some(&json!(true)));
        assert_eq!(
            td.extra.get("cache_control"),
            Some(&json!({"type": "ephemeral"}))
        );

        let req: ResponsesRequest = serde_json::from_value(json!({
            "input": "no tools",
            "reasoning": {"effort": "none"},
            "store": false
        }))
        .unwrap();
        let resp = create_response_handler(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(val["temperature"], json!(0.93_f32));
        assert_eq!(val["top_p"], json!(0.89_f32));
        assert_eq!(val["output"][0]["type"], "message");
        assert_eq!(val["output"][0]["content"][0]["text"], fake_tool);

        let caps = exec.captured.lock().unwrap();
        assert_eq!(caps.len(), 1);
        assert_eq!(caps[0].temperature, 0.93);
        assert_eq!(caps[0].top_p, 0.89);
        assert_eq!(caps[0].top_k, 28);
        assert_eq!(caps[0].repetition_penalty, 1.06);
        assert!(caps[0].max_tokens > 4096);
    }

    #[tokio::test]
    async fn responses_capacity_unavailable_returns_503_with_retry_after() {
        use crate::executor::RequestExecutor;
        use sm75_core::{EngineHandle, EngineMetrics, KvPoolStats, Sm75Config, TokenDelta};

        struct CapFailExecutor(crate::executor::EchoMockExecutor);
        impl EngineHandle for CapFailExecutor {
            fn config(&self) -> &Sm75Config {
                self.0.config()
            }
            fn metrics(&self) -> Arc<EngineMetrics> {
                self.0.metrics()
            }
            fn kv_stats(&self) -> KvPoolStats {
                self.0.kv_stats()
            }
            fn is_ready(&self) -> bool {
                true
            }
        }
        impl RequestExecutor for CapFailExecutor {
            fn submit(
                &self,
                _req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                Err(Sm75Error::CapacityUnavailable("SSD slots busy".to_string()))
            }
        }

        let prep = map_prepare_error(Sm75Error::CapacityUnavailable("staging full".to_string()));
        assert_eq!(prep.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(prep.headers().get(axum::http::header::RETRY_AFTER).unwrap(), "1");

        let cfg = Sm75Config::default();
        let tok = Arc::new(sm75_tokenizer::Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(CapFailExecutor(crate::executor::EchoMockExecutor::new(
            cfg,
            Arc::clone(&tok),
        )));
        let state = Arc::new(ServerState::new(exec, tok));
        let req: ResponsesRequest = serde_json::from_value(json!({
            "input": "hi",
            "store": false
        }))
        .unwrap();
        let resp = create_response_handler(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers().get(axum::http::header::RETRY_AFTER).unwrap(), "1");
    }
}
