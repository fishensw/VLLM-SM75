//! Native Anthropic `/v1/messages` and `/v1/messages/count_tokens` gateway.
//!
//! Both endpoints share `prepare_anthropic_prompt()` so Claude Code's preflight token
//! count matches the exact prompt token IDs submitted to `RequestExecutor` bit-for-bit.

use crate::anthropic_stream::{
    drive_anthropic_messages_sse, find_stop_cut_with_match, map_anthropic_stop_reason,
    AnthropicSseStreamCtx,
};
use crate::executor::{
    handle_submit_error, CancelOnDrop, ExecutionErrorDisposition, ExecutionRequest,
    VideoInputSource, DEFAULT_CAPACITY_RETRY_AFTER_SECS,
};
use crate::grammar::{
    resolve_request_constraints_for_parser, PreparedRequestConstraints, ToolChoiceSpec,
};
use crate::openai_stream::{
    recv_delta_with_deadline, StreamOutcomeTracker, StreamTermination, SSE_CHANNEL_CAPACITY,
};
use crate::protocol::try_resolve_effective_max_tokens;
use crate::routes::{
    decode_collected_media, encode_chat_prompt, is_stripped_control_token, merge_parsed_delta,
    prompt_tail_is_muse_content, prompt_tail_opened_think, resolved_max_model_len,
    resolved_request_deadline, CollectedMediaItem, DecodedMediaBundle, RequestTelemetryObserver,
    ServerState, DEFAULT_IMAGE_TOKENS_FALLBACK,
};
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sm75_core::step::MediaInput;
use sm75_core::{DecodedImage, Result, SamplingParams, Sm75Error};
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

/// Anthropic-compatible error body (`{"type": "...", "message": "..."}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicErrorBody {
    pub r#type: String,
    pub message: String,
}

/// Anthropic-compatible top-level error envelope (`{"type": "error", "error": {...}}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicErrorResponse {
    pub r#type: String,
    pub error: AnthropicErrorBody,
}

impl AnthropicErrorResponse {
    pub fn new(err_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            r#type: "error".to_string(),
            error: AnthropicErrorBody {
                r#type: err_type.into(),
                message: message.into(),
            },
        }
    }
}

fn anthropic_error_response(
    status: StatusCode,
    err_type: &str,
    message: impl Into<String>,
) -> Response {
    (status, Json(AnthropicErrorResponse::new(err_type, message))).into_response()
}

fn anthropic_capacity_unavailable_response(
    message: impl Into<String>,
    retry_after_secs: u64,
) -> Response {
    let mut resp = anthropic_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "capacity_unavailable",
        message,
    );
    if let Ok(val) = HeaderValue::from_str(&retry_after_secs.max(1).to_string()) {
        resp.headers_mut().insert(header::RETRY_AFTER, val);
    }
    resp
}

/// One block inside an Anthropic `system` array.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicSystemBlock {
    #[serde(default)]
    pub r#type: String,
    #[serde(default)]
    pub text: String,
}

/// Anthropic `system` prompt accepting either a plain string or an array of text blocks.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystemPrompt {
    Text(String),
    Blocks(Vec<AnthropicSystemBlock>),
}

impl AnthropicSystemPrompt {
    pub fn to_plain_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Blocks(blocks) => {
                let parts: Vec<&str> = blocks
                    .iter()
                    .filter(|b| b.r#type.is_empty() || b.r#type == "text")
                    .map(|b| b.text.as_str())
                    .filter(|s| !s.is_empty())
                    .collect();
                parts.join("\n\n")
            }
        }
    }
}

/// Image source inside an Anthropic `image` content block.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicImageSource {
    Base64 { media_type: String, data: String },
    Url { url: String },
}

impl AnthropicImageSource {
    /// Convert to a URI string validated and decoded by `media_policy`.
    pub fn to_media_source_uri(&self) -> String {
        match self {
            Self::Base64 { media_type, data } => {
                let mt = media_type.trim();
                let fmt = if mt.is_empty() { "image/png" } else { mt };
                format!("data:{fmt};base64,{data}")
            }
            Self::Url { url } => url.clone(),
        }
    }
}

/// Video source inside an Anthropic `video` content block.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicVideoSource {
    Base64 { media_type: String, data: String },
    Url { url: String },
    Frames { frames: Vec<String> },
}

impl AnthropicVideoSource {
    /// Convert to a `VideoInputSource` validated and decoded by `media_policy` / `RequestExecutor`.
    pub fn to_video_input_source(&self) -> Result<VideoInputSource> {
        match self {
            Self::Base64 { media_type, data } => {
                let mt = media_type.trim();
                let fmt = if mt.is_empty() { "video/mp4" } else { mt };
                Ok(VideoInputSource::DataUrlOrPath(format!(
                    "data:{fmt};base64,{data}"
                )))
            }
            Self::Url { url } => {
                let trimmed = url.trim();
                if trimmed.is_empty() {
                    return Err(Sm75Error::InvalidConfig(
                        "Anthropic video source URL must not be empty".to_string(),
                    ));
                }
                Ok(VideoInputSource::DataUrlOrPath(trimmed.to_string()))
            }
            Self::Frames { frames } => Ok(VideoInputSource::FrameList(frames.clone())),
        }
    }
}

/// Nested content inside an Anthropic `tool_result` block.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

/// Supported Anthropic content blocks (`text`, `image`, `video`, `audio`, `input_audio`,
/// `thinking`, `redacted_thinking`, `tool_use`, `tool_result`).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Image {
        source: AnthropicImageSource,
    },
    Video {
        #[serde(default)]
        source: Option<AnthropicVideoSource>,
        #[serde(default)]
        frames: Option<Vec<String>>,
        #[serde(default)]
        fps: Option<f32>,
        #[serde(default)]
        max_frames: Option<u32>,
    },
    Audio {
        #[serde(default)]
        #[allow(dead_code)]
        source: Option<Value>,
    },
    InputAudio {
        #[serde(default)]
        #[allow(dead_code)]
        input_audio: Option<Value>,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        #[allow(dead_code)]
        signature: Option<String>,
    },
    RedactedThinking {
        #[serde(default)]
        #[allow(dead_code)]
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default = "default_empty_object")]
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
        #[serde(default)]
        is_error: Option<bool>,
    },
}

/// Message body content accepting either a string or typed block array.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicMessageContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

/// One turn inside Anthropic `messages`.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicMessageContent,
}

/// One tool declaration in Anthropic `/v1/messages`.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_empty_object")]
    pub input_schema: Value,
    #[serde(default)]
    #[allow(dead_code)]
    pub r#type: Option<String>,
    #[serde(flatten, default)]
    pub extra: serde_json::Map<String, Value>,
}

/// Anthropic `tool_choice` specification (`auto`, `any`, `none`, or `{type:"tool",name:...}`).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolChoice {
    Mode(String),
    Object {
        r#type: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
}

impl AnthropicToolChoice {
    /// Convert to `(ToolChoiceSpec, parallel_tool_calls_override)`.
    pub fn to_tool_choice_spec(&self) -> Result<(ToolChoiceSpec, Option<bool>)> {
        match self {
            Self::Mode(mode) => match mode.trim().to_ascii_lowercase().as_str() {
                "auto" => Ok((ToolChoiceSpec::Auto, None)),
                "none" => Ok((ToolChoiceSpec::None, None)),
                "any" | "required" => Ok((ToolChoiceSpec::Required, None)),
                other => Err(Sm75Error::InvalidConfig(format!(
                    "unsupported Anthropic tool_choice mode '{other}'"
                ))),
            },
            Self::Object {
                r#type,
                name,
                disable_parallel_tool_use,
            } => {
                let parallel = disable_parallel_tool_use.map(|disabled| !disabled);
                match r#type.trim().to_ascii_lowercase().as_str() {
                    "auto" => Ok((ToolChoiceSpec::Auto, parallel)),
                    "none" => Ok((ToolChoiceSpec::None, parallel)),
                    "any" | "required" => Ok((ToolChoiceSpec::Required, parallel)),
                    "tool" | "function" => {
                        let tool_name = name
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                Sm75Error::InvalidConfig(
                                    "Anthropic tool_choice.name is required when type='tool'"
                                        .to_string(),
                                )
                            })?;
                        Ok((ToolChoiceSpec::Function(tool_name.to_string()), parallel))
                    }
                    other => Err(Sm75Error::InvalidConfig(format!(
                        "unsupported Anthropic tool_choice.type '{other}'"
                    ))),
                }
            }
        }
    }
}

/// Anthropic `thinking` budget configuration (`enabled` / `disabled` / `adaptive`).
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicThinkingConfig {
    pub r#type: String,
    #[serde(default)]
    pub budget_tokens: Option<u32>,
}

impl AnthropicThinkingConfig {
    fn resolve(&self) -> Result<(bool, Option<u32>)> {
        match self.r#type.trim().to_ascii_lowercase().as_str() {
            "disabled" => Ok((false, None)),
            "enabled" | "adaptive" => Ok((true, self.budget_tokens)),
            other => Err(Sm75Error::InvalidConfig(format!(
                "unsupported Anthropic thinking.type '{other}'; expected enabled, disabled, or adaptive"
            ))),
        }
    }
}

/// Optional Anthropic request metadata.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnthropicMetadata {
    #[serde(default)]
    #[allow(dead_code)]
    pub user_id: Option<String>,
}

/// Shared request schema for `POST /v1/messages` and `POST /v1/messages/count_tokens`.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<AnthropicSystemPrompt>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    #[allow(dead_code)]
    pub metadata: Option<AnthropicMetadata>,
}

/// `POST /v1/messages/count_tokens` reuses the exact `/v1/messages` request schema.
pub type AnthropicCountTokensRequest = AnthropicMessagesRequest;

/// Response for `POST /v1/messages/count_tokens`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicCountTokensResponse {
    pub input_tokens: u32,
}

/// Token usage report returned by `/v1/messages`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u32>,
}

/// Content blocks serialized in non-streaming `/v1/messages` responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlockOut {
    Thinking {
        thinking: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

/// Non-streaming response body for `POST /v1/messages`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessagesResponse {
    pub id: String,
    pub r#type: String,
    pub role: String,
    pub content: Vec<AnthropicContentBlockOut>,
    pub model: String,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

/// Shared encoded prompt output produced by `prepare_anthropic_prompt()`.
#[derive(Debug, Clone)]
pub struct AnthropicPromptInput {
    pub prompt_token_ids: Vec<u32>,
    pub vision_token_positions: Vec<u32>,
    pub images: Vec<DecodedImage>,
    pub media: Vec<MediaInput>,
    pub mm_block_hashes: Vec<[u8; 32]>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoiceSpec,
    pub parallel_tool_calls: Option<bool>,
    pub enable_thinking: bool,
    pub thinking_budget: Option<u32>,
    pub prompt_opened_think: bool,
    pub has_tools: bool,
    pub first_tool_name: Option<String>,
    pub prepared_constraints: PreparedRequestConstraints,
}

fn collect_anthropic_block_media(
    blk: &AnthropicContentBlock,
    items: &mut Vec<CollectedMediaItem>,
    audio_count: &mut usize,
) -> Result<()> {
    match blk {
        AnthropicContentBlock::Image { source } => {
            items.push(CollectedMediaItem::Image(source.to_media_source_uri()));
        }
        AnthropicContentBlock::Video {
            source,
            frames,
            fps,
            max_frames,
        } => {
            let video_source = if let Some(src) = source {
                src.to_video_input_source()?
            } else if let Some(f) = frames {
                VideoInputSource::FrameList(f.clone())
            } else {
                return Err(Sm75Error::InvalidConfig(
                    "Anthropic video block requires 'source' or 'frames'".to_string(),
                ));
            };
            items.push(CollectedMediaItem::Video {
                source: video_source,
                fps: *fps,
                max_frames: *max_frames,
            });
        }
        AnthropicContentBlock::Audio { .. } | AnthropicContentBlock::InputAudio { .. } => {
            *audio_count += 1;
        }
        AnthropicContentBlock::ToolResult {
            content: Some(AnthropicToolResultContent::Blocks(inner)),
            ..
        } => {
            for sub in inner {
                collect_anthropic_block_media(sub, items, audio_count)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn collect_anthropic_media_items(
    messages: &[AnthropicMessage],
) -> Result<(Vec<CollectedMediaItem>, usize)> {
    let mut items = Vec::new();
    let mut audio_count = 0usize;
    for msg in messages {
        if let AnthropicMessageContent::Blocks(blocks) = &msg.content {
            for blk in blocks {
                collect_anthropic_block_media(blk, &mut items, &mut audio_count)?;
            }
        }
    }
    Ok((items, audio_count))
}

fn convert_anthropic_tools(tools: Option<&[AnthropicTool]>) -> Result<Vec<ToolDefinition>> {
    let Some(list) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        let name = t.name.trim();
        if name.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "Anthropic tool name must not be empty".to_string(),
            ));
        }
        out.push(ToolDefinition {
            r#type: "function".to_string(),
            function: ToolFunctionSpec {
                name: name.to_string(),
                description: t.description.clone(),
                parameters: t.input_schema.clone(),
                extra: t.extra.clone(),
            },
            extra: serde_json::Map::new(),
        });
    }
    Ok(out)
}

fn next_image_part(
    image_token_counts: &[usize],
    img_idx: &mut usize,
    default_image_tokens: usize,
) -> ContentPart {
    let num_visual_tokens = image_token_counts
        .get(*img_idx)
        .copied()
        .filter(|&n| n > 0)
        .unwrap_or(default_image_tokens);
    *img_idx += 1;
    ContentPart::Image { num_visual_tokens }
}

fn next_video_part(
    video_frame_token_counts: &[Vec<(f32, usize)>],
    vid_idx: &mut usize,
) -> ContentPart {
    let frame_tokens = video_frame_token_counts
        .get(*vid_idx)
        .cloned()
        .unwrap_or_default();
    *vid_idx += 1;
    ContentPart::Video { frame_tokens }
}

fn build_chat_messages_from_anthropic(
    req: &AnthropicMessagesRequest,
    image_token_counts: &[usize],
    video_frame_token_counts: &[Vec<(f32, usize)>],
    default_image_tokens: usize,
) -> Result<Vec<ChatMessage>> {
    let mut out = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = &req.system {
        let text = sys.to_plain_text();
        if !text.is_empty() {
            out.push(ChatMessage::system(text));
        }
    }

    let mut img_idx = 0usize;
    let mut vid_idx = 0usize;
    for msg in &req.messages {
        let role = msg.role.trim().to_ascii_lowercase();
        match role.as_str() {
            "user" => match &msg.content {
                AnthropicMessageContent::Text(text) => {
                    out.push(ChatMessage::user(text.clone()));
                }
                AnthropicMessageContent::Blocks(blocks) => {
                    let mut pending_user_parts: Vec<ContentPart> = Vec::new();
                    for blk in blocks {
                        match blk {
                            AnthropicContentBlock::Text { text } => {
                                pending_user_parts.push(ContentPart::Text(text.clone()));
                            }
                            AnthropicContentBlock::Image { .. } => {
                                pending_user_parts.push(next_image_part(
                                    image_token_counts,
                                    &mut img_idx,
                                    default_image_tokens,
                                ));
                            }
                            AnthropicContentBlock::Video { .. } => {
                                pending_user_parts.push(next_video_part(
                                    video_frame_token_counts,
                                    &mut vid_idx,
                                ));
                            }
                            AnthropicContentBlock::Audio { .. }
                            | AnthropicContentBlock::InputAudio { .. } => {
                                pending_user_parts.push(ContentPart::Audio {
                                    num_audio_tokens: 1,
                                });
                            }
                            AnthropicContentBlock::ToolResult {
                                tool_use_id,
                                content,
                                is_error,
                            } => {
                                if !pending_user_parts.is_empty() {
                                    out.push(ChatMessage::user_parts(std::mem::take(
                                        &mut pending_user_parts,
                                    )));
                                }
                                let mut tool_parts = Vec::new();
                                if is_error == &Some(true) {
                                    tool_parts.push(ContentPart::Text("Error: ".to_string()));
                                }
                                if let Some(inner) = content {
                                    match inner {
                                        AnthropicToolResultContent::Text(t) => {
                                            tool_parts.push(ContentPart::Text(t.clone()));
                                        }
                                        AnthropicToolResultContent::Blocks(sub_blocks) => {
                                            for sub in sub_blocks {
                                                match sub {
                                                    AnthropicContentBlock::Text { text } => {
                                                        tool_parts.push(ContentPart::Text(
                                                            text.clone(),
                                                        ));
                                                    }
                                                    AnthropicContentBlock::Image { .. } => {
                                                        tool_parts.push(next_image_part(
                                                            image_token_counts,
                                                            &mut img_idx,
                                                            default_image_tokens,
                                                        ));
                                                    }
                                                    AnthropicContentBlock::Video { .. } => {
                                                        tool_parts.push(next_video_part(
                                                            video_frame_token_counts,
                                                            &mut vid_idx,
                                                        ));
                                                    }
                                                    AnthropicContentBlock::Audio { .. }
                                                    | AnthropicContentBlock::InputAudio { .. } => {
                                                        tool_parts.push(ContentPart::Audio {
                                                            num_audio_tokens: 1,
                                                        });
                                                    }
                                                    _ => {}
                                                }
                                            }
                                        }
                                    }
                                }
                                out.push(ChatMessage {
                                    role: "tool".to_string(),
                                    content: tool_parts,
                                    reasoning_content: None,
                                    tool_calls: Vec::new(),
                                    tool_call_id: Some(tool_use_id.clone()),
                                    name: None,
                                });
                            }
                            AnthropicContentBlock::Thinking { .. }
                            | AnthropicContentBlock::RedactedThinking { .. }
                            | AnthropicContentBlock::ToolUse { .. } => {
                                return Err(Sm75Error::InvalidConfig(
                                    "thinking/tool_use blocks are only valid in assistant messages"
                                        .to_string(),
                                ));
                            }
                        }
                    }
                    if !pending_user_parts.is_empty() {
                        out.push(ChatMessage::user_parts(pending_user_parts));
                    }
                }
            },
            "assistant" => match &msg.content {
                AnthropicMessageContent::Text(text) => {
                    out.push(ChatMessage::assistant(text.clone()));
                }
                AnthropicMessageContent::Blocks(blocks) => {
                    let mut parts = Vec::new();
                    let mut reasoning_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for blk in blocks {
                        match blk {
                            AnthropicContentBlock::Text { text } => {
                                parts.push(ContentPart::Text(text.clone()));
                            }
                            AnthropicContentBlock::Image { .. } => {
                                parts.push(next_image_part(
                                    image_token_counts,
                                    &mut img_idx,
                                    default_image_tokens,
                                ));
                            }
                            AnthropicContentBlock::Video { .. } => {
                                parts.push(next_video_part(
                                    video_frame_token_counts,
                                    &mut vid_idx,
                                ));
                            }
                            AnthropicContentBlock::Audio { .. }
                            | AnthropicContentBlock::InputAudio { .. } => {
                                parts.push(ContentPart::Audio {
                                    num_audio_tokens: 1,
                                });
                            }
                            AnthropicContentBlock::Thinking { thinking, .. } => {
                                if !thinking.is_empty() {
                                    reasoning_parts.push(thinking.as_str());
                                }
                            }
                            AnthropicContentBlock::RedactedThinking { .. } => {}
                            AnthropicContentBlock::ToolUse { id, name, input } => {
                                tool_calls.push(ChatToolCall {
                                    id: Some(id.clone()),
                                    name: name.clone(),
                                    arguments: input.clone(),
                                });
                            }
                            AnthropicContentBlock::ToolResult { .. } => {
                                return Err(Sm75Error::InvalidConfig(
                                    "tool_result blocks are only valid in user messages"
                                        .to_string(),
                                ));
                            }
                        }
                    }
                    let reasoning_content = (!reasoning_parts.is_empty())
                        .then(|| reasoning_parts.join("\n"));
                    out.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: parts,
                        reasoning_content,
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    });
                }
            },
            other => {
                return Err(Sm75Error::InvalidConfig(format!(
                    "unsupported Anthropic message role '{other}'; expected 'user' or 'assistant' (use top-level 'system' for system instructions)"
                )));
            }
        }
    }

    Ok(out)
}

/// Shared prompt builder powering BOTH `POST /v1/messages` and `POST /v1/messages/count_tokens`.
pub async fn prepare_anthropic_prompt(
    state: &Arc<ServerState>,
    req: &AnthropicMessagesRequest,
) -> Result<AnthropicPromptInput> {
    if req.messages.is_empty() {
        return Err(Sm75Error::InvalidConfig(
            "messages must not be empty".to_string(),
        ));
    }

    let cfg = state.executor.config();
    let max_images = (cfg.max_images_per_prompt as usize).min(MAX_IMAGES_PER_PROMPT);
    let (collected_media, audio_count) = collect_anthropic_media_items(&req.messages)?;
    let DecodedMediaBundle {
        images,
        media,
        mm_block_hashes,
        image_token_counts,
        video_frame_token_counts,
    } = decode_collected_media(state, collected_media, audio_count, None, None).await?;

    let messages = build_chat_messages_from_anthropic(
        req,
        &image_token_counts,
        &video_frame_token_counts,
        DEFAULT_IMAGE_TOKENS_FALLBACK,
    )?;

    let (enable_thinking, thinking_budget) = match &req.thinking {
        Some(cfg) => cfg.resolve()?,
        None => (false, None),
    };
    let tools = convert_anthropic_tools(req.tools.as_deref())?;
    let (tool_choice, parallel_tool_calls) = match &req.tool_choice {
        Some(tc) => tc.to_tool_choice_spec()?,
        None => (ToolChoiceSpec::Auto, None),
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
        thinking_token_budget: thinking_budget,
        reasoning_effort: None,
        add_generation_prompt: true,
        prefill_think_open: false,
        tools: tools.clone(),
        max_images_per_prompt: max_images,
        default_image_tokens: DEFAULT_IMAGE_TOKENS_FALLBACK,
    };
    let encoded = encode_chat_prompt(state, cfg.arch, messages, enc_opts).await?;
    let prompt_opened_think = prompt_tail_opened_think(&encoded.token_ids, &state.tokenizer);

    let prepared_constraints = resolve_request_constraints_for_parser(
        None,
        &tools,
        &tool_choice,
        parallel_tool_calls,
        prompt_opened_think,
        state.tokenizer.vocab_size(),
        state.parser_kind,
    )?;

    Ok(AnthropicPromptInput {
        prompt_token_ids: encoded.token_ids,
        vision_token_positions: encoded.vision_token_positions,
        images,
        media,
        mm_block_hashes,
        tools,
        tool_choice,
        parallel_tool_calls,
        enable_thinking,
        thinking_budget,
        prompt_opened_think,
        has_tools,
        first_tool_name,
        prepared_constraints,
    })
}

fn map_prepare_error(err: Sm75Error) -> Response {
    match err {
        Sm75Error::CapacityUnavailable(msg) => {
            tracing::warn!(
                error = %msg,
                retry_after_secs = DEFAULT_CAPACITY_RETRY_AFTER_SECS,
                "cache-tier capacity unavailable on /v1/messages; returning HTTP 503"
            );
            anthropic_capacity_unavailable_response(msg, DEFAULT_CAPACITY_RETRY_AFTER_SECS)
        }
        Sm75Error::Internal(msg) => anthropic_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            msg,
        ),
        other => anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            other.to_string(),
        ),
    }
}

/// `POST /v1/messages/count_tokens` — exact preflight token count via `prepare_anthropic_prompt()`.
pub async fn anthropic_count_tokens_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Response {
    let input = match prepare_anthropic_prompt(&state, &req).await {
        Ok(i) => i,
        Err(e) => return map_prepare_error(e),
    };
    (
        StatusCode::OK,
        Json(AnthropicCountTokensResponse {
            input_tokens: input.prompt_token_ids.len() as u32,
        }),
    )
        .into_response()
}

/// `POST /v1/messages` — non-streaming and SSE streaming Anthropic Messages endpoint.
pub async fn anthropic_messages_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    let input = match prepare_anthropic_prompt(&state, &req).await {
        Ok(i) => i,
        Err(e) => return map_prepare_error(e),
    };
    let compiled_grammar = if input.prepared_constraints.is_active() {
        let compiled = match state.compile_grammar_constraint(&input.prepared_constraints) {
            Ok(c) => c,
            Err(e) => {
                return anthropic_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };
        tracing::debug!(
            grammar = ?input.prepared_constraints.grammar_spec.as_ref().map(|g| g.kind_name()),
            single_tool_stop = input.prepared_constraints.single_tool_stop,
            "prepared Anthropic grammar constraints"
        );
        compiled.map(|c| {
            crate::executor::adapt_compiled_grammar(c, Arc::clone(&state.tokenizer))
        })
    } else {
        None
    };

    let cfg = state.executor.config();
    let stop_sequences: Vec<String> = req
        .stop_sequences
        .clone()
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    let prompt_tokens_est = input.prompt_token_ids.len() as u32;
    let max_tokens = match try_resolve_effective_max_tokens(
        req.max_tokens,
        resolved_max_model_len(&state),
        prompt_tokens_est,
    ) {
        Ok(m) => m,
        Err(msg) => {
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                msg,
            );
        }
    };
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(state.default_gen.temperature),
        top_p: req.top_p.unwrap_or(state.default_gen.top_p),
        top_k: req.top_k.unwrap_or(state.default_gen.top_k),
        min_p: 0.0,
        repetition_penalty: state.default_gen.repetition_penalty,
        max_tokens,
        stop_token_ids: state.tokenizer.special_tokens().default_stop_token_ids(),
        stop_strings: stop_sequences.clone(),
        seed: None,
        thinking_token_budget: input.thinking_budget,
        logprobs: false,
        top_logprobs: 0,
    };

    let short_id = Uuid::new_v4().simple().to_string();
    let message_id = format!("msg_{}", &short_id[..24]);
    let call_prefix = format!("toolu_{}", &short_id[..12]);
    let model_name = req
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.served_model_name.clone());
    let stream_mode = req.stream.unwrap_or(false);

    let initial_muse_content =
        prompt_tail_is_muse_content(cfg.arch, &input.prompt_token_ids, &state.tokenizer);

    let exec_req = ExecutionRequest {
        request_id: message_id.clone(),
        prompt_token_ids: input.prompt_token_ids,
        sampling,
        images: input.images,
        media: input.media,
        mm_block_hashes: input.mm_block_hashes,
        vision_token_positions: input.vision_token_positions,
        enable_thinking: input.enable_thinking,
        has_tools: input.has_tools,
        first_tool_name: input.first_tool_name,
    };

    let submitted_at = Instant::now();
    let mut token_rx = match state
        .executor
        .submit_with_grammar(exec_req, compiled_grammar)
    {
        Ok(rx) => rx,
        Err(e) => match handle_submit_error(&message_id, e) {
            ExecutionErrorDisposition::RetryableCapacity {
                message,
                retry_after_secs,
            } => return anthropic_capacity_unavailable_response(message, retry_after_secs),
            ExecutionErrorDisposition::InvalidRequest(msg) => {
                return anthropic_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    msg,
                );
            }
            ExecutionErrorDisposition::Internal(msg) => {
                return anthropic_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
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

    let deadline = resolved_request_deadline();
    if stream_mode {
        let (sse_tx, sse_rx) =
            mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let ctx = AnthropicSseStreamCtx {
            message_id,
            call_prefix,
            model_name,
            prompt_tokens_est,
            prompt_opened_think: input.prompt_opened_think,
            initial_muse_content,
            stop_sequences,
            tools: input.tools,
            has_tools: input.has_tools,
            parser_kind: state.parser_kind,
            tokenizer: Arc::clone(&state.tokenizer),
            executor: Arc::clone(&state.executor),
            deadline,
        };
        tokio::spawn(drive_anthropic_messages_sse(ctx, token_rx, sse_tx, telemetry));

        let stream = futures::stream::unfold(sse_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming JSON response (RAII guard cancels GPU compute if client disconnects)
    let mut cancel_guard = CancelOnDrop::new(Arc::clone(&state.executor), message_id.clone());
    let sp = state.tokenizer.special_tokens();
    let mut inc = state.tokenizer.streaming_decoder(false);
    let mut parser = StreamOutputParser::new(state.parser_kind, input.tools)
        .with_tool_parsing(input.has_tools)
        .with_initial_thinking(input.prompt_opened_think)
        .with_call_id_prefix(call_prefix);
    if initial_muse_content {
        parser = parser.with_initial_muse_content(true);
    }

    let mut thinking = String::new();
    let mut text = String::new();
    let mut tool_blocks: Vec<AnthropicContentBlockOut> = Vec::new();
    let mut prompt_tokens = prompt_tokens_est;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut matched_stop_seq: Option<String> = None;
    let mut outcome = StreamOutcomeTracker::new();

    loop {
        let td = match recv_delta_with_deadline(&mut token_rx, deadline).await {
            Ok(Some(td)) => td,
            Ok(None) => break,
            Err(()) => {
                cancel_guard.cancel_now();
                telemetry.abort();
                return anthropic_error_response(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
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

        let mut text_chunk = String::new();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                text_chunk.push_str(&inc.push_token(tid));
            }
        }
        let mut parsed = parser.feed(&text_chunk);
        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.feed(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }

        if let Some(r) = parsed.reasoning_content {
            thinking.push_str(&r);
        }
        if let Some(c) = parsed.content {
            text.push_str(&c);
        }
        for tc in parsed.tool_calls {
            let input_val: Value =
                serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
            tool_blocks.push(AnthropicContentBlockOut::ToolUse {
                id: tc.id.unwrap_or_else(|| format!("toolu_{}", tc.index)),
                name: tc.name.unwrap_or_default(),
                input: input_val,
            });
        }

        if !stop_sequences.is_empty() {
            if let Some((cut, seq)) = find_stop_cut_with_match(&text, &stop_sequences) {
                text.truncate(cut);
                matched_stop_seq = Some(seq);
                outcome.record_stop_string();
                cancel_guard.cancel_now();
                break;
            }
        }
        if td.finished {
            break;
        }
    }

    let finish_reason = match outcome.finalize() {
        StreamTermination::Finished { finish_reason } => finish_reason,
        StreamTermination::Error { message, .. } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return anthropic_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                message,
            );
        }
        StreamTermination::Cancelled { message } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return anthropic_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "request_cancelled",
                message,
            );
        }
    };
    cancel_guard.disarm();
    telemetry.finish();

    let mut content = Vec::new();
    if !thinking.is_empty() {
        content.push(AnthropicContentBlockOut::Thinking {
            thinking,
            signature: None,
        });
    }
    if !text.is_empty() {
        content.push(AnthropicContentBlockOut::Text { text });
    }
    let has_tool_use = !tool_blocks.is_empty();
    content.extend(tool_blocks);
    if content.is_empty() {
        content.push(AnthropicContentBlockOut::Text {
            text: String::new(),
        });
    }

    let stop_reason = if matched_stop_seq.is_some() {
        "stop_sequence"
    } else {
        map_anthropic_stop_reason(has_tool_use, &finish_reason)
    };

    let resp = AnthropicMessagesResponse {
        id: message_id,
        r#type: "message".to_string(),
        role: "assistant".to_string(),
        content,
        model: model_name,
        stop_reason: Some(stop_reason.to_string()),
        stop_sequence: matched_stop_seq,
        usage: AnthropicUsage {
            input_tokens: prompt_tokens,
            output_tokens: completion_tokens,
            cache_read_input_tokens: (cached_tokens > 0).then_some(cached_tokens),
            cache_creation_input_tokens: None,
        },
    };
    (StatusCode::OK, Json(resp)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::EchoMockExecutor;
    use sm75_core::Sm75Config;
    use sm75_tokenizer::Sm75Tokenizer;

    #[tokio::test]
    async fn prepare_anthropic_prompt_handles_system_blocks_tools_thinking_and_images() {
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4".to_string();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let state = Arc::new(ServerState::new(exec, tok));

        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "Qwen4",
            "max_tokens": 256,
            "system": [
                {"type": "text", "text": "Be concise."},
                {"type": "text", "text": "Use tools carefully."}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 512},
            "tools": [{
                "name": "read_file",
                "description": "Read file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }],
            "tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": true},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Need to read config."},
                        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "Cargo.toml"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "[package]"}
                    ]
                }
            ]
        }))
        .unwrap();

        let prepared = prepare_anthropic_prompt(&state, &req).await.unwrap();
        assert_eq!(prepared.images.len(), 1);
        assert_eq!(prepared.vision_token_positions.len(), DEFAULT_IMAGE_TOKENS_FALLBACK);
        assert!(prepared.enable_thinking);
        assert_eq!(prepared.thinking_budget, Some(512));
        assert_eq!(prepared.parallel_tool_calls, Some(false));
        assert!(prepared.prepared_constraints.single_tool_stop);
        assert_eq!(
            prepared.tool_choice,
            ToolChoiceSpec::Function("read_file".to_string())
        );
        assert!(!prepared.prompt_token_ids.is_empty());

        // Calling prepare_anthropic_prompt again yields identical prompt_token_ids (parity guarantee).
        let prepared2 = prepare_anthropic_prompt(&state, &req).await.unwrap();
        assert_eq!(prepared.prompt_token_ids, prepared2.prompt_token_ids);
    }

    #[tokio::test]
    async fn prepare_anthropic_prompt_rejects_ssrf_remote_image_url() {
        let cfg = Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let state = Arc::new(ServerState::new(exec, tok));

        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": {"type": "url", "url": "http://169.254.169.254/latest/meta-data/"}
                }]
            }]
        }))
        .unwrap();
        let err = prepare_anthropic_prompt(&state, &req).await.unwrap_err();
        assert!(err.to_string().contains("SSRF policy"));
    }

    #[tokio::test]
    async fn anthropic_preserves_tool_extra_applies_defaults_and_guards_empty_tools() {
        use crate::executor::RequestExecutor;
        use crate::protocol::DefaultGenerationParams;
        use sm75_core::{EngineHandle, EngineMetrics, KvPoolStats, TokenDelta};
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
        let fake_tool = "<tool_call>\n<function=bash>\n</function>\n</tool_call>";
        let exec = Arc::new(CaptureExec {
            inner: EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output(fake_tool),
            captured: Mutex::new(Vec::new()),
        });
        let custom_gen = DefaultGenerationParams {
            temperature: 0.91,
            top_p: 0.87,
            top_k: 45,
            repetition_penalty: 1.04,
        };
        let state = Arc::new(ServerState::new(exec.clone(), tok).with_default_gen(custom_gen));

        let tool_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "tools": [{
                "name": "read_file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                "strict": true,
                "cache_control": {"type": "ephemeral"}
            }],
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let prep = prepare_anthropic_prompt(&state, &tool_req).await.unwrap();
        assert_eq!(prep.tools[0].function.extra.get("strict"), Some(&json!(true)));
        assert_eq!(
            prep.tools[0].function.extra.get("cache_control"),
            Some(&json!({"type": "ephemeral"}))
        );

        let plain_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "no tools"}]
        }))
        .unwrap();
        let resp = anthropic_messages_handler(State(Arc::clone(&state)), Json(plain_req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let msg: AnthropicMessagesResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(msg.stop_reason.as_deref(), Some("end_turn"));
        assert!(matches!(
            msg.content.as_slice(),
            [AnthropicContentBlockOut::Text { text }] if text == fake_tool
        ));

        let caps = exec.captured.lock().unwrap();
        assert_eq!(caps.len(), 1);
        assert_eq!(caps[0].temperature, 0.91);
        assert_eq!(caps[0].top_p, 0.87);
        assert_eq!(caps[0].top_k, 45);
        assert_eq!(caps[0].repetition_penalty, 1.04);
        assert!(caps[0].max_tokens > 4096);
        drop(caps);

        // tool_choice="none" disables tool parsing even when tools are declared.
        let tc_none_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "tools": [{
                "name": "bash",
                "input_schema": {"type": "object"}
            }],
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "no tool calls"}]
        }))
        .unwrap();
        let resp_none = anthropic_messages_handler(State(Arc::clone(&state)), Json(tc_none_req)).await;
        assert_eq!(resp_none.status(), StatusCode::OK);
        let bytes_none = axum::body::to_bytes(resp_none.into_body(), 1024 * 1024).await.unwrap();
        let msg_none: AnthropicMessagesResponse = serde_json::from_slice(&bytes_none).unwrap();
        assert_eq!(msg_none.stop_reason.as_deref(), Some("end_turn"));
        assert!(matches!(
            msg_none.content.as_slice(),
            [AnthropicContentBlockOut::Text { text }] if text == fake_tool
        ));

        // prompt_tokens >= max_model_len rejected with HTTP 400.
        let over_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "x".repeat(16_384)}]
        }))
        .unwrap();
        let resp_over = anthropic_messages_handler(State(state), Json(over_req)).await;
        assert_eq!(resp_over.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn anthropic_capacity_unavailable_returns_503_with_retry_after() {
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
        assert_eq!(prep.headers().get(header::RETRY_AFTER).unwrap(), "1");

        let cfg = Sm75Config::default();
        let tok = Arc::new(sm75_tokenizer::Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(CapFailExecutor(crate::executor::EchoMockExecutor::new(
            cfg,
            Arc::clone(&tok),
        )));
        let state = Arc::new(ServerState::new(exec, tok));
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let resp = anthropic_messages_handler(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers().get(header::RETRY_AFTER).unwrap(), "1");
    }

    #[tokio::test]
    async fn anthropic_supports_video_reading_order_and_rejects_audio_honestly() {
        let cfg = Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let state = Arc::new(ServerState::new(exec, tok));

        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let png_url = format!("data:image/png;base64,{png_b64}");

        // Mixed [image, video(frames), image] reading order preserved in prepared.media.
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                    {"type": "video", "source": {"type": "frames", "frames": [png_url.clone(), png_url.clone(), png_url.clone(), png_url]}},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                    {"type": "text", "text": "Compare all three."}
                ]
            }]
        }))
        .unwrap();
        let prep = prepare_anthropic_prompt(&state, &req).await.unwrap();
        assert_eq!(prep.media.len(), 3);
        assert!(matches!(prep.media[0], MediaInput::Image(_)));
        assert!(matches!(prep.media[1], MediaInput::Video(_)));
        assert!(matches!(prep.media[2], MediaInput::Image(_)));

        // Audio block returns crisp HTTP 400 explaining vision-only checkpoint.
        let audio_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "AAAA"}}
                ]
            }]
        }))
        .unwrap();
        let resp = anthropic_messages_handler(State(state), Json(audio_req)).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.contains("vision-only; no audio_tower weights loaded"),
            "unexpected audio 400 body: {body}"
        );
    }
}
