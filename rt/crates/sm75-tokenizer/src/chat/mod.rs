use crate::bpe::Sm75Tokenizer;
use crate::special::{
    TOK_AUDIO_END, TOK_AUDIO_PAD, TOK_AUDIO_START, TOK_IMAGE_PAD, TOK_MUSE_EOM, TOK_MUSE_EOT,
    TOK_MUSE_IMAGE, TOK_MUSE_IMAGE_END, TOK_MUSE_IMAGE_START, TOK_MUSE_MESSAGE, TOK_MUSE_START,
    TOK_MUSE_VIDEO, TOK_VIDEO_PAD, TOK_VISION_END, TOK_VISION_START,
};
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};
use std::collections::HashMap;

/// Hard maximum multimodal images per prompt supported by VLLM-SM75-RT.
pub const MAX_IMAGES_PER_PROMPT: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFunctionSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default = "default_empty_object")]
    pub parameters: serde_json::Value,
    #[serde(flatten, default)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_empty_object() -> serde_json::Value {
    serde_json::json!({})
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(default = "default_function_type")]
    pub r#type: String,
    pub function: ToolFunctionSpec,
    #[serde(flatten, default)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_function_type() -> String {
    "function".to_string()
}

impl ToolDefinition {
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            r#type: "function".to_string(),
            function: ToolFunctionSpec {
                name: name.into(),
                description: Some(description.into()),
                parameters,
                extra: serde_json::Map::new(),
            },
            extra: serde_json::Map::new(),
        }
    }
}

/// Serialize a `serde_json::Value` matching Python's `json.dumps(v, ensure_ascii=False)`.
///
/// Uses `": "` between object keys/values, `", "` between array/object elements, and
/// emits non-ASCII UTF-8 characters unescaped.
pub fn to_python_json_string(value: &serde_json::Value) -> String {
    let mut out = String::new();
    write_python_json(value, &mut out);
    out
}

fn write_python_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::String(s) => {
            if let Ok(encoded) = serde_json::to_string(s) {
                out.push_str(&encoded);
            } else {
                out.push_str("\"\"");
            }
        }
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if let Ok(encoded_key) = serde_json::to_string(k) {
                    out.push_str(&encoded_key);
                } else {
                    out.push_str("\"\"");
                }
                out.push_str(": ");
                write_python_json(v, out);
            }
            out.push('}');
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ContentPart {
    Text(String),
    /// Placeholder for one image occupying `num_visual_tokens` `<|image_pad|>` tokens.
    Image {
        num_visual_tokens: usize,
    },
    /// Placeholder for one video as `(midpoint_ts_sec, num_merged_tokens)` frame slices
    /// matching `processing_qwen4.py`.
    Video {
        frame_tokens: Vec<(f32, usize)>,
    },
    /// Placeholder for one audio segment occupying `num_audio_tokens` `<|audio_pad|>` tokens.
    Audio {
        num_audio_tokens: usize,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: Vec<ContentPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: vec![ContentPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn system(text: impl Into<String>) -> Self {
        Self::text("system", text)
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self::text("user", text)
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self::text("assistant", text)
    }

    pub fn tool(tool_call_id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: vec![ContentPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            name: None,
        }
    }

    pub fn user_parts(parts: Vec<ContentPart>) -> Self {
        Self {
            role: "user".to_string(),
            content: parts,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn plain_text(&self) -> String {
        let mut out = String::new();
        for p in &self.content {
            if let ContentPart::Text(s) = p {
                out.push_str(s);
            }
        }
        out
    }

    pub fn image_count(&self) -> usize {
        self.content
            .iter()
            .filter(|p| matches!(p, ContentPart::Image { .. }))
            .count()
    }
}

#[derive(Debug, Clone)]
pub struct ChatEncodingOptions {
    pub enable_thinking: bool,
    pub preserve_thinking: bool,
    pub thinking_token_budget: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub add_generation_prompt: bool,
    pub prefill_think_open: bool,
    pub tools: Vec<ToolDefinition>,
    pub max_images_per_prompt: usize,
    pub default_image_tokens: usize,
}

impl Default for ChatEncodingOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            preserve_thinking: true,
            thinking_token_budget: None,
            reasoning_effort: None,
            add_generation_prompt: true,
            prefill_think_open: false,
            tools: Vec::new(),
            max_images_per_prompt: sm75_core::config::DEFAULT_MAX_IMAGES_PER_PROMPT as usize,
            default_image_tokens: 64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedChatPrompt {
    pub token_ids: Vec<u32>,
    pub image_count: usize,
    /// Exact token offsets of every visual placeholder (`<|image_pad|>`, `<|video_pad|>`,
    /// or `<|patch|>`) in `token_ids`.
    pub vision_token_positions: Vec<u32>,
}

pub(super) fn validate_image_limit(messages: &[ChatMessage], max_images: usize) -> Result<usize> {
    let limit = max_images.min(MAX_IMAGES_PER_PROMPT);
    let total: usize = messages.iter().map(ChatMessage::image_count).sum();
    if total > limit {
        return Err(Sm75Error::InvalidConfig(format!(
            "prompt contains {total} images, exceeding max_images_per_prompt={limit}"
        )));
    }
    Ok(total)
}

mod muse;
mod qwen38;
mod qwen4;

pub use muse::MuseGlimmerChatTemplate;
pub use qwen38::{Qwen38ChatTemplate, DEFAULT_QWEN38_TEMPLATE};
pub use qwen4::Qwen4ChatEncoder;
use qwen4::tool_to_schema_value;

#[cfg(test)]
mod tests;
