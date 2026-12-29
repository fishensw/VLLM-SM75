use crate::grammar::ToolChoiceSpec;
use crate::protocol::{JsonSchemaConfig, ResponseFormat};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sm75_core::{Result, Sm75Error};
use sm75_tokenizer::{ChatMessage, ChatToolCall, ContentPart, ToolDefinition, ToolFunctionSpec};

pub(super) fn default_empty_object() -> Value {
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

    pub(super) fn to_json_value(&self) -> Value {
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
    pub(super) fn resolve(&self) -> (bool, Option<String>) {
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
    pub(super) fn to_tool_definition(&self) -> Result<ToolDefinition> {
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

