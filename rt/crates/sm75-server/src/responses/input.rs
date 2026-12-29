use super::types::{ResponsesInput, ResponsesTool};
use crate::executor::VideoInputSource;
use crate::routes::CollectedMediaItem;
use serde_json::{json, Value};
use sm75_core::{Result, Sm75Error};
use sm75_tokenizer::{ChatMessage, ChatToolCall, ContentPart, ToolDefinition};

pub(super) enum ParsedInputPart {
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

pub(super) enum ParsedInputTurn {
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

pub(super) fn parse_input_turns(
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
                                ParsedInputPart::ImageSource(_) => {
                                    return Err(Sm75Error::InvalidConfig(format!(
                                        "input[{idx}] input_image is not supported in function_call_output; only role='user' messages may include images"
                                    )));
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

pub(super) fn materialize_input_messages(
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

pub(super) fn convert_responses_tools(tools: Option<&[ResponsesTool]>) -> Result<Vec<ToolDefinition>> {
    let Some(list) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        out.push(t.to_tool_definition()?);
    }
    Ok(out)
}

