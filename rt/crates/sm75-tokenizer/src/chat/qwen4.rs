use super::*;

const QWEN4_TOOLS_HEADER: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const QWEN4_TOOLS_FOOTER: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const QWEN4_TOOL_FORMAT_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

pub(super) fn tool_to_schema_value(tool: &ToolDefinition) -> serde_json::Value {
    let mut val = match serde_json::to_value(tool) {
        Ok(v) => v,
        Err(_) => {
            let mut fn_obj = serde_json::Map::new();
            fn_obj.insert(
                "name".to_string(),
                serde_json::Value::String(tool.function.name.clone()),
            );
            if let Some(desc) = &tool.function.description {
                fn_obj.insert(
                    "description".to_string(),
                    serde_json::Value::String(desc.clone()),
                );
            }
            fn_obj.insert("parameters".to_string(), tool.function.parameters.clone());
            for (k, v) in &tool.function.extra {
                fn_obj.entry(k.clone()).or_insert_with(|| v.clone());
            }
            let mut root = serde_json::Map::new();
            root.insert(
                "type".to_string(),
                serde_json::Value::String(if tool.r#type.is_empty() {
                    "function".to_string()
                } else {
                    tool.r#type.clone()
                }),
            );
            root.insert("function".to_string(), serde_json::Value::Object(fn_obj));
            for (k, v) in &tool.extra {
                root.entry(k.clone()).or_insert_with(|| v.clone());
            }
            serde_json::Value::Object(root)
        }
    };
    if let Some(obj) = val.as_object_mut() {
        if obj
            .get("type")
            .and_then(serde_json::Value::as_str)
            .map_or(true, str::is_empty)
        {
            obj.insert(
                "type".to_string(),
                serde_json::Value::String("function".to_string()),
            );
        }
        if !obj.contains_key("function") {
            if let Ok(fn_val) = serde_json::to_value(&tool.function) {
                obj.insert("function".to_string(), fn_val);
            }
        }
    }
    val
}

fn reorder_tool_results(messages: &mut [ChatMessage]) {
    let mut last_tool_order: HashMap<String, usize> = HashMap::new();
    let mut i = 0usize;
    while i < messages.len() {
        let role = messages[i].role.as_str();
        if role == "assistant" {
            last_tool_order.clear();
            for (pos, tc) in messages[i].tool_calls.iter().enumerate() {
                if let Some(id) = &tc.id {
                    if !id.is_empty() {
                        last_tool_order.entry(id.clone()).or_insert(pos);
                    }
                }
            }
            i += 1;
            continue;
        }
        if role == "tool" {
            let start = i;
            while i < messages.len() && messages[i].role == "tool" {
                i += 1;
            }
            let run = &mut messages[start..i];
            if run.len() > 1 && !last_tool_order.is_empty() {
                let all_mapped = run.iter().all(|m| {
                    m.tool_call_id
                        .as_deref()
                        .map_or(false, |id| last_tool_order.contains_key(id))
                });
                if all_mapped {
                    run.sort_by_key(|m| {
                        m.tool_call_id
                            .as_deref()
                            .and_then(|id| last_tool_order.get(id).copied())
                            .unwrap_or(usize::MAX)
                    });
                }
            }
            continue;
        }
        i += 1;
    }
}

fn normalize_messages_qwen4(
    messages: &[ChatMessage],
    preserve_thinking: bool,
) -> Vec<ChatMessage> {
    let mut normalized = messages.to_vec();
    for msg in &mut normalized {
        if msg.role == "developer" {
            msg.role = "system".to_string();
        }
    }
    if !preserve_thinking {
        if let Some(last_user) = normalized.iter().rposition(|m| m.role == "user") {
            for msg in &mut normalized[..last_user] {
                if msg.role == "assistant" {
                    msg.reasoning_content = None;
                }
            }
        }
    }
    reorder_tool_results(&mut normalized);
    normalized
}

fn trim_content_edges(parts: &mut [ContentPart]) {
    for part in parts.iter_mut() {
        match part {
            ContentPart::Image { .. }
            | ContentPart::Video { .. }
            | ContentPart::Audio { .. } => break,
            ContentPart::Text(s) => {
                let trimmed = s.trim_start();
                if trimmed.is_empty() {
                    s.clear();
                } else {
                    if trimmed.len() != s.len() {
                        *s = trimmed.to_string();
                    }
                    break;
                }
            }
        }
    }
    for part in parts.iter_mut().rev() {
        match part {
            ContentPart::Image { .. }
            | ContentPart::Video { .. }
            | ContentPart::Audio { .. } => break,
            ContentPart::Text(s) => {
                let trimmed = s.trim_end();
                if trimmed.is_empty() {
                    s.clear();
                } else {
                    if trimmed.len() != s.len() {
                        *s = trimmed.to_string();
                    }
                    break;
                }
            }
        }
    }
}

fn format_xml_tool_call_body(tc: &ChatToolCall) -> String {
    let mut body = String::new();
    body.push_str("<function=");
    body.push_str(&tc.name);
    body.push_str(">\n");

    let owned_parsed = match &tc.arguments {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                serde_json::from_str::<serde_json::Value>(trimmed).ok()
            }
        }
        _ => None,
    };
    let args_obj = match &tc.arguments {
        serde_json::Value::Object(map) => Some(map),
        serde_json::Value::String(_) => {
            owned_parsed.as_ref().and_then(serde_json::Value::as_object)
        }
        _ => None,
    };

    if let Some(map) = args_obj {
        for (k, v) in map {
            body.push_str("<parameter=");
            body.push_str(k);
            body.push_str(">\n");
            match v {
                serde_json::Value::String(s) => body.push_str(s),
                other => body.push_str(&to_python_json_string(other)),
            }
            body.push_str("\n</parameter>\n");
        }
    }

    body.push_str("</function>\n");
    body
}

/// Direct token-space chat prompt encoder for Qwen4.
///
/// Structural boundaries (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`,
/// `<tool_call>`, `</tool_call>`, `<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`)
/// are pushed directly as special token IDs while all user/system/tool text is encoded
/// via `Sm75Tokenizer::encode_ordinary`. User content containing `<think>` or
/// `<|im_start|>` can NEVER hijack chat or reasoning boundaries.
pub struct Qwen4ChatEncoder<'a> {
    tokenizer: &'a Sm75Tokenizer,
}

impl<'a> Qwen4ChatEncoder<'a> {
    pub fn new(tokenizer: &'a Sm75Tokenizer) -> Self {
        Self { tokenizer }
    }

    pub fn encode(
        &self,
        messages: &[ChatMessage],
        opts: &ChatEncodingOptions,
    ) -> Result<EncodedChatPrompt> {
        let image_count = validate_image_limit(messages, opts.max_images_per_prompt)?;
        let normalized = normalize_messages_qwen4(messages, opts.preserve_thinking);
        let sp = self.tokenizer.special_tokens();
        let nl = self.tokenizer.encode_ordinary("\n");

        let video_tokens_est: usize = normalized
            .iter()
            .flat_map(|m| m.content.iter())
            .map(|p| match p {
                ContentPart::Video { frame_tokens } => {
                    frame_tokens.iter().map(|&(_, n)| n).sum::<usize>()
                }
                _ => 0,
            })
            .sum();
        let vis_est = image_count * opts.default_image_tokens + video_tokens_est;
        let mut token_ids = Vec::with_capacity(256 + vis_est);
        let mut vision_token_positions = Vec::with_capacity(vis_est);

        let effort_norm = opts
            .reasoning_effort
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let thinking_enabled =
            opts.enable_thinking && !matches!(effort_norm.as_deref(), Some("off" | "none"));
        let effective_effort = if !thinking_enabled {
            "off"
        } else {
            match effort_norm.as_deref() {
                Some("xhigh") => "xhigh",
                Some("high") => "high",
                Some("low") => "low",
                _ => "high",
            }
        };

        // Turn 0 is always the reasoning-effort system turn (plus budget and `# Tools`).
        token_ids.push(sp.im_start);
        token_ids.extend(self.tokenizer.encode_ordinary("system\n"));
        token_ids.extend(
            self.tokenizer
                .encode_ordinary(&format!("Reasoning effort is set to {effective_effort}.")),
        );
        if let Some(budget) = opts.thinking_token_budget {
            token_ids.extend(self.tokenizer.encode_ordinary(&format!(
                "\nKeep your internal reasoning within {budget} tokens."
            )));
        }
        if !opts.tools.is_empty() {
            token_ids.extend(self.tokenizer.encode_ordinary("\n\n"));
            token_ids.extend(self.tokenizer.encode_ordinary(QWEN4_TOOLS_HEADER));
            for tool in &opts.tools {
                let val = tool_to_schema_value(tool);
                token_ids.extend(self.tokenizer.encode_ordinary(&to_python_json_string(&val)));
                token_ids.extend_from_slice(&nl);
            }
            token_ids.extend(self.tokenizer.encode_ordinary(QWEN4_TOOLS_FOOTER));
            token_ids.push(sp.tool_call_start);
            token_ids.extend_from_slice(&nl);
            token_ids.extend(self.tokenizer.encode_ordinary(QWEN4_TOOL_FORMAT_EXAMPLE));
            token_ids.push(sp.tool_call_end);
        }
        token_ids.push(sp.im_end);
        token_ids.extend_from_slice(&nl);

        let push_parts =
            |parts: &[ContentPart], token_ids: &mut Vec<u32>, vis_pos: &mut Vec<u32>| -> Result<()> {
                for part in parts {
                    match part {
                        ContentPart::Text(t) => {
                            // Strictly ordinary encoding: prevents `<think>` / `<|im_end|>` injection.
                            token_ids.extend(self.tokenizer.encode_ordinary(t));
                        }
                        ContentPart::Image { num_visual_tokens } => {
                            let count = if *num_visual_tokens == 0 {
                                opts.default_image_tokens.max(1)
                            } else {
                                *num_visual_tokens
                            };
                            token_ids.push(sp.vision_start);
                            for _ in 0..count {
                                vis_pos.push(token_ids.len() as u32);
                                token_ids.push(sp.image_pad);
                            }
                            token_ids.push(sp.vision_end);
                        }
                        ContentPart::Video { frame_tokens } => {
                            let video_pad = sp.id_of(TOK_VIDEO_PAD).ok_or_else(|| {
                                Sm75Error::Tokenizer(
                                    "tokenizer does not define <|video_pad|> special token required for video input"
                                        .to_string(),
                                )
                            })?;
                            for &(ts_sec, n_tok) in frame_tokens {
                                let ts_tag = format!("<{:.1} seconds>", ts_sec);
                                // Strictly ordinary encoding for timestamp tags (anti-injection).
                                token_ids.extend(self.tokenizer.encode_ordinary(&ts_tag));
                                token_ids.push(sp.vision_start);
                                for _ in 0..n_tok {
                                    vis_pos.push(token_ids.len() as u32);
                                    token_ids.push(video_pad);
                                }
                                token_ids.push(sp.vision_end);
                            }
                        }
                        ContentPart::Audio { num_audio_tokens } => {
                            if let (Some(a_start), Some(a_pad), Some(a_end)) =
                                (sp.audio_start, sp.audio_pad, sp.audio_end)
                            {
                                token_ids.push(a_start);
                                for _ in 0..*num_audio_tokens {
                                    token_ids.push(a_pad);
                                }
                                token_ids.push(a_end);
                            }
                        }
                    }
                }
                Ok(())
            };

        for mut msg in normalized {
            token_ids.push(sp.im_start);
            token_ids.extend(self.tokenizer.encode_ordinary(&format!("{}\n", msg.role)));

            if msg.role == "tool" {
                push_parts(&msg.content, &mut token_ids, &mut vision_token_positions)?;
                token_ids.extend_from_slice(&nl);
            } else {
                if msg.role == "assistant" {
                    token_ids.push(sp.think_start);
                    if let Some(rc) = &msg.reasoning_content {
                        let trimmed = rc.trim();
                        if !trimmed.is_empty() {
                            token_ids.extend(self.tokenizer.encode_ordinary(trimmed));
                        }
                    }
                    token_ids.push(sp.think_end);
                    trim_content_edges(&mut msg.content);
                }

                push_parts(&msg.content, &mut token_ids, &mut vision_token_positions)?;

                if msg.role == "assistant" && !msg.tool_calls.is_empty() {
                    for tc in &msg.tool_calls {
                        token_ids.push(sp.tool_call_start);
                        token_ids.extend_from_slice(&nl);
                        let body = format_xml_tool_call_body(tc);
                        token_ids.extend(self.tokenizer.encode_ordinary(&body));
                        token_ids.push(sp.tool_call_end);
                    }
                }
            }

            token_ids.push(sp.im_end);
            token_ids.extend_from_slice(&nl);
        }

        if opts.add_generation_prompt {
            token_ids.push(sp.im_start);
            token_ids.extend(self.tokenizer.encode_ordinary("assistant\n"));
            token_ids.push(sp.think_start);
            if effective_effort == "off" {
                token_ids.push(sp.think_end);
            }
        }

        Ok(EncodedChatPrompt {
            token_ids,
            image_count,
            vision_token_positions,
        })
    }
}
