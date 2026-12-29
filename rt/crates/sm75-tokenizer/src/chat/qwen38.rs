use super::*;

/// Built-in MiniJinja chat template for Qwen3.8 supporting `enable_thinking`,
/// `thinking_token_budget`, `reasoning_effort`, tool definitions, and multi-image inputs.
pub const DEFAULT_QWEN38_TEMPLATE: &str = concat!(
    "{% if tools and tools|length > 0 -%}",
    "<|im_start|>system\n",
    "{% if messages and messages[0].role == 'system' %}{{ messages[0].content }}{% else %}You are a helpful assistant.{% endif %}\n\n",
    "# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n",
    "<tools>\n",
    "{% for tool in tools %}{{ tool | tojson }}\n{% endfor %}",
    "</tools>\n\n",
    "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n",
    "<tool_call>\n",
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n",
    "</tool_call>",
    "{% if thinking_token_budget %}\nKeep your internal reasoning within {{ thinking_token_budget }} tokens.{% endif %}",
    "<|im_end|>\n",
    "{% elif messages and messages[0].role == 'system' -%}",
    "<|im_start|>system\n{{ messages[0].content }}",
    "{% if thinking_token_budget %}\nKeep your internal reasoning within {{ thinking_token_budget }} tokens.{% endif %}",
    "<|im_end|>\n",
    "{% elif thinking_token_budget -%}",
    "<|im_start|>system\nYou are a helpful assistant.\nKeep your internal reasoning within {{ thinking_token_budget }} tokens.<|im_end|>\n",
    "{% endif -%}",
    "{% for message in messages -%}",
    "{% if not (loop.first and message.role == 'system') -%}",
    "<|im_start|>{{ message.role }}\n",
    "{% if message.role == 'tool' %}<tool_response>\n{{ message.content }}\n</tool_response>",
    "{% else %}",
    "{% if message.role == 'assistant' and message.reasoning_content is defined and message.reasoning_content %}<think>\n{{ message.reasoning_content }}\n</think>\n\n{% endif %}",
    "{% if message.content is string %}{{ message.content }}",
    "{% else %}{% for part in message.content %}{% if part.type == 'text' %}{{ part.text }}{% elif part.type == 'image' %}{{ part.placeholder }}{% elif part.type == 'video' %}{{ part.placeholder }}{% elif part.type == 'audio' %}{{ part.placeholder }}{% endif %}{% endfor %}{% endif %}",
    "{% if message.tool_calls %}{% for tc in message.tool_calls %}\n<tool_call>\n{{ tc | tojson }}\n</tool_call>{% endfor %}{% endif %}",
    "{% endif %}<|im_end|>\n",
    "{% endif -%}",
    "{% endfor -%}",
    "{% if add_generation_prompt -%}",
    "<|im_start|>assistant\n",
    "{% if not enable_thinking %}<think>\n\n</think>\n\n",
    "{% elif prefill_think_open %}<think>\n",
    "{% endif %}",
    "{% endif %}"
);

fn expand_sentinels(s: &str, prefix: &str, segments: &[String]) -> String {
    if prefix.is_empty() || !s.contains(prefix) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find(prefix) {
        out.push_str(&rest[..pos]);
        let after_prefix = &rest[pos + prefix.len()..];
        if let Some(end_rel) = after_prefix.find('\u{E001}') {
            let idx_str = &after_prefix[..end_rel];
            if let Ok(seg_idx) = idx_str.parse::<usize>() {
                if let Some(raw) = segments.get(seg_idx) {
                    out.push_str(raw);
                    rest = &after_prefix[end_rel + '\u{E001}'.len_utf8()..];
                    continue;
                }
            }
        }
        out.push_str(prefix);
        rest = after_prefix;
    }
    out.push_str(rest);
    out
}

struct SentinelState {
    prefix: String,
    segments: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl SentinelState {
    fn expand_if_hit<'a>(
        &self,
        s: &'a str,
    ) -> std::result::Result<(std::borrow::Cow<'a, str>, bool), minijinja::Error> {
        if self.prefix.is_empty() || !s.contains(&self.prefix) {
            return Ok((std::borrow::Cow::Borrowed(s), false));
        }
        let guard = self.segments.lock().map_err(|_| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "raw segment lock poisoned",
            )
        })?;
        Ok((
            std::borrow::Cow::Owned(expand_sentinels(s, &self.prefix, &guard)),
            true,
        ))
    }

    fn intern(&self, text: String) -> std::result::Result<String, minijinja::Error> {
        let mut guard = self.segments.lock().map_err(|_| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "raw segment lock poisoned",
            )
        })?;
        let idx = guard.len();
        guard.push(text);
        Ok(format!("{}{idx}\u{E001}", self.prefix))
    }
}

fn match_py_affix(
    s: &str,
    arg: &minijinja::Value,
    is_prefix: bool,
    sentinel: Option<&SentinelState>,
) -> std::result::Result<bool, minijinja::Error> {
    if let Some(needle) = arg.as_str() {
        let expanded = match sentinel {
            Some(st) => st.expand_if_hit(needle)?.0,
            None => std::borrow::Cow::Borrowed(needle),
        };
        let n = expanded.as_ref();
        return Ok(if is_prefix {
            s.starts_with(n)
        } else {
            s.ends_with(n)
        });
    }
    if matches!(
        arg.kind(),
        minijinja::value::ValueKind::Seq | minijinja::value::ValueKind::Iterable
    ) {
        for item in arg.try_iter()? {
            let needle = item.as_str().ok_or_else(|| {
                minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    "startswith/endswith tuple elements must be strings",
                )
            })?;
            let expanded = match sentinel {
                Some(st) => st.expand_if_hit(needle)?.0,
                None => std::borrow::Cow::Borrowed(needle),
            };
            let n = expanded.as_ref();
            let hit = if is_prefix {
                s.starts_with(n)
            } else {
                s.ends_with(n)
            };
            if hit {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        "startswith/endswith expects a string or sequence of strings",
    ))
}

fn py_split_whitespace<'a>(
    s: &'a str,
    maxsplit: Option<usize>,
    from_right: bool,
) -> Vec<&'a str> {
    if maxsplit == Some(0) {
        let trimmed = if from_right {
            s.trim_end()
        } else {
            s.trim_start()
        };
        return if trimmed.is_empty() {
            Vec::new()
        } else {
            vec![trimmed]
        };
    }
    let Some(limit) = maxsplit else {
        return s.split_whitespace().collect();
    };
    if !from_right {
        let mut out = Vec::new();
        let mut rest = s.trim_start();
        let mut splits = 0usize;
        while !rest.is_empty() {
            if splits >= limit {
                out.push(rest);
                break;
            }
            if let Some(ws_pos) = rest.find(char::is_whitespace) {
                out.push(&rest[..ws_pos]);
                rest = rest[ws_pos..].trim_start();
                splits += 1;
            } else {
                out.push(rest);
                break;
            }
        }
        out
    } else {
        let mut out = Vec::new();
        let mut rest = s.trim_end();
        let mut splits = 0usize;
        while !rest.is_empty() {
            if splits >= limit {
                out.push(rest);
                break;
            }
            if let Some(ws_pos) = rest.rfind(char::is_whitespace) {
                let ch_len = rest[ws_pos..].chars().next().map_or(1, char::len_utf8);
                out.push(&rest[ws_pos + ch_len..]);
                rest = rest[..ws_pos].trim_end();
                splits += 1;
            } else {
                out.push(rest);
                break;
            }
        }
        out.reverse();
        out
    }
}

fn py_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut new_word = true;
    for ch in s.chars() {
        if ch.is_alphabetic() {
            if new_word {
                for up in ch.to_uppercase() {
                    out.push(up);
                }
                new_word = false;
            } else {
                for lo in ch.to_lowercase() {
                    out.push(lo);
                }
            }
        } else {
            out.push(ch);
            new_word = true;
        }
    }
    out
}

fn expand_opt<'a>(
    sentinel: Option<&SentinelState>,
    input: &'a str,
) -> std::result::Result<(std::borrow::Cow<'a, str>, bool), minijinja::Error> {
    match sentinel {
        Some(st) => st.expand_if_hit(input),
        None => Ok((std::borrow::Cow::Borrowed(input), false)),
    }
}

fn configure_hf_jinja_env(
    env: &mut minijinja::Environment<'_>,
    sentinel: Option<SentinelState>,
) {
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );

    env.set_unknown_method_callback(move |_state, value, method, args| {
        if let Some(raw_s) = value.as_str() {
            let wrap_mut = |text: String, taint: bool| -> std::result::Result<minijinja::Value, minijinja::Error> {
                if taint {
                    if let Some(st) = sentinel.as_ref() {
                        return Ok(minijinja::Value::from(st.intern(text)?));
                    }
                }
                Ok(minijinja::Value::from(text))
            };
            match method {
                "startswith" => {
                    let arg = args.first().ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::MissingArgument,
                            "startswith requires 1 argument",
                        )
                    })?;
                    let (s_exp, _) = expand_opt(sentinel.as_ref(), raw_s)?;
                    return Ok(minijinja::Value::from(match_py_affix(
                        s_exp.as_ref(),
                        arg,
                        true,
                        sentinel.as_ref(),
                    )?));
                }
                "endswith" => {
                    let arg = args.first().ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::MissingArgument,
                            "endswith requires 1 argument",
                        )
                    })?;
                    let (s_exp, _) = expand_opt(sentinel.as_ref(), raw_s)?;
                    return Ok(minijinja::Value::from(match_py_affix(
                        s_exp.as_ref(),
                        arg,
                        false,
                        sentinel.as_ref(),
                    )?));
                }
                "strip" | "lstrip" | "rstrip" => {
                    let chars = match args.first() {
                        None => None,
                        Some(v) if v.is_none() || v.is_undefined() => None,
                        Some(v) => Some(v.as_str().ok_or_else(|| {
                            minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "strip/lstrip/rstrip argument must be a string",
                            )
                        })?),
                    };
                    let (s_exp, s_hit) = expand_opt(sentinel.as_ref(), raw_s)?;
                    let chars_exp = match chars {
                        Some(cs) => Some(expand_opt(sentinel.as_ref(), cs)?.0),
                        None => None,
                    };
                    let s = s_exp.as_ref();
                    let res = match (method, chars_exp.as_deref()) {
                        ("strip", None) => s.trim(),
                        ("lstrip", None) => s.trim_start(),
                        (_, None) => s.trim_end(),
                        ("strip", Some(cs)) => s.trim_matches(|c| cs.contains(c)),
                        ("lstrip", Some(cs)) => s.trim_start_matches(|c| cs.contains(c)),
                        (_, Some(cs)) => s.trim_end_matches(|c| cs.contains(c)),
                    };
                    return wrap_mut(res.to_string(), s_hit);
                }
                "lower" => {
                    let (s_exp, s_hit) = expand_opt(sentinel.as_ref(), raw_s)?;
                    return wrap_mut(s_exp.to_lowercase(), s_hit);
                }
                "upper" => {
                    let (s_exp, s_hit) = expand_opt(sentinel.as_ref(), raw_s)?;
                    return wrap_mut(s_exp.to_uppercase(), s_hit);
                }
                "title" => {
                    let (s_exp, s_hit) = expand_opt(sentinel.as_ref(), raw_s)?;
                    return wrap_mut(py_title(s_exp.as_ref()), s_hit);
                }
                "replace" => {
                    let old = args.first().and_then(|v| v.as_str()).ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::MissingArgument,
                            "replace requires (old, new) string arguments",
                        )
                    })?;
                    let new = args.get(1).and_then(|v| v.as_str()).ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::MissingArgument,
                            "replace requires (old, new) string arguments",
                        )
                    })?;
                    let (s_exp, s_hit) = expand_opt(sentinel.as_ref(), raw_s)?;
                    let (old_exp, _) = expand_opt(sentinel.as_ref(), old)?;
                    let (new_exp, new_hit) = expand_opt(sentinel.as_ref(), new)?;
                    let replaced = match args.get(2).and_then(|v| v.as_i64()) {
                        Some(n) if n >= 0 => {
                            s_exp.replacen(old_exp.as_ref(), new_exp.as_ref(), n as usize)
                        }
                        _ => s_exp.replace(old_exp.as_ref(), new_exp.as_ref()),
                    };
                    let taint = s_hit || (new_hit && s_exp.contains(old_exp.as_ref()));
                    return wrap_mut(replaced, taint);
                }
                "split" | "rsplit" => {
                    let from_right = method == "rsplit";
                    let sep = match args.first() {
                        None => None,
                        Some(v) if v.is_none() || v.is_undefined() => None,
                        Some(v) => Some(v.as_str().ok_or_else(|| {
                            minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "split/rsplit separator must be a string",
                            )
                        })?),
                    };
                    let maxsplit = args
                        .get(1)
                        .and_then(|v| v.as_i64())
                        .filter(|&n| n >= 0)
                        .map(|n| n as usize);
                    let (s_exp, s_hit) = expand_opt(sentinel.as_ref(), raw_s)?;
                    let sep_exp = match sep {
                        Some(delim) => Some(expand_opt(sentinel.as_ref(), delim)?.0),
                        None => None,
                    };
                    let s = s_exp.as_ref();
                    let raw_parts: Vec<&str> = match sep_exp.as_deref() {
                        None => py_split_whitespace(s, maxsplit, from_right),
                        Some("") => {
                            return Err(minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "empty separator",
                            ));
                        }
                        Some(delim) => match (from_right, maxsplit) {
                            (_, None) => s.split(delim).collect(),
                            (false, Some(n)) => s.splitn(n.saturating_add(1), delim).collect(),
                            (true, Some(n)) => {
                                let mut v: Vec<&str> =
                                    s.rsplitn(n.saturating_add(1), delim).collect();
                                v.reverse();
                                v
                            }
                        },
                    };
                    let mut parts = Vec::with_capacity(raw_parts.len());
                    for piece in raw_parts {
                        parts.push(wrap_mut(piece.to_string(), s_hit)?);
                    }
                    return Ok(minijinja::Value::from(parts));
                }
                "find" => {
                    let sub = args.first().and_then(|v| v.as_str()).ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::MissingArgument,
                            "find requires a substring argument",
                        )
                    })?;
                    let (s_exp, _) = expand_opt(sentinel.as_ref(), raw_s)?;
                    let (sub_exp, _) = expand_opt(sentinel.as_ref(), sub)?;
                    let s = s_exp.as_ref();
                    let idx = s
                        .find(sub_exp.as_ref())
                        .map(|byte_pos| s[..byte_pos].chars().count() as i64)
                        .unwrap_or(-1);
                    return Ok(minijinja::Value::from(idx));
                }
                "count" => {
                    let sub = args.first().and_then(|v| v.as_str()).ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::MissingArgument,
                            "count requires a substring argument",
                        )
                    })?;
                    let (s_exp, _) = expand_opt(sentinel.as_ref(), raw_s)?;
                    let (sub_exp, _) = expand_opt(sentinel.as_ref(), sub)?;
                    let s = s_exp.as_ref();
                    let sub_s = sub_exp.as_ref();
                    let cnt = if sub_s.is_empty() {
                        (s.chars().count() + 1) as i64
                    } else {
                        s.matches(sub_s).count() as i64
                    };
                    return Ok(minijinja::Value::from(cnt));
                }
                _ => {}
            }
        }

        if value.kind() == minijinja::value::ValueKind::Map {
            match method {
                "items" => {
                    let mut pairs = Vec::new();
                    for k in value.try_iter()? {
                        let v = value.get_item(&k)?;
                        pairs.push(minijinja::Value::from(vec![k, v]));
                    }
                    return Ok(minijinja::Value::from(pairs));
                }
                "keys" => {
                    let keys: Vec<minijinja::Value> = value.try_iter()?.collect();
                    return Ok(minijinja::Value::from(keys));
                }
                "values" => {
                    let mut vals = Vec::new();
                    for k in value.try_iter()? {
                        vals.push(value.get_item(&k)?);
                    }
                    return Ok(minijinja::Value::from(vals));
                }
                "get" => {
                    let key = args.first().ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::MissingArgument,
                            "get requires at least 1 argument",
                        )
                    })?;
                    let v = value.get_item(key)?;
                    if v.is_undefined() {
                        return Ok(args
                            .get(1)
                            .cloned()
                            .unwrap_or_else(|| minijinja::Value::from(())));
                    }
                    return Ok(v);
                }
                _ => {}
            }
        }

        Err(minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))
    });
}

fn push_raw_segment(
    raw_segments: &mut Vec<String>,
    sentinel_prefix: &str,
    sentinelize: bool,
    text: String,
) -> String {
    if !sentinelize {
        return text;
    }
    let idx = raw_segments.len();
    raw_segments.push(text);
    format!("{sentinel_prefix}{idx}\u{E001}")
}

#[derive(Serialize)]
struct JinjaMessage {
    role: String,
    content: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    tool_calls: Vec<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

struct RenderedTemplateInternal {
    rendered: String,
    raw_segments: Vec<String>,
    image_token_counts: Vec<usize>,
    video_specs: Vec<Vec<(f32, usize)>>,
    audio_token_counts: Vec<usize>,
}

/// `minijinja`-based chat template renderer for Qwen3.8 (and custom HF `chat_template.jinja`).
#[derive(Debug, Clone)]
pub struct Qwen38ChatTemplate {
    template_source: String,
}

impl Default for Qwen38ChatTemplate {
    fn default() -> Self {
        Self {
            template_source: DEFAULT_QWEN38_TEMPLATE.to_string(),
        }
    }
}

impl Qwen38ChatTemplate {
    pub fn new(template_source: impl Into<String>) -> Result<Self> {
        let src = template_source.into();
        let mut env = minijinja::Environment::new();
        env.add_template("chat", &src)
            .map_err(|e| Sm75Error::Tokenizer(format!("invalid chat template: {e}")))?;
        Ok(Self {
            template_source: src,
        })
    }

    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let src = std::fs::read_to_string(path)?;
        Self::new(src)
    }

    pub fn source(&self) -> &str {
        &self.template_source
    }

    /// Render messages + options into a chat prompt string using `minijinja`.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        opts: &ChatEncodingOptions,
    ) -> Result<String> {
        let internal = self.render_internal(messages, opts, false, true)?;
        Ok(internal.rendered)
    }

    fn render_internal(
        &self,
        messages: &[ChatMessage],
        opts: &ChatEncodingOptions,
        sentinelize_user_text: bool,
        emit_audio_parts: bool,
    ) -> Result<RenderedTemplateInternal> {
        let _ = validate_image_limit(messages, opts.max_images_per_prompt)?;

        let mut raw_segments: Vec<String> = Vec::new();
        let mut image_token_counts: Vec<usize> = Vec::new();
        let mut video_specs: Vec<Vec<(f32, usize)>> = Vec::new();
        let mut audio_token_counts: Vec<usize> = Vec::new();
        let sentinel_prefix = if sentinelize_user_text {
            let mut nonce = 0u64;
            loop {
                let cand = format!("\u{E000}:{nonce}:");
                let collision = messages.iter().any(|m| {
                    m.content
                        .iter()
                        .any(|p| matches!(p, ContentPart::Text(t) if t.contains(&cand)))
                        || m.reasoning_content
                            .as_deref()
                            .is_some_and(|r| r.contains(&cand))
                });
                if !collision {
                    break cand;
                }
                nonce += 1;
            }
        } else {
            String::new()
        };

        let jinja_messages: Vec<JinjaMessage> = messages
            .iter()
            .map(|m| {
                let has_multimodal = m.content.iter().any(|p| match p {
                    ContentPart::Text(_) => false,
                    ContentPart::Image { .. } | ContentPart::Video { .. } => true,
                    ContentPart::Audio { .. } => emit_audio_parts,
                });
                let content = if !has_multimodal {
                    serde_json::Value::String(push_raw_segment(
                        &mut raw_segments,
                        &sentinel_prefix,
                        sentinelize_user_text,
                        m.plain_text(),
                    ))
                } else {
                    let parts: Vec<serde_json::Value> = m
                        .content
                        .iter()
                        .filter_map(|part| match part {
                            ContentPart::Text(t) => Some(serde_json::json!({
                                "type": "text",
                                "text": push_raw_segment(
                                    &mut raw_segments,
                                    &sentinel_prefix,
                                    sentinelize_user_text,
                                    t.clone(),
                                ),
                            })),
                            ContentPart::Image { num_visual_tokens } => {
                                let count = if *num_visual_tokens == 0 {
                                    opts.default_image_tokens.max(1)
                                } else {
                                    *num_visual_tokens
                                };
                                image_token_counts.push(count);
                                let mut placeholder = String::with_capacity(
                                    TOK_VISION_START.len()
                                        + count * TOK_IMAGE_PAD.len()
                                        + TOK_VISION_END.len(),
                                );
                                placeholder.push_str(TOK_VISION_START);
                                for _ in 0..count {
                                    placeholder.push_str(TOK_IMAGE_PAD);
                                }
                                placeholder.push_str(TOK_VISION_END);
                                Some(serde_json::json!({
                                    "type": "image",
                                    "num_tokens": count,
                                    "placeholder": placeholder,
                                }))
                            }
                            ContentPart::Video { frame_tokens } => {
                                video_specs.push(frame_tokens.clone());
                                let placeholder = if sentinelize_user_text {
                                    format!("{TOK_VISION_START}{TOK_VIDEO_PAD}{TOK_VISION_END}")
                                } else {
                                    let total_pads: usize =
                                        frame_tokens.iter().map(|&(_, n)| n).sum();
                                    let mut ph = String::with_capacity(
                                        frame_tokens.len()
                                            * (18 + TOK_VISION_START.len() + TOK_VISION_END.len())
                                            + total_pads * TOK_VIDEO_PAD.len(),
                                    );
                                    for &(ts_sec, n_tok) in frame_tokens {
                                        let _ = std::fmt::write(
                                            &mut ph,
                                            format_args!("<{:.1} seconds>{}", ts_sec, TOK_VISION_START),
                                        );
                                        for _ in 0..n_tok {
                                            ph.push_str(TOK_VIDEO_PAD);
                                        }
                                        ph.push_str(TOK_VISION_END);
                                    }
                                    ph
                                };
                                Some(serde_json::json!({
                                    "type": "video",
                                    "placeholder": placeholder,
                                }))
                            }
                            ContentPart::Audio { num_audio_tokens } => {
                                if !emit_audio_parts {
                                    return None;
                                }
                                audio_token_counts.push(*num_audio_tokens);
                                let placeholder = if sentinelize_user_text {
                                    format!("{TOK_AUDIO_START}{TOK_AUDIO_PAD}{TOK_AUDIO_END}")
                                } else {
                                    let mut ph = String::with_capacity(
                                        TOK_AUDIO_START.len()
                                            + (*num_audio_tokens) * TOK_AUDIO_PAD.len()
                                            + TOK_AUDIO_END.len(),
                                    );
                                    ph.push_str(TOK_AUDIO_START);
                                    for _ in 0..*num_audio_tokens {
                                        ph.push_str(TOK_AUDIO_PAD);
                                    }
                                    ph.push_str(TOK_AUDIO_END);
                                    ph
                                };
                                Some(serde_json::json!({
                                    "type": "audio",
                                    "num_tokens": *num_audio_tokens,
                                    "placeholder": placeholder,
                                }))
                            }
                        })
                        .collect();
                    serde_json::Value::Array(parts)
                };

                let tool_calls = m
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        serde_json::json!({
                            "name": tc.name,
                            "arguments": tc.arguments,
                        })
                    })
                    .collect();

                let reasoning_content = m
                    .reasoning_content
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        push_raw_segment(
                            &mut raw_segments,
                            &sentinel_prefix,
                            sentinelize_user_text,
                            s.to_string(),
                        )
                    });

                JinjaMessage {
                    role: m.role.clone(),
                    content,
                    reasoning_content,
                    tool_calls,
                    tool_call_id: m.tool_call_id.clone(),
                    name: m.name.clone(),
                }
            })
            .collect();

        let effort_norm = opts
            .reasoning_effort
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let thinking_enabled =
            opts.enable_thinking && !matches!(effort_norm.as_deref(), Some("off" | "none"));

        let raw_segments_shared =
            std::sync::Arc::new(std::sync::Mutex::new(raw_segments));
        let sentinel_state = if sentinelize_user_text && !sentinel_prefix.is_empty() {
            Some(SentinelState {
                prefix: sentinel_prefix.clone(),
                segments: std::sync::Arc::clone(&raw_segments_shared),
            })
        } else {
            None
        };

        let mut env = minijinja::Environment::new();
        configure_hf_jinja_env(&mut env, sentinel_state);
        env.add_template("chat", &self.template_source)
            .map_err(|e| Sm75Error::Tokenizer(format!("chat template compile error: {e}")))?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| Sm75Error::Tokenizer(format!("chat template lookup error: {e}")))?;

        let reasoning_effort_val = opts
            .reasoning_effort
            .as_deref()
            .map(minijinja::Value::from)
            .unwrap_or(minijinja::Value::UNDEFINED);
        let thinking_budget_val = opts
            .thinking_token_budget
            .map(minijinja::Value::from)
            .unwrap_or(minijinja::Value::UNDEFINED);

        let rendered = tmpl
            .render(minijinja::context! {
                messages => jinja_messages,
                tools => &opts.tools,
                add_generation_prompt => opts.add_generation_prompt,
                enable_thinking => thinking_enabled,
                thinking_token_budget => thinking_budget_val,
                reasoning_effort => reasoning_effort_val,
                prefill_think_open => opts.prefill_think_open,
            })
            .map_err(|e| Sm75Error::Tokenizer(format!("chat template render error: {e}")))?;
        drop(tmpl);
        drop(env);

        let raw_segments = raw_segments_shared
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .map_err(|_| Sm75Error::Tokenizer("raw segment lock poisoned".to_string()))?;

        let mut out = rendered.strip_prefix('\n').unwrap_or(&rendered).to_string();
        if sentinelize_user_text && !sentinel_prefix.is_empty() {
            out.push_str("\u{E002}");
            out.push_str(&sentinel_prefix);
        }
        Ok(RenderedTemplateInternal {
            rendered: out,
            raw_segments,
            image_token_counts,
            video_specs,
            audio_token_counts,
        })
    }

    /// Render the Jinja template and tokenize it safely:
    /// - Trusted template boundaries use `encode(part, true)` (special tokens permitted).
    /// - Untrusted message text & reasoning strictly use `encode_ordinary` (zero special-token hijacking).
    /// - Single `<|image_pad|>` placeholders emitted by HF `chat_template.jinja` are expanded to
    ///   exact `image_token_counts[i]` copies so `vision_token_positions` aligns 1:1 with `VisionBatch`.
    /// - Video placeholders expand per frame slice to `<{ts:.1} seconds>` (ordinary text) +
    ///   `<|vision_start|><|video_pad|>*n_tok<|vision_end|>`.
    /// - Audio placeholders expand cleanly when audio special tokens exist, and are skipped otherwise.
    pub fn encode(
        &self,
        tokenizer: &Sm75Tokenizer,
        messages: &[ChatMessage],
        opts: &ChatEncodingOptions,
    ) -> Result<EncodedChatPrompt> {
        let image_count = validate_image_limit(messages, opts.max_images_per_prompt)?;
        let sp = tokenizer.special_tokens();
        let has_audio_special_tokens =
            sp.audio_start.is_some() && sp.audio_pad.is_some() && sp.audio_end.is_some();
        let internal =
            self.render_internal(messages, opts, true, has_audio_special_tokens)?;
        let RenderedTemplateInternal {
            rendered: tagged,
            raw_segments,
            image_token_counts,
            video_specs,
            audio_token_counts,
        } = internal;
        let (rendered, sentinel_prefix) = tagged
            .rsplit_once('\u{E002}')
            .ok_or_else(|| Sm75Error::Tokenizer("missing internal sentinel tag".to_string()))?;

        let pad_id = sp.image_pad;
        let video_pad_id = if !video_specs.is_empty() {
            Some(sp.id_of(TOK_VIDEO_PAD).ok_or_else(|| {
                Sm75Error::Tokenizer(
                    "tokenizer does not define <|video_pad|> special token required for video input"
                        .to_string(),
                )
            })?)
        } else {
            None
        };
        let vision_start_id = sp.vision_start;
        let vision_end_id = sp.vision_end;
        let audio_pad_id = if has_audio_special_tokens {
            sp.audio_pad
        } else {
            None
        };

        let vis_est = image_token_counts.iter().sum::<usize>()
            + video_specs
                .iter()
                .flat_map(|v| v.iter())
                .map(|&(_, n)| n)
                .sum::<usize>();
        let mut token_ids: Vec<u32> = Vec::with_capacity(256 + vis_est);
        let mut vision_token_positions: Vec<u32> = Vec::with_capacity(vis_est);
        let mut img_cursor = 0usize;
        let mut vid_cursor = 0usize;
        let mut aud_cursor = 0usize;

        let emit_video_frames = |frames: &[(f32, usize)],
                                 video_pad: u32,
                                 tok_ids: &mut Vec<u32>,
                                 vis_pos: &mut Vec<u32>| {
            for &(ts_sec, n_tok) in frames {
                let ts_tag = format!("<{:.1} seconds>", ts_sec);
                // Strictly ordinary encoding for timestamp tags (anti-injection).
                tok_ids.extend(tokenizer.encode_ordinary(&ts_tag));
                tok_ids.push(vision_start_id);
                for _ in 0..n_tok {
                    vis_pos.push(tok_ids.len() as u32);
                    tok_ids.push(video_pad);
                }
                tok_ids.push(vision_end_id);
            }
        };

        let push_template_slice = |tpl_part: &str,
                                   tok_ids: &mut Vec<u32>,
                                   vis_pos: &mut Vec<u32>,
                                   img_cur: &mut usize,
                                   vid_cur: &mut usize,
                                   aud_cur: &mut usize| {
            if tpl_part.is_empty() {
                return;
            }
            let encoded = tokenizer.encode(tpl_part, true);
            let mut i = 0usize;
            while i < encoded.len() {
                if let Some(v_pad) = video_pad_id {
                    if encoded[i] == vision_start_id
                        && i + 1 < encoded.len()
                        && encoded[i + 1] == v_pad
                        && *vid_cur < video_specs.len()
                    {
                        let mut j = i + 1;
                        while j < encoded.len() && encoded[j] == v_pad {
                            j += 1;
                        }
                        if j < encoded.len() && encoded[j] == vision_end_id {
                            j += 1;
                        }
                        emit_video_frames(&video_specs[*vid_cur], v_pad, tok_ids, vis_pos);
                        *vid_cur += 1;
                        i = j;
                        continue;
                    }
                    if encoded[i] == v_pad && *vid_cur < video_specs.len() {
                        while i < encoded.len() && encoded[i] == v_pad {
                            i += 1;
                        }
                        emit_video_frames(&video_specs[*vid_cur], v_pad, tok_ids, vis_pos);
                        *vid_cur += 1;
                        continue;
                    }
                }
                if encoded[i] == pad_id {
                    let run_start = i;
                    while i < encoded.len() && encoded[i] == pad_id {
                        i += 1;
                    }
                    let run_len = i - run_start;
                    let expand_to = if *img_cur < image_token_counts.len() {
                        let target = image_token_counts[*img_cur];
                        *img_cur += 1;
                        target
                    } else {
                        run_len
                    };
                    for _ in 0..expand_to {
                        vis_pos.push(tok_ids.len() as u32);
                        tok_ids.push(pad_id);
                    }
                } else if audio_pad_id == Some(encoded[i]) {
                    let a_pad = encoded[i];
                    let run_start = i;
                    while i < encoded.len() && encoded[i] == a_pad {
                        i += 1;
                    }
                    let run_len = i - run_start;
                    let expand_to = if *aud_cur < audio_token_counts.len() {
                        let target = audio_token_counts[*aud_cur];
                        *aud_cur += 1;
                        target
                    } else {
                        run_len
                    };
                    for _ in 0..expand_to {
                        tok_ids.push(a_pad);
                    }
                } else {
                    tok_ids.push(encoded[i]);
                    i += 1;
                }
            }
        };

        let mut rest = rendered;
        while let Some(pos) = rest.find(sentinel_prefix) {
            let before = &rest[..pos];
            push_template_slice(
                before,
                &mut token_ids,
                &mut vision_token_positions,
                &mut img_cursor,
                &mut vid_cursor,
                &mut aud_cursor,
            );
            let after_prefix = &rest[pos + sentinel_prefix.len()..];
            let Some(end_rel) = after_prefix.find('\u{E001}') else {
                return Err(Sm75Error::Tokenizer(
                    "unterminated internal raw-text sentinel in rendered template".to_string(),
                ));
            };
            let idx_str = &after_prefix[..end_rel];
            let seg_idx: usize = idx_str.parse().map_err(|e| {
                Sm75Error::Tokenizer(format!("invalid internal sentinel index '{idx_str}': {e}"))
            })?;
            let raw_text = raw_segments.get(seg_idx).ok_or_else(|| {
                Sm75Error::Tokenizer(format!("sentinel index {seg_idx} out of bounds"))
            })?;
            token_ids.extend(tokenizer.encode_ordinary(raw_text));
            rest = &after_prefix[end_rel + '\u{E001}'.len_utf8()..];
        }
        push_template_slice(
            rest,
            &mut token_ids,
            &mut vision_token_positions,
            &mut img_cursor,
            &mut vid_cursor,
            &mut aud_cursor,
        );

        if image_count > 0 && img_cursor != image_token_counts.len() {
            return Err(Sm75Error::Tokenizer(format!(
                "chat template emitted {img_cursor} <|image_pad|> spans for {image_count} images"
            )));
        }
        if !video_specs.is_empty() && vid_cursor != video_specs.len() {
            return Err(Sm75Error::Tokenizer(format!(
                "chat template emitted {vid_cursor} <|video_pad|> spans for {} videos",
                video_specs.len()
            )));
        }

        Ok(EncodedChatPrompt {
            token_ids,
            image_count,
            vision_token_positions,
        })
    }
}
