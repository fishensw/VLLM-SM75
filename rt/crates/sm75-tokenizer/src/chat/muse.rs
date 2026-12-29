use super::*;

const MUSE_DEFAULT_CUTOFF_DATE: &str = "2026-02-28";
const MUSE_DEFAULT_DEFERRED_MODE: &str = "tool_name_and_description";
const MUSE_IDENTITY_LINE: &str =
    "You are an open source large language model trained by Meta Superintelligence Labs";

#[inline]
fn muse_esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

#[inline]
fn muse_esc_header(value: &str) -> String {
    muse_esc(value).replace('\r', " ").replace('\n', " ")
}

#[inline]
fn muse_esc_attr(value: &str) -> String {
    muse_esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn muse_replace_reasoning_effort_terms(input: &str) -> String {
    input
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

/// Resolve `reasoning_effort` to `(strength_value, skip_thinking_prefill)`.
///
/// Official Muse mapping:
/// - `low` -> `8`
/// - `medium` -> `32`
/// - `high` -> `256`
/// - `xhigh` -> `512` (default)
/// - `none` / `off` (or `enable_thinking == false`) -> `8` + optional ` to=user<|message|>` prefill when no tools
fn muse_resolve_reasoning_strength(opts: &ChatEncodingOptions) -> Result<(u32, bool)> {
    let raw = opts
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if !opts.enable_thinking {
        return Ok((8, true));
    }
    match raw.map(str::to_ascii_lowercase).as_deref() {
        None | Some("xhigh") => Ok((512, false)),
        Some("high") => Ok((256, false)),
        Some("medium") => Ok((32, false)),
        Some("low") => Ok((8, false)),
        Some("none") | Some("off") => Ok((8, true)),
        Some(other) => Err(Sm75Error::InvalidConfig(format!(
            "Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh, none."
        ))),
    }
}

fn muse_fn_line(
    name: &str,
    fn_obj: &serde_json::Value,
    deferred: bool,
    deferred_render_mode: &str,
) -> String {
    let desc = fn_obj
        .get("description")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let name_json = muse_esc(&to_python_json_string(&serde_json::Value::String(
        name.to_string(),
    )));
    if deferred {
        let ann = if deferred_render_mode == "tool_name_only" {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{desc} [deferred: use tool_search to load full schema]")
        };
        let desc_json = muse_esc(&to_python_json_string(&serde_json::Value::String(ann)));
        return format!(
            "\n{{\"name\": {name_json}, \"description\": {desc_json}, \"defer_loading\": true}}"
        );
    }

    let desc_json = muse_esc(&to_python_json_string(&serde_json::Value::String(
        desc.to_string(),
    )));
    let p_val = fn_obj.get("parameters");
    let p_str = match p_val {
        None | Some(serde_json::Value::Null) => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        }
        Some(serde_json::Value::Object(map)) if map.is_empty() => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        }
        Some(serde_json::Value::Object(map)) if !map.contains_key("additionalProperties") => {
            let j = to_python_json_string(p_val.unwrap());
            format!("{}, \"additionalProperties\": false}}", &j[..j.len() - 1])
        }
        Some(other) => to_python_json_string(other),
    };
    let p_esc = muse_esc(&p_str);
    format!("\n{{\"name\": {name_json}, \"description\": {desc_json}, \"parameters\": {p_esc}}}")
}

fn muse_json_truthy(val: Option<&serde_json::Value>) -> bool {
    match val {
        None | Some(serde_json::Value::Null) | Some(serde_json::Value::Bool(false)) => false,
        Some(serde_json::Value::Bool(true)) => true,
        Some(serde_json::Value::String(s)) => !s.is_empty(),
        Some(serde_json::Value::Number(n)) => n.as_f64().map_or(false, |f| f != 0.0),
        Some(serde_json::Value::Array(a)) => !a.is_empty(),
        Some(serde_json::Value::Object(o)) => !o.is_empty(),
    }
}

fn muse_render_tool_defs(tools: &[serde_json::Value], deferred_render_mode: &str) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");

    let mut td_meta = String::new();
    let mut td_fns = String::new();
    let mut td_loose = false;

    for tool in tools {
        let tool_type = tool.get("type").and_then(serde_json::Value::as_str);
        if tool_type == Some("namespace") {
            let ns_deferred = muse_json_truthy(tool.get("defer_loading"));
            let ns_name = tool
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let mut ns_desc = tool
                .get("description")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            let members = tool
                .get("tools")
                .and_then(serde_json::Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            let mut flag_t = false;
            let mut flag_f = false;
            for m in members {
                let mfn = m.get("function").unwrap_or(m);
                let is_explicit_false =
                    matches!(mfn.get("defer_loading"), Some(serde_json::Value::Bool(false)));
                flag_t = flag_t || !is_explicit_false;
                flag_f = flag_f || is_explicit_false;
            }
            if ns_deferred {
                ns_desc = if deferred_render_mode == "tool_name_only" {
                    "[deferred: use tool_search to load descriptions and schemas]".to_string()
                } else if !ns_desc.is_empty() {
                    format!("{ns_desc} [deferred: use tool_search to discover functions]")
                } else {
                    "[deferred: use tool_search to discover functions]".to_string()
                };
            }
            let ns_name_json = muse_esc(&to_python_json_string(&serde_json::Value::String(
                ns_name.to_string(),
            )));
            let ns_desc_json = muse_esc(&to_python_json_string(&serde_json::Value::String(
                ns_desc,
            )));
            td_meta.push_str(&format!(
                "\n{{\"name\": {ns_name_json}, \"description\": {ns_desc_json}{}",
                if ns_deferred {
                    ", \"has_deferred_functions\": true}"
                } else {
                    "}"
                }
            ));
            for m in members {
                let mfn = m.get("function").unwrap_or(m);
                let explicit_false =
                    matches!(mfn.get("defer_loading"), Some(serde_json::Value::Bool(false)));
                let eager = flag_t && flag_f && explicit_false;
                if !ns_deferred || eager || deferred_render_mode == "tool_name_only" {
                    let m_name = mfn
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    let m_deferred = if ns_deferred {
                        !eager
                    } else {
                        muse_json_truthy(mfn.get("defer_loading"))
                    };
                    td_fns.push_str(&muse_fn_line(
                        &format!("{ns_name}.{m_name}"),
                        mfn,
                        m_deferred,
                        deferred_render_mode,
                    ));
                }
            }
        } else {
            let fn_obj = tool.get("function").unwrap_or(tool);
            if !td_loose {
                td_meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                td_loose = true;
            }
            let fn_name = fn_obj
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let deferred = muse_json_truthy(fn_obj.get("defer_loading"));
            td_fns.push_str(&muse_fn_line(
                fn_name,
                fn_obj,
                deferred,
                deferred_render_mode,
            ));
        }
    }

    out.push_str("// Tool metadata");
    out.push_str(&td_meta);
    out.push_str("\n// Function schemas");
    out.push_str(&td_fns);
    out.push_str("\n\n");
    out.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn muse_render_valid_recipients(tools: &[serde_json::Value]) -> String {
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut out = String::new();
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    if !tools.is_empty() {
        let mut first_loose: Option<String> = None;
        let mut names: Vec<String> = Vec::new();
        for tool in tools {
            if tool.get("type").and_then(serde_json::Value::as_str) == Some("namespace") {
                let ns_name = tool
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                names.push(format!("{ns_name}.*"));
            } else if first_loose.is_none() {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let fn_name = fn_obj
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                first_loose = Some(fn_name.to_string());
                names.push(format!("[func_name] (e.g., {fn_name})"));
            }
        }
        names.sort();
        names.dedup();
        for name in names {
            recipients.push(format!("\"{}\"", muse_esc_header(&name)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }

    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    out
}

fn muse_render_atem_call(name: &str, arguments: &serde_json::Value) -> Result<String> {
    let owned_parsed = match arguments {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Some(serde_json::Value::Object(serde_json::Map::new()))
            } else {
                Some(serde_json::from_str::<serde_json::Value>(trimmed).map_err(|e| {
                    Sm75Error::InvalidConfig(format!(
                        "Muse tool_call arguments string is not valid JSON object for '{name}': {e}"
                    ))
                })?)
            }
        }
        _ => None,
    };
    let map = match arguments {
        serde_json::Value::Object(m) => m,
        serde_json::Value::String(_) => owned_parsed
            .as_ref()
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!(
                    "Muse tool_call.function.arguments must be an object for '{name}'"
                ))
            })?,
        _ => {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse tool_call.function.arguments must be an object for '{name}'"
            )));
        }
    };

    let mut out = String::new();
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&muse_esc_attr(name));
    out.push_str("\">\n");
    for (k, v) in map {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&muse_esc_attr(k));
        out.push_str("\">");
        match v {
            serde_json::Value::Bool(true) => out.push_str("true"),
            serde_json::Value::Bool(false) => out.push_str("false"),
            serde_json::Value::Null => out.push_str("null"),
            serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
                out.push_str(&muse_esc(&to_python_json_string(v)));
            }
            serde_json::Value::String(s) => out.push_str(&muse_esc(s)),
            serde_json::Value::Number(n) => out.push_str(&muse_esc(&n.to_string())),
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

fn muse_tool_def_to_json(tool: &ToolDefinition) -> serde_json::Value {
    if tool.r#type == "namespace" {
        let mut obj = serde_json::Map::new();
        obj.insert(
            "type".to_string(),
            serde_json::Value::String("namespace".to_string()),
        );
        for (k, v) in &tool.extra {
            obj.insert(k.clone(), v.clone());
        }
        return serde_json::Value::Object(obj);
    }
    tool_to_schema_value(tool)
}

fn muse_resolve_tool_name(messages: &[ChatMessage], msg: &ChatMessage) -> Result<String> {
    if let Some(name) = msg.name.as_deref().filter(|s| !s.is_empty()) {
        return Ok(name.to_string());
    }
    let tcid = msg.tool_call_id.as_deref().filter(|s| !s.is_empty());
    if let Some(id) = tcid {
        for m in messages {
            for tc in &m.tool_calls {
                if tc.id.as_deref() == Some(id) && !tc.name.is_empty() {
                    return Ok(tc.name.clone());
                }
            }
        }
        return Ok(id.to_string());
    }
    Err(Sm75Error::InvalidConfig(
        "tool message has no name and no matching tool_call_id".to_string(),
    ))
}

fn muse_resolve_tool_name_json(
    messages: &[serde_json::Value],
    msg: &serde_json::Value,
) -> Result<String> {
    if let Some(name) = msg
        .get("name")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Ok(name.to_string());
    }
    let tcid = msg
        .get("tool_call_id")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty());
    if let Some(id) = tcid {
        for m in messages {
            if let Some(tcs) = m.get("tool_calls").and_then(serde_json::Value::as_array) {
                for tc in tcs {
                    if tc.get("id").and_then(serde_json::Value::as_str) == Some(id) {
                        if let Some(name) = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .or_else(|| tc.get("name"))
                            .and_then(serde_json::Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            return Ok(name.to_string());
                        }
                    }
                }
            }
        }
        return Ok(id.to_string());
    }
    Err(Sm75Error::InvalidConfig(
        "tool message has no name and no matching tool_call_id".to_string(),
    ))
}

enum MuseEmitOp<'a> {
    Start,
    Message,
    Eom,
    Eot,
    Video,
    Patch,
    Text(&'a str),
}

fn muse_push_op(
    tok: &Sm75Tokenizer,
    op: MuseEmitOp<'_>,
    token_ids: &mut Vec<u32>,
    vision_token_positions: &mut Vec<u32>,
) {
    let sp = tok.special_tokens();
    match op {
        MuseEmitOp::Start => {
            if let Some(id) = sp.msg_start.or_else(|| sp.id_of(TOK_MUSE_START)) {
                token_ids.push(id);
            } else {
                token_ids.extend(tok.encode_ordinary(TOK_MUSE_START));
            }
        }
        MuseEmitOp::Message => {
            if let Some(id) = sp.msg_sep.or_else(|| sp.id_of(TOK_MUSE_MESSAGE)) {
                token_ids.push(id);
            } else {
                token_ids.extend(tok.encode_ordinary(TOK_MUSE_MESSAGE));
            }
        }
        MuseEmitOp::Eom => {
            if let Some(id) = sp.eom.or_else(|| sp.id_of(TOK_MUSE_EOM)) {
                token_ids.push(id);
            } else {
                token_ids.extend(tok.encode_ordinary(TOK_MUSE_EOM));
            }
        }
        MuseEmitOp::Eot => {
            if let Some(id) = sp.eot.or_else(|| sp.id_of(TOK_MUSE_EOT)) {
                token_ids.push(id);
            } else {
                token_ids.extend(tok.encode_ordinary(TOK_MUSE_EOT));
            }
        }
        MuseEmitOp::Video => {
            if let Some(id) = sp.video_token.or_else(|| sp.id_of(TOK_MUSE_VIDEO)) {
                token_ids.push(id);
            } else {
                token_ids.extend(tok.encode_ordinary(TOK_MUSE_VIDEO));
            }
        }
        MuseEmitOp::Patch => {
            vision_token_positions.push(token_ids.len() as u32);
            if let Some(id) = sp.image_patch.or_else(|| sp.id_of(TOK_MUSE_IMAGE)) {
                token_ids.push(id);
            } else {
                token_ids.extend(tok.encode_ordinary(TOK_MUSE_IMAGE));
            }
        }
        MuseEmitOp::Text(s) => {
            token_ids.extend(tok.encode_ordinary(s));
        }
    }
}

/// Faithful pure-Rust renderer and token-space encoder for the official
/// `Muse-Glimmer-1.5-30B` ATEM `chat_template.jinja`.
#[derive(Debug, Clone)]
pub struct MuseGlimmerChatTemplate {
    cutoff_date: String,
    current_date: Option<String>,
    deferred_render_mode: String,
    response_format: Option<serde_json::Value>,
    bos_token: Option<String>,
    prepend_bos: bool,
}

impl Default for MuseGlimmerChatTemplate {
    fn default() -> Self {
        Self {
            cutoff_date: MUSE_DEFAULT_CUTOFF_DATE.to_string(),
            current_date: None,
            deferred_render_mode: MUSE_DEFAULT_DEFERRED_MODE.to_string(),
            response_format: None,
            bos_token: None,
            prepend_bos: true,
        }
    }
}

impl MuseGlimmerChatTemplate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_cutoff_date(mut self, date: impl Into<String>) -> Self {
        self.cutoff_date = date.into();
        self
    }

    pub fn with_current_date(mut self, date: Option<String>) -> Self {
        self.current_date = date;
        self
    }

    pub fn with_deferred_render_mode(mut self, mode: impl Into<String>) -> Self {
        self.deferred_render_mode = mode.into();
        self
    }

    pub fn with_response_format(mut self, response_format: Option<serde_json::Value>) -> Self {
        self.response_format = response_format;
        self
    }

    pub fn with_bos_token(mut self, bos_token: impl Into<String>) -> Self {
        self.bos_token = Some(bos_token.into());
        self
    }

    pub fn with_prepend_bos(mut self, prepend_bos: bool) -> Self {
        self.prepend_bos = prepend_bos;
        self
    }

    fn build_system_body(
        &self,
        instructions: Option<&str>,
        tools_json: &[serde_json::Value],
        response_format: Option<&serde_json::Value>,
        strength: u32,
    ) -> String {
        let mut parts = vec![
            MUSE_IDENTITY_LINE.to_string(),
            format!("Knowledge cutoff: {}.", self.cutoff_date),
        ];
        if let Some(cd) = self.current_date.as_deref().filter(|s| !s.is_empty()) {
            parts.push(format!("Current date: {cd}."));
        }
        let instr_rewritten = instructions
            .filter(|s| !s.is_empty())
            .map(muse_replace_reasoning_effort_terms);
        if let Some(instr) = instr_rewritten.as_deref() {
            parts.push(instr.to_string());
        }
        if !tools_json.is_empty() {
            let defs = muse_render_tool_defs(tools_json, &self.deferred_render_mode);
            parts.push(defs.trim().to_string());
        }
        let rf = response_format.or(self.response_format.as_ref());
        if let Some(schema) = rf
            .filter(|v| v.get("type").and_then(serde_json::Value::as_str) == Some("json_schema"))
            .and_then(|v| v.get("json_schema"))
            .and_then(|v| v.get("schema"))
            .filter(|v| v.is_object())
        {
            parts.push(format!(
                "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                muse_esc(&to_python_json_string(schema))
            ));
        }
        let instr_lower = instr_rewritten
            .as_deref()
            .unwrap_or("")
            .to_lowercase();
        if !instr_lower.contains("reasoning strength:") {
            parts.push(format!("Reasoning strength: {strength}."));
        }
        parts.push(
            muse_render_valid_recipients(tools_json)
                .trim()
                .to_string(),
        );
        parts.join("\n\n")
    }

    fn render_parts_string(parts: &[ContentPart], default_image_tokens: usize) -> String {
        let mut out = String::new();
        for part in parts {
            match part {
                ContentPart::Text(t) => out.push_str(&muse_esc(t)),
                ContentPart::Image { num_visual_tokens } => {
                    let count = if *num_visual_tokens == 0 {
                        default_image_tokens.max(1)
                    } else {
                        *num_visual_tokens
                    };
                    for _ in 0..count {
                        out.push_str(TOK_MUSE_IMAGE);
                    }
                }
                ContentPart::Video { frame_tokens } => {
                    for &(_ts_sec, n_tok) in frame_tokens {
                        out.push_str(TOK_MUSE_VIDEO);
                        for _ in 0..n_tok {
                            out.push_str(TOK_MUSE_IMAGE);
                        }
                    }
                }
                ContentPart::Audio { .. } => {}
            }
        }
        out
    }

    fn render_json_content_string(content: Option<&serde_json::Value>) -> String {
        let Some(content) = content else {
            return String::new();
        };
        if let Some(s) = content.as_str() {
            return muse_esc(s);
        }
        if let Some(arr) = content.as_array() {
            let mut out = String::new();
            for part in arr {
                let ptype = part
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                match ptype {
                    "image" | "input_image" | "image_url" => out.push_str(TOK_MUSE_IMAGE),
                    "video" | "input_video" | "video_url" => out.push_str(TOK_MUSE_VIDEO),
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = part.get("text").and_then(serde_json::Value::as_str) {
                            out.push_str(&muse_esc(t));
                        }
                    }
                    _ => {}
                }
            }
            return out;
        }
        String::new()
    }

    /// Render `ChatMessage` slice into a Muse ATEM prompt string.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        opts: &ChatEncodingOptions,
    ) -> Result<String> {
        let _ = validate_image_limit(messages, opts.max_images_per_prompt)?;
        let (strength, skip_thinking) = muse_resolve_reasoning_strength(opts)?;
        let tools_json: Vec<serde_json::Value> =
            opts.tools.iter().map(muse_tool_def_to_json).collect();

        let (instructions, rest) = match messages.first() {
            Some(m) if matches!(m.role.as_str(), "system" | "developer") => (
                Some(Self::render_parts_string(
                    &m.content,
                    opts.default_image_tokens,
                )),
                &messages[1..],
            ),
            _ => (None, messages),
        };

        let mut out = String::with_capacity(512);
        if let Some(bos) = &self.bos_token {
            out.push_str(bos);
        }
        out.push_str(TOK_MUSE_START);
        out.push_str("system");
        out.push_str(TOK_MUSE_MESSAGE);
        out.push_str(&self.build_system_body(
            instructions.as_deref(),
            &tools_json,
            None,
            strength,
        ));
        out.push_str(TOK_MUSE_EOT);

        for (idx, msg) in rest.iter().enumerate() {
            let end_token = if idx + 1 < rest.len() && rest[idx + 1].role == msg.role {
                TOK_MUSE_EOM
            } else {
                TOK_MUSE_EOT
            };
            match msg.role.as_str() {
                "system" | "developer" => {
                    out.push_str(TOK_MUSE_START);
                    out.push_str(&msg.role);
                    out.push_str(TOK_MUSE_MESSAGE);
                    out.push_str(&Self::render_parts_string(
                        &msg.content,
                        opts.default_image_tokens,
                    ));
                    out.push_str(TOK_MUSE_EOT);
                }
                "user" => {
                    out.push_str(TOK_MUSE_START);
                    out.push_str("user");
                    out.push_str(TOK_MUSE_MESSAGE);
                    out.push_str(&Self::render_parts_string(
                        &msg.content,
                        opts.default_image_tokens,
                    ));
                    out.push_str(TOK_MUSE_EOT);
                }
                "tool" => {
                    let tname = muse_resolve_tool_name(messages, msg)?;
                    out.push_str(TOK_MUSE_START);
                    out.push_str("tool ");
                    out.push_str(&muse_esc_header(&tname));
                    out.push_str(TOK_MUSE_MESSAGE);
                    out.push_str("<tool_output name=\"");
                    out.push_str(&muse_esc_attr(&tname));
                    out.push_str("\">\n");
                    out.push_str(&Self::render_parts_string(
                        &msg.content,
                        opts.default_image_tokens,
                    ));
                    out.push_str("\n</tool_output>");
                    out.push_str(TOK_MUSE_EOT);
                }
                "assistant" => {
                    let reasoning = msg.reasoning_content.as_deref().filter(|s| !s.is_empty());
                    if let Some(r) = reasoning {
                        out.push_str(TOK_MUSE_START);
                        out.push_str("assistant to=self");
                        out.push_str(TOK_MUSE_MESSAGE);
                        out.push_str(&muse_esc(r));
                        out.push_str(TOK_MUSE_EOM);
                    }
                    let body = Self::render_parts_string(&msg.content, opts.default_image_tokens);
                    if !msg.tool_calls.is_empty() {
                        if !body.is_empty() {
                            out.push_str(TOK_MUSE_START);
                            out.push_str("assistant to=commentary");
                            out.push_str(TOK_MUSE_MESSAGE);
                            out.push_str(&body);
                            out.push_str(TOK_MUSE_EOM);
                        }
                        for (tc_i, tc) in msg.tool_calls.iter().enumerate() {
                            out.push_str(TOK_MUSE_START);
                            out.push_str("assistant to=");
                            out.push_str(&muse_esc_header(&tc.name));
                            out.push_str(TOK_MUSE_MESSAGE);
                            out.push_str(&muse_render_atem_call(&tc.name, &tc.arguments)?);
                            out.push_str(if tc_i + 1 == msg.tool_calls.len() {
                                end_token
                            } else {
                                TOK_MUSE_EOM
                            });
                        }
                    } else if !body.is_empty() || reasoning.is_none() {
                        out.push_str(TOK_MUSE_START);
                        out.push_str("assistant to=user");
                        out.push_str(TOK_MUSE_MESSAGE);
                        out.push_str(&body);
                        out.push_str(TOK_MUSE_EOT);
                    }
                }
                _ => {}
            }
        }

        if opts.add_generation_prompt {
            out.push_str(TOK_MUSE_START);
            out.push_str("assistant");
            if tools_json.is_empty() && skip_thinking {
                out.push_str(" to=user");
                out.push_str(TOK_MUSE_MESSAGE);
            }
        }
        Ok(out)
    }

    /// Encode `ChatMessage` slice directly into token IDs with strict anti-injection isolation:
    /// framing & multimodal markers are pushed via special IDs when registered, while all
    /// caller-supplied text is escaped via `esc()` and encoded strictly with `encode_ordinary`.
    pub fn encode(
        &self,
        tokenizer: &Sm75Tokenizer,
        messages: &[ChatMessage],
        opts: &ChatEncodingOptions,
    ) -> Result<EncodedChatPrompt> {
        let image_count = validate_image_limit(messages, opts.max_images_per_prompt)?;
        let (strength, skip_thinking) = muse_resolve_reasoning_strength(opts)?;
        let tools_json: Vec<serde_json::Value> =
            opts.tools.iter().map(muse_tool_def_to_json).collect();

        let sp = tokenizer.special_tokens();
        let video_tokens_est: usize = messages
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

        if self.prepend_bos {
            if let Some(bos_id) = sp.bos {
                token_ids.push(bos_id);
            } else if let Some(bos) = &self.bos_token {
                token_ids.extend(tokenizer.encode(bos, true));
            }
        }

        let (instructions, rest) = match messages.first() {
            Some(m) if matches!(m.role.as_str(), "system" | "developer") => (
                Some(Self::render_parts_string(
                    &m.content,
                    opts.default_image_tokens,
                )),
                &messages[1..],
            ),
            _ => (None, messages),
        };

        let sys_body = self.build_system_body(instructions.as_deref(), &tools_json, None, strength);
        muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
        muse_push_op(tokenizer, MuseEmitOp::Text("system"), &mut token_ids, &mut vision_token_positions);
        muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
        muse_push_op(tokenizer, MuseEmitOp::Text(&sys_body), &mut token_ids, &mut vision_token_positions);
        muse_push_op(tokenizer, MuseEmitOp::Eot, &mut token_ids, &mut vision_token_positions);

        let emit_parts = |parts: &[ContentPart],
                          tok_ids: &mut Vec<u32>,
                          vis_pos: &mut Vec<u32>| {
            for part in parts {
                match part {
                    ContentPart::Text(t) => {
                        let escaped = muse_esc(t);
                        muse_push_op(tokenizer, MuseEmitOp::Text(&escaped), tok_ids, vis_pos);
                    }
                    ContentPart::Image { num_visual_tokens } => {
                        let count = if *num_visual_tokens == 0 {
                            opts.default_image_tokens.max(1)
                        } else {
                            *num_visual_tokens
                        };
                        let sp_img = tokenizer.special_tokens();
                        if let Some(id) = sp_img
                            .image_start
                            .or_else(|| sp_img.id_of(TOK_MUSE_IMAGE_START))
                        {
                            tok_ids.push(id);
                        }
                        for _ in 0..count {
                            muse_push_op(tokenizer, MuseEmitOp::Patch, tok_ids, vis_pos);
                        }
                        if let Some(id) = sp_img
                            .image_end
                            .or_else(|| sp_img.id_of(TOK_MUSE_IMAGE_END))
                        {
                            tok_ids.push(id);
                        }
                    }
                    ContentPart::Video { frame_tokens } => {
                        for &(_ts_sec, n_tok) in frame_tokens {
                            muse_push_op(tokenizer, MuseEmitOp::Video, tok_ids, vis_pos);
                            for _ in 0..n_tok {
                                muse_push_op(tokenizer, MuseEmitOp::Patch, tok_ids, vis_pos);
                            }
                        }
                    }
                    ContentPart::Audio { .. } => {}
                }
            }
        };

        for (idx, msg) in rest.iter().enumerate() {
            let same_next = idx + 1 < rest.len() && rest[idx + 1].role == msg.role;
            match msg.role.as_str() {
                "system" | "developer" => {
                    muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Text(&msg.role), &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
                    emit_parts(&msg.content, &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Eot, &mut token_ids, &mut vision_token_positions);
                }
                "user" => {
                    muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Text("user"), &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
                    emit_parts(&msg.content, &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Eot, &mut token_ids, &mut vision_token_positions);
                }
                "tool" => {
                    let tname = muse_resolve_tool_name(messages, msg)?;
                    let hdr_name = muse_esc_header(&tname);
                    let attr_name = muse_esc_attr(&tname);
                    muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Text("tool "), &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Text(&hdr_name), &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
                    let open_tag = format!("<tool_output name=\"{attr_name}\">\n");
                    muse_push_op(tokenizer, MuseEmitOp::Text(&open_tag), &mut token_ids, &mut vision_token_positions);
                    emit_parts(&msg.content, &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Text("\n</tool_output>"), &mut token_ids, &mut vision_token_positions);
                    muse_push_op(tokenizer, MuseEmitOp::Eot, &mut token_ids, &mut vision_token_positions);
                }
                "assistant" => {
                    let reasoning = msg.reasoning_content.as_deref().filter(|s| !s.is_empty());
                    if let Some(r) = reasoning {
                        let esc_r = muse_esc(r);
                        muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
                        muse_push_op(tokenizer, MuseEmitOp::Text("assistant to=self"), &mut token_ids, &mut vision_token_positions);
                        muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
                        muse_push_op(tokenizer, MuseEmitOp::Text(&esc_r), &mut token_ids, &mut vision_token_positions);
                        muse_push_op(tokenizer, MuseEmitOp::Eom, &mut token_ids, &mut vision_token_positions);
                    }
                    let has_body = msg.content.iter().any(|p| match p {
                        ContentPart::Text(t) => !t.is_empty(),
                        ContentPart::Image { .. } => true,
                        ContentPart::Video { frame_tokens } => !frame_tokens.is_empty(),
                        ContentPart::Audio { .. } => false,
                    });
                    if !msg.tool_calls.is_empty() {
                        if has_body {
                            muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
                            muse_push_op(tokenizer, MuseEmitOp::Text("assistant to=commentary"), &mut token_ids, &mut vision_token_positions);
                            muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
                            emit_parts(&msg.content, &mut token_ids, &mut vision_token_positions);
                            muse_push_op(tokenizer, MuseEmitOp::Eom, &mut token_ids, &mut vision_token_positions);
                        }
                        for (tc_i, tc) in msg.tool_calls.iter().enumerate() {
                            let hdr = format!("assistant to={}", muse_esc_header(&tc.name));
                            let atem = muse_render_atem_call(&tc.name, &tc.arguments)?;
                            muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
                            muse_push_op(tokenizer, MuseEmitOp::Text(&hdr), &mut token_ids, &mut vision_token_positions);
                            muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
                            muse_push_op(tokenizer, MuseEmitOp::Text(&atem), &mut token_ids, &mut vision_token_positions);
                            let op = if tc_i + 1 == msg.tool_calls.len() && !same_next {
                                MuseEmitOp::Eot
                            } else {
                                MuseEmitOp::Eom
                            };
                            muse_push_op(tokenizer, op, &mut token_ids, &mut vision_token_positions);
                        }
                    } else if has_body || reasoning.is_none() {
                        muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
                        muse_push_op(tokenizer, MuseEmitOp::Text("assistant to=user"), &mut token_ids, &mut vision_token_positions);
                        muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
                        emit_parts(&msg.content, &mut token_ids, &mut vision_token_positions);
                        muse_push_op(tokenizer, MuseEmitOp::Eot, &mut token_ids, &mut vision_token_positions);
                    }
                }
                _ => {}
            }
        }

        if opts.add_generation_prompt {
            muse_push_op(tokenizer, MuseEmitOp::Start, &mut token_ids, &mut vision_token_positions);
            muse_push_op(tokenizer, MuseEmitOp::Text("assistant"), &mut token_ids, &mut vision_token_positions);
            if tools_json.is_empty() && skip_thinking {
                muse_push_op(tokenizer, MuseEmitOp::Text(" to=user"), &mut token_ids, &mut vision_token_positions);
                muse_push_op(tokenizer, MuseEmitOp::Message, &mut token_ids, &mut vision_token_positions);
            }
        }

        Ok(EncodedChatPrompt {
            token_ids,
            image_count,
            vision_token_positions,
        })
    }

    /// Render raw OpenAI/ATEM JSON messages, tools (including `namespace` & `defer_loading`),
    /// and optional `response_format` JSON schema into a Muse ATEM prompt string.
    ///
    /// Supports `image`/`input_image`/`image_url` (`<|patch|>`), `video`/`input_video`/`video_url`
    /// (`<|video|>`), `render_timestamp` + `timestamp`, `recipient`, `end_turn`, and `reasoning`.
    pub fn render_from_json(
        &self,
        messages: &[serde_json::Value],
        tools: &[serde_json::Value],
        opts: &ChatEncodingOptions,
        response_format: Option<&serde_json::Value>,
    ) -> Result<String> {
        let (strength, skip_thinking) = muse_resolve_reasoning_strength(opts)?;
        let (instructions, rest) = match messages.first() {
            Some(m)
                if matches!(
                    m.get("role").and_then(serde_json::Value::as_str),
                    Some("system" | "developer")
                ) =>
            {
                (
                    Some(Self::render_json_content_string(m.get("content"))),
                    &messages[1..],
                )
            }
            _ => (None, messages),
        };

        let mut out = String::with_capacity(512);
        if let Some(bos) = &self.bos_token {
            out.push_str(bos);
        }
        out.push_str(TOK_MUSE_START);
        out.push_str("system");
        out.push_str(TOK_MUSE_MESSAGE);
        out.push_str(&self.build_system_body(
            instructions.as_deref(),
            tools,
            response_format,
            strength,
        ));
        out.push_str(TOK_MUSE_EOT);

        for (idx, msg) in rest.iter().enumerate() {
            let role = msg
                .get("role")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let next_role = rest
                .get(idx + 1)
                .and_then(|m| m.get("role"))
                .and_then(serde_json::Value::as_str);
            let end_token = if next_role == Some(role) {
                TOK_MUSE_EOM
            } else {
                TOK_MUSE_EOT
            };
            match role {
                "system" | "developer" => {
                    out.push_str(TOK_MUSE_START);
                    out.push_str(role);
                    out.push_str(TOK_MUSE_MESSAGE);
                    out.push_str(&Self::render_json_content_string(msg.get("content")));
                    out.push_str(TOK_MUSE_EOT);
                }
                "user" => {
                    out.push_str(TOK_MUSE_START);
                    out.push_str("user");
                    out.push_str(TOK_MUSE_MESSAGE);
                    if muse_json_truthy(msg.get("render_timestamp")) {
                        if let Some(ts) = msg
                            .get("timestamp")
                            .and_then(serde_json::Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            out.push('[');
                            out.push_str(&muse_esc_header(ts));
                            out.push_str("] ");
                        }
                    }
                    out.push_str(&Self::render_json_content_string(msg.get("content")));
                    out.push_str(TOK_MUSE_EOT);
                }
                "tool" => {
                    let tname = muse_resolve_tool_name_json(messages, msg)?;
                    out.push_str(TOK_MUSE_START);
                    out.push_str("tool ");
                    out.push_str(&muse_esc_header(&tname));
                    out.push_str(TOK_MUSE_MESSAGE);
                    out.push_str("<tool_output name=\"");
                    out.push_str(&muse_esc_attr(&tname));
                    out.push_str("\">\n");
                    out.push_str(&Self::render_json_content_string(msg.get("content")));
                    out.push_str("\n</tool_output>");
                    out.push_str(TOK_MUSE_EOT);
                }
                "assistant" => {
                    let reasoning = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(serde_json::Value::as_str)
                        .filter(|s| !s.is_empty());
                    if let Some(r) = reasoning {
                        out.push_str(TOK_MUSE_START);
                        out.push_str("assistant to=self");
                        out.push_str(TOK_MUSE_MESSAGE);
                        out.push_str(&muse_esc(r));
                        out.push_str(TOK_MUSE_EOM);
                    }
                    let body = Self::render_json_content_string(msg.get("content"));
                    let tcs = msg
                        .get("tool_calls")
                        .and_then(serde_json::Value::as_array)
                        .filter(|a| !a.is_empty());
                    if let Some(tcs) = tcs {
                        if !body.is_empty() {
                            out.push_str(TOK_MUSE_START);
                            out.push_str("assistant to=commentary");
                            out.push_str(TOK_MUSE_MESSAGE);
                            out.push_str(&body);
                            out.push_str(TOK_MUSE_EOM);
                        }
                        for (tc_i, tc) in tcs.iter().enumerate() {
                            let fn_obj = tc.get("function").unwrap_or(tc);
                            let name = fn_obj
                                .get("name")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("");
                            let args = fn_obj
                                .get("arguments")
                                .unwrap_or(&serde_json::Value::Null);
                            out.push_str(TOK_MUSE_START);
                            out.push_str("assistant to=");
                            out.push_str(&muse_esc_header(name));
                            out.push_str(TOK_MUSE_MESSAGE);
                            out.push_str(&muse_render_atem_call(name, args)?);
                            out.push_str(if tc_i + 1 == tcs.len() {
                                end_token
                            } else {
                                TOK_MUSE_EOM
                            });
                        }
                    } else if !body.is_empty() || reasoning.is_none() {
                        let recipient = msg
                            .get("recipient")
                            .and_then(serde_json::Value::as_str)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("user");
                        let end_turn = match recipient {
                            "user" => true,
                            "self" | "commentary" => false,
                            _ => msg
                                .get("end_turn")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false),
                        };
                        out.push_str(TOK_MUSE_START);
                        out.push_str("assistant to=");
                        out.push_str(&muse_esc_header(recipient));
                        out.push_str(TOK_MUSE_MESSAGE);
                        out.push_str(&body);
                        out.push_str(if end_turn { TOK_MUSE_EOT } else { TOK_MUSE_EOM });
                    }
                }
                _ => {}
            }
        }

        if opts.add_generation_prompt {
            out.push_str(TOK_MUSE_START);
            out.push_str("assistant");
            if tools.is_empty() && skip_thinking {
                out.push_str(" to=user");
                out.push_str(TOK_MUSE_MESSAGE);
            }
        }
        Ok(out)
    }
}
